import CLamABI
import Foundation
import Metal
import QuartzCore

public struct LamCallRequest: @unchecked Sendable {
    public let bundle: String
    public let kernel: String
    public let backend: LamBackend
    public let dims: [String: Int32]
    public let inputs: [String: Any]
    public let outBuffers: [String: String] // output param name -> existing LamBuffer ID
    public let jobId: String?

    public init(
        bundle: String,
        kernel: String,
        backend: LamBackend = .metal,
        dims: [String: Int32] = [:],
        inputs: [String: Any] = [:],
        outBuffers: [String: String] = [:],
        jobId: String? = nil
    ) {
        self.bundle = bundle
        self.kernel = kernel
        self.backend = backend
        self.dims = dims
        self.inputs = inputs
        self.outBuffers = outBuffers
        self.jobId = jobId
    }
}

public struct LamBwdRequest: @unchecked Sendable {
    public let tapeId: String
    public let cotangents: [String: Any]
    public let outBuffers: [String: String]

    public init(tapeId: String, cotangents: [String: Any] = [:], outBuffers: [String: String] = [:]) {
        self.tapeId = tapeId
        self.cotangents = cotangents
        self.outBuffers = outBuffers
    }
}

public struct LamCallResult: @unchecked Sendable {
    public let outputs: [String: Any]
    public let outputBufs: [String: LamBufferInfo]
    public let gpuMs: Double
    public let faultBits: UInt32

    public init(outputs: [String: Any], outputBufs: [String: LamBufferInfo] = [:], gpuMs: Double, faultBits: UInt32) {
        self.outputs = outputs
        self.outputBufs = outputBufs
        self.gpuMs = gpuMs
        self.faultBits = faultBits
    }
}

public struct LamFwdResult: @unchecked Sendable {
    public let outputs: [String: Any]
    public let outputBufs: [String: LamBufferInfo]
    public let tapeId: String
    public let gpuMs: Double
    public let faultBits: UInt32

    public init(outputs: [String: Any], outputBufs: [String: LamBufferInfo] = [:], tapeId: String, gpuMs: Double, faultBits: UInt32) {
        self.outputs = outputs
        self.outputBufs = outputBufs
        self.tapeId = tapeId
        self.gpuMs = gpuMs
        self.faultBits = faultBits
    }
}

public final class LamExecutor: @unchecked Sendable {
    private final class TapeRecord {
        let bundle: LamLoadedBundle
        let kernelIndex: UInt32
        let kernelMeta: LamManifestKernel
        let dims: [String: Int32]
        let ptr: UnsafeMutableRawPointer
        init(bundle: LamLoadedBundle, kernelIndex: UInt32, kernelMeta: LamManifestKernel, dims: [String: Int32], ptr: UnsafeMutableRawPointer) {
            self.bundle = bundle
            self.kernelIndex = kernelIndex
            self.kernelMeta = kernelMeta
            self.dims = dims
            self.ptr = ptr
        }
        deinit {
            bundle.descriptor.pointee.destroy_tape?(kernelIndex, ptr)
        }
    }

    public let device: MTLDevice
    public let commandQueue: MTLCommandQueue
    public let loader: LamPluginLoader
    public let buffers: LamBufferTable
    private let execQueue = DispatchQueue(label: "lam.executor", qos: .userInitiated)

    private let stateLock = NSLock()
    private var cancelledJobs: Set<String> = []
    private var tapes: [String: TapeRecord] = [:]

    // Reusable 256KB uniform host slab for batched Metal dispatches (grows if needed)
    private var hostSlab: MTLBuffer
    private var faultBuf: MTLBuffer
    // Per-bundle scratch contexts owned exclusively by `execQueue` (keyed by bundle.name so `--watch` reloads evict stale pools)
    private var scratchByBundle: [String: LamScratchContext] = [:]

    public var onProgress: (@Sendable (_ jobId: String, _ step: Int, _ gpuMs: Double) -> Void)?

    public init(device: MTLDevice, commandQueue: MTLCommandQueue, loader: LamPluginLoader, buffers: LamBufferTable) throws {
        self.device = device
        self.commandQueue = commandQueue
        self.loader = loader
        self.buffers = buffers
        guard let hs = device.makeBuffer(length: 256 * 1024, options: .storageModeShared),
              let fb = device.makeBuffer(length: 4, options: .storageModeShared) else {
            throw LamHostError.metalFailure("Failed to allocate executor host slab / fault buffer")
        }
        self.hostSlab = hs
        self.faultBuf = fb
    }

    public func cancel(jobId: String) {
        stateLock.lock()
        cancelledJobs.insert(jobId)
        stateLock.unlock()
    }

    private func isCancelled(_ jobId: String?) -> Bool {
        guard let id = jobId else { return false }
        stateLock.lock()
        let c = cancelledJobs.contains(id)
        stateLock.unlock()
        return c
    }

    private func clearCancel(_ jobId: String?) {
        guard let id = jobId else { return }
        stateLock.lock()
        cancelledJobs.remove(id)
        stateLock.unlock()
    }

    public func destroyTape(id: String) -> Bool {
        stateLock.lock()
        let removed = tapes.removeValue(forKey: id) != nil
        stateLock.unlock()
        return removed
    }

    // MARK: - Async Entry Points (run off main thread)

    public func call(_ req: LamCallRequest) async throws -> LamCallResult {
        let res = try await batch([req], jobId: req.jobId)
        return res[0]
    }

    /// Executes an ordered batch of kernel calls.
    /// Consecutive Metal calls with `hostSync == false` share one `MTLCommandBuffer` and distinct `hostSlab` offsets;
    /// the executor splits command buffers around `hostSync == true`, `{ backend: "c" }`, or slab capacity boundaries,
    /// checking `jobId` cancellation between command buffers.
    public func batch(_ requests: [LamCallRequest], jobId: String? = nil) async throws -> [LamCallResult] {
        return try await withCheckedThrowingContinuation { cont in
            execQueue.async {
                do {
                    let res = try self.runBatchSync(requests, jobId: jobId)
                    cont.resume(returning: res)
                } catch {
                    cont.resume(throwing: error)
                }
            }
        }
    }

    public func callFwd(_ req: LamCallRequest) async throws -> LamFwdResult {
        return try await withCheckedThrowingContinuation { cont in
            execQueue.async {
                do {
                    let res = try self.runFwdSync(req)
                    cont.resume(returning: res)
                } catch {
                    cont.resume(throwing: error)
                }
            }
        }
    }

    public func callBwd(_ req: LamBwdRequest) async throws -> LamCallResult {
        return try await withCheckedThrowingContinuation { cont in
            execQueue.async {
                do {
                    let res = try self.runBwdSync(tapeId: req.tapeId, cotangents: req.cotangents, outBuffers: req.outBuffers)
                    cont.resume(returning: res)
                } catch {
                    cont.resume(throwing: error)
                }
            }
        }
    }

    // MARK: - Resolution Helpers

    private func resolveBundleAndKernel(bundleName: String, kernelName: String) throws -> (LamLoadedBundle, LamManifestKernel) {
        guard let b = loader.bundle(named: bundleName) else {
            throw LamHostError.notFound("Bundle '\(bundleName)' is not loaded")
        }
        if let km = b.manifest.kernels[kernelName] {
            return (b, km)
        }
        // Also allow matching by short selector when unambiguous
        let matches = b.manifest.kernels.values.filter { $0.selector == kernelName }
        if matches.count == 1 {
            return (b, matches[0])
        }
        throw LamHostError.notFound("Kernel '\(kernelName)' not found in bundle '\(bundleName)'")
    }

    private func lookupInput(_ inputs: [String: Any], param: LamManifestParam) -> Any? {
        if let v = inputs[param.jsKey] { return v }
        if let v = inputs[param.label] { return v }
        if let v = inputs[param.name] { return v }
        let cleanLabel = param.label.replacingOccurrences(of: ".", with: "_")
        if let v = inputs[cleanLabel] { return v }
        if param.name.hasPrefix("in_") {
            let trimmed = String(param.name.dropFirst(3))
            if let v = inputs[trimmed] { return v }
        }
        return nil
    }

    private func lookupOutBuffer(_ outBuffers: [String: String], param: LamManifestParam) -> String? {
        outBuffers[param.jsKey] ?? outBuffers[param.name] ?? outBuffers[param.label]
    }

    private func scratchFor(_ bundle: LamLoadedBundle) throws -> UnsafeMutableRawPointer {
        if let ctx = scratchByBundle[bundle.name], ctx.bundle === bundle {
            return ctx.ptr
        }
        let ctx = try bundle.makeScratchContext()
        scratchByBundle[bundle.name] = ctx
        return ctx.ptr
    }

    private func checkedByteCount(elems: Int, elemSize: Int, label: String) throws -> Int {
        guard elems >= 0 else {
            throw LamHostError.invalidRequest("Negative element count \(elems) for '\(label)'")
        }
        let (bytes, overflow) = elems.multipliedReportingOverflow(by: elemSize)
        guard !overflow else {
            throw LamHostError.invalidRequest("Buffer size overflow for '\(label)'")
        }
        return bytes
    }

    private func resolveDims(
        meta: LamManifestKernel,
        explicit: [String: Int32],
        inputs: [String: Any]
    ) throws -> (dimMap: [String: Int32], dimArray: [Int32]) {
        var dimMap = explicit
        // Infer missing single-symbol dims from input buffer lengths
        for p in meta.inputs where p.kind == "buf" {
            guard let expr = p.dimExpr?.trimmingCharacters(in: .whitespaces),
                  !expr.contains("*"), Int(expr) == nil, dimMap[expr] == nil else { continue }
            if let bufId = lookupInput(inputs, param: p) as? String,
               let info = try? buffers.info(id: bufId) {
                let count = p.metalSize > 0 ? (info.byteLength / p.metalSize) : info.length
                dimMap[expr] = Int32(count)
            }
        }
        var arr: [Int32] = []
        arr.reserveCapacity(meta.dims.count)
        for dp in meta.dims {
            guard let v = dimMap[dp] else {
                throw LamHostError.invalidRequest("Missing dimension '\(dp)' for kernel '\(meta.selector)'")
            }
            if v < 0 {
                throw LamHostError.invalidRequest("Negative dimension '\(dp)' = \(v)")
            }
            arr.append(v)
        }
        return (dimMap, arr)
    }

    private func ensureHostSlab(bytes: Int) throws {
        if hostSlab.length >= bytes { return }
        guard let fresh = device.makeBuffer(length: max(bytes, hostSlab.length * 2), options: .storageModeShared) else {
            throw LamHostError.metalFailure("Failed to grow hostSlab to \(bytes) bytes")
        }
        hostSlab = fresh
    }

    // MARK: - Synchronous Batch Execution (runs on execQueue)

    private struct PendingMetalOp {
        let resultIndex: Int
        let bundle: LamLoadedBundle
        let meta: LamManifestKernel
        let hostOffset: Int
        let allocatedOutBufs: [(key: String, id: String, buffer: MTLBuffer, didSwap: Bool, autoAllocated: Bool)]
        let readerIds: [String]
    }

    private func runBatchSync(_ requests: [LamCallRequest], jobId: String?) throws -> [LamCallResult] {
        defer { clearCancel(jobId) }
        var results = [LamCallResult?](repeating: nil, count: requests.count)

        var cbPtr: UnsafeMutableRawPointer? = nil
        var encPtr: UnsafeMutableRawPointer? = nil
        var slabOffset: Int = 0
        var pending: [PendingMetalOp] = []
        var pendingWritesById: [String: MTLBuffer] = [:]
        var stepCounter = 0

        func cleanupPendingOnError() {
            if let ep = encPtr {
                let enc = Unmanaged<AnyObject>.fromOpaque(ep).takeRetainedValue() as! MTLComputeCommandEncoder
                enc.endEncoding()
                encPtr = nil
            }
            if let cp = cbPtr {
                _ = Unmanaged<AnyObject>.fromOpaque(cp).takeRetainedValue()
                cbPtr = nil
            }
            for op in pending {
                for w in op.allocatedOutBufs {
                    buffers.abortWriter(id: w.id)
                    if w.autoAllocated {
                        _ = buffers.dispose(id: w.id)
                    }
                }
                for rid in op.readerIds {
                    buffers.releaseReader(id: rid)
                }
            }
            pending.removeAll(keepingCapacity: true)
            pendingWritesById.removeAll(keepingCapacity: true)
            slabOffset = 0
        }

        defer {
            // Guarantees no leaked CB/encoder or pinned/leaked buffers if any error throws out of runBatchSync.
            if !pending.isEmpty || encPtr != nil || cbPtr != nil {
                cleanupPendingOnError()
            }
        }

        func flushPending() throws {
            guard !pending.isEmpty || cbPtr != nil else { return }
            let opsToFinish = pending
            pending.removeAll(keepingCapacity: true)
            pendingWritesById.removeAll(keepingCapacity: true)
            slabOffset = 0

            if let ep = encPtr {
                let enc = Unmanaged<AnyObject>.fromOpaque(ep).takeRetainedValue() as! MTLComputeCommandEncoder
                enc.endEncoding()
                encPtr = nil
            }
            var gpuMs: Double = 0
            if let cp = cbPtr {
                let cb = Unmanaged<AnyObject>.fromOpaque(cp).takeRetainedValue() as! MTLCommandBuffer
                cbPtr = nil
                cb.commit()
                cb.waitUntilCompleted()
                if cb.gpuEndTime > cb.gpuStartTime {
                    gpuMs = (cb.gpuEndTime - cb.gpuStartTime) * 1000.0
                }
            }
            let faultBits = faultBuf.contents().load(as: UInt32.self)
            let slabBase = UnsafeRawPointer(hostSlab.contents())
            let perOpGpuMs = opsToFinish.isEmpty ? 0.0 : (gpuMs / Double(opsToFinish.count))

            for (opIdx, op) in opsToFinish.enumerated() {
                // Always commit writers and release readers for every op in the completed CB
                var outDict: [String: Any] = [:]
                var outBufInfos: [String: LamBufferInfo] = [:]
                for w in op.allocatedOutBufs {
                    buffers.commitWriter(id: w.id, buffer: w.buffer, didSwap: w.didSwap)
                    outDict[w.key] = w.id
                    if let info = try? buffers.info(id: w.id) {
                        outBufInfos[w.key] = info
                    }
                }
                for rid in op.readerIds {
                    buffers.releaseReader(id: rid)
                }
                // Unpack scalar/struct outputs directly from hostSlab
                do {
                    for p in op.meta.outputs where p.kind == "val" {
                        let hOff = p.hostOffset ?? 0
                        let val = try LamValueCodec.unpack(
                            from: slabBase,
                            offset: op.hostOffset + hOff,
                            typeName: p.type,
                            structs: op.bundle.manifest.structs,
                            backend: .metal
                        )
                        outDict[p.jsKey] = val
                    }
                } catch {
                    // Release remaining ops' readers/writers before rethrowing
                    for rem in opsToFinish[(opIdx + 1)...] {
                        for w in rem.allocatedOutBufs { buffers.commitWriter(id: w.id, buffer: w.buffer, didSwap: w.didSwap) }
                        for rid in rem.readerIds { buffers.releaseReader(id: rid) }
                    }
                    throw error
                }
                results[op.resultIndex] = LamCallResult(outputs: outDict, outputBufs: outBufInfos, gpuMs: perOpGpuMs, faultBits: faultBits)
                stepCounter += 1
                if let jid = jobId {
                    onProgress?(jid, stepCounter, perOpGpuMs)
                }
            }
        }

        for (idx, req) in requests.enumerated() {
            if isCancelled(jobId ?? req.jobId) {
                try flushPending()
                throw LamHostError.cancelled(jobId ?? req.jobId ?? "")
            }

            let (bundle, meta) = try resolveBundleAndKernel(bundleName: req.bundle, kernelName: req.kernel)
            let (dimMap, dimArr) = try resolveDims(meta: meta, explicit: req.dims, inputs: req.inputs)

            if req.backend == .c {
                // Flush any in-flight Metal work before running CPU C99
                try flushPending()
                if isCancelled(jobId ?? req.jobId) {
                    throw LamHostError.cancelled(jobId ?? req.jobId ?? "")
                }
                let cRes = try runOneCSync(bundle: bundle, meta: meta, dimMap: dimMap, dimArr: dimArr, req: req)
                results[idx] = cRes
                stepCounter += 1
                if let jid = jobId {
                    onProgress?(jid, stepCounter, cRes.gpuMs)
                }
                continue
            }

            // Metal path: split before hostSync kernels, WAW on a pending output buffer, or hostSlab overflow
            let needHostBytes = max(16, meta.hostBytes)
            var hasWAW = false
            for p in meta.outputs where p.kind == "buf" {
                if let existingId = lookupOutBuffer(req.outBuffers, param: p), pendingWritesById[existingId] != nil {
                    hasWAW = true
                    break
                }
            }
            if (meta.hostSync || hasWAW) && !pending.isEmpty {
                try flushPending()
                if isCancelled(jobId ?? req.jobId) {
                    throw LamHostError.cancelled(jobId ?? req.jobId ?? "")
                }
            }
            if slabOffset + needHostBytes > hostSlab.length {
                if !pending.isEmpty {
                    try flushPending()
                    if isCancelled(jobId ?? req.jobId) {
                        throw LamHostError.cancelled(jobId ?? req.jobId ?? "")
                    }
                }
                try ensureHostSlab(bytes: needHostBytes)
            }
            if pending.isEmpty {
                memset(faultBuf.contents(), 0, 4)
            }

            // Acquire input buffers & pack input values (forwarding intra-batch COW writes to avoid RAW staleness)
            var readerIds: [String] = []
            var inBufPtrs: [UnsafeRawPointer?] = []
            var inValDatas: [Data] = []
            do {
                for p in meta.inputs {
                    if p.kind == "buf" {
                        guard let bid = lookupInput(req.inputs, param: p) as? String else {
                            throw LamHostError.invalidRequest("Missing buffer input '\(p.label)' for '\(meta.selector)'")
                        }
                        let (acquiredBuf, byteLen, _) = try buffers.acquireReader(id: bid)
                        readerIds.append(bid)
                        let mtlBuf = pendingWritesById[bid] ?? acquiredBuf
                        let wantElems = try LamValueCodec.evalDimExpr(p.dimExpr, dims: dimMap)
                        let wantBytes = try checkedByteCount(elems: wantElems, elemSize: p.metalSize, label: p.label)
                        if byteLen < wantBytes {
                            throw LamHostError.invalidRequest("Input buffer '\(p.label)' has \(byteLen)B, need \(wantBytes)B")
                        }
                        inBufPtrs.append(Unmanaged.passUnretained(mtlBuf as AnyObject).toOpaque())
                    } else {
                        let rawVal = lookupInput(req.inputs, param: p)
                        let packed = try LamValueCodec.pack(rawVal, typeName: p.type, structs: bundle.manifest.structs, backend: .metal)
                        inValDatas.append(packed)
                    }
                }
            } catch {
                for rid in readerIds { buffers.releaseReader(id: rid) }
                throw error
            }

            // Acquire or allocate output buffers
            var outBufPtrs: [UnsafeMutableRawPointer?] = []
            var outWrites: [(key: String, id: String, buffer: MTLBuffer, didSwap: Bool, autoAllocated: Bool)] = []
            var autoAllocIds: [String] = []
            do {
                for p in meta.outputs where p.kind == "buf" {
                    let wantElems = try LamValueCodec.evalDimExpr(p.dimExpr, dims: dimMap)
                    let wantBytes = try checkedByteCount(elems: wantElems, elemSize: p.metalSize, label: p.jsKey)
                    let outId: String
                    let isAuto: Bool
                    if let existingId = lookupOutBuffer(req.outBuffers, param: p) {
                        outId = existingId
                        isAuto = false
                    } else {
                        let info = try buffers.alloc(dtype: p.type, length: wantElems, elemBytes: max(1, p.metalSize))
                        outId = info.id
                        isAuto = true
                        autoAllocIds.append(outId)
                    }
                    let (wBuf, wLen, swapped) = try buffers.acquireWriter(id: outId, partial: false)
                    if wLen < wantBytes {
                        buffers.abortWriter(id: outId)
                        throw LamHostError.invalidRequest("Output buffer '\(p.jsKey)' has \(wLen)B, need \(wantBytes)B")
                    }
                    outWrites.append((p.jsKey, outId, wBuf, swapped, isAuto))
                    outBufPtrs.append(Unmanaged.passUnretained(wBuf as AnyObject).toOpaque())
                }
            } catch {
                for w in outWrites { buffers.abortWriter(id: w.id) }
                for id in autoAllocIds { _ = buffers.dispose(id: id) }
                for rid in readerIds { buffers.releaseReader(id: rid) }
                throw error
            }

            // Call encode_metal
            let myOffset = slabOffset
            slabOffset += (needHostBytes + 15) & ~15

            guard let encodeMetal = bundle.descriptor.pointee.encode_metal else {
                for w in outWrites { buffers.abortWriter(id: w.id) }
                for id in autoAllocIds { _ = buffers.dispose(id: id) }
                for rid in readerIds { buffers.releaseReader(id: rid) }
                throw LamHostError.abiMismatch("Bundle missing encode_metal")
            }
            let scratchPtr: UnsafeMutableRawPointer
            let psoPtrs: [UnsafeRawPointer?]
            do {
                scratchPtr = try scratchFor(bundle)
                psoPtrs = try bundle.ensurePsoPointers()
            } catch {
                for w in outWrites { buffers.abortWriter(id: w.id) }
                for id in autoAllocIds { _ = buffers.dispose(id: id) }
                for rid in readerIds { buffers.releaseReader(id: rid) }
                throw error
            }

            let status: Int32 = withPackedValPointers(inValDatas) { inValPtrs in
                dimArr.withUnsafeBufferPointer { dimBP in
                    inBufPtrs.withUnsafeBufferPointer { inBBP in
                        outBufPtrs.withUnsafeBufferPointer { outBBP in
                            psoPtrs.withUnsafeBufferPointer { psoBP in
                                encodeMetal(
                                    UInt32(meta.index),
                                    Unmanaged.passUnretained(device as AnyObject).toOpaque(),
                                    Unmanaged.passUnretained(commandQueue as AnyObject).toOpaque(),
                                    &cbPtr,
                                    &encPtr,
                                    Unmanaged.passUnretained(hostSlab as AnyObject).toOpaque(),
                                    myOffset,
                                    Unmanaged.passUnretained(faultBuf as AnyObject).toOpaque(),
                                    scratchPtr,
                                    psoBP.baseAddress,
                                    dimBP.baseAddress,
                                    inBBP.baseAddress,
                                    inValPtrs,
                                    outBBP.baseAddress,
                                    nil
                                )
                            }
                        }
                    }
                }
            }
            if status != 0 {
                for w in outWrites { buffers.abortWriter(id: w.id) }
                for id in autoAllocIds { _ = buffers.dispose(id: id) }
                for rid in readerIds { buffers.releaseReader(id: rid) }
                throw LamHostError.kernelError(status, "encode_metal failed for '\(meta.selector)'")
            }

            for w in outWrites {
                pendingWritesById[w.id] = w.buffer
            }
            pending.append(PendingMetalOp(
                resultIndex: idx,
                bundle: bundle,
                meta: meta,
                hostOffset: myOffset,
                allocatedOutBufs: outWrites,
                readerIds: readerIds
            ))

            if meta.hostSync {
                try flushPending()
            }
        }

        try flushPending()
        return results.map { $0! }
    }

    private func runOneCSync(
        bundle: LamLoadedBundle,
        meta: LamManifestKernel,
        dimMap: [String: Int32],
        dimArr: [Int32],
        req: LamCallRequest
    ) throws -> LamCallResult {
        guard let callC = bundle.descriptor.pointee.call_c else {
            throw LamHostError.abiMismatch("Bundle missing call_c")
        }
        var readerIds: [String] = []
        var inBufPtrs: [UnsafeRawPointer?] = []
        var inValDatas: [Data] = []
        defer {
            for rid in readerIds { buffers.releaseReader(id: rid) }
        }
        for p in meta.inputs {
            if p.kind == "buf" {
                guard let bid = lookupInput(req.inputs, param: p) as? String else {
                    throw LamHostError.invalidRequest("Missing buffer input '\(p.label)' for '\(meta.selector)'")
                }
                let (mtlBuf, byteLen, _) = try buffers.acquireReader(id: bid)
                readerIds.append(bid)
                let wantElems = try LamValueCodec.evalDimExpr(p.dimExpr, dims: dimMap)
                let wantBytes = try checkedByteCount(elems: wantElems, elemSize: p.metalSize, label: p.label)
                if byteLen < wantBytes {
                    throw LamHostError.invalidRequest("Input buffer '\(p.label)' has \(byteLen)B, need \(wantBytes)B")
                }
                inBufPtrs.append(UnsafeRawPointer(mtlBuf.contents()))
            } else {
                let rawVal = lookupInput(req.inputs, param: p)
                let packed = try LamValueCodec.pack(rawVal, typeName: p.type, structs: bundle.manifest.structs, backend: .c)
                inValDatas.append(packed)
            }
        }

        var outBufPtrs: [UnsafeMutableRawPointer?] = []
        var outWrites: [(key: String, id: String, buffer: MTLBuffer, didSwap: Bool)] = []
        var autoAllocIds: [String] = []
        var outValParams: [LamManifestParam] = []
        var outValDatas: [Data] = []
        var committed = false
        defer {
            if !committed {
                for w in outWrites { buffers.abortWriter(id: w.id) }
                for id in autoAllocIds { _ = buffers.dispose(id: id) }
            }
        }

        for p in meta.outputs {
            if p.kind == "buf" {
                let wantElems = try LamValueCodec.evalDimExpr(p.dimExpr, dims: dimMap)
                let wantBytes = try checkedByteCount(elems: wantElems, elemSize: p.metalSize, label: p.jsKey)
                let outId: String
                if let existingId = lookupOutBuffer(req.outBuffers, param: p) {
                    outId = existingId
                } else {
                    let info = try buffers.alloc(dtype: p.type, length: wantElems, elemBytes: max(1, p.metalSize))
                    outId = info.id
                    autoAllocIds.append(outId)
                }
                let (wBuf, wLen, swapped) = try buffers.acquireWriter(id: outId, partial: false)
                if wLen < wantBytes {
                    buffers.abortWriter(id: outId)
                    throw LamHostError.invalidRequest("Output buffer '\(p.jsKey)' has \(wLen)B, need \(wantBytes)B")
                }
                outWrites.append((p.jsKey, outId, wBuf, swapped))
                outBufPtrs.append(wBuf.contents())
            } else {
                outValParams.append(p)
                outValDatas.append(Data(count: max(8, p.cSize)))
            }
        }

        let t0 = CACurrentMediaTime()
        var flt: UInt32 = 0
        let status: Int32 = withPackedValPointers(inValDatas) { inValPtrs in
            withMutableValPointers(&outValDatas) { outValPtrs in
                dimArr.withUnsafeBufferPointer { dimBP in
                    inBufPtrs.withUnsafeBufferPointer { inBBP in
                        outBufPtrs.withUnsafeBufferPointer { outBBP in
                            callC(
                                UInt32(meta.index),
                                dimBP.baseAddress,
                                inBBP.baseAddress,
                                inValPtrs,
                                outBBP.baseAddress,
                                outValPtrs,
                                &flt
                            )
                        }
                    }
                }
            }
        }
        let elapsedMs = (CACurrentMediaTime() - t0) * 1000.0
        if status != 0 {
            throw LamHostError.kernelError(status, "call_c failed for '\(meta.selector)'")
        }

        var outDict: [String: Any] = [:]
        var outBufInfos: [String: LamBufferInfo] = [:]
        committed = true
        for w in outWrites {
            buffers.commitWriter(id: w.id, buffer: w.buffer, didSwap: w.didSwap)
            outDict[w.key] = w.id
            if let info = try? buffers.info(id: w.id) {
                outBufInfos[w.key] = info
            }
        }
        for (i, p) in outValParams.enumerated() {
            let val = try outValDatas[i].withUnsafeBytes { raw in
                try LamValueCodec.unpack(
                    from: raw.baseAddress!,
                    offset: 0,
                    typeName: p.type,
                    structs: bundle.manifest.structs,
                    backend: .c
                )
            }
            outDict[p.jsKey] = val
        }
        return LamCallResult(outputs: outDict, outputBufs: outBufInfos, gpuMs: elapsedMs, faultBits: flt)
    }

    // MARK: - Split-Tape @grad Execution

    private func runFwdSync(_ req: LamCallRequest) throws -> LamFwdResult {
        let (bundle, meta) = try resolveBundleAndKernel(bundleName: req.bundle, kernelName: req.kernel)
        guard meta.hasGrad, let gradMeta = meta.grad, let encodeFwd = bundle.descriptor.pointee.encode_fwd else {
            throw LamHostError.invalidRequest("Kernel '\(meta.selector)' does not support @grad")
        }
        let (dimMap, dimArr) = try resolveDims(meta: meta, explicit: req.dims, inputs: req.inputs)

        var readerIds: [String] = []
        var inBufPtrs: [UnsafeRawPointer?] = []
        var inValDatas: [Data] = []
        defer { for rid in readerIds { buffers.releaseReader(id: rid) } }

        for p in meta.inputs {
            if p.kind == "buf" {
                guard let bid = lookupInput(req.inputs, param: p) as? String else {
                    throw LamHostError.invalidRequest("Missing buffer input '\(p.label)'")
                }
                let (mtlBuf, byteLen, _) = try buffers.acquireReader(id: bid)
                readerIds.append(bid)
                let wantElems = try LamValueCodec.evalDimExpr(p.dimExpr, dims: dimMap)
                let wantBytes = try checkedByteCount(elems: wantElems, elemSize: p.metalSize, label: p.label)
                if byteLen < wantBytes {
                    throw LamHostError.invalidRequest("Input buffer '\(p.label)' has \(byteLen)B, need \(wantBytes)B")
                }
                inBufPtrs.append(Unmanaged.passUnretained(mtlBuf as AnyObject).toOpaque())
            } else {
                inValDatas.append(try LamValueCodec.pack(lookupInput(req.inputs, param: p), typeName: p.type, structs: bundle.manifest.structs, backend: .metal))
            }
        }

        var outBufPtrs: [UnsafeMutableRawPointer?] = []
        var outWrites: [(key: String, id: String, buffer: MTLBuffer, didSwap: Bool)] = []
        var autoAllocIds: [String] = []
        var committed = false
        var cbPtr: UnsafeMutableRawPointer? = nil
        var encPtr: UnsafeMutableRawPointer? = nil
        var tapePtr: UnsafeMutableRawPointer? = nil
        var tapeOwned = false
        defer {
            if let ep = encPtr {
                (Unmanaged<AnyObject>.fromOpaque(ep).takeRetainedValue() as! MTLComputeCommandEncoder).endEncoding()
                encPtr = nil
            }
            if let cp = cbPtr {
                _ = Unmanaged<AnyObject>.fromOpaque(cp).takeRetainedValue()
                cbPtr = nil
            }
            if !tapeOwned, let tp = tapePtr {
                bundle.descriptor.pointee.destroy_tape?(UInt32(meta.index), tp)
                tapePtr = nil
            }
            if !committed {
                for w in outWrites { buffers.abortWriter(id: w.id) }
                for id in autoAllocIds { _ = buffers.dispose(id: id) }
            }
        }

        for p in gradMeta.primalOutputs where p.kind == "buf" {
            let wantElems = try LamValueCodec.evalDimExpr(p.dimExpr, dims: dimMap)
            let wantBytes = try checkedByteCount(elems: wantElems, elemSize: p.metalSize, label: p.jsKey)
            let outId: String
            if let existingId = lookupOutBuffer(req.outBuffers, param: p) {
                outId = existingId
            } else {
                outId = try buffers.alloc(dtype: p.type, length: wantElems, elemBytes: max(1, p.metalSize)).id
                autoAllocIds.append(outId)
            }
            let (wBuf, wLen, swapped) = try buffers.acquireWriter(id: outId, partial: false)
            if wLen < wantBytes {
                buffers.abortWriter(id: outId)
                throw LamHostError.invalidRequest("Output buffer '\(p.jsKey)' has \(wLen)B, need \(wantBytes)B")
            }
            outWrites.append((p.jsKey, outId, wBuf, swapped))
            outBufPtrs.append(Unmanaged.passUnretained(wBuf as AnyObject).toOpaque())
        }

        // Dedicated hostBuf for fwd (retained by tape so scalar tape leaves stay valid until destroy_tape)
        guard let fwdHostBuf = device.makeBuffer(length: max(16, gradMeta.fwdHostBytes), options: .storageModeShared) else {
            throw LamHostError.metalFailure("Failed to allocate fwdHostBuf")
        }
        let scratchPtr = try scratchFor(bundle)
        let psoPtrs = try bundle.ensurePsoPointers()
        memset(faultBuf.contents(), 0, 4)

        let status: Int32 = withPackedValPointers(inValDatas) { inValPtrs in
            dimArr.withUnsafeBufferPointer { dimBP in
                inBufPtrs.withUnsafeBufferPointer { inBBP in
                    outBufPtrs.withUnsafeBufferPointer { outBBP in
                        psoPtrs.withUnsafeBufferPointer { psoBP in
                            encodeFwd(
                                UInt32(meta.index),
                                Unmanaged.passUnretained(device as AnyObject).toOpaque(),
                                Unmanaged.passUnretained(commandQueue as AnyObject).toOpaque(),
                                &cbPtr,
                                &encPtr,
                                Unmanaged.passUnretained(fwdHostBuf as AnyObject).toOpaque(),
                                0,
                                Unmanaged.passUnretained(faultBuf as AnyObject).toOpaque(),
                                scratchPtr,
                                psoBP.baseAddress,
                                dimBP.baseAddress,
                                inBBP.baseAddress,
                                inValPtrs,
                                outBBP.baseAddress,
                                nil,
                                &tapePtr
                            )
                        }
                    }
                }
            }
        }
        if status != 0 || tapePtr == nil {
            throw LamHostError.kernelError(status, "encode_fwd failed for '\(meta.selector)'")
        }
        if let ep = encPtr {
            (Unmanaged<AnyObject>.fromOpaque(ep).takeRetainedValue() as! MTLComputeCommandEncoder).endEncoding()
            encPtr = nil
        }
        var gpuMs: Double = 0
        if let cp = cbPtr {
            let cb = Unmanaged<AnyObject>.fromOpaque(cp).takeRetainedValue() as! MTLCommandBuffer
            cbPtr = nil
            cb.commit()
            cb.waitUntilCompleted()
            if cb.gpuEndTime > cb.gpuStartTime { gpuMs = (cb.gpuEndTime - cb.gpuStartTime) * 1000.0 }
        }

        let faultBits = faultBuf.contents().load(as: UInt32.self)
        var outDict: [String: Any] = [:]
        var outBufInfos: [String: LamBufferInfo] = [:]
        committed = true
        for w in outWrites {
            buffers.commitWriter(id: w.id, buffer: w.buffer, didSwap: w.didSwap)
            outDict[w.key] = w.id
            if let info = try? buffers.info(id: w.id) {
                outBufInfos[w.key] = info
            }
        }
        let base = UnsafeRawPointer(fwdHostBuf.contents())
        for p in gradMeta.primalOutputs where p.kind == "val" {
            outDict[p.jsKey] = try LamValueCodec.unpack(from: base, offset: p.hostOffset ?? 0, typeName: p.type, structs: bundle.manifest.structs, backend: .metal)
        }

        let tapeId = "tape_" + UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased()
        let rec = TapeRecord(bundle: bundle, kernelIndex: UInt32(meta.index), kernelMeta: meta, dims: dimMap, ptr: tapePtr!)
        tapeOwned = true
        stateLock.lock()
        tapes[tapeId] = rec
        stateLock.unlock()
        return LamFwdResult(outputs: outDict, outputBufs: outBufInfos, tapeId: tapeId, gpuMs: gpuMs, faultBits: faultBits)
    }

    private func runBwdSync(tapeId: String, cotangents: [String: Any], outBuffers: [String: String]) throws -> LamCallResult {
        stateLock.lock()
        let rec = tapes[tapeId]
        stateLock.unlock()
        guard let rec = rec, let gradMeta = rec.kernelMeta.grad, let encodeBwd = rec.bundle.descriptor.pointee.encode_bwd else {
            throw LamHostError.notFound("Tape '\(tapeId)' not found")
        }
        let bundle = rec.bundle
        let allowSingleDOutFallback = (gradMeta.cotInputs.count == 1)

        var readerIds: [String] = []
        var cotBufPtrs: [UnsafeRawPointer?] = []
        var cotValDatas: [Data] = []
        defer { for rid in readerIds { buffers.releaseReader(id: rid) } }

        for p in gradMeta.cotInputs {
            if p.kind == "buf" {
                let raw = lookupInput(cotangents, param: p) ?? (allowSingleDOutFallback ? cotangents["dOut"] : nil)
                guard let bid = raw as? String else {
                    throw LamHostError.invalidRequest("Missing cotangent buffer '\(p.label)'")
                }
                let (mtlBuf, byteLen, _) = try buffers.acquireReader(id: bid)
                readerIds.append(bid)
                let wantElems = try LamValueCodec.evalDimExpr(p.dimExpr, dims: rec.dims)
                let wantBytes = try checkedByteCount(elems: wantElems, elemSize: p.metalSize, label: p.label)
                if byteLen < wantBytes {
                    throw LamHostError.invalidRequest("Cotangent buffer '\(p.label)' has \(byteLen)B, need \(wantBytes)B")
                }
                cotBufPtrs.append(Unmanaged.passUnretained(mtlBuf as AnyObject).toOpaque())
            } else {
                let raw = lookupInput(cotangents, param: p) ?? (allowSingleDOutFallback ? cotangents["dOut"] : nil)
                cotValDatas.append(try LamValueCodec.pack(raw, typeName: p.type, structs: bundle.manifest.structs, backend: .metal))
            }
        }

        var gradBufPtrs: [UnsafeMutableRawPointer?] = []
        var outWrites: [(key: String, id: String, buffer: MTLBuffer, didSwap: Bool)] = []
        var autoAllocIds: [String] = []
        var committed = false
        var cbPtr: UnsafeMutableRawPointer? = nil
        var encPtr: UnsafeMutableRawPointer? = nil
        defer {
            if let ep = encPtr {
                (Unmanaged<AnyObject>.fromOpaque(ep).takeRetainedValue() as! MTLComputeCommandEncoder).endEncoding()
                encPtr = nil
            }
            if let cp = cbPtr {
                _ = Unmanaged<AnyObject>.fromOpaque(cp).takeRetainedValue()
                cbPtr = nil
            }
            if !committed {
                for w in outWrites { buffers.abortWriter(id: w.id) }
                for id in autoAllocIds { _ = buffers.dispose(id: id) }
            }
        }

        for p in gradMeta.gradOutputs where p.kind == "buf" {
            let wantElems = try LamValueCodec.evalDimExpr(p.dimExpr, dims: rec.dims)
            let wantBytes = try checkedByteCount(elems: wantElems, elemSize: p.metalSize, label: p.jsKey)
            let outId: String
            if let existingId = lookupOutBuffer(outBuffers, param: p) {
                outId = existingId
            } else {
                outId = try buffers.alloc(dtype: p.type, length: wantElems, elemBytes: max(1, p.metalSize)).id
                autoAllocIds.append(outId)
            }
            let (wBuf, wLen, swapped) = try buffers.acquireWriter(id: outId, partial: false)
            if wLen < wantBytes {
                buffers.abortWriter(id: outId)
                throw LamHostError.invalidRequest("Grad output buffer '\(p.jsKey)' has \(wLen)B, need \(wantBytes)B")
            }
            outWrites.append((p.jsKey, outId, wBuf, swapped))
            gradBufPtrs.append(Unmanaged.passUnretained(wBuf as AnyObject).toOpaque())
        }

        try ensureHostSlab(bytes: max(16, gradMeta.bwdHostBytes))
        let scratchPtr = try scratchFor(bundle)
        let psoPtrs = try bundle.ensurePsoPointers()
        memset(faultBuf.contents(), 0, 4)

        let status: Int32 = withPackedValPointers(cotValDatas) { cotValPtrs in
            cotBufPtrs.withUnsafeBufferPointer { cotBBP in
                gradBufPtrs.withUnsafeBufferPointer { gradBBP in
                    psoPtrs.withUnsafeBufferPointer { psoBP in
                        encodeBwd(
                            rec.kernelIndex,
                            Unmanaged.passUnretained(device as AnyObject).toOpaque(),
                            Unmanaged.passUnretained(commandQueue as AnyObject).toOpaque(),
                            &cbPtr,
                            &encPtr,
                            Unmanaged.passUnretained(hostSlab as AnyObject).toOpaque(),
                            0,
                            Unmanaged.passUnretained(faultBuf as AnyObject).toOpaque(),
                            scratchPtr,
                            psoBP.baseAddress,
                            rec.ptr,
                            cotBBP.baseAddress,
                            cotValPtrs,
                            gradBBP.baseAddress,
                            nil
                        )
                    }
                }
            }
        }
        if status != 0 {
            throw LamHostError.kernelError(status, "encode_bwd failed for '\(rec.kernelMeta.selector)'")
        }
        if let ep = encPtr {
            (Unmanaged<AnyObject>.fromOpaque(ep).takeRetainedValue() as! MTLComputeCommandEncoder).endEncoding()
            encPtr = nil
        }
        var gpuMs: Double = 0
        if let cp = cbPtr {
            let cb = Unmanaged<AnyObject>.fromOpaque(cp).takeRetainedValue() as! MTLCommandBuffer
            cbPtr = nil
            cb.commit()
            cb.waitUntilCompleted()
            if cb.gpuEndTime > cb.gpuStartTime { gpuMs = (cb.gpuEndTime - cb.gpuStartTime) * 1000.0 }
        }

        let faultBits = faultBuf.contents().load(as: UInt32.self)
        var outDict: [String: Any] = [:]
        var outBufInfos: [String: LamBufferInfo] = [:]
        committed = true
        for w in outWrites {
            buffers.commitWriter(id: w.id, buffer: w.buffer, didSwap: w.didSwap)
            outDict[w.key] = w.id
            if let info = try? buffers.info(id: w.id) {
                outBufInfos[w.key] = info
            }
        }
        let base = UnsafeRawPointer(hostSlab.contents())
        for p in gradMeta.gradOutputs where p.kind == "val" {
            outDict[p.jsKey] = try LamValueCodec.unpack(from: base, offset: p.hostOffset ?? 0, typeName: p.type, structs: bundle.manifest.structs, backend: .metal)
        }
        return LamCallResult(outputs: outDict, outputBufs: outBufInfos, gpuMs: gpuMs, faultBits: faultBits)
    }

    // MARK: - Pointer Array Helpers

    private func withPackedValPointers<R>(_ datas: [Data], _ body: (UnsafePointer<UnsafeRawPointer?>?) -> R) -> R {
        if datas.isEmpty { return body(nil) }
        var ptrs = [UnsafeRawPointer?](repeating: nil, count: datas.count)
        func recurse(_ i: Int) -> R {
            if i == datas.count {
                return ptrs.withUnsafeBufferPointer { body($0.baseAddress) }
            }
            return datas[i].withUnsafeBytes { raw in
                ptrs[i] = raw.baseAddress
                return recurse(i + 1)
            }
        }
        return recurse(0)
    }

    private func withMutableValPointers<R>(_ datas: inout [Data], _ body: (UnsafePointer<UnsafeMutableRawPointer?>?) -> R) -> R {
        if datas.isEmpty { return body(nil) }
        var rawPtrs: [UnsafeMutableRawPointer?] = []
        rawPtrs.reserveCapacity(datas.count)
        let sizes = datas.map { max(1, $0.count) }
        for (i, sz) in sizes.enumerated() {
            let p = UnsafeMutableRawPointer.allocate(byteCount: sz, alignment: 16)
            p.initializeMemory(as: UInt8.self, repeating: 0, count: sz)
            if datas[i].count > 0 {
                // `copyBytes`, not a `withUnsafeBytes` closure around `memcpy`: see `LamBufferTable.writeBytes`.
                datas[i].copyBytes(to: p.assumingMemoryBound(to: UInt8.self), count: datas[i].count)
            }
            rawPtrs.append(p)
        }
        defer {
            for (i, p) in rawPtrs.enumerated() {
                if let p = p {
                    if datas[i].count > 0 {
                        datas[i] = Data(bytes: p, count: datas[i].count)
                    }
                    p.deallocate()
                }
            }
        }
        return rawPtrs.withUnsafeBufferPointer { body($0.baseAddress) }
    }
}
