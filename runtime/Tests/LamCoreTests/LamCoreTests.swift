import Foundation
import Metal
import XCTest
@testable import LamCore

final class LamCoreTests: XCTestCase {
    private static let lamBinLock = NSLock()
    nonisolated(unsafe) private static var cachedLamBin: String? = nil

    static func findLamBinary() throws -> String {
        if let envBin = ProcessInfo.processInfo.environment["LAM_BIN"],
           !envBin.isEmpty,
           FileManager.default.isExecutableFile(atPath: envBin) {
            return envBin
        }
        lamBinLock.lock()
        defer { lamBinLock.unlock() }
        if let cached = cachedLamBin, FileManager.default.isExecutableFile(atPath: cached) {
            return cached
        }
        let thisFile = URL(fileURLWithPath: #filePath)
        let repoRoot = thisFile
            .deletingLastPathComponent() // LamCoreTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // runtime
            .deletingLastPathComponent() // laminate root
        let tmpLam = FileManager.default.temporaryDirectory
            .appendingPathComponent("lam_test_cli_\(ProcessInfo.processInfo.processIdentifier)").path
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        proc.arguments = ["go", "build", "-o", tmpLam, "./cmd/lam"]
        proc.currentDirectoryURL = repoRoot
        try proc.run()
        proc.waitUntilExit()
        guard proc.terminationStatus == 0 else {
            throw LamHostError.metalFailure("Failed to build lam CLI")
        }
        cachedLamBin = tmpLam
        return tmpLam
    }

    private static func buildTestPlugin(in tmpDir: URL) throws -> URL {
        let lamBin = try findLamBinary()
        let layURL = tmpDir.appendingPathComponent("core_suite.lay")
        let src = """
        package test.core

        case class RGB(r: F32, g: F32, b: F32)

        kernel def scale_rgb[N](src: Buf[RGB, N], gain: F32): Buf[RGB, N] = {
          src.view.map { p => RGB(p.r * gain, p.g * gain, p.b * gain) }.toBuf
        }

        kernel def weighted_f64[N](xs: Buf[F64, N], w: F64): (Buf[F64, N], F64) = {
          val scaled = xs.view.map { x => x * w + 1.0 }.toBuf
          val total = scaled.view.sum
          (scaled, total)
        }

        kernel def converge_sqrt(target: F64): F64 = {
          Solver.converge(1.0d, 1e-11d, 40) { x =>
            val next = 0.5d * (x + target / x)
            val diff = next - x
            val res = select(diff < 0.0d, -diff, diff)
            (next, res)
          }
        }

        @grad
        kernel def quad_energy[N](xs: Buf[F64, N], scale: F64): F64 = {
          xs.view.map { x => x * x * scale }.sum
        }
        """
        try src.write(to: layURL, atomically: true, encoding: .utf8)
        let pluginDir = tmpDir.appendingPathComponent("core_suite.lamp")
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: lamBin)
        proc.arguments = ["compile", "-target", "lamp", "-bundle", "core_suite", "-out", pluginDir.path, layURL.path]
        let pipe = Pipe()
        proc.standardError = pipe
        proc.standardOutput = pipe
        try proc.run()
        proc.waitUntilExit()
        if proc.terminationStatus != 0 {
            let out = String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
            throw LamHostError.metalFailure("lam compile failed: \(out)")
        }
        return pluginDir
    }

    // MARK: - 1. Buffer Table COW, Deferred Disposal & Path Security

    func testBufferTableCOWDeferredDisposeAndPathSecurity() throws {
        guard let dev = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device")
        }
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("lam_core_buf_\(UUID().uuidString)")
        let approvedDir = tmp.appendingPathComponent("approved")
        let outsideDir = tmp.appendingPathComponent("outside")
        try FileManager.default.createDirectory(at: approvedDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: outsideDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let goodFile = approvedDir.appendingPathComponent("data.bin")
        let secretFile = outsideDir.appendingPathComponent("secret.bin")
        let escapeLink = approvedDir.appendingPathComponent("escape.bin")
        var fVals: [Float] = [1.5, 2.5, 3.5, 4.5]
        let rawBytes = Data(bytes: &fVals, count: fVals.count * 4)
        try rawBytes.write(to: goodFile)
        try rawBytes.write(to: secretFile)
        try FileManager.default.createSymbolicLink(at: escapeLink, withDestinationURL: secretFile)

        let table = LamBufferTable(device: dev, allowRoots: [approvedDir.path])

        // Approved file loads cleanly
        let loaded = try table.loadFile(pathOrToken: goodFile.path, dtype: "f32")
        XCTAssertEqual(loaded.length, 4)
        XCTAssertEqual(loaded.byteLength, 16)

        // Outside file and symlink escape are rejected
        XCTAssertThrowsError(try table.loadFile(pathOrToken: secretFile.path, dtype: "f32"))
        XCTAssertThrowsError(try table.loadFile(pathOrToken: escapeLink.path, dtype: "f32"))

        // Non-existent child under approved root (even via /private prefix or symlinked parent) resolves inside root
        let pendingOut = approvedDir.appendingPathComponent("new_subdir/snapshot.png")
        let resolvedOut = try table.resolveApprovedPath(pendingOut.path)
        XCTAssertTrue(resolvedOut.hasSuffix("/new_subdir/snapshot.png"))
        let altPrefixOut = pendingOut.path.hasPrefix("/private/")
            ? String(pendingOut.path.dropFirst("/private".count))
            : "/private" + pendingOut.path
        XCTAssertEqual(try table.resolveApprovedPath(altPrefixOut), resolvedOut)

        // Dangling symlink pointing outside approved root is rejected
        let danglingOutside = outsideDir.appendingPathComponent("does_not_exist.png")
        let danglingLink = approvedDir.appendingPathComponent("dangling_escape.png")
        try FileManager.default.createSymbolicLink(at: danglingLink, withDestinationURL: danglingOutside)
        XCTAssertThrowsError(try table.resolveApprovedPath(danglingLink.path))

        // Root "/" approval matches paths cleanly (no "//" prefix bug)
        let rootTable = LamBufferTable(device: dev, allowRoots: ["/"])
        XCTAssertNoThrow(try rootTable.resolveApprovedPath(goodFile.path))

        // Explicit token allows loading outside file
        let tok = table.registerApprovedFile(secretFile.path)
        let fromTok = try table.loadFile(pathOrToken: tok, dtype: "f32")
        XCTAssertEqual(fromTok.length, 4)
        XCTAssertTrue(table.dispose(id: fromTok.id))

        // COW double buffering: reader pins v1 while writer performs partial write -> reader still sees v1
        let (readBufV1, _, v1) = try table.acquireReader(id: loaded.id)
        XCTAssertEqual(v1, 1)
        var newElem: Float = 99.0
        let v2 = try table.writeBytes(id: loaded.id, offset: 4, data: Data(bytes: &newElem, count: 4))
        XCTAssertEqual(v2, 2)

        let oldVal = readBufV1.contents().load(fromByteOffset: 4, as: Float.self)
        XCTAssertEqual(oldVal, 2.5)

        let freshData = try table.readBytes(id: loaded.id, offset: 0, length: 16)
        freshData.withUnsafeBytes { raw in
            let p = raw.bindMemory(to: Float.self)
            XCTAssertEqual(p[0], 1.5)
            XCTAssertEqual(p[1], 99.0)
            XCTAssertEqual(p[2], 3.5)
            XCTAssertEqual(p[3], 4.5)
        }

        // Writer-first then reader isolation + abortWriter does not bump version
        let (wBufPending, _, wSwapped) = try table.acquireWriter(id: loaded.id, partial: true)
        XCTAssertTrue(wSwapped)
        var pendingVal: Float = 777.0
        memcpy(wBufPending.contents(), &pendingVal, 4)
        let (rBufDuringWrite, _, vDuringWrite) = try table.acquireReader(id: loaded.id)
        XCTAssertEqual(vDuringWrite, 2)
        XCTAssertEqual(rBufDuringWrite.contents().load(fromByteOffset: 0, as: Float.self), 1.5)
        table.abortWriter(id: loaded.id)
        XCTAssertEqual(try table.info(id: loaded.id).version, 2)
        table.releaseReader(id: loaded.id)

        // Integer overflow checks throw invalidRequest instead of trapping
        XCTAssertThrowsError(try table.alloc(dtype: "f64", length: Int.max))
        XCTAssertThrowsError(try table.readBytes(id: loaded.id, offset: 8, length: Int.max))
        XCTAssertThrowsError(try table.writeBytes(id: loaded.id, offset: Int.max, data: Data([1])))

        // Deferred disposal: dispose while reader holds buffer -> stays alive until releaseReader
        XCTAssertTrue(table.dispose(id: loaded.id))
        XCTAssertEqual(table.liveCount, 1)
        table.releaseReader(id: loaded.id)
        XCTAssertEqual(table.liveCount, 0)
    }

    // MARK: - 2. Plugin Loading, Metal vs C99, hostSync Batch Splitting, Cancel & Split-Tape @grad

    func testPluginExecutorBatchCancelAndGrad() async throws {
        guard let dev = MTLCreateSystemDefaultDevice(),
              let queue = dev.makeCommandQueue() else {
            throw XCTSkip("No Metal device")
        }
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("lam_core_exec_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let pluginDir = try Self.buildTestPlugin(in: tmp)
        let loader = LamPluginLoader(device: dev, cacheDir: tmp.appendingPathComponent("cache"))
        let loaded = try loader.loadPlugin(directory: pluginDir.path)
        XCTAssertEqual(loaded.name, "core_suite")
        XCTAssertTrue(loaded.manifest.kernels["test.core.converge_sqrt"]?.hostSync == true)
        XCTAssertTrue(loaded.manifest.kernels["test.core.scale_rgb"]?.hostSync == false)

        let buffers = LamBufferTable(device: dev)
        let exec = try LamExecutor(device: dev, commandQueue: queue, loader: loader, buffers: buffers)

        // A. F32 struct buffer Metal vs C99 parity
        let nRgb = 8
        let rgbIn = try buffers.alloc(dtype: "vec3f32", length: nRgb)
        var rgbArr = [Float](repeating: 0, count: nRgb * 3)
        for i in 0..<(nRgb * 3) { rgbArr[i] = Float(i + 1) * 0.25 }
        _ = try buffers.writeBytes(id: rgbIn.id, offset: 0, data: Data(bytes: &rgbArr, count: rgbArr.count * 4))

        let rgbM = try await exec.call(LamCallRequest(bundle: "core_suite", kernel: "scale_rgb", backend: .metal, inputs: ["src": rgbIn.id, "gain": 2.5]))
        let rgbC = try await exec.call(LamCallRequest(bundle: "core_suite", kernel: "scale_rgb", backend: .c, inputs: ["src": rgbIn.id, "gain": 2.5]))
        XCTAssertEqual(rgbM.faultBits, 0)
        XCTAssertEqual(rgbC.faultBits, 0)
        let outMId = try XCTUnwrap(rgbM.outputs["out"] as? String)
        let outCId = try XCTUnwrap(rgbC.outputs["out"] as? String)
        XCTAssertNotNil(rgbM.outputBufs["out"])
        let mBytes = try buffers.readBytes(id: outMId, offset: 0, length: nil)
        let cBytes = try buffers.readBytes(id: outCId, offset: 0, length: nil)
        mBytes.withUnsafeBytes { mr in
            cBytes.withUnsafeBytes { cr in
                let mp = mr.bindMemory(to: Float.self)
                let cp = cr.bindMemory(to: Float.self)
                for i in 0..<(nRgb * 3) {
                    XCTAssertEqual(mp[i], cp[i], accuracy: 1e-5)
                    XCTAssertEqual(mp[i], rgbArr[i] * 2.5, accuracy: 1e-5)
                }
            }
        }

        // A2. Intra-batch COW read-after-write chaining while an active reader pins the shared buffer
        let chainBuf = try buffers.alloc(dtype: "vec3f32", length: nRgb)
        let (pinnedOld, _, _) = try buffers.acquireReader(id: chainBuf.id)
        let chainRes = try await exec.batch([
            LamCallRequest(bundle: "core_suite", kernel: "scale_rgb", backend: .metal, inputs: ["src": rgbIn.id, "gain": 2.0], outBuffers: ["out": chainBuf.id]),
            LamCallRequest(bundle: "core_suite", kernel: "scale_rgb", backend: .metal, inputs: ["src": chainBuf.id, "gain": 3.0]),
        ])
        XCTAssertEqual(pinnedOld.contents().load(as: Float.self), 0.0, accuracy: 1e-6)
        buffers.releaseReader(id: chainBuf.id)
        let chainOutId = try XCTUnwrap(chainRes[1].outputs["out"] as? String)
        let chainBytes = try buffers.readBytes(id: chainOutId, offset: 0, length: nil)
        chainBytes.withUnsafeBytes { cr in
            let cp = cr.bindMemory(to: Float.self)
            for i in 0..<(nRgb * 3) {
                XCTAssertEqual(cp[i], rgbArr[i] * 6.0, accuracy: 1e-4)
            }
        }

        // B. Batch mixing ordinary Metal + hostSync (converge_sqrt) + ordinary Metal matches separate calls
        let nF64 = 16
        let xsBuf = try buffers.alloc(dtype: "f64", length: nF64)
        var xs = (0..<nF64).map { Double($0 + 1) * 0.5 }
        _ = try buffers.writeBytes(id: xsBuf.id, offset: 0, data: Data(bytes: &xs, count: xs.count * 8))

        let sepSqrt = try await exec.call(LamCallRequest(bundle: "core_suite", kernel: "converge_sqrt", backend: .metal, inputs: ["target": 9.0]))
        let sepWeighted = try await exec.call(LamCallRequest(bundle: "core_suite", kernel: "weighted_f64", backend: .metal, inputs: ["xs": xsBuf.id, "w": 3.0]))
        let batchRes = try await exec.batch([
            LamCallRequest(bundle: "core_suite", kernel: "scale_rgb", backend: .metal, inputs: ["src": rgbIn.id, "gain": 2.5]),
            LamCallRequest(bundle: "core_suite", kernel: "converge_sqrt", backend: .metal, inputs: ["target": 9.0]),
            LamCallRequest(bundle: "core_suite", kernel: "weighted_f64", backend: .metal, inputs: ["xs": xsBuf.id, "w": 3.0]),
        ])
        XCTAssertEqual(batchRes.count, 3)
        let sqrtVal = try XCTUnwrap(batchRes[1].outputs["out"] as? Double)
        let sepSqrtVal = try XCTUnwrap(sepSqrt.outputs["out"] as? Double)
        XCTAssertEqual(sqrtVal, 3.0, accuracy: 1e-10)
        XCTAssertEqual(sqrtVal, sepSqrtVal, accuracy: 1e-12)
        let wSum = try XCTUnwrap(batchRes[2].outputs["out_1"] as? Double)
        let sepWSum = try XCTUnwrap(sepWeighted.outputs["out_1"] as? Double)
        XCTAssertEqual(wSum, sepWSum, accuracy: 1e-12)

        // C. Chunked solve cancellation between command buffers
        final class StepBox: @unchecked Sendable {
            private let lock = NSLock()
            private var _value = 0
            var value: Int {
                get { lock.lock(); defer { lock.unlock() }; return _value }
                set { lock.lock(); _value = newValue; lock.unlock() }
            }
        }
        let cancelJob = "job_cancel_test"
        let stepsBox = StepBox()
        exec.onProgress = { jid, step, _ in
            if jid == cancelJob {
                stepsBox.value = step
                if step >= 2 { exec.cancel(jobId: cancelJob) }
            }
        }
        let manyHostSync = (0..<12).map { _ in
            LamCallRequest(bundle: "core_suite", kernel: "converge_sqrt", backend: .metal, inputs: ["target": 25.0], jobId: cancelJob)
        }
        do {
            _ = try await exec.batch(manyHostSync, jobId: cancelJob)
            XCTFail("Expected batch to be cancelled")
        } catch let LamHostError.cancelled(cid) {
            XCTAssertEqual(cid, cancelJob)
            XCTAssertGreaterThanOrEqual(stepsBox.value, 2)
            XCTAssertLessThan(stepsBox.value, 12)
        }
        exec.onProgress = nil

        // D. Split-tape @grad (fwd + bwd auto-alloc + destroyTape)
        let fwd = try await exec.callFwd(LamCallRequest(bundle: "core_suite", kernel: "quad_energy", inputs: ["xs": xsBuf.id, "scale": 2.0]))
        XCTAssertEqual(fwd.faultBits, 0)
        let expectSumSq = xs.reduce(0.0) { $0 + $1 * $1 }
        XCTAssertEqual(try XCTUnwrap(fwd.outputs["out_0"] as? Double), 2.0 * expectSumSq, accuracy: 1e-9)

        let bwd = try await exec.callBwd(LamBwdRequest(tapeId: fwd.tapeId, cotangents: ["dOut": 1.5]))
        XCTAssertEqual(bwd.faultBits, 0)
        let dScale = try XCTUnwrap(bwd.outputs["out_scale"] as? Double)
        XCTAssertEqual(dScale, 1.5 * expectSumSq, accuracy: 1e-9)
        let dxId = try XCTUnwrap(bwd.outputs["out_xs"] as? String)
        let dxData = try buffers.readBytes(id: dxId, offset: 0, length: nil)
        dxData.withUnsafeBytes { raw in
            let p = raw.bindMemory(to: Double.self)
            for i in 0..<nF64 {
                XCTAssertEqual(p[i], 2.0 * 2.0 * xs[i] * 1.5, accuracy: 1e-9)
            }
        }
        XCTAssertTrue(exec.destroyTape(id: fwd.tapeId))
    }
}
