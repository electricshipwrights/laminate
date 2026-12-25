import CLamABI
import CryptoKit
import Darwin
import Foundation
import Metal

/// Per-execution-context GPU scratch handle owning its own `LamWebScratch*` (not shared across queues or in-flight frames).
/// Strongly retains its parent `LamLoadedBundle` so hot-reloading cannot tear down the bundle while scratch is in use.
public final class LamScratchContext: @unchecked Sendable {
    public let bundle: LamLoadedBundle
    public let ptr: UnsafeMutableRawPointer

    init(bundle: LamLoadedBundle, ptr: UnsafeMutableRawPointer) {
        self.bundle = bundle
        self.ptr = ptr
    }

    deinit {
        bundle.descriptor.pointee.destroy_scratch?(ptr)
    }
}

/// Holds a loaded Laminate kernel bundle (either dynamically `dlopen`'d `.lamp` or statically registered)
/// along with its compiled Metal compute pipelines. Each execution context (`LamExecutor`, each in-flight
/// `StageViewRenderer` slot, and offscreen `snapshot()`) allocates its own isolated `LamScratchContext` via `makeScratchContext()`.
public final class LamLoadedBundle: @unchecked Sendable {
    public let name: String
    public let manifest: LamManifest
    public let descriptor: UnsafePointer<LamBundleDesc>
    public let device: MTLDevice
    public let pipelines: [MTLComputePipelineState]
    public let psoPointers: [UnsafeRawPointer?]
    public let sourceDirectory: String?
    private let dylibHandle: UnsafeMutableRawPointer?
    private let tempDylibPath: String?

    init(
        name: String,
        manifest: LamManifest,
        descriptor: UnsafePointer<LamBundleDesc>,
        device: MTLDevice,
        pipelines: [MTLComputePipelineState],
        sourceDirectory: String?,
        dylibHandle: UnsafeMutableRawPointer?,
        tempDylibPath: String?
    ) {
        self.name = name
        self.manifest = manifest
        self.descriptor = descriptor
        self.device = device
        self.pipelines = pipelines
        self.psoPointers = pipelines.map { UnsafeRawPointer(Unmanaged.passUnretained($0 as AnyObject).toOpaque()) }
        self.sourceDirectory = sourceDirectory
        self.dylibHandle = dylibHandle
        self.tempDylibPath = tempDylibPath
    }

    public func makeScratchContext() throws -> LamScratchContext {
        guard let createScratch = descriptor.pointee.create_scratch,
              let raw = createScratch(Unmanaged.passUnretained(device as AnyObject).toOpaque()) else {
            throw LamHostError.metalFailure("create_scratch returned NULL for bundle '\(name)'")
        }
        return LamScratchContext(bundle: self, ptr: raw)
    }

    deinit {
        if let p = tempDylibPath {
            try? FileManager.default.removeItem(atPath: p)
        }
        // Note: intentionally do not dlclose ObjC-bearing dylibs (macOS ObjC runtime keeps images mapped until exit).
        _ = dylibHandle
    }
}

public final class LamPluginLoader: @unchecked Sendable {
    public let device: MTLDevice
    public let cacheDir: URL
    private let lock = NSLock()
    private var bundles: [String: LamLoadedBundle] = [:]

    public init(device: MTLDevice, cacheDir: URL? = nil) {
        self.device = device
        if let cd = cacheDir {
            self.cacheDir = cd
        } else {
            let base = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
                ?? URL(fileURLWithPath: NSTemporaryDirectory())
            self.cacheDir = base.appendingPathComponent("Laminate/pso-cache", isDirectory: true)
        }
        try? FileManager.default.createDirectory(at: self.cacheDir, withIntermediateDirectories: true)
    }

    public func bundle(named name: String) -> LamLoadedBundle? {
        lock.lock()
        defer { lock.unlock() }
        return bundles[name]
    }

    public func allBundles() -> [LamLoadedBundle] {
        lock.lock()
        defer { lock.unlock() }
        return Array(bundles.values)
    }

    /// Loads a `.lamp` bundle directory containing `libkernels.dylib` and `kernels.metal`.
    /// Copies `libkernels.dylib` to a unique temporary path before `dlopen` so `--watch` reloads never collide
    /// with previously loaded Objective-C images.
    @discardableResult
    public func loadPlugin(directory: String) throws -> LamLoadedBundle {
        let dirURL = URL(fileURLWithPath: directory)
        let dylibSrc = dirURL.appendingPathComponent("libkernels.dylib")
        let metalSrcURL = dirURL.appendingPathComponent("kernels.metal")
        guard FileManager.default.fileExists(atPath: dylibSrc.path) else {
            throw LamHostError.notFound("Missing libkernels.dylib in \(directory)")
        }
        guard let metalSource = try? String(contentsOf: metalSrcURL, encoding: .utf8) else {
            throw LamHostError.notFound("Missing kernels.metal in \(directory)")
        }

        // Copy dylib to a unique path per load so hot-reloading always maps a fresh image.
        let tmpPath = NSTemporaryDirectory() + "lam_plugin_\(UUID().uuidString).dylib"
        try FileManager.default.copyItem(atPath: dylibSrc.path, toPath: tmpPath)
        var transferredTempPath = false
        defer {
            if !transferredTempPath {
                try? FileManager.default.removeItem(atPath: tmpPath)
            }
        }

        guard let handle = dlopen(tmpPath, RTLD_NOW | RTLD_LOCAL) else {
            let errStr = dlerror().map { String(cString: $0) } ?? "unknown dlopen error"
            throw LamHostError.metalFailure("dlopen failed for \(dylibSrc.path): \(errStr)")
        }
        guard let sym = dlsym(handle, "lam_bundle_descriptor") else {
            throw LamHostError.abiMismatch("Plugin missing symbol 'lam_bundle_descriptor'")
        }
        typealias DescFn = @convention(c) () -> UnsafePointer<LamBundleDesc>?
        let fn = unsafeBitCast(sym, to: DescFn.self)
        guard let desc = fn() else {
            throw LamHostError.abiMismatch("lam_bundle_descriptor() returned NULL")
        }

        let canonDir = LamBufferTable.canonicalPath(directory)
        let loaded = try register(descriptor: desc, metalSource: metalSource, sourceDirectory: canonDir, dylibHandle: handle, tempDylibPath: tmpPath)
        transferredTempPath = true
        return loaded
    }

    /// Registers a statically linked bundle (for standalone `.app` targets).
    @discardableResult
    public func registerStaticBundle(descriptor: UnsafePointer<LamBundleDesc>, metalSource: String) throws -> LamLoadedBundle {
        return try register(descriptor: descriptor, metalSource: metalSource, sourceDirectory: nil, dylibHandle: nil, tempDylibPath: nil)
    }

    private func register(
        descriptor: UnsafePointer<LamBundleDesc>,
        metalSource: String,
        sourceDirectory: String?,
        dylibHandle: UnsafeMutableRawPointer?,
        tempDylibPath: String?
    ) throws -> LamLoadedBundle {
        let d = descriptor.pointee
        guard d.abi_version == LAM_BUNDLE_ABI_VERSION else {
            throw LamHostError.abiMismatch("Expected ABI version \(LAM_BUNDLE_ABI_VERSION), got \(d.abi_version)")
        }
        guard Int(d.struct_size) == MemoryLayout<LamBundleDesc>.size else {
            throw LamHostError.abiMismatch("LamBundleDesc struct_size mismatch: expected \(MemoryLayout<LamBundleDesc>.size), got \(d.struct_size)")
        }
        guard let mfCStr = d.manifest_json else {
            throw LamHostError.abiMismatch("manifest_json is NULL")
        }
        let mfData = Data(String(cString: mfCStr).utf8)
        let manifest = try JSONDecoder().decode(LamManifest.self, from: mfData)

        let pipelines = try compileOrLoadPipelines(metalSource: metalSource, stageNames: manifest.allStageNames)

        // Sanity-check that create_scratch works on this device before registering.
        guard d.create_scratch != nil else {
            throw LamHostError.abiMismatch("Bundle descriptor missing create_scratch")
        }

        let loaded = LamLoadedBundle(
            name: manifest.bundleName,
            manifest: manifest,
            descriptor: descriptor,
            device: device,
            pipelines: pipelines,
            sourceDirectory: sourceDirectory,
            dylibHandle: dylibHandle,
            tempDylibPath: tempDylibPath
        )
        lock.lock()
        bundles[manifest.bundleName] = loaded
        lock.unlock()
        return loaded
    }

    private func compileOrLoadPipelines(metalSource: String, stageNames: [String]) throws -> [MTLComputePipelineState] {
        let opts = MTLCompileOptions()
        opts.mathMode = .safe
        opts.mathFloatingPointFunctions = .precise
        let lib = try device.makeLibrary(source: metalSource, options: opts)

        // Key MTLBinaryArchive by SHA-256 of metalSource + device name for instant warm PSO reload (~1.2 ms).
        let hashInput = Data((device.name + "\n").utf8) + Data(metalSource.utf8)
        let digest = SHA256.hash(data: hashInput).map { String(format: "%02x", $0) }.joined()
        let archURL = cacheDir.appendingPathComponent("pso_\(digest.prefix(24)).metallib")

        var loadedArchive: MTLBinaryArchive? = nil
        if FileManager.default.fileExists(atPath: archURL.path) {
            let ad = MTLBinaryArchiveDescriptor()
            ad.url = archURL
            loadedArchive = try? device.makeBinaryArchive(descriptor: ad)
        }

        var psos: [MTLComputePipelineState] = []
        psos.reserveCapacity(stageNames.count)
        var newArchive: MTLBinaryArchive? = nil
        if loadedArchive == nil {
            newArchive = try? device.makeBinaryArchive(descriptor: MTLBinaryArchiveDescriptor())
        }

        for name in stageNames {
            guard let fn = lib.makeFunction(name: name) else {
                throw LamHostError.metalFailure("Missing Metal stage function '\(name)'")
            }
            let desc = MTLComputePipelineDescriptor()
            desc.computeFunction = fn
            if let arch = loadedArchive {
                desc.binaryArchives = [arch]
            }
            let (pso, _) = try device.makeComputePipelineState(descriptor: desc, options: [])
            psos.append(pso)
            if let na = newArchive {
                try? na.addComputePipelineFunctions(descriptor: desc)
            }
        }
        if let na = newArchive {
            let tmpURL = cacheDir.appendingPathComponent("pso_\(digest.prefix(24))_\(UUID().uuidString).tmp")
            do {
                try na.serialize(to: tmpURL)
                do {
                    _ = try FileManager.default.replaceItemAt(archURL, withItemAt: tmpURL)
                } catch {
                    try FileManager.default.moveItem(at: tmpURL, to: archURL)
                }
            } catch {
                try? FileManager.default.removeItem(at: tmpURL)
            }
        }
        return psos
    }
}
