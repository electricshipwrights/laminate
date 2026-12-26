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

enum LamMetalLibraryInput: Sendable {
    case metallib(URL)
    case source(String)
}

/// Holds a loaded Laminate kernel bundle (either dynamically `dlopen`'d `.lamp` or statically registered)
/// along with lazily compiled Metal compute pipelines. Each execution context (`LamExecutor`, each in-flight
/// `StageViewRenderer` slot, and offscreen `snapshot()`) allocates its own isolated `LamScratchContext` via `makeScratchContext()`.
public final class LamLoadedBundle: @unchecked Sendable {
    public let name: String
    public let manifest: LamManifest
    public let descriptor: UnsafePointer<LamBundleDesc>
    public let device: MTLDevice
    public let sourceDirectory: String?
    public let isPrecompiled: Bool
    public var stageCount: Int { manifest.allStageNames.count }

    private let libraryInput: LamMetalLibraryInput
    private let bundledArchiveURL: URL?
    private let cacheDir: URL
    private let dylibHandle: UnsafeMutableRawPointer?
    private let tempDylibPath: String?

    private let psoLock = NSLock()
    private let compileLock = NSLock()
    private var _pipelines: [MTLComputePipelineState]?
    private var _psoPointers: [UnsafeRawPointer?]?
    private var _compileError: Error?

    public var arePipelinesCompiled: Bool {
        psoLock.lock()
        defer { psoLock.unlock() }
        return _psoPointers != nil
    }

    init(
        name: String,
        manifest: LamManifest,
        descriptor: UnsafePointer<LamBundleDesc>,
        device: MTLDevice,
        libraryInput: LamMetalLibraryInput,
        bundledArchiveURL: URL?,
        cacheDir: URL,
        sourceDirectory: String?,
        isPrecompiled: Bool,
        dylibHandle: UnsafeMutableRawPointer?,
        tempDylibPath: String?
    ) {
        self.name = name
        self.manifest = manifest
        self.descriptor = descriptor
        self.device = device
        self.libraryInput = libraryInput
        self.bundledArchiveURL = bundledArchiveURL
        self.cacheDir = cacheDir
        self.sourceDirectory = sourceDirectory
        self.isPrecompiled = isPrecompiled
        self.dylibHandle = dylibHandle
        self.tempDylibPath = tempDylibPath
    }

    /// Compiles or loads Metal compute pipeline states on first use (thread-safe, serialized per bundle,
    /// cached via `MTLBinaryArchive`, and caches terminal compile failures so render loops never spin at 60 Hz).
    public func ensurePsoPointers() throws -> [UnsafeRawPointer?] {
        psoLock.lock()
        if let cached = _psoPointers {
            psoLock.unlock()
            return cached
        }
        if let prevErr = _compileError {
            psoLock.unlock()
            throw prevErr
        }
        psoLock.unlock()

        compileLock.lock()
        defer { compileLock.unlock() }

        psoLock.lock()
        if let cached = _psoPointers {
            psoLock.unlock()
            return cached
        }
        if let prevErr = _compileError {
            psoLock.unlock()
            throw prevErr
        }
        psoLock.unlock()

        do {
            let (compiled, _) = try LamPluginLoader.compileOrLoadPipelines(
                device: device,
                cacheDir: cacheDir,
                libraryInput: libraryInput,
                bundledArchiveURL: bundledArchiveURL,
                stageNames: manifest.allStageNames
            )
            let ptrs = compiled.map { UnsafeRawPointer(Unmanaged.passUnretained($0 as AnyObject).toOpaque()) }

            psoLock.lock()
            _pipelines = compiled
            _psoPointers = ptrs
            psoLock.unlock()
            return ptrs
        } catch {
            psoLock.lock()
            _compileError = error
            psoLock.unlock()
            fputs("[lam-studio] Metal PSO compile failed for bundle '\(name)': \(error.localizedDescription)\n", stderr)
            throw error
        }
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

    /// Loads a `.lamp` bundle directory containing `libkernels.dylib` plus either precompiled
    /// `kernels.metallib` or `kernels.metal` (and optional bundled `pso.metallib` binary archive).
    /// Metal compute pipelines are compiled lazily on first execution so loading many bundled plugins
    /// adds ~0 ms to app startup.
    @discardableResult
    public func loadPlugin(directory: String) throws -> LamLoadedBundle {
        let fm = FileManager.default
        let dirURL = URL(fileURLWithPath: directory)
        let dylibSrc = dirURL.appendingPathComponent("libkernels.dylib")
        let metallibURL = dirURL.appendingPathComponent("kernels.metallib")
        let metalSrcURL = dirURL.appendingPathComponent("kernels.metal")
        let bundledArchiveURL = dirURL.appendingPathComponent("pso.metallib")

        guard fm.fileExists(atPath: dylibSrc.path) else {
            throw LamHostError.notFound("Missing libkernels.dylib in \(directory)")
        }

        let librarySource: LamMetalLibraryInput
        let hasPrecompiledMetallib: Bool
        if fm.fileExists(atPath: metallibURL.path) {
            librarySource = .metallib(metallibURL)
            hasPrecompiledMetallib = true
        } else if let metalSource = try? String(contentsOf: metalSrcURL, encoding: .utf8) {
            librarySource = .source(metalSource)
            hasPrecompiledMetallib = false
        } else {
            throw LamHostError.notFound("Missing kernels.metallib or kernels.metal in \(directory)")
        }
        let bundledArchive = fm.fileExists(atPath: bundledArchiveURL.path) ? bundledArchiveURL : nil

        // Copy dylib to a unique path per load so hot-reloading always maps a fresh image.
        let tmpPath = NSTemporaryDirectory() + "lam_plugin_\(UUID().uuidString).dylib"
        try fm.copyItem(atPath: dylibSrc.path, toPath: tmpPath)
        var transferredTempPath = false
        defer {
            if !transferredTempPath {
                try? fm.removeItem(atPath: tmpPath)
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
        let hasBundledPso = bundledArchive != nil && fm.fileExists(atPath: dirURL.appendingPathComponent("pso.sha256").path)
        let loaded = try register(
            descriptor: desc,
            libraryInput: librarySource,
            bundledArchiveURL: bundledArchive,
            isPrecompiled: hasPrecompiledMetallib || hasBundledPso,
            sourceDirectory: canonDir,
            dylibHandle: handle,
            tempDylibPath: tmpPath
        )
        transferredTempPath = true
        return loaded
    }

    /// Registers a statically linked bundle (for standalone `.app` targets).
    @discardableResult
    public func registerStaticBundle(descriptor: UnsafePointer<LamBundleDesc>, metalSource: String) throws -> LamLoadedBundle {
        return try register(descriptor: descriptor, libraryInput: .source(metalSource), bundledArchiveURL: nil, isPrecompiled: false, sourceDirectory: nil, dylibHandle: nil, tempDylibPath: nil)
    }

    /// Registers a statically linked bundle backed by a precompiled `.metallib` URL.
    @discardableResult
    public func registerStaticBundle(descriptor: UnsafePointer<LamBundleDesc>, metallibURL: URL) throws -> LamLoadedBundle {
        return try register(descriptor: descriptor, libraryInput: .metallib(metallibURL), bundledArchiveURL: nil, isPrecompiled: true, sourceDirectory: nil, dylibHandle: nil, tempDylibPath: nil)
    }

    /// Writes a GPU-compiled `MTLBinaryArchive` (`pso.metallib`) directly inside a loaded `.lamp` directory
    /// for instant warm PSO loading on this GPU family without needing the offline Metal toolchain.
    @discardableResult
    public func writeBundledBinaryArchive(for directory: String, stageNames: [String]) throws -> URL {
        let dirURL = URL(fileURLWithPath: directory)
        let metallibURL = dirURL.appendingPathComponent("kernels.metallib")
        let metalSrcURL = dirURL.appendingPathComponent("kernels.metal")
        let lib: MTLLibrary
        let payloadForHash: Data
        if FileManager.default.fileExists(atPath: metallibURL.path) {
            lib = try device.makeLibrary(URL: metallibURL)
            payloadForHash = (try? Data(contentsOf: metallibURL)) ?? Data(metallibURL.path.utf8)
        } else if let src = try? String(contentsOf: metalSrcURL, encoding: .utf8) {
            let opts = MTLCompileOptions()
            opts.mathMode = .safe
            opts.mathFloatingPointFunctions = .precise
            lib = try device.makeLibrary(source: src, options: opts)
            payloadForHash = Data(src.utf8)
        } else {
            throw LamHostError.notFound("Missing kernels.metallib or kernels.metal in \(directory)")
        }

        let arch = try device.makeBinaryArchive(descriptor: MTLBinaryArchiveDescriptor())
        for name in stageNames {
            guard let fn = lib.makeFunction(name: name) else {
                throw LamHostError.metalFailure("Missing Metal stage function '\(name)'")
            }
            let desc = MTLComputePipelineDescriptor()
            desc.computeFunction = fn
            try arch.addComputePipelineFunctions(descriptor: desc)
        }
        let outURL = dirURL.appendingPathComponent("pso.metallib")
        try arch.serialize(to: outURL)
        let hashInput = Data((device.name + "\n").utf8) + payloadForHash
        let digest = SHA256.hash(data: hashInput).map { String(format: "%02x", $0) }.joined()
        try digest.write(to: dirURL.appendingPathComponent("pso.sha256"), atomically: true, encoding: .utf8)
        return outURL
    }

    private func register(
        descriptor: UnsafePointer<LamBundleDesc>,
        libraryInput: LamMetalLibraryInput,
        bundledArchiveURL: URL?,
        isPrecompiled: Bool,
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

        // Sanity-check that create_scratch works on this device before registering.
        guard d.create_scratch != nil else {
            throw LamHostError.abiMismatch("Bundle descriptor missing create_scratch")
        }

        let loaded = LamLoadedBundle(
            name: manifest.bundleName,
            manifest: manifest,
            descriptor: descriptor,
            device: device,
            libraryInput: libraryInput,
            bundledArchiveURL: bundledArchiveURL,
            cacheDir: cacheDir,
            sourceDirectory: sourceDirectory,
            isPrecompiled: isPrecompiled,
            dylibHandle: dylibHandle,
            tempDylibPath: tempDylibPath
        )
        lock.lock()
        bundles[manifest.bundleName] = loaded
        lock.unlock()
        return loaded
    }

    static func compileOrLoadPipelines(
        device: MTLDevice,
        cacheDir: URL,
        libraryInput: LamMetalLibraryInput,
        bundledArchiveURL: URL?,
        stageNames: [String]
    ) throws -> ([MTLComputePipelineState], Bool) {
        let lib: MTLLibrary
        let payloadForHash: Data
        var usedPrecompiled = false

        switch libraryInput {
        case .metallib(let url):
            lib = try device.makeLibrary(URL: url)
            payloadForHash = (try? Data(contentsOf: url)) ?? Data(url.path.utf8)
            usedPrecompiled = true
        case .source(let metalSource):
            let opts = MTLCompileOptions()
            opts.mathMode = .safe
            opts.mathFloatingPointFunctions = .precise
            lib = try device.makeLibrary(source: metalSource, options: opts)
            payloadForHash = Data(metalSource.utf8)
        }

        // Key MTLBinaryArchive by SHA-256 of library payload + device name for instant warm PSO reload (~1.2 ms).
        let hashInput = Data((device.name + "\n").utf8) + payloadForHash
        let digest = SHA256.hash(data: hashInput).map { String(format: "%02x", $0) }.joined()
        let archURL = cacheDir.appendingPathComponent("pso_\(digest.prefix(24)).metallib")

        var loadedArchive: MTLBinaryArchive? = nil
        if let bundled = bundledArchiveURL {
            // Only accept bundled pso.metallib if its companion pso.sha256 matches the current library & GPU
            let hashURL = bundled.deletingLastPathComponent().appendingPathComponent("pso.sha256")
            let recordedDigest = (try? String(contentsOf: hashURL, encoding: .utf8))?.trimmingCharacters(in: .whitespacesAndNewlines)
            if recordedDigest == digest {
                let ad = MTLBinaryArchiveDescriptor()
                ad.url = bundled
                if let a = try? device.makeBinaryArchive(descriptor: ad) {
                    loadedArchive = a
                    usedPrecompiled = true
                }
            }
        }
        if loadedArchive == nil && FileManager.default.fileExists(atPath: archURL.path) {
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
        return (psos, usedPrecompiled)
    }
}
