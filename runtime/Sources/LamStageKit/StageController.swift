import CryptoKit
import Foundation
import LamCore
import Metal
import simd

public struct StageToolContent: Sendable {
    public let type: String     // "text" | "image"
    public let text: String?
    public let data: String?    // base64 for image
    public let mimeType: String?

    public static func text(_ s: String) -> StageToolContent {
        StageToolContent(type: "text", text: s, data: nil, mimeType: nil)
    }

    public static func png(_ data: Data) -> StageToolContent {
        StageToolContent(type: "image", text: nil, data: data.base64EncodedString(), mimeType: "image/png")
    }

    public func toDictionary() -> [String: Any] {
        var d: [String: Any] = ["type": type]
        if let text { d["text"] = text }
        if let data { d["data"] = data }
        if let mimeType { d["mimeType"] = mimeType }
        return d
    }
}

public struct StageToolResult: Sendable {
    public let content: [StageToolContent]
    public let isError: Bool

    public init(content: [StageToolContent], isError: Bool = false) {
        self.content = content
        self.isError = isError
    }

    private static func sanitizeJSON(_ obj: Any) -> Any {
        switch obj {
        case let d as Double:
            return d.isFinite ? d : NSNull()
        case let f as Float:
            return f.isFinite ? f : NSNull()
        case let n as NSNumber:
            if CFGetTypeID(n) == CFBooleanGetTypeID() { return n }
            let d = n.doubleValue
            return d.isFinite ? n : NSNull()
        case let arr as [Any]:
            return arr.map { sanitizeJSON($0) }
        case let dict as [String: Any]:
            var out: [String: Any] = [:]
            out.reserveCapacity(dict.count)
            for (k, v) in dict {
                out[k] = sanitizeJSON(v)
            }
            return out
        default:
            return obj
        }
    }

    public static func json(_ obj: Any) -> StageToolResult {
        let safe = sanitizeJSON(obj)
        if JSONSerialization.isValidJSONObject(safe),
           let data = try? JSONSerialization.data(withJSONObject: safe, options: [.sortedKeys]),
           let str = String(data: data, encoding: .utf8) {
            return StageToolResult(content: [.text(str)], isError: false)
        }
        return StageToolResult(content: [.text("{}")], isError: false)
    }

    public static func error(_ message: String) -> StageToolResult {
        StageToolResult(content: [.text(message)], isError: true)
    }

    public func toDictionary() -> [String: Any] {
        [
            "content": content.map { $0.toDictionary() },
            "isError": isError,
        ]
    }
}

public struct StageConfig: Sendable {
    public var allowRoots: [String]
    public var allowAllFiles: Bool
    public var pluginPaths: [String]
    public var pluginSearchDirs: [String]
    public var autoDiscoverBundledPlugins: Bool
    public var lamBinary: String?
    public var cacheDir: URL
    public var socketPath: String
    public var extraContext: String?
    public var guiEnabled: Bool

    public init(
        allowRoots: [String] = [],
        allowAllFiles: Bool = false,
        pluginPaths: [String] = [],
        pluginSearchDirs: [String] = [],
        autoDiscoverBundledPlugins: Bool = true,
        lamBinary: String? = nil,
        cacheDir: URL? = nil,
        socketPath: String = defaultStageSocketPath(),
        extraContext: String? = nil,
        guiEnabled: Bool = false
    ) {
        let baseCache = cacheDir ?? (
            FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
                ?? URL(fileURLWithPath: NSTemporaryDirectory())
        ).appendingPathComponent("lam-stage", isDirectory: true)
        self.cacheDir = baseCache

        var roots = allowRoots
        if roots.isEmpty && !allowAllFiles {
            roots.append(FileManager.default.currentDirectoryPath)
        }
        roots.append("/tmp")
        roots.append(NSTemporaryDirectory())
        // Only approve dedicated captures & plugins subdirs under cacheDir (never sessions/ or sockets).
        roots.append(baseCache.appendingPathComponent("captures", isDirectory: true).path)
        roots.append(baseCache.appendingPathComponent("plugins", isDirectory: true).path)
        self.allowRoots = roots
        self.allowAllFiles = allowAllFiles
        self.pluginPaths = pluginPaths
        self.pluginSearchDirs = pluginSearchDirs
        self.autoDiscoverBundledPlugins = autoDiscoverBundledPlugins
        self.lamBinary = lamBinary
        self.socketPath = socketPath
        self.extraContext = extraContext
        self.guiEnabled = guiEnabled
    }
}

public struct StageLoadedLampSummary: Sendable {
    public let name: String
    public let kind: String // "laminate" | "msl_shader" | "file_provider"
    public let detail: String
    public let sourceDirectory: String?
    public let kernels: [String]
    public let stageCount: Int
    public let isPrecompiled: Bool
    public let fileExtensions: [String]

    public init(
        name: String,
        kind: String,
        detail: String,
        sourceDirectory: String?,
        kernels: [String],
        stageCount: Int,
        isPrecompiled: Bool,
        fileExtensions: [String] = []
    ) {
        self.name = name
        self.kind = kind
        self.detail = detail
        self.sourceDirectory = sourceDirectory
        self.kernels = kernels
        self.stageCount = stageCount
        self.isPrecompiled = isPrecompiled
        self.fileExtensions = fileExtensions
    }

    public func toDictionary() -> [String: Any] {
        var d: [String: Any] = [
            "bundle": name,
            "kind": kind,
            "detail": detail,
            "kernels": kernels,
            "stageCount": stageCount,
            "precompiled": isPrecompiled,
        ]
        if let sourceDirectory { d["pluginDir"] = sourceDirectory }
        if !fileExtensions.isEmpty { d["fileExtensions"] = fileExtensions }
        return d
    }
}

/// What made an artifact row: the provider, the row it was run on and the options it was given.
public struct StageArtifactDerivation: Sendable, Equatable {
    /// `id` of the row the artifact was made from.
    public let sourceId: String
    public let sourceName: String
    public let bundle: String
    public let providerId: String
    /// `mesh`, `sdf_brick`, `field`, `buffers`, ...
    public let artifactKind: String
    /// The options the provider was given, as canonical JSON (`{}` when none).
    public let optionsJSON: String

    public init(sourceId: String, sourceName: String, bundle: String, providerId: String, artifactKind: String, optionsJSON: String = "{}") {
        self.sourceId = sourceId
        self.sourceName = sourceName
        self.bundle = bundle
        self.providerId = providerId
        self.artifactKind = artifactKind
        self.optionsJSON = optionsJSON
    }
}

/// One row of the Stage Hub's file list: a file the user opened, or an artifact made from another row.
///
/// A row is data. The list works like a layer list: opening a file gives one row, which carries whatever the
/// file was loaded as (a mesh, an SDF brick, a field) as GPU buffers, with what describes them in `details`.
/// Producing a *different* kind of artifact from a row, such as an SDF brick baked from a mesh, adds a new
/// row with `derivation` set. That row is held in memory only: its `path` is the file it descends from, kept
/// for provenance, and it is addressed by `id`.
///
/// A row does not own a view. A viewer for the kind of data the row holds opens one on it
/// (`StageController.openDataView`), and the view records which row it shows. `viewIds` is read from the
/// views when rows are listed.
public struct StageOpenedFile: Sendable {
    public let id: String
    public let name: String
    public let path: String
    public let kind: String // "model_3d" | "sdf_brick" | "npy" | "field" | "plugin" | "lay" | "binary" | "file"
    public let byteLength: Int
    public let summary: String
    public let bufferIDs: [String: String]
    public let pluginName: String?
    /// Set when the row is an artifact made from another row instead of a file on disk.
    public let derivation: StageArtifactDerivation?
    /// What describes the data besides its buffers, as a JSON object: a brick's grid and bounds, a field's
    /// `dims`, a mesh's triangle count and units. With the buffers it is all a viewer or a kernel call needs.
    public let detailsJSON: String?
    /// The open views that show this row, the one opened most recently first, as of when the row was listed.
    public internal(set) var viewIds: [String] = []

    public init(
        id: String,
        name: String,
        path: String,
        kind: String,
        byteLength: Int,
        summary: String,
        bufferIDs: [String: String],
        pluginName: String?,
        derivation: StageArtifactDerivation? = nil,
        detailsJSON: String? = nil
    ) {
        self.id = id
        self.name = name
        self.path = path
        self.kind = kind
        self.byteLength = byteLength
        self.summary = summary
        self.bufferIDs = bufferIDs
        self.pluginName = pluginName
        self.derivation = derivation
        self.detailsJSON = detailsJSON
    }

    public var isDerived: Bool { derivation != nil }

    /// The view opened on this row most recently, when one is open.
    public var viewId: String? { viewIds.first }

    /// `detailsJSON` as a dictionary, empty for a row that carries no description.
    public var details: [String: Any] {
        guard let data = detailsJSON?.data(using: .utf8),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return [:]
        }
        return object
    }

    /// A description as `detailsJSON` keeps it. `nil` for an empty one, or one that is not JSON.
    public static func encodeDetails(_ details: [String: Any]) -> String? {
        guard !details.isEmpty, JSONSerialization.isValidJSONObject(details),
              let data = try? JSONSerialization.data(withJSONObject: details, options: [.sortedKeys]) else {
            return nil
        }
        return String(data: data, encoding: .utf8)
    }

    /// The triangle buffer of a mesh row: `tris` from a CAD import, `positions` from an `.stl` / `.obj`.
    public var triangleBufferID: String? { bufferIDs["tris"] ?? bufferIDs["positions"] }

    /// The kind of artifact this row holds in GPU buffers, which a provider can take in place of a file.
    public var artifactKind: String? {
        if let derivation { return derivation.artifactKind }
        switch kind {
        case "model_3d": return triangleBufferID != nil ? "mesh" : nil
        case "sdf_brick": return bufferIDs.isEmpty ? nil : "sdf_brick"
        case "npy", "field": return bufferIDs.isEmpty ? nil : "field"
        default: return nil
        }
    }

    func with(id newId: String) -> StageOpenedFile {
        var row = StageOpenedFile(
            id: newId, name: name, path: path, kind: kind, byteLength: byteLength, summary: summary,
            bufferIDs: bufferIDs, pluginName: pluginName, derivation: derivation, detailsJSON: detailsJSON
        )
        row.viewIds = viewIds
        return row
    }

    public func toDictionary() -> [String: Any] {
        var d: [String: Any] = [
            "id": id,
            "name": name,
            "path": path,
            "kind": kind,
            "byteLength": byteLength,
            "summary": summary,
        ]
        if !bufferIDs.isEmpty { d["buffers"] = bufferIDs }
        if let viewId { d["viewId"] = viewId }
        if !viewIds.isEmpty { d["viewIds"] = viewIds }
        if let pluginName { d["pluginName"] = pluginName }
        if let artifactKind { d["artifactKind"] = artifactKind }
        let details = self.details
        if !details.isEmpty { d["details"] = details }
        if let derivation {
            d["inMemory"] = true
            d["derivedFrom"] = derivation.sourceId
            d["derivedFromName"] = derivation.sourceName
            d["provider"] = ["bundle": derivation.bundle, "id": derivation.providerId]
            if derivation.optionsJSON != "{}",
               let data = derivation.optionsJSON.data(using: .utf8),
               let options = try? JSONSerialization.jsonObject(with: data) {
                d["options"] = options
            }
        }
        return d
    }
}

/// Central controller executing MCP tools against `LamBufferTable`, `LamPluginLoader`,
/// `LamExecutor`, and `StageViewManager` (dynamic multi-window Metal views).
public final class StageController: @unchecked Sendable {
    private static let maxInlineBytes = 64 * 1024

    public let config: StageConfig
    private let stateLock = NSLock()
    private var _envInfo: StageEnvironmentInfo
    private var _userProjectRoots: [String] = []
    private var _openedFiles: [StageOpenedFile] = []

    public var envInfo: StageEnvironmentInfo {
        stateLock.lock()
        defer { stateLock.unlock() }
        return _envInfo
    }

    public let device: MTLDevice
    public let commandQueue: MTLCommandQueue
    public let loader: LamPluginLoader
    public let shaderLamps: StageShaderLampRegistry
    public let fileProviders = StageFileProviderRegistry()
    public let captures: StageCaptureStore
    public let progress: StageProgressTracker
    public let watcher: StageFileWatcher
    public let buffers: LamBufferTable
    public let executor: LamExecutor
    public let views: StageViewManager
    public let optimizers = StageOptimizerStore()
    public let fieldShaders: StageFieldShaderLibrary
    public var onOpenCapture: (@MainActor @Sendable (StageCaptureItem) -> Void)?

    public init(config: StageConfig = StageConfig()) throws {
        guard let dev = MTLCreateSystemDefaultDevice(),
              let queue = dev.makeCommandQueue() else {
            throw LamHostError.metalFailure("MTLCreateSystemDefaultDevice failed")
        }
        try? FileManager.default.createDirectory(at: config.cacheDir, withIntermediateDirectories: true)
        self.config = config
        self.device = dev
        self.commandQueue = queue
        self.loader = LamPluginLoader(
            device: dev,
            cacheDir: config.cacheDir.appendingPathComponent("pso-cache", isDirectory: true)
        )
        self.buffers = LamBufferTable(
            device: dev,
            allowRoots: config.allowRoots,
            allowAllFiles: config.allowAllFiles
        )
        self.executor = try LamExecutor(device: dev, commandQueue: queue, loader: loader, buffers: buffers)
        self.views = try StageViewManager(
            device: dev,
            commandQueue: queue,
            loader: loader,
            buffers: buffers,
            guiEnabled: config.guiEnabled
        )
        self.fieldShaders = StageFieldShaderLibrary(device: dev)
        self.shaderLamps = StageShaderLampRegistry(engine: self.views.shaderEngine)
        self.captures = StageCaptureStore(capturesDir: config.cacheDir.appendingPathComponent("captures", isDirectory: true))
        self.progress = StageProgressTracker()
        self.watcher = StageFileWatcher()

        // Auto-discover bundled (.app/Contents/Resources/Plugins) & user-installed .lamp plugins first
        // (lazy PSO compilation means loading all bundled physics solvers takes ~5 ms at startup).
        var searchDirs = config.pluginSearchDirs
        if config.autoDiscoverBundledPlugins {
            if let resURL = Bundle.main.resourceURL {
                let bundledDir = resURL.appendingPathComponent("Plugins", isDirectory: true).path
                if !searchDirs.contains(bundledDir) { searchDirs.append(bundledDir) }
            }
            if let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first {
                let userDir = appSupport.appendingPathComponent("Lam Studio/Plugins", isDirectory: true).path
                if !searchDirs.contains(userDir) { searchDirs.append(userDir) }
            }
        }
        for dir in searchDirs {
            guard let items = try? FileManager.default.contentsOfDirectory(atPath: dir) else { continue }
            for item in items.sorted() {
                let lower = item.lowercased()
                guard lower.hasSuffix(".lamp") || lower.hasSuffix(".lamplugin") else { continue }
                let fullPath = (dir as NSString).appendingPathComponent(item)
                do {
                    if StageFileProviderRegistry.isFileProviderLamp(directory: fullPath) {
                        _ = try self.fileProviders.loadFileProviderLamp(directory: fullPath)
                    } else if StageShaderLampRegistry.isShaderLamp(directory: fullPath) {
                        let s = try self.shaderLamps.loadShaderLamp(directory: fullPath)
                        try? self.fileProviders.registerFromBundleDirectory(bundleName: s.name, bundleKind: "msl_shader", directory: s.sourceDirectory, explicitAssociations: s.manifest.fileAssociations)
                    } else {
                        let b = try self.loader.loadPlugin(directory: fullPath)
                        try? self.fileProviders.registerFromBundleDirectory(bundleName: b.name, bundleKind: "laminate", directory: b.sourceDirectory)
                    }
                } catch {
                    fputs("[lam-studio] warning: skipping plugin \(item): \(error.localizedDescription)\n", stderr)
                }
            }
        }

        // Explicit --plugin paths load last so they can override bundled plugins.
        for p in config.pluginPaths {
            if StageFileProviderRegistry.isFileProviderLamp(directory: p) {
                _ = try self.fileProviders.loadFileProviderLamp(directory: p)
            } else if StageShaderLampRegistry.isShaderLamp(directory: p) {
                let s = try self.shaderLamps.loadShaderLamp(directory: p)
                try self.fileProviders.registerFromBundleDirectory(bundleName: s.name, bundleKind: "msl_shader", directory: s.sourceDirectory, explicitAssociations: s.manifest.fileAssociations)
            } else {
                let b = try self.loader.loadPlugin(directory: p)
                try self.fileProviders.registerFromBundleDirectory(bundleName: b.name, bundleKind: "laminate", directory: b.sourceDirectory)
            }
        }
        self._envInfo = StageEnvironment.discover(
            explicitLamBin: config.lamBinary,
            cacheDir: config.cacheDir,
            allowRoots: self.buffers.currentApprovedRoots(),
            allowAllFiles: config.allowAllFiles,
            socketPath: config.socketPath,
            loadedBundles: (
                self.loader.allBundles().map { $0.name }
                + self.shaderLamps.allShaderLamps().map { $0.name }
                + self.fileProviders.allFileProviderLamps().map { $0.name }
            ).sorted()
        )
        // Track user-supplied project roots (excluding internal temp/cache roots)
        let ignored = Set([
            LamBufferTable.canonicalPath("/tmp"),
            LamBufferTable.canonicalPath(NSTemporaryDirectory()),
            LamBufferTable.canonicalPath(config.cacheDir.path),
            LamBufferTable.canonicalPath(config.cacheDir.appendingPathComponent("captures", isDirectory: true).path),
            LamBufferTable.canonicalPath(config.cacheDir.appendingPathComponent("plugins", isDirectory: true).path),
        ])
        self._userProjectRoots = config.allowRoots
            .map { LamBufferTable.canonicalPath($0) }
            .filter { !ignored.contains($0) }
            .reduce(into: [String]()) { acc, item in
                if !acc.contains(item) { acc.append(item) }
            }
        installWatcherHandler()
    }

    // MARK: - Interactive Workspace Folders & Files (Hub UI + Agent Visibility)

    public func listLoadedLamps() -> [StageLoadedLampSummary] {
        let computeBundles = loader.allBundles()
        let shaderBundles = shaderLamps.allShaderLamps()
        var out: [StageLoadedLampSummary] = []
        for b in computeBundles {
            let ks = b.manifest.kernelOrder
            let preview = ks.prefix(3).joined(separator: ", ") + (ks.count > 3 ? ", …" : "")
            let exts = fileProviders.extensionsSummary(forBundle: b.name, loadedComputeBundles: computeBundles, loadedShaderLamps: shaderBundles)
            out.append(StageLoadedLampSummary(
                name: b.name,
                kind: "laminate",
                detail: "\(ks.count) kernel\(ks.count == 1 ? "" : "s")\(preview.isEmpty ? "" : " · \(preview)")",
                sourceDirectory: b.sourceDirectory,
                kernels: ks,
                stageCount: b.stageCount,
                isPrecompiled: b.isPrecompiled,
                fileExtensions: exts
            ))
        }
        for s in shaderBundles {
            let exts = fileProviders.extensionsSummary(forBundle: s.name, loadedComputeBundles: computeBundles, loadedShaderLamps: shaderBundles)
            out.append(StageLoadedLampSummary(
                name: s.name,
                kind: "msl_shader",
                detail: "entry: \(s.manifest.entry)\(s.manifest.animate ? " · live" : "")",
                sourceDirectory: s.sourceDirectory,
                kernels: [s.manifest.entry],
                stageCount: 1,
                isPrecompiled: s.isPrecompiled,
                fileExtensions: exts
            ))
        }
        for fp in fileProviders.allFileProviderLamps() {
            let exts = fileProviders.extensionsSummary(forBundle: fp.name, loadedComputeBundles: computeBundles, loadedShaderLamps: shaderBundles)
            out.append(StageLoadedLampSummary(
                name: fp.name,
                kind: "file_provider",
                detail: fp.summaryDetail,
                sourceDirectory: fp.sourceDirectory,
                kernels: fp.manifest.fileAssociations.map { $0.id },
                stageCount: 0,
                isPrecompiled: false,
                fileExtensions: exts
            ))
        }
        return out.sorted { $0.name.localizedCaseInsensitiveCompare($1.name) == .orderedAscending }
    }

    @discardableResult
    public func loadLamp(directory: String) throws -> StageLoadedLampSummary {
        let canon = LamBufferTable.canonicalPath(directory)
        if StageFileProviderRegistry.isFileProviderLamp(directory: canon) {
            let loaded = try fileProviders.loadFileProviderLamp(directory: canon)
            refreshEnvironmentDiscovery()
            let exts = fileProviders.extensionsSummary(forBundle: loaded.name, loadedComputeBundles: loader.allBundles(), loadedShaderLamps: shaderLamps.allShaderLamps())
            return StageLoadedLampSummary(
                name: loaded.name,
                kind: "file_provider",
                detail: loaded.summaryDetail,
                sourceDirectory: loaded.sourceDirectory,
                kernels: loaded.manifest.fileAssociations.map { $0.id },
                stageCount: 0,
                isPrecompiled: false,
                fileExtensions: exts
            )
        } else if StageShaderLampRegistry.isShaderLamp(directory: canon) {
            let loaded = try shaderLamps.loadShaderLamp(directory: canon)
            try fileProviders.registerFromBundleDirectory(bundleName: loaded.name, bundleKind: "msl_shader", directory: loaded.sourceDirectory, explicitAssociations: loaded.manifest.fileAssociations)
            views.reloadShaderLamp(loaded)
            refreshEnvironmentDiscovery()
            let exts = fileProviders.extensionsSummary(forBundle: loaded.name, loadedComputeBundles: loader.allBundles(), loadedShaderLamps: shaderLamps.allShaderLamps())
            return StageLoadedLampSummary(
                name: loaded.name,
                kind: "msl_shader",
                detail: "entry: \(loaded.manifest.entry)\(loaded.manifest.animate ? " · live" : "")",
                sourceDirectory: loaded.sourceDirectory,
                kernels: [loaded.manifest.entry],
                stageCount: 1,
                isPrecompiled: loaded.isPrecompiled,
                fileExtensions: exts
            )
        } else {
            let loaded = try loader.loadPlugin(directory: canon)
            try fileProviders.registerFromBundleDirectory(bundleName: loaded.name, bundleKind: "laminate", directory: loaded.sourceDirectory)
            views.invalidateAll()
            refreshEnvironmentDiscovery()
            let ks = loaded.manifest.kernelOrder
            let preview = ks.prefix(3).joined(separator: ", ") + (ks.count > 3 ? ", …" : "")
            let exts = fileProviders.extensionsSummary(forBundle: loaded.name, loadedComputeBundles: loader.allBundles(), loadedShaderLamps: shaderLamps.allShaderLamps())
            return StageLoadedLampSummary(
                name: loaded.name,
                kind: "laminate",
                detail: "\(ks.count) kernel\(ks.count == 1 ? "" : "s")\(preview.isEmpty ? "" : " · \(preview)")",
                sourceDirectory: loaded.sourceDirectory,
                kernels: ks,
                stageCount: loaded.stageCount,
                isPrecompiled: loaded.isPrecompiled,
                fileExtensions: exts
            )
        }
    }

    public func openShaderLampView(bundleName: String) throws {
        guard let loaded = shaderLamps.shaderLamp(named: bundleName) else {
            throw LamHostError.notFound("Shader .lamp '\(bundleName)' is not loaded")
        }
        let (renderer, _) = try views.openOrGetView(
            id: loaded.name,
            title: loaded.name,
            width: 820,
            height: 620,
            stealFocus: true
        )
        renderer.setShader(loaded.compiled, hud: StageHudSpec(title: loaded.name, subtitle: "shader .lamp"))
    }

    // MARK: - Native Photo & Video Capture

    public func capturePhoto(
        viewId: String,
        width: Int? = nil,
        height: Int? = nil,
        ssaa: Int = 4,
        outPath: String? = nil
    ) async throws -> (item: StageCaptureItem, pngData: Data) {
        let renderer = try views.renderer(id: viewId)
        let snap = try await renderer.snapshotPNG(width: width, height: height, ssaa: ssaa)
        let outURL: URL
        if let explicit = outPath, !explicit.isEmpty {
            let resolved = try buffers.resolveApprovedPath(explicit)
            outURL = URL(fileURLWithPath: resolved)
            try FileManager.default.createDirectory(at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        } else {
            outURL = captures.makeOutputURL(viewId: viewId, ext: "png")
        }
        try snap.data.write(to: outURL, options: .atomic)
        let item = captures.add(StageCaptureItem(
            kind: "photo",
            viewId: viewId,
            name: outURL.lastPathComponent,
            path: outURL.path,
            width: snap.width,
            height: snap.height,
            byteLength: snap.data.count
        ))
        return (item, snap.data)
    }

    public func startLiveRecording(
        viewId: String,
        fps: Int = 30,
        width: Int? = nil,
        height: Int? = nil,
        outPath: String? = nil
    ) throws -> (outputURL: URL, fps: Int) {
        let renderer = try views.renderer(id: viewId)
        let outURL: URL
        if let explicit = outPath, !explicit.isEmpty {
            let resolved = try buffers.resolveApprovedPath(explicit)
            outURL = URL(fileURLWithPath: resolved)
        } else {
            outURL = captures.makeOutputURL(viewId: viewId, ext: "mp4")
        }
        try renderer.startLiveRecording(outputURL: outURL, fps: fps, width: width, height: height)
        return (outURL, max(1, min(60, fps)))
    }

    public func stopLiveRecording(viewId: String) async throws -> StageCaptureItem {
        let renderer = try views.renderer(id: viewId)
        let item = try await renderer.stopLiveRecording()
        return captures.add(item)
    }

    public func recordVideo(
        viewId: String,
        durationSec: Double = 4.0,
        fps: Int = 30,
        width: Int? = nil,
        height: Int? = nil,
        ssaa: Int = 1,
        orbitTurns: Double = 0.0,
        outPath: String? = nil
    ) async throws -> StageCaptureItem {
        let renderer = try views.renderer(id: viewId)
        let outURL: URL
        if let explicit = outPath, !explicit.isEmpty {
            let resolved = try buffers.resolveApprovedPath(explicit)
            outURL = URL(fileURLWithPath: resolved)
        } else {
            outURL = captures.makeOutputURL(viewId: viewId, ext: "mp4")
        }
        let tid = "video_\(viewId)"
        _ = progress.start(id: tid, title: "Recording \(viewId).mp4", detail: "starting…", progress: 0.0)
        do {
            let item = try await renderer.recordVideoMP4(
                outputURL: outURL,
                durationSec: durationSec,
                fps: fps,
                width: width,
                height: height,
                ssaa: ssaa,
                orbitTurns: orbitTurns,
                onProgress: { [weak self] cur, total in
                    _ = self?.progress.upsert(
                        id: tid,
                        detail: "frame \(cur)/\(total)",
                        progress: Double(cur) / Double(max(1, total))
                    )
                }
            )
            progress.finish(id: tid, detail: "\(item.frameCount ?? 0) frames · \(item.name)")
            return captures.add(item)
        } catch {
            progress.finish(id: tid, detail: error.localizedDescription, isError: true)
            throw error
        }
    }

    public func listUserProjectRoots() -> [String] {
        stateLock.lock()
        defer { stateLock.unlock() }
        return _userProjectRoots
    }

    /// The rows of the Hub's file list in display order: every row is followed by the artifacts made from it.
    public func listOpenedFiles() -> [StageOpenedFile] {
        listOpenedFileTree().map(\.file)
    }

    /// `listOpenedFiles()` with each row's depth below the file it descends from (0 for a file).
    public func listOpenedFileTree() -> [(file: StageOpenedFile, depth: Int)] {
        stateLock.lock()
        var rows = _openedFiles
        stateLock.unlock()
        // A row does not hold its views: the views know which row they show.
        let shown = views.viewIdsByRow()
        for index in rows.indices { rows[index].viewIds = shown[rows[index].id] ?? [] }
        return Self.arrangeOpenedFiles(rows)
    }

    /// The row with `id` as it is now, with the views open on it.
    func openedFile(id: String) -> StageOpenedFile? {
        listOpenedFiles().first { $0.id == id }
    }

    /// Orders rows so that an artifact follows the row it was made from. An artifact whose source has been
    /// removed from the list stays, at the top level.
    static func arrangeOpenedFiles(_ rows: [StageOpenedFile]) -> [(file: StageOpenedFile, depth: Int)] {
        let ids = Set(rows.map(\.id))
        func parent(of row: StageOpenedFile) -> String? {
            guard let source = row.derivation?.sourceId, source != row.id, ids.contains(source) else { return nil }
            return source
        }
        var children: [String: [StageOpenedFile]] = [:]
        for row in rows {
            if let source = parent(of: row) { children[source, default: []].append(row) }
        }
        var out: [(file: StageOpenedFile, depth: Int)] = []
        var placed: Set<String> = []
        func place(_ row: StageOpenedFile, depth: Int) {
            guard placed.insert(row.id).inserted else { return }
            out.append((row, depth))
            for child in children[row.id] ?? [] { place(child, depth: depth + 1) }
        }
        for row in rows where parent(of: row) == nil { place(row, depth: 0) }
        for row in rows { place(row, depth: 0) }  // rows that only reach each other
        return out
    }

    public func addProjectRoot(_ path: String) {
        let canon = LamBufferTable.canonicalPath(path)
        buffers.addApprovedRoot(canon)
        stateLock.lock()
        if !_userProjectRoots.contains(canon) {
            _userProjectRoots.append(canon)
        }
        stateLock.unlock()
        refreshEnvironmentDiscovery()
    }

    public func removeProjectRoot(_ path: String) {
        let canon = LamBufferTable.canonicalPath(path)
        buffers.removeApprovedRoot(canon)
        stateLock.lock()
        _userProjectRoots.removeAll { $0 == canon }
        stateLock.unlock()
        refreshEnvironmentDiscovery()
    }

    public func removeOpenedFile(id: String) {
        stateLock.lock()
        let removed = _openedFiles.first { $0.id == id }
        _openedFiles.removeAll { $0.id == id }
        stateLock.unlock()
        guard let r = removed else { return }
        let shown = views.viewIds(showing: id)
        if r.isDerived {
            // An artifact exists only as this row: removing the row removes it, with the views that show it.
            // (Its `path` is its source file's, which stays approved.)
            for viewId in shown { _ = views.closeView(id: viewId) }
            releaseBuffers(Array(r.bufferIDs.values))
        } else {
            // What the file was loaded as is left to whoever still uses it, and its views stay open on their own.
            for viewId in shown { views.bind(viewId: viewId, to: nil) }
            buffers.removeApprovedFile(r.path)
        }
    }

    /// Disposes buffers that a row has stopped holding, leaving any that another row still lists.
    func releaseBuffers(_ ids: [String]) {
        stateLock.lock()
        var stillHeld = Set(_openedFiles.flatMap { $0.bufferIDs.values })
        stateLock.unlock()
        // A view someone opened on one of these buffers keeps it: a view is never left with nothing to draw.
        stillHeld.formUnion(views.boundBufferIDs())
        for id in Set(ids) where !stillHeld.contains(id) {
            _ = buffers.dispose(id: id)
        }
    }

    @discardableResult
    public func openUserFile(_ path: String) throws -> StageOpenedFile {
        let canon = LamBufferTable.canonicalPath(path)
        let url = URL(fileURLWithPath: canon)
        let name = url.lastPathComponent
        let ext = url.pathExtension.lowercased()
        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: canon, isDirectory: &isDir) else {
            throw LamHostError.notFound("File not found: \(canon)")
        }

        // Handle .lamp (and legacy .lamplugin) directory bundles directly
        if isDir.boolValue {
            if ext == "lamp" || ext == "lamplugin" {
                let loaded = try loadLamp(directory: canon)
                let entry = StageOpenedFile(
                    id: UUID().uuidString.prefix(8).lowercased(),
                    name: name,
                    path: canon,
                    kind: "plugin",
                    byteLength: 0,
                    summary: "bundle '\(loaded.name)' (\(loaded.detail))",
                    bufferIDs: [:],
                    pluginName: loaded.name
                )
                let upserted = upsertOpenedFile(entry)
                releaseBuffers(upserted.dropped)
                return upserted.row
            }
            addProjectRoot(canon)
            return StageOpenedFile(
                id: UUID().uuidString.prefix(8).lowercased(),
                name: name,
                path: canon,
                kind: "folder",
                byteLength: 0,
                summary: "project root",
                bufferIDs: [:],
                pluginName: nil
            )
        }

        buffers.approveFile(canon)
        // A `.lay` is compiled together with the guide beside it (`<stem>.guide.md`), so approve that sibling too
        if ext == "lay" {
            let guidePath = url.deletingPathExtension().path + StagePluginGuide.sourceSuffix
            if fm.fileExists(atPath: guidePath) { buffers.approveFile(guidePath) }
        }
        let attrs = try? fm.attributesOfItem(atPath: canon)
        let byteLen = (attrs?[.size] as? NSNumber)?.intValue ?? 0

        // 0. Check for a default-open synchronous .lamp file provider (e.g. shader .lamp with defaultForOpen, or sdf_raymarch for format-v2 SDF)
        let defaultMatches = fileProviders.matchingProviders(
            for: canon,
            defaultOpenOnly: true,
            loadedComputeBundles: loader.allBundles(),
            loadedShaderLamps: shaderLamps.allShaderLamps()
        )
        if let firstDefault = defaultMatches.first, firstDefault.association.strategy != "adapter" {
            // Approve required sibling files (e.g. .pool.bin / .blocks.bin / .coarse.bin for format-v2 SDF)
            if let sibs = firstDefault.association.requiresSiblings,
               let base = firstDefault.association.resolvedSiblingBase(for: canon) {
                for s in sibs {
                    let sibPath = base + s
                    if fm.fileExists(atPath: sibPath) { buffers.approveFile(sibPath) }
                }
            }
            if firstDefault.association.strategy == "shader",
               let loadedShader = shaderLamps.shaderLamp(named: firstDefault.bundleName) {
                var compiled = loadedShader.compiled
                var bufMap: [String: String] = [:]
                var bound: [String] = []
                if ext == "npy",
                   let data = try? Data(contentsOf: URL(fileURLWithPath: canon)),
                   let hdr = try? StageNpy.parseHeader(data),
                   let info = try? buffers.loadFile(pathOrToken: canon, dtype: hdr.dtype, byteOffset: hdr.dataOffset, byteLength: data.count - hdr.dataOffset) {
                    bound = [info.id]
                    bufMap["data"] = info.id
                    if compiled.uniforms.isEmpty { compiled.uniforms = hdr.shape.prefix(4).map { Float($0) } }
                } else if let info = try? buffers.loadFile(pathOrToken: canon, dtype: "u8") {
                    bound = [info.id]
                    bufMap["raw"] = info.id
                }
                compiled.bufferIDs = bound
                let cleanStem = String(url.deletingPathExtension().lastPathComponent.lowercased().map { ($0.isLetter || $0.isNumber) ? $0 : "_" }.prefix(24))
                let vid = "\(firstDefault.bundleName)_\(cleanStem)"
                let renderer: StageViewRenderer
                do {
                    (renderer, _) = try views.openOrGetView(id: vid, title: "\(name) · \(firstDefault.association.label)", width: 860, height: 640, stealFocus: true)
                } catch {
                    for id in bufMap.values { _ = buffers.dispose(id: id) }
                    throw error
                }
                renderer.setShader(compiled, hud: StageHudSpec(title: name, subtitle: "\(firstDefault.bundleName).lamp"))
                let entry = StageOpenedFile(
                    id: UUID().uuidString.prefix(8).lowercased(),
                    name: name,
                    path: canon,
                    kind: "file",
                    byteLength: byteLen,
                    summary: "\(firstDefault.bundleName).lamp",
                    bufferIDs: bufMap,
                    pluginName: firstDefault.bundleName
                )
                let upserted = upsertOpenedFile(entry)
                views.bind(viewId: vid, to: StageViewSource(rowId: upserted.row.id, viewer: Self.providerViewer(firstDefault)))
                releaseBuffers(upserted.dropped)
                return openedFile(id: upserted.row.id) ?? upserted.row
            }
        }

        // 1. Format-v2 SDF brick (.json with sibling .pool.bin/.blocks.bin/.coarse.bin)
        if ext == "json" {
            let base = String(canon.dropLast(5))
            if fm.fileExists(atPath: base + ".pool.bin")
                && fm.fileExists(atPath: base + ".blocks.bin")
                && fm.fileExists(atPath: base + ".coarse.bin") {
                buffers.approveFile(base + ".pool.bin")
                buffers.approveFile(base + ".blocks.bin")
                buffers.approveFile(base + ".coarse.bin")
                let brick = try StageBrickLoader.loadTwoLevelBrick(basePath: base, buffers: buffers)
                if let bufs = brick["buffers"] as? [String: String] {
                    let bName = (brick["name"] as? String) ?? url.deletingPathExtension().lastPathComponent
                    // The row keeps the brick's grid and bounds with its buffers: what a viewer or a kernel needs.
                    let entry = StageOpenedFile(
                        id: UUID().uuidString.prefix(8).lowercased(),
                        name: name,
                        path: canon,
                        kind: "sdf_brick",
                        byteLength: byteLen,
                        summary: "SDF brick '\(bName)'",
                        bufferIDs: bufs,
                        pluginName: nil,
                        detailsJSON: StageOpenedFile.encodeDetails(Self.dataDetails(from: brick))
                    )
                    let upserted = upsertOpenedFile(entry)
                    defer { releaseBuffers(upserted.dropped) }
                    // A brick that is opened again has been loaded again: the views on its row show the new one.
                    refreshViews(of: upserted.row)
                    return openedFile(id: upserted.row.id) ?? upserted.row
                }
            }
        }

        // 2. NumPy .npy array -> load straight into GPU buffer
        if ext == "npy" {
            let res = try handleLoadFile(["path": canon])
            if !res.isError,
               let text = res.content.first?.text,
               let obj = try? JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any],
               let bid = obj["id"] as? String {
                let dtype = (obj["dtype"] as? String) ?? "f32"
                let shape = (obj["shape"] as? [Int]) ?? []
                let length = (obj["length"] as? NSNumber)?.intValue ?? 0
                let shapeStr = shape.isEmpty ? "" : " [\(shape.map(String.init).joined(separator: "×"))]"
                // A field is its buffer and its dimensions. A flat array is one row of samples.
                let dims = shape.isEmpty ? [length, 1] : (shape.count == 1 ? [shape[0], 1] : shape)
                let entry = StageOpenedFile(
                    id: UUID().uuidString.prefix(8).lowercased(),
                    name: name,
                    path: canon,
                    kind: "npy",
                    byteLength: byteLen,
                    summary: "\(dtype)\(shapeStr) · GPU ready",
                    bufferIDs: ["data": bid],
                    pluginName: nil,
                    detailsJSON: StageOpenedFile.encodeDetails(["dims": dims, "shape": shape, "dtype": dtype])
                )
                let upserted = upsertOpenedFile(entry)
                defer { releaseBuffers(upserted.dropped) }
                refreshViews(of: upserted.row)
                return openedFile(id: upserted.row.id) ?? upserted.row
            }
        }

        // 3. 3D Mesh (.stl / .obj) -> parse into GPU buffers. The user opened a model, so the mesh viewer shows it.
        if StageMeshLoader.canPreviewNatively(path: canon) {
            let mesh = try StageMeshLoader.load(path: canon, into: buffers)
            let entry = StageOpenedFile(
                id: UUID().uuidString.prefix(8).lowercased(),
                name: name,
                path: canon,
                kind: "model_3d",
                byteLength: byteLen,
                summary: "\(mesh.triangleCount) tris",
                bufferIDs: ["positions": mesh.positionsBufferID, "normals": mesh.normalsBufferID],
                pluginName: nil,
                detailsJSON: StageOpenedFile.encodeDetails([
                    "triangleCount": mesh.triangleCount,
                    "boundsMin": [mesh.boundsMin.x, mesh.boundsMin.y, mesh.boundsMin.z].map(Double.init),
                    "boundsMax": [mesh.boundsMax.x, mesh.boundsMax.y, mesh.boundsMax.z].map(Double.init),
                ])
            )
            let upserted = upsertOpenedFile(entry)
            defer { releaseBuffers(upserted.dropped) }
            do {
                let shown = try openDataView(of: upserted.row, focus: true)
                refreshViews(of: upserted.row, except: shown.viewId)
            } catch {
                refreshViews(of: upserted.row)
                throw error
            }
            return openedFile(id: upserted.row.id) ?? upserted.row
        }

        // 4. Other 3D models (.ply, .glb, .gltf, .usdz, .step, ...) or .lay / generic files
        let kind: String
        if StageMeshLoader.model3DExtensions.contains(ext) {
            kind = "model_3d"
        } else if ext == "lay" {
            kind = "lay"
        } else if ext == "bin" {
            kind = "binary"
        } else {
            kind = "file"
        }
        let sizeStr = ByteCountFormatter.string(fromByteCount: Int64(byteLen), countStyle: .file)
        let entry = StageOpenedFile(
            id: UUID().uuidString.prefix(8).lowercased(),
            name: name,
            path: canon,
            kind: kind,
            byteLength: byteLen,
            summary: "\(ext.isEmpty ? "file" : ".\(ext)") · \(sizeStr)",
            bufferIDs: [:],
            pluginName: nil
        )
        let upserted = upsertOpenedFile(entry)
        defer { releaseBuffers(upserted.dropped) }
        refreshViews(of: upserted.row)
        return openedFile(id: upserted.row.id) ?? upserted.row
    }

    /// Async version of `openUserFile` used by the Stage Hub UI so `defaultForOpen` adapter and GPU providers
    /// (such as custom format `.lamp` importers or `sdf_raymarch` for format-v2 SDF bricks) execute seamlessly on drop/open.
    @discardableResult
    public func openUserFileAsync(_ path: String) async throws -> StageOpenedFile {
        let canon = LamBufferTable.canonicalPath(path)
        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: canon, isDirectory: &isDir) else {
            throw LamHostError.notFound("File not found: \(canon)")
        }
        if isDir.boolValue {
            return try openUserFile(canon)
        }
        buffers.approveFile(canon)
        let url = URL(fileURLWithPath: canon)
        let name = url.lastPathComponent
        let attrs = try? fm.attributesOfItem(atPath: canon)
        let byteLen = (attrs?[.size] as? NSNumber)?.intValue ?? 0

        let defaultMatches = fileProviders.matchingProviders(
            for: canon,
            defaultOpenOnly: true,
            loadedComputeBundles: loader.allBundles(),
            loadedShaderLamps: shaderLamps.allShaderLamps()
        )
        if let firstDefault = defaultMatches.first {
            if let sibs = firstDefault.association.requiresSiblings,
               let base = firstDefault.association.resolvedSiblingBase(for: canon) {
                for s in sibs {
                    let sibPath = base + s
                    if fm.fileExists(atPath: sibPath) { buffers.approveFile(sibPath) }
                }
            }
            let preferredCap = firstDefault.association.provides.contains("view_3d")
                ? "view_3d"
                : (firstDefault.association.provides.contains("view_2d") ? "view_2d" : firstDefault.association.provides.first)
            let provided = try await provideFromFileRecording(
                path: canon,
                provides: preferredCap,
                bundle: firstDefault.bundleName,
                providerId: firstDefault.association.id,
                openView: true,
                focus: true
            )
            // The provider's result is recorded as the file's own row: the file opened as what it holds.
            if let row = provided.row, !row.isDerived, row.path == canon {
                return row
            }
            // The provider made something of another kind from a file that is already listed, and that has a
            // row of its own under the file. The file's row stays as it is, with what it holds.
            if let listed = openedFileRow(forPath: canon) {
                return listed
            }
            let artKind = (provided.result["artifactKind"] as? String) ?? "file"
            let entry = StageOpenedFile(
                id: UUID().uuidString.prefix(8).lowercased(),
                name: name,
                path: canon,
                kind: "file",
                byteLength: byteLen,
                summary: "\(firstDefault.bundleName).lamp · \(artKind)",
                bufferIDs: [:],
                pluginName: firstDefault.bundleName
            )
            let upserted = upsertOpenedFile(entry)
            releaseBuffers(upserted.dropped)
            return upserted.row
        }
        return try openUserFile(canon)
    }

    /// Adds or replaces the row for a file on disk. A file that is opened again keeps its `id`, so that the
    /// artifacts made from it stay attached and an agent's reference to it stays valid. Returns the buffers
    /// the earlier row held and the new one no longer lists, for the caller to release after refreshing views.
    func upsertOpenedFile(_ entry: StageOpenedFile) -> (row: StageOpenedFile, dropped: [String]) {
        stateLock.lock()
        let existing = _openedFiles.first { !$0.isDerived && $0.path == entry.path }
        let row = existing.map { entry.with(id: $0.id) } ?? entry
        _openedFiles.removeAll { !$0.isDerived && $0.path == entry.path }
        _openedFiles.insert(row, at: 0)
        stateLock.unlock()
        let kept = Set(row.bufferIDs.values)
        return (row, existing.map { $0.bufferIDs.values.filter { !kept.contains($0) } } ?? [])
    }

    /// Replaces a row in place, by `id`. Returns `entry`, which is added when the row has gone, and the buffers
    /// the new row no longer lists: the row held that artifact, and it has been superseded. The caller releases
    /// them with `releaseBuffers`, after the row's views have been redrawn from what it holds now.
    func replaceOpenedFile(_ entry: StageOpenedFile) -> (row: StageOpenedFile, dropped: [String]) {
        stateLock.lock()
        var dropped: [String] = []
        if let index = _openedFiles.firstIndex(where: { $0.id == entry.id }) {
            let kept = Set(entry.bufferIDs.values)
            dropped = _openedFiles[index].bufferIDs.values.filter { !kept.contains($0) }
            _openedFiles[index] = entry
        } else {
            _openedFiles.insert(entry, at: 0)
        }
        stateLock.unlock()
        return (entry, dropped)
    }

    /// Adds the row for an artifact made from `source`. Running the same provider with the same options on
    /// the same row again replaces the earlier result and keeps its `id`; the buffers of the earlier result
    /// are returned for the caller to release, as with `replaceOpenedFile`.
    func upsertDerivedFile(_ entry: StageOpenedFile) -> (row: StageOpenedFile, dropped: [String]) {
        guard let derivation = entry.derivation else { return upsertOpenedFile(entry) }
        stateLock.lock()
        let existing = _openedFiles.first { $0.derivation == derivation }
        let row = existing.map { entry.with(id: $0.id) } ?? entry
        _openedFiles.removeAll { $0.derivation == derivation }
        _openedFiles.insert(row, at: 0)
        stateLock.unlock()
        let kept = Set(row.bufferIDs.values)
        return (row, existing.map { $0.bufferIDs.values.filter { !kept.contains($0) } } ?? [])
    }

    /// The row of the file at `path`, when the user (or a provider) has opened it.
    func openedFileRow(forPath path: String) -> StageOpenedFile? {
        let canon = LamBufferTable.canonicalPath(path)
        return listOpenedFiles().first { !$0.isDerived && $0.path == canon }
    }

    private func refreshEnvironmentDiscovery() {
        let updated = StageEnvironment.discover(
            explicitLamBin: config.lamBinary,
            cacheDir: config.cacheDir,
            allowRoots: self.buffers.currentApprovedRoots(),
            allowAllFiles: config.allowAllFiles,
            socketPath: config.socketPath,
            loadedBundles: listLoadedLamps().map { $0.name }
        )
        stateLock.lock()
        self._envInfo = updated
        stateLock.unlock()
    }

    // MARK: - MCP Instructions & Tool Catalog

    public static let mcpInstructions = """
    lam-stage is a native macOS multi-window Metal physics & shader stage.
    Each visualization opens in its own native macOS window (which the user can move across monitors, resize, full-screen with ^⌘F, keep around for comparison, or close with ⌘W).
    If the user gives you a 6-character pairing code from their Laminate Stage Hub window (e.g. "K7M-429"), call `connect_stage(code)` first to attach to that specific window.

    Finding what the user mentions — look in the session, not on the filesystem:
    - When the user refers to a file, model, hull, brick, dataset or plugin ("the hull", "kcs.stl", "my propeller"), call `stage_info` and resolve it against `openedFiles` first, then `plugins`, `views` and `list_buffers`.
    - The user opens things in the Stage Hub (⌘O or drag-and-drop) at any time, so call `stage_info` again whenever they mention something new. The environment summary at the end of these instructions is only a snapshot from when you connected.
    - Do not hunt for it with your own shell or file tools (`ls`, `find`, `grep`, your working directory). Your working directory is not the Stage's, and a same-named file on disk may be a different file. An opened file is already loaded: its entry carries GPU buffer IDs you can use directly, and it is readable by these tools even when it lives outside the approved roots.
    - Input `path` arguments (`open_view_data`, `open_view_mesh`, `load_file`, `load_sdf_brick`, `provide_from_file`, `compile_lay`, `load_plugin`, `watch_path`) accept an opened file's `name`, `id` or full `path`. Output paths must be real paths under the approved roots.
    - If nothing in the session matches, say so and ask the user to open the file in the Hub or add its folder. Do not substitute a file you found yourself.
    - `openedFiles` works like a layer list. A file is one entry, carrying what it was loaded as: a STEP, IGES or Rhino 3DM file opens as a triangle mesh (`buffers.tris`, 9 `f32` per triangle, in metres). Making a different kind of artifact from an entry with `provide_from_file`, such as an SDF brick baked from a mesh, adds a new entry with `inMemory: true` and `derivedFrom` set to its source's `id`. Such an entry has buffers and no file: pass its `id` to `provide_from_file` to make something further from it, and use its `buffers` with kernels and views directly.
    - An entry is data, not a view. `buffers` and `details` (a brick's grid and bounds, a field's `dims`, a mesh's triangle count and units) are what it holds; `viewers` lists the ways it can be looked at, and `viewIds` the views open on it now. To show an entry, call `open_view_data(path)` with its name or id: the viewer for its kind of data draws it (a mesh, an SDF brick through `sdf_raymarch`, a field as slices or a surface), whatever made the entry. A view opened this way follows its entry: when the entry is loaded or made again, the view shows the new data.

    Running physics kernels — read the plugin's guide first:
    - Call `describe_solver()` for the catalog of loaded plugins. Before the first `run_kernel`, `run_batch` or `run_grad` on a bundle, call `describe_solver(bundle='<name>')` and read the guide it returns (the Markdown after the JSON). It is written by the solver's authors and ships inside the plugin: what each kernel means, the order to call them in, buffer layouts, units and sign conventions, a worked example of calls that run, and known pitfalls. Follow it instead of guessing from kernel names. The JSON before it lists each kernel's signature; `describe_solver(bundle='<name>', kernel='<kernel>')` gives one kernel's full typed signature and the struct layouts it uses.
    - `inputs` is keyed by parameter name. Buffer parameters (`buf`) take a buffer ID. Value parameters (`val`) take inline JSON: a number or boolean; a struct as an object keyed by field name; a tuple as `{"_1": a, "_2": b}` or `[a, b]` (longer tuples nest to the right: `(a, b, c)` is `[a, [b, c]]`); a fixed-size array as a JSON array of exactly that length.
    - A buffer is raw bytes. `alloc_buffer`, `write_buffer` and `read_buffer` handle `f32`, `f64`, `i32`, `u32`, `u8` and `bool`. For a buffer of structs built from one scalar type, allocate that scalar type with `length = elements × scalars per element` and write the fields flat, in the order and at the byte offsets `describe_solver(bundle, kernel)` lists under `structs`.
    - An output buffer whose element type is a struct cannot be read by `read_buffer` or `buffer_stats`. To read one, pre-allocate a plain `f32`/`f64` buffer and pass it through `out` (`grad_out` for gradients).
    - Tuple results are nested pairs: `(a, b, c)` comes back as `{"_1": a, "_2": {"_1": b, "_2": c}}`.
    - Check `faultBits` in every result. Non-zero means the kernel flagged a numerical fault (no convergence, NaN, out of range) although the call succeeded and returned numbers.

    Workflow — compile & load `.lamp` plugins for all physics and shaders:
    - Every shader and physics kernel runs from a loaded `.lamp` plugin bundle (visible & reloadable in the Stage Hub).
    - For Laminate physics/render kernels (`.lay`): call `compile_lay(bundle, path | source)` to compile & load `<bundle>.lamp`, then `open_view_kernel(bundle, kernel, ...)`, `run_kernel`, `run_batch`, or `run_grad`.
    - For gradient-based optimization loops: pair `run_grad` with native GPU-buffer `step_optimizer` (Adam / projected SGD with box bounds, zero JSON round-trips) and `open_view_plot` / `append_plot_points`.
    - For 2D/3D GPU scalar or vector fields (`f32` or `f64`): call `open_view_field` (`slice2d`, `orthoslice3d`, or `heightfield3d`) for instant zero-copy GPU visualization with interactive slice/height sliders and colorbar.
    - For GPU triangle buffers (`hull_cad`, `prop_cad`): call `open_view_mesh(buffer=...)` for live zero-copy 3D preview, `sdf_mesh_bake` to bake meshes into two-level SDF bricks, and `export_stl` to write binary `.stl`.
    - For new MSL compute shaders: call `compile_shader(bundle, msl, ...)` to compile & load `<bundle>.lamp`, then `open_view_shader(bundle, ...)` (or pass `msl` directly to `open_view_shader`, which compiles and loads `<bundle>.lamp` automatically).
    - Call `load_plugin(path)` to load or hot-reload any `.lamp` bundle from disk.

    Window management best practices:
    - Call `open_view_kernel` or `open_view_shader` with a descriptive `id` (or omit `id` to spawn a fresh window).
    - Passing a new `id` (or omitting `id`) opens a new cascaded window without stealing keyboard focus from the user's terminal.
    - Passing an existing `id` updates that window live in place (great when iterating on a shader or updating a simulation).
    - Call `tile_views` to arrange open windows into a clean grid, `list_views` to see which windows the user kept open, and `snapshot(id)` to visually inspect any view as a PNG image.

    On-the-fly MSL shader contract for `compile_shader` / `open_view_shader`:
    - The host auto-prepends `struct LamPaneFrame`, `lam_ray_dir(frame, gid)`, `lam_viridis(t)`, `lam_coolwarm(t)`, and `lam_turbo(t)`.
    - Bindings:
      - `constant LamPaneFrame& frame [[buffer(0)]]` (auto-updated with per-window orbit/pan/zoom camera, dims, jitter, time)
      - Your listed `buffers` in order at `[[buffer(1)]]`, `[[buffer(2)]]`, ...
      - Your optional flat `uniforms` float array at `[[buffer(buffers.count + 1)]]`
      - Output linear HDR texture `texture2d<float, access::write> outTex [[texture(0)]]`
    - Write `kernel void shade(...)` (or set `entry`), guard `if (gid.x >= frame.dims.x || gid.y >= frame.dims.y) return;`, and write `outTex.write(float4(rgb, 1.0f), gid)`.
    """

    public func dynamicMcpInstructions() -> String {
        var sections: [String] = [Self.mcpInstructions]
        var envLines: [String] = ["## Live Stage Environment (snapshot at connect — call `stage_info` for the current state)"]
        let opened = listOpenedFiles()
        if opened.isEmpty {
            envLines.append("- Files/models opened in Stage Hub: none yet")
        } else {
            let desc = opened.map { f in
                let bufs = f.bufferIDs.isEmpty ? "" : " buffers=\(f.bufferIDs)"
                let view = f.viewId.map { " view=\($0)" } ?? ""
                // An artifact made from another row is held in memory: it has a name and an id, not a path.
                let what = f.derivation.map { "`\(f.name)` (in memory, made from `\($0.sourceName)` by \($0.bundle); " } ?? "`\(f.path)` ("
                return "\(what)id \(f.id), \(f.kind): \(f.summary)\(bufs)\(view))"
            }.joined(separator: "; ")
            envLines.append("- Files/models opened in Stage Hub: " + desc)
        }
        envLines.append("- Approved file roots: " + (buffers.isAllowAllFiles() ? "ALL (--allow-all-files)" : buffers.currentApprovedRoots().joined(separator: ", ")))
        envLines.append("- GPU: \(device.name)")
        if let lamBin = envInfo.lamBinary {
            envLines.append("- `lam` compiler is ALREADY BUILT at `\(lamBin)` (also on `$PATH` / `$LAM_BIN`). Use `compile_lay` or run `lam` directly — do NOT install Go or rebuild `lam`.")
        }
        if let lr = envInfo.laminateRepo {
            envLines.append("- `laminate` repo: `\(lr)`")
        }
        if let pr = envInfo.laminatePhysicsRepo {
            envLines.append("- `laminate-physics` repo: `\(pr)` (raymarcher: `\(pr)/lam_sdf_brick/sdf_raymarch.lay`)")
        }
        if !envInfo.availableBricks.isEmpty {
            envLines.append("- Baked reference SDF bricks in `validation/bricks/`: " + envInfo.availableBricks.joined(separator: ", "))
        }
        let bundles = loader.allBundles().map { b in "\(b.name) [\(b.manifest.kernelOrder.joined(separator: ", "))]" }.sorted()
        if !bundles.isEmpty {
            envLines.append("- Pre-loaded bundles: " + bundles.joined(separator: "; "))
        }
        sections.append(envLines.joined(separator: "\n"))

        if let extra = config.extraContext, !extra.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            sections.append("## Session Context\n" + extra)
        }
        return sections.joined(separator: "\n\n")
    }

    public static func toolDefinitions() -> [[String: Any]] {
        [
            toolDef(
                name: "connect_stage",
                description: "Pair with a specific running Laminate Stage window using the 6-character code shown in its Hub window (e.g. \"K7M-429\").",
                properties: [
                    "code": ["type": "string", "description": "6-character pairing code shown in the Laminate Stage Hub window (dashes optional)."],
                ],
                required: ["code"]
            ),
            toolDef(
                name: "stage_info",
                description: "Start here whenever the user refers to a file, model, hull, brick, plugin or view by name. Returns `openedFiles`: everything the user has opened in the Stage Hub and every artifact made from those files (entries with `derivedFrom`), each with its `id`, `name`, `path`, kind, GPU buffer IDs and view ID. Resolve what the user mentions against this list instead of searching the filesystem, and call it again when they mention something new, since they can open files at any time. Also returns loaded `.lamp` plugins and file providers, open view windows, project and approved file roots, captures, watches, progress, GPU device and the `lam` compiler path.",
                properties: [:],
                required: []
            ),
            toolDef(
                name: "load_file",
                description: "Load a raw little-endian binary (.bin) or NumPy (.npy) file directly from disk into a GPU MTLBuffer. For .npy files dtype and shape are auto-detected.",
                properties: [
                    "path": ["type": "string", "description": "Path to .bin or .npy file within approved roots, or the name / id of a file opened in the Stage Hub (see stage_info.openedFiles)."],
                    "dtype": ["type": "string", "description": "Element dtype for raw .bin (f32, f64, i32, u32, u8, vec3f32, ...). Optional for .npy."],
                    "offset": ["type": "integer", "description": "Optional byte offset for raw .bin."],
                    "length": ["type": "integer", "description": "Optional byte length for raw .bin."],
                ],
                required: ["path"]
            ),
            toolDef(
                name: "load_sdf_brick",
                description: "Load a laminate-physics format-v2 two-level SDF brick (<base>.{json,pool.bin,blocks.bin,coarse.bin}) directly into Metal GPU buffers and return buffer IDs, dims, geom, bounds, and reference metadata.",
                properties: [
                    "base_path": ["type": "string", "description": "Path to brick base name or .json file (e.g. .../validation/bricks/hummingbird), or the name / id of a file opened in the Stage Hub (see stage_info.openedFiles)."],
                ],
                required: ["base_path"]
            ),
            toolDef(
                name: "alloc_buffer",
                description: "Allocate a zero-initialized GPU MTLBuffer.",
                properties: [
                    "dtype": ["type": "string", "description": "f32, f64, i32, u32, i64, u64, u8, bool, vec3f32, vec4f32, vec3f64."],
                    "length": ["type": "integer", "description": "Number of elements."],
                    "elem_bytes": ["type": "integer", "description": "Optional override byte size per element."],
                ],
                required: ["dtype", "length"]
            ),
            toolDef(
                name: "write_buffer",
                description: "Write a small numeric array (<= 64 KB) into an existing GPU buffer. For large arrays, use load_file.",
                properties: [
                    "id": ["type": "string", "description": "Buffer ID."],
                    "values": ["type": "array", "items": ["type": "number"], "description": "Numeric elements matching buffer dtype."],
                    "element_offset": ["type": "integer", "description": "Optional starting element index (default 0)."],
                ],
                required: ["id", "values"]
            ),
            toolDef(
                name: "read_buffer",
                description: "Read a small slice of numeric elements (<= 64 KB) from a GPU buffer. For large buffers, use buffer_stats or save_buffer.",
                properties: [
                    "id": ["type": "string", "description": "Buffer ID."],
                    "element_offset": ["type": "integer", "description": "Starting element index (default 0)."],
                    "count": ["type": "integer", "description": "Number of elements to read."],
                ],
                required: ["id"]
            ),
            toolDef(
                name: "buffer_stats",
                description: "Compute fast summary statistics (min, max, mean, std, p5, p50, p95, finite/NaN/Inf/nonzero counts) directly on a GPU buffer.",
                properties: [
                    "id": ["type": "string", "description": "Buffer ID."],
                ],
                required: ["id"]
            ),
            toolDef(
                name: "save_buffer",
                description: "Save a GPU buffer directly to disk as raw binary (.bin) or NumPy (.npy) within approved roots.",
                properties: [
                    "id": ["type": "string", "description": "Buffer ID."],
                    "path": ["type": "string", "description": "Output file path within approved roots."],
                    "format": ["type": "string", "enum": ["bin", "npy"], "description": "Output format (auto-inferred from .npy extension if omitted)."],
                    "shape": ["type": "array", "items": ["type": "integer"], "description": "Optional shape for .npy header."],
                ],
                required: ["id", "path"]
            ),
            toolDef(
                name: "list_buffers",
                description: "List all live GPU buffers (id, dtype, length, byteLength, version).",
                properties: [:],
                required: []
            ),
            toolDef(
                name: "dispose_buffer",
                description: "Dispose a GPU buffer when no longer needed.",
                properties: [
                    "id": ["type": "string", "description": "Buffer ID."],
                ],
                required: ["id"]
            ),
            toolDef(
                name: "load_plugin",
                description: "Load (or hot-reload) a compiled .lamp plugin bundle directory.",
                properties: [
                    "path": ["type": "string", "description": "Path to .lamp directory containing libkernels.dylib and kernels.metal, or the name / id of a file opened in the Stage Hub (see stage_info.openedFiles)."],
                ],
                required: ["path"]
            ),
            toolDef(
                name: "compile_lay",
                description: "Compile a Laminate .lay file (or inline .lay source) via `lam compile -target lamp` into a .lamp bundle and hot-load it immediately. With `path`, a `<name>.guide.md` beside `<name>.lay` is bundled as the plugin's guide and returned by describe_solver.",
                properties: [
                    "bundle": ["type": "string", "description": "Bundle name (e.g. 'sdf_raymarch' or 'custom_sim')."],
                    "path": ["type": "string", "description": "Path to an existing .lay file, or the name / id of a file opened in the Stage Hub (see stage_info.openedFiles) (mutually exclusive with source)."],
                    "source": ["type": "string", "description": "Inline .lay source code to compile (mutually exclusive with path)."],
                ],
                required: ["bundle"]
            ),
            toolDef(
                name: "compile_shader",
                description: "Compile an MSL compute shader (or package a precompiled .metallib) into a .lamp plugin bundle with bundled binary archive, load it into lam-stage, and hot-reload any open views using that bundle.",
                properties: [
                    "bundle": ["type": "string", "description": "Plugin bundle name (e.g. 'wave_field' or 'hull_slice')."],
                    "msl": ["type": "string", "description": "Metal Shading Language compute shader source (mutually exclusive with metallib_path)."],
                    "metallib_path": ["type": "string", "description": "Path to an existing precompiled .metallib binary, or the name / id of a file opened in the Stage Hub (see stage_info.openedFiles) (mutually exclusive with msl)."],
                    "entry": ["type": "string", "description": "Compute kernel entry function name (default 'shade')."],
                    "raw": ["type": "boolean", "description": "If true, do not prepend standard LamPaneFrame prelude."],
                    "uniforms": ["type": "array", "items": ["type": "number"], "description": "Optional default float32 uniforms stored in the .lamp manifest."],
                    "tone_map": ["type": "string", "enum": ["aces-narkowicz", "none"], "description": "Presentation tone mapping (default 'aces-narkowicz')."],
                    "exposure": ["type": "number", "description": "ACES exposure multiplier (default 1.0)."],
                    "animate": ["type": "boolean", "description": "If true, re-render continuously every display tick updating frame.right.w (time)."],
                    "idle_samples": ["type": "integer", "description": "Progressive R2 SSAA sample count when static (default 8)."],
                    "out_path": ["type": "string", "description": "Optional output .lamp directory path within approved roots (defaults to stage cache plugins dir)."],
                    "file_associations": [
                        "type": "array",
                        "description": "Optional list of file-type associations [{ id, label, extensions, provides, strategy? ('shader'), default_for_open?, priority? }] saved in manifest.json.",
                        "items": ["type": "object", "additionalProperties": true],
                    ],
                ],
                required: ["bundle"]
            ),
            toolDef(
                name: "list_kernels",
                description: "List loaded Laminate bundles, their kernels, input/output signatures, struct definitions, and @render contracts.",
                properties: [
                    "bundle": ["type": "string", "description": "Optional bundle name filter."],
                ],
                required: []
            ),
            toolDef(
                name: "run_kernel",
                description: "Execute a kernel of a loaded .lamp plugin on Metal (default) or C99. Call describe_solver(bundle) first: its guide shows calls that work and says what the inputs mean. Returns `outputs` (values inline, buffers as buffer IDs; a single output is named 'out'), `outputBufs`, `gpuMs` and `faultBits`. A non-zero `faultBits` means the kernel flagged a numerical fault (no convergence, NaN, out of range) even though the call succeeded.",
                properties: [
                    "bundle": ["type": "string", "description": "Loaded .lamp bundle name."],
                    "kernel": ["type": "string", "description": "Short kernel name (e.g. 'm1_hull_hydro_bml') or its fully qualified name."],
                    "inputs": ["type": "object", "additionalProperties": true, "description": "Map of parameter name to value. Buffer parameters (kind 'buf') take a buffer ID string. Value parameters (kind 'val') take inline JSON: a number or boolean; a struct as an object keyed by field name, e.g. {\"x\":0,\"y\":0,\"z\":1}; a tuple as {\"_1\":a,\"_2\":b} or [a, b] (longer tuples nest to the right: (a,b,c) is [a,[b,c]]); a fixed-size array as a JSON array of exactly that length."],
                    "dims": ["type": "object", "additionalProperties": ["type": "integer"], "description": "Dimension symbols to integers. A dimension equal to one input buffer's element count is inferred; pass any other (for example one that only appears in a product such as NX*NY)."],
                    "out": ["type": "object", "additionalProperties": ["type": "string"], "description": "Optional map of output name to an existing buffer ID to write into. Outputs left out are allocated. Pre-allocate a plain f32/f64 buffer here when the output's element type is a struct, so read_buffer and buffer_stats can read it."],
                    "backend": ["type": "string", "enum": ["metal", "c"]],
                ],
                required: ["bundle", "kernel"]
            ),
            toolDef(
                name: "open_view_kernel",
                description: "Open a new Metal output window (or update an existing window with the same `id`) bound to a Laminate @render kernel (e.g. geom.sdf_raymarch.render_two_level_sdf) with progressive R2 SSAA and interactive orbit/pan/zoom.",
                properties: [
                    "id": ["type": "string", "description": "Optional view window ID. Omit to spawn a new window; pass an existing ID to update that window in place."],
                    "title": ["type": "string", "description": "Window title (also used as HUD title if hud.title is omitted)."],
                    "width": ["type": "integer", "description": "Initial window width in points (default 820)."],
                    "height": ["type": "integer", "description": "Initial window height in points (default 620)."],
                    "focus": ["type": "boolean", "description": "Bring window to keyboard focus (default false so your terminal stays focused)."],
                    "bundle": ["type": "string"],
                    "kernel": ["type": "string"],
                    "buffers": ["type": "object", "additionalProperties": ["type": "string"]],
                    "params": ["type": "object", "additionalProperties": true],
                    "dims": ["type": "object", "additionalProperties": ["type": "integer"]],
                    "render": ["type": "object", "additionalProperties": true, "description": "Optional @render override: format, widthPath, heightPath, pixelDim, jitterXPath, jitterYPath, outputLinearPath, toneMapCurve, toneMapExposure."],
                    "camera": ["type": "object", "additionalProperties": true, "description": "Optional Z-up orbit camera: target [x,y,z], azimuth, elevation, distance, tanHalfFov."],
                    "camera_paths": ["type": "object", "additionalProperties": true, "description": "Dot-path mapping into params: prefix or eyeX/Y/Z, targetX/Y/Z, tanHalfFov."],
                    "quality": ["type": "object", "additionalProperties": true, "description": "Optional interactiveScale, idleSamples."],
                    "hud": ["type": "object", "additionalProperties": true, "description": "Optional CoreText overlay: title, subtitle, metrics (string[]), colorbar {label, min, max, colormap}."],
                ],
                required: ["bundle", "kernel"]
            ),
            toolDef(
                name: "open_view_shader",
                description: "Display a loaded shader .lamp plugin in a Metal output window (or compile `msl` into a .lamp bundle, load it, and open/update the window in one step). On compile error, keeps any existing .lamp and window intact and returns exact Metal compiler diagnostics.",
                properties: [
                    "id": ["type": "string", "description": "Optional view window ID. Omit to spawn a new window; pass an existing ID to hot-swap that window in place."],
                    "bundle": ["type": "string", "description": "Shader .lamp bundle name (loads an already-compiled shader .lamp when `msl` is omitted, or names the compiled .lamp when `msl` is provided)."],
                    "title": ["type": "string", "description": "Window title (also used as HUD title if hud.title is omitted)."],
                    "width": ["type": "integer", "description": "Initial window width in points (default 820)."],
                    "height": ["type": "integer", "description": "Initial window height in points (default 620)."],
                    "focus": ["type": "boolean", "description": "Bring window to keyboard focus (default false)."],
                    "msl": ["type": "string", "description": "Optional MSL compute shader source. When provided, compiles into a .lamp bundle and loads it before opening the view."],
                    "entry": ["type": "string", "description": "Compute kernel entry function name (default 'shade')."],
                    "raw": ["type": "boolean", "description": "If true, do not prepend standard LamPaneFrame prelude."],
                    "buffers": ["type": "array", "items": ["type": "string"], "description": "Ordered LamBuffer IDs bound to [[buffer(1)]], [[buffer(2)]], ..."],
                    "uniforms": ["type": "array", "items": ["type": "number"], "description": "Flat float32 array bound at [[buffer(buffers.count + 1)]]."],
                    "tone_map": ["type": "string", "enum": ["aces-narkowicz", "none"], "description": "Presentation tone mapping (default 'aces-narkowicz')."],
                    "exposure": ["type": "number", "description": "ACES exposure multiplier (default 1.0)."],
                    "animate": ["type": "boolean", "description": "If true, re-render continuously every display tick updating frame.right.w (time)."],
                    "idle_samples": ["type": "integer", "description": "Progressive R2 SSAA sample count when static (default 8)."],
                    "out_path": ["type": "string", "description": "Optional output .lamp directory path within approved roots when compiling `msl`."],
                    "camera": ["type": "object", "additionalProperties": true],
                    "hud": ["type": "object", "additionalProperties": true],
                ],
                required: []
            ),
            toolDef(
                name: "open_view_mesh",
                description: "Display a 3D triangle mesh in a native interactive Metal 3D window from either a local .stl/.obj file ('path') or a GPU triangle buffer ('buffer', NT x 36 bytes = 3 x vec3f32 per triangle, matching hull_cad/prop_cad/sdf_mesh_bake output). Returns vertex/normal buffer IDs, bounds, and view ID.",
                properties: [
                    "path": ["type": "string", "description": "Path to .stl or .obj file within approved roots, or the name / id of a file opened in the Stage Hub (see stage_info.openedFiles)."],
                    "buffer": ["type": "string", "description": "GPU buffer ID of tightly packed triangle vertices (NT x 36 bytes, e.g. HullTriF32 / PropTriF32 / vec3f32 positions)."],
                    "normals_buffer": ["type": "string", "description": "Optional GPU buffer ID of per-vertex vec3f32 normals (computed automatically if omitted)."],
                    "id": ["type": "string", "description": "Optional view window ID."],
                    "title": ["type": "string", "description": "Optional window title."],
                    "width": ["type": "integer", "description": "Initial window width in points (default 860)."],
                    "height": ["type": "integer", "description": "Initial window height in points (default 640)."],
                    "focus": ["type": "boolean", "description": "If true, brings the window to the front (default false)."],
                    "camera": ["type": "object", "additionalProperties": true],
                    "hud": ["type": "object", "additionalProperties": true],
                ],
                required: []
            ),
            toolDef(
                name: "update_view_uniforms",
                description: "Update an open MSL shader view window's float uniforms and/or bound buffer IDs without recompiling.",
                properties: [
                    "id": ["type": "string", "description": "Open view window ID."],
                    "uniforms": ["type": "array", "items": ["type": "number"]],
                    "buffers": ["type": "array", "items": ["type": "string"]],
                ],
                required: ["id"]
            ),
            toolDef(
                name: "set_view_camera",
                description: "Set an open view window's Z-up spherical orbit camera (target, azimuth, elevation, distance, tanHalfFov).",
                properties: [
                    "id": ["type": "string", "description": "Open view window ID."],
                    "target": ["type": "array", "items": ["type": "number"]],
                    "azimuth": ["type": "number"],
                    "elevation": ["type": "number"],
                    "distance": ["type": "number"],
                    "tan_half_fov": ["type": "number"],
                ],
                required: ["id"]
            ),
            toolDef(
                name: "set_view_hud",
                description: "Update an open view window's CoreText HUD overlay (title, subtitle, metrics lines, colorbar legend) and window title.",
                properties: [
                    "id": ["type": "string", "description": "Open view window ID."],
                    "title": ["type": "string"],
                    "subtitle": ["type": "string"],
                    "metrics": ["type": "array", "items": ["type": "string"]],
                    "colorbar": ["type": "object", "additionalProperties": true],
                    "show_stats": ["type": "boolean"],
                ],
                required: ["id"]
            ),
            toolDef(
                name: "list_views",
                description: "List all currently open Metal view windows (reflects windows the user kept open or closed).",
                properties: [:],
                required: []
            ),
            toolDef(
                name: "close_view",
                description: "Close an open view window by ID and free its GPU render targets.",
                properties: [
                    "id": ["type": "string", "description": "Open view window ID."],
                ],
                required: ["id"]
            ),
            toolDef(
                name: "close_all_views",
                description: "Close all currently open Metal view windows.",
                properties: [:],
                required: []
            ),
            toolDef(
                name: "tile_views",
                description: "Arrange all currently open Metal view windows into a clean non-overlapping grid on screen.",
                properties: [:],
                required: []
            ),
            toolDef(
                name: "snapshot",
                description: "Render an open view window (including its CoreText HUD) to PNG. Returns an MCP image block directly so you can inspect it visually, and optionally writes to out_path.",
                properties: [
                    "id": ["type": "string", "description": "Open view window ID (defaults to the most recently opened view if omitted)."],
                    "width": ["type": "integer", "description": "Output width in pixels."],
                    "height": ["type": "integer", "description": "Output height in pixels."],
                    "ssaa": ["type": "integer", "description": "SSAA sample count (default 4)."],
                    "out_path": ["type": "string", "description": "Optional PNG output path within approved roots."],
                    "save_capture": ["type": "boolean", "description": "If true (or when out_path is set), also save and list the photo in the Stage Hub Captures gallery."],
                ],
                required: []
            ),
            toolDef(
                name: "capture_photo",
                description: "Take a PNG photo of an open view window, save it to the Stage Hub Captures gallery, and return both metadata and an inline PNG image.",
                properties: [
                    "id": ["type": "string", "description": "Open view window ID (defaults to most recently opened view)."],
                    "width": ["type": "integer", "description": "Output width in pixels."],
                    "height": ["type": "integer", "description": "Output height in pixels."],
                    "ssaa": ["type": "integer", "description": "SSAA sample count (default 4)."],
                    "out_path": ["type": "string", "description": "Optional custom PNG output path within approved roots."],
                ],
                required: []
            ),
            toolDef(
                name: "start_recording",
                description: "Start live H.264 MP4 video recording of an open view window (captures interactive camera motion & live animations until stop_recording is called).",
                properties: [
                    "id": ["type": "string", "description": "Open view window ID (defaults to most recently opened view)."],
                    "fps": ["type": "integer", "description": "Target frames per second (default 30, range 1..60)."],
                    "width": ["type": "integer", "description": "Optional output video width in pixels (rounded to even)."],
                    "height": ["type": "integer", "description": "Optional output video height in pixels (rounded to even)."],
                    "out_path": ["type": "string", "description": "Optional custom MP4 output path within approved roots."],
                ],
                required: []
            ),
            toolDef(
                name: "stop_recording",
                description: "Stop live video recording on a view window, finalize the MP4, and add it to the Stage Hub Captures gallery.",
                properties: [
                    "id": ["type": "string", "description": "Open view window ID (defaults to currently recording view)."],
                ],
                required: []
            ),
            toolDef(
                name: "record_video",
                description: "Deterministically render an H.264 MP4 video offscreen from an open view window (advancing shader time and optionally orbiting the camera by `orbit_turns`), and add it to the Stage Hub Captures gallery.",
                properties: [
                    "id": ["type": "string", "description": "Open view window ID (defaults to most recently opened view)."],
                    "duration_sec": ["type": "number", "description": "Video duration in seconds (default 4.0, range 0.1..60)."],
                    "fps": ["type": "integer", "description": "Frames per second (default 30, range 1..60)."],
                    "width": ["type": "integer", "description": "Output width in pixels (rounded to even)."],
                    "height": ["type": "integer", "description": "Output height in pixels (rounded to even)."],
                    "ssaa": ["type": "integer", "description": "SSAA samples per frame (default 1, max 8)."],
                    "orbit_turns": ["type": "number", "description": "Optional full 360-degree camera orbit turns across the video (e.g. 1.0 for a full turntable)."],
                    "out_path": ["type": "string", "description": "Optional custom MP4 output path within approved roots."],
                ],
                required: []
            ),
            toolDef(
                name: "list_captures",
                description: "List all captured photos (.png) and videos (.mp4) saved in the Stage Hub Captures gallery.",
                properties: [:],
                required: []
            ),
            toolDef(
                name: "open_capture",
                description: "Open a captured photo or video in a native macOS preview/player window.",
                properties: [
                    "id": ["type": "string", "description": "Capture ID from list_captures / capture_photo / record_video."],
                ],
                required: ["id"]
            ),
        ] + extendedToolDefinitions()
    }

    static func toolDef(name: String, description: String, properties: [String: Any], required: [String]) -> [String: Any] {
        [
            "name": name,
            "description": description,
            "inputSchema": [
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": false,
            ] as [String: Any],
        ]
    }

    // MARK: - Tool Dispatch

    public func callTool(name: String, arguments args: [String: Any]) async -> StageToolResult {
        do {
            switch name {
            case "connect_stage":
                return .json([
                    "connected": true,
                    "mode": "in_process",
                    "note": "Running in-process (--headless); already attached to local StageController.",
                ])
            case "stage_info": return handleStageInfo()
            case "load_file": return try handleLoadFile(args)
            case "load_sdf_brick": return try handleLoadSdfBrick(args)
            case "alloc_buffer": return try handleAllocBuffer(args)
            case "write_buffer": return try handleWriteBuffer(args)
            case "read_buffer": return try handleReadBuffer(args)
            case "buffer_stats": return try handleBufferStats(args)
            case "save_buffer": return try handleSaveBuffer(args)
            case "list_buffers": return handleListBuffers()
            case "dispose_buffer": return try handleDisposeBuffer(args)
            case "load_plugin": return try handleLoadPlugin(args)
            case "compile_lay": return try await handleCompileLay(args)
            case "compile_shader": return try handleCompileShader(args)
            case "list_kernels": return handleListKernels(args)
            case "run_kernel": return try await handleRunKernel(args)
            case "open_view_kernel": return try handleOpenViewKernel(args)
            case "open_view_shader": return try handleOpenViewShader(args)
            case "open_view_mesh": return try handleOpenViewMesh(args)
            case "update_view_uniforms": return try handleUpdateViewUniforms(args)
            case "set_view_camera": return try handleSetViewCamera(args)
            case "set_view_hud": return try handleSetViewHud(args)
            case "list_views": return handleListViews()
            case "close_view": return try handleCloseView(args)
            case "close_all_views": return .json(["closed": views.closeAllViews()])
            case "tile_views": return .json(["tiled": views.tileViews()])
            case "snapshot": return try await handleSnapshot(args)
            case "capture_photo": return try await handleCapturePhoto(args)
            case "start_recording": return try handleStartRecording(args)
            case "stop_recording": return try await handleStopRecording(args)
            case "record_video": return try await handleRecordVideo(args)
            case "list_captures": return handleListCaptures()
            case "open_capture": return try handleOpenCapture(args)
            default:
                if let ext = try await dispatchExtendedTool(name: name, args: args) {
                    return ext
                }
                return .error("Unknown tool '\(name)'")
            }
        } catch {
            return .error(error.localizedDescription)
        }
    }

    // MARK: - Handlers

    private func handleStageInfo() -> StageToolResult {
        let lamps = listLoadedLamps()
        return .json([
            "gpuName": device.name,
            "views": views.listSummaries().map { $0.toDictionary() },
            "bundles": lamps.map { $0.name },
            "plugins": lamps.map { $0.toDictionary() },
            "fileProviders": listFileProviders().map { $0.toDictionary() },
            "liveBuffers": buffers.liveCount,
            "allowAllFiles": buffers.isAllowAllFiles(),
            "approvedRoots": buffers.currentApprovedRoots(),
            "projectRoots": listUserProjectRoots(),
            "openedFiles": listOpenedFiles().map { describe(openedFile: $0) },
            "captures": captures.list().map { $0.toDictionary() },
            "cameraLinks": views.listCameraLinks(),
            "watches": watcher.list().map { $0.toDictionary() },
            "progress": progress.list().map { $0.toDictionary() },
            "environment": envInfo.toDictionary(),
        ])
    }

    private func handleOpenViewMesh(_ args: [String: Any]) throws -> StageToolResult {
        let mesh: StageMeshAsset
        let defaultName: String
        if let bufId = args["buffer"] as? String, !bufId.isEmpty {
            let nrmId = (args["normals_buffer"] as? String).flatMap { $0.isEmpty ? nil : $0 }
            let label = (args["title"] as? String) ?? "gpu://\(bufId)"
            mesh = try StageMeshLoader.fromTriangleBuffer(
                bufferID: bufId,
                normalsBufferID: nrmId,
                label: label,
                buffers: buffers
            )
            defaultName = label
        } else if let path = args["path"] as? String, !path.isEmpty {
            let resolved = try resolveInputPath(path)
            mesh = try StageMeshLoader.load(path: resolved, into: buffers)
            defaultName = URL(fileURLWithPath: resolved).lastPathComponent
        } else {
            throw LamHostError.invalidRequest("open_view_mesh requires 'path' (.stl/.obj) or 'buffer' (GPU triangle buffer ID)")
        }

        let reqId = args["id"] as? String
        var hud = parseHud(args["hud"] as? [String: Any])
        let title = (args["title"] as? String) ?? hud?.title ?? defaultName
        if hud != nil && hud!.title.isEmpty { hud!.title = title }
        let width = (args["width"] as? NSNumber)?.intValue ?? 860
        let height = (args["height"] as? NSNumber)?.intValue ?? 640
        let focus = (args["focus"] as? Bool) ?? false
        let (renderer, created) = try views.openOrGetView(
            id: reqId,
            title: title,
            width: width,
            height: height,
            stealFocus: focus
        )
        let explicitCam = parseCamera(args["camera"] as? [String: Any])
        renderer.setMesh(mesh, camera: explicitCam ?? (created ? nil : renderer.currentCamera()), hud: hud)
        var out = mesh.toDictionary()
        out["id"] = renderer.id
        out["created"] = created
        out["title"] = title
        return .json(out)
    }

    private func handleLoadFile(_ args: [String: Any]) throws -> StageToolResult {
        guard let path = args["path"] as? String else {
            throw LamHostError.invalidRequest("load_file requires 'path'")
        }
        let resolved = try resolveInputPath(path)
        guard let data = FileManager.default.contents(atPath: resolved) else {
            throw LamHostError.notFound("Could not read file at '\(resolved)'")
        }
        if StageNpy.isNpy(data) || resolved.hasSuffix(".npy") {
            let hdr = try StageNpy.parseHeader(data)
            let payloadLen = try hdr.elementCount * LamBufferTable.elemBytesForDtype(hdr.dtype)
            let info = try buffers.loadFile(
                pathOrToken: resolved,
                dtype: hdr.dtype,
                byteOffset: hdr.dataOffset,
                byteLength: payloadLen
            )
            return .json([
                "id": info.id,
                "dtype": info.dtype,
                "shape": hdr.shape,
                "length": info.length,
                "byteLength": info.byteLength,
                "format": "npy",
                "path": resolved,
            ])
        }
        guard let dtype = args["dtype"] as? String else {
            throw LamHostError.invalidRequest("load_file requires 'dtype' for non-.npy binary files")
        }
        let offset = (args["offset"] as? NSNumber)?.intValue ?? 0
        let length = (args["length"] as? NSNumber)?.intValue
        let info = try buffers.loadFile(pathOrToken: resolved, dtype: dtype, byteOffset: offset, byteLength: length)
        return .json([
            "id": info.id,
            "dtype": info.dtype,
            "length": info.length,
            "byteLength": info.byteLength,
            "format": "bin",
            "path": resolved,
        ])
    }

    private func handleLoadSdfBrick(_ args: [String: Any]) throws -> StageToolResult {
        guard let basePath = args["base_path"] as? String else {
            throw LamHostError.invalidRequest("load_sdf_brick requires 'base_path'")
        }
        // An opened brick is named by its `.json`; a literal base path may omit the extension, so the loader resolves it.
        let opened = try openedFile(referencedBy: basePath)
        if let opened, opened.isDerived { throw Self.notAFile(opened) }
        let base = opened?.path ?? basePath
        do {
            return .json(try StageBrickLoader.loadTwoLevelBrick(basePath: base, buffers: buffers))
        } catch {
            throw addingOpenedFilesHint(to: error, reference: basePath)
        }
    }

    private func handleAllocBuffer(_ args: [String: Any]) throws -> StageToolResult {
        guard let dtype = args["dtype"] as? String,
              let length = (args["length"] as? NSNumber)?.intValue else {
            throw LamHostError.invalidRequest("alloc_buffer requires 'dtype' and 'length'")
        }
        let elemBytes = (args["elem_bytes"] as? NSNumber)?.intValue
        let info = try buffers.alloc(dtype: dtype, length: length, elemBytes: elemBytes)
        return .json(encodeBufferInfo(info))
    }

    private func handleWriteBuffer(_ args: [String: Any]) throws -> StageToolResult {
        guard let id = args["id"] as? String,
              let values = args["values"] as? [NSNumber] else {
            throw LamHostError.invalidRequest("write_buffer requires 'id' and numeric array 'values'")
        }
        let info = try buffers.info(id: id)
        let elemOff = (args["element_offset"] as? NSNumber)?.intValue ?? 0
        guard elemOff >= 0 else {
            throw LamHostError.invalidRequest("write_buffer 'element_offset' must be >= 0")
        }
        let (byteOffset, offOverflow) = elemOff.multipliedReportingOverflow(by: info.elemBytes)
        let (byteCount, cntOverflow) = values.count.multipliedReportingOverflow(by: info.elemBytes)
        guard !offOverflow && !cntOverflow else {
            throw LamHostError.invalidRequest("write_buffer offset or length overflow")
        }
        guard byteCount <= Self.maxInlineBytes else {
            throw LamHostError.invalidRequest("write_buffer exceeds 64 KB inline cap (\(byteCount) bytes); write a file and use load_file instead")
        }
        let data = try packScalarArray(values: values, dtype: info.dtype)
        let version = try buffers.writeBytes(id: id, offset: byteOffset, data: data)
        views.markAllNeedsComposite()
        return .json(["id": id, "version": version, "bytesWritten": data.count])
    }

    private func handleReadBuffer(_ args: [String: Any]) throws -> StageToolResult {
        guard let id = args["id"] as? String else {
            throw LamHostError.invalidRequest("read_buffer requires 'id'")
        }
        let info = try buffers.info(id: id)
        let elemOff = (args["element_offset"] as? NSNumber)?.intValue ?? 0
        guard elemOff >= 0 && elemOff <= info.length else {
            throw LamHostError.invalidRequest("read_buffer 'element_offset' out of range [0, \(info.length)]")
        }
        let maxElems = max(1, Self.maxInlineBytes / max(1, info.elemBytes))
        let reqCount = (args["count"] as? NSNumber)?.intValue ?? min(info.length - elemOff, maxElems)
        guard reqCount >= 0 else {
            throw LamHostError.invalidRequest("read_buffer 'count' must be >= 0")
        }
        let (byteOffset, offOverflow) = elemOff.multipliedReportingOverflow(by: info.elemBytes)
        let (byteLen, cntOverflow) = reqCount.multipliedReportingOverflow(by: info.elemBytes)
        guard !offOverflow && !cntOverflow else {
            throw LamHostError.invalidRequest("read_buffer offset or count overflow")
        }
        guard byteLen <= Self.maxInlineBytes else {
            throw LamHostError.invalidRequest("read_buffer exceeds 64 KB inline cap; pass a smaller 'count' or use buffer_stats / save_buffer")
        }
        let data = try buffers.readBytes(id: id, offset: byteOffset, length: byteLen)
        let values = try unpackScalarArray(data: data, dtype: info.dtype)
        return .json(["id": id, "dtype": info.dtype, "offset": elemOff, "values": values])
    }

    private func handleBufferStats(_ args: [String: Any]) throws -> StageToolResult {
        guard let id = args["id"] as? String else {
            throw LamHostError.invalidRequest("buffer_stats requires 'id'")
        }
        let stats = try StageBufferInspector.computeStats(buffers: buffers, id: id)
        return .json(stats.toDictionary())
    }

    private func handleSaveBuffer(_ args: [String: Any]) throws -> StageToolResult {
        guard let id = args["id"] as? String,
              let path = args["path"] as? String else {
            throw LamHostError.invalidRequest("save_buffer requires 'id' and 'path'")
        }
        let resolved = try buffers.resolveApprovedPath(path)
        let info = try buffers.info(id: id)
        let raw = try buffers.readBytes(id: id, offset: 0, length: nil)
        let fmt = (args["format"] as? String) ?? (resolved.hasSuffix(".npy") ? "npy" : "bin")
        let outData: Data
        if fmt == "npy" {
            let shape = (args["shape"] as? [NSNumber])?.map { $0.intValue }
            outData = try StageNpy.encode(bytes: raw, dtype: info.dtype, shape: shape)
        } else {
            outData = raw
        }
        let outURL = URL(fileURLWithPath: resolved)
        try FileManager.default.createDirectory(at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        try outData.write(to: outURL, options: .atomic)
        return .json(["id": id, "path": resolved, "format": fmt, "byteLength": outData.count])
    }

    private func handleListBuffers() -> StageToolResult {
        .json(["buffers": buffers.listInfos().map { encodeBufferInfo($0) }])
    }

    private func handleDisposeBuffer(_ args: [String: Any]) throws -> StageToolResult {
        guard let id = args["id"] as? String else {
            throw LamHostError.invalidRequest("dispose_buffer requires 'id'")
        }
        return .json(["id": id, "disposed": buffers.dispose(id: id)])
    }

    private func handleLoadPlugin(_ args: [String: Any]) throws -> StageToolResult {
        guard let path = args["path"] as? String else {
            throw LamHostError.invalidRequest("load_plugin requires 'path'")
        }
        let resolved = try resolveInputPath(path)
        let loaded = try loadLamp(directory: resolved)
        return .json(loaded.toDictionary())
    }

    private func sanitizeLampSlug(_ raw: String) -> String {
        let cleaned = raw.lowercased().map { ($0.isLetter || $0.isNumber || $0 == "_" || $0 == "-") ? $0 : "_" }
        let s = String(cleaned).trimmingCharacters(in: CharacterSet(charactersIn: "_-"))
        return s.isEmpty ? "shader" : String(s.prefix(48))
    }

    private func resolveShaderLampOutDir(bundleName: String, explicitOutPath: String?) throws -> URL {
        if let outPath = explicitOutPath, !outPath.isEmpty {
            let resolved = try buffers.resolveApprovedPath(outPath)
            return URL(fileURLWithPath: resolved, isDirectory: true)
        }
        let slug = sanitizeLampSlug(bundleName)
        return config.cacheDir
            .appendingPathComponent("plugins", isDirectory: true)
            .appendingPathComponent("\(slug).lamp", isDirectory: true)
    }

    private func validateBundleName(_ raw: String) throws -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty,
              trimmed.count <= 64,
              !trimmed.hasPrefix("-"),
              !trimmed.hasPrefix("."),
              !trimmed.contains(".."),
              !trimmed.contains("/"),
              !trimmed.contains("\\"),
              !trimmed.contains("\0") else {
            throw LamHostError.invalidRequest("Invalid bundle name '\(raw)': must be a safe identifier without path separators, '..', or leading '-'")
        }
        let allowed = CharacterSet(charactersIn: "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-")
        guard trimmed.unicodeScalars.allSatisfy({ allowed.contains($0) }) else {
            throw LamHostError.invalidRequest("Invalid bundle name '\(raw)': only ASCII letters, digits, '.', '_', and '-' are allowed")
        }
        return trimmed
    }

    private func handleCompileShader(_ args: [String: Any]) throws -> StageToolResult {
        guard let rawBundleName = args["bundle"] as? String, !rawBundleName.isEmpty else {
            throw LamHostError.invalidRequest("compile_shader requires 'bundle'")
        }
        let bundleName = try validateBundleName(rawBundleName)
        let entry = (args["entry"] as? String) ?? "shade"
        let raw = (args["raw"] as? Bool) ?? false
        let uniforms = ((args["uniforms"] as? [NSNumber]) ?? []).map { $0.floatValue }
        guard uniforms.count <= 1024 else {
            throw LamHostError.invalidRequest("compile_shader 'uniforms' exceeds 1024-float (4 KB) Metal setBytes limit")
        }
        let toneMap = (args["tone_map"] as? String).flatMap(StageToneMapMode.init(rawValue:)) ?? .aces
        let exposure = (args["exposure"] as? NSNumber)?.floatValue ?? 1.0
        let animate = (args["animate"] as? Bool) ?? false
        let idleSamples = (args["idle_samples"] as? NSNumber)?.intValue ?? 8
        let outDir = try resolveShaderLampOutDir(bundleName: bundleName, explicitOutPath: args["out_path"] as? String)

        var parsedAssocs: [LampFileAssociation]?
        if let rawAssocs = args["file_associations"] as? [[String: Any]], !rawAssocs.isEmpty {
            let decoded = try rawAssocs.map { try LampFileAssociation.decodeFromDictionary($0) }
            try fileProviders.validateAssociations(decoded, bundleDir: outDir.path)
            parsedAssocs = decoded
        }

        let tid = "shader_\(bundleName)"
        if let metallibPath = args["metallib_path"] as? String, !metallibPath.isEmpty {
            let resolved = try resolveInputPath(metallibPath)
            _ = progress.start(id: tid, title: "Loading \(bundleName).lamp", detail: "precompiled metallib")
            do {
                let loaded = try shaderLamps.packagePrecompiledMetallibLamp(
                    bundleName: bundleName,
                    metallibPath: resolved,
                    entry: entry,
                    toneMap: toneMap,
                    exposure: exposure,
                    animate: animate,
                    idleSamples: idleSamples,
                    defaultUniforms: uniforms,
                    fileAssociations: parsedAssocs,
                    outDir: outDir
                )
                views.reloadShaderLamp(loaded)
                refreshEnvironmentDiscovery()
                progress.finish(id: tid, detail: String(format: "precompiled · %.1f ms", loaded.compiled.compileMs))
                var res = loaded.toDictionary()
                if let parsedAssocs { res["fileAssociations"] = parsedAssocs.map { $0.toDictionary() } }
                return .json(res)
            } catch {
                progress.finish(id: tid, detail: "load error", isError: true)
                throw error
            }
        }

        guard let msl = args["msl"] as? String else {
            throw LamHostError.invalidRequest("compile_shader requires 'msl' or 'metallib_path'")
        }
        _ = progress.start(id: tid, title: "Compiling \(bundleName).lamp", detail: "Metal MSL (\(entry))")
        do {
            let loaded = try shaderLamps.compileAndLoadLamp(
                bundleName: bundleName,
                source: msl,
                entry: entry,
                raw: raw,
                toneMap: toneMap,
                exposure: exposure,
                animate: animate,
                idleSamples: idleSamples,
                defaultUniforms: uniforms,
                fileAssociations: parsedAssocs,
                outDir: outDir
            )
            views.reloadShaderLamp(loaded)
            refreshEnvironmentDiscovery()
            progress.finish(id: tid, detail: String(format: "%.1f ms", loaded.compiled.compileMs))
            var res = loaded.toDictionary()
            if let parsedAssocs { res["fileAssociations"] = parsedAssocs.map { $0.toDictionary() } }
            return .json(res)
        } catch {
            progress.finish(id: tid, detail: "compile error", isError: true)
            throw error
        }
    }

    private func handleCompileLay(_ args: [String: Any]) async throws -> StageToolResult {
        guard let rawBundleName = args["bundle"] as? String, !rawBundleName.isEmpty else {
            throw LamHostError.invalidRequest("compile_lay requires 'bundle'")
        }
        let bundleName = try validateBundleName(rawBundleName)
        let layPath: String
        if let p = args["path"] as? String {
            layPath = try resolveInputPath(p)
        } else if let src = args["source"] as? String {
            let srcDir = config.cacheDir.appendingPathComponent("sources", isDirectory: true)
            try FileManager.default.createDirectory(at: srcDir, withIntermediateDirectories: true)
            let digest = SHA256.hash(data: Data(src.utf8)).prefix(8).map { String(format: "%02x", $0) }.joined()
            let fileURL = srcDir.appendingPathComponent("\(bundleName)_\(digest).lay")
            try src.write(to: fileURL, atomically: true, encoding: .utf8)
            layPath = fileURL.path
        } else {
            throw LamHostError.invalidRequest("compile_lay requires either 'path' or 'source'")
        }

        let outDir = config.cacheDir
            .appendingPathComponent("plugins", isDirectory: true)
            .appendingPathComponent("\(bundleName)_\(UUID().uuidString.prefix(8)).lamp")
        try FileManager.default.createDirectory(at: outDir.deletingLastPathComponent(), withIntermediateDirectories: true)

        let tid = "lay_\(bundleName)"
        _ = progress.start(id: tid, title: "Compiling \(bundleName).lamp", detail: "lam compile -target lamp")
        let lamExec = resolveLamExecutable()
        let t0 = CFAbsoluteTimeGetCurrent()
        let (exitCode, stdout, stderr) = try await runSubprocess(
            executable: lamExec.executable,
            arguments: lamExec.prefixArgs + [
                "compile", "-target", "lamp",
                "-bundle", bundleName,
                "-out", outDir.path,
                layPath,
            ],
            currentDirectory: lamExec.workingDir
        )
        let compileMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        guard exitCode == 0 else {
            progress.finish(id: tid, detail: "exit \(exitCode)", isError: true)
            throw LamHostError.metalFailure("lam compile failed (exit \(exitCode)):\n\(stderr)\n\(stdout)")
        }

        // A guide beside the source (`<stem>.guide.md`) ships inside the plugin, as in laminate-physics' Bazel build.
        if args["path"] is String {
            StagePluginGuide.copySourceGuide(besideLay: layPath, intoPlugin: outDir) { candidate in
                (try? self.buffers.resolveApprovedPath(candidate)) != nil
            }
        }

        var loaded = try loadLamp(directory: outDir.path)
        // Bundle GPU-compiled MTLBinaryArchive (`pso.metallib`) inside the `.lamp` so subsequent loads are instant
        if let rawBundle = loader.bundle(named: loaded.name),
           !FileManager.default.fileExists(atPath: outDir.appendingPathComponent("pso.metallib").path) {
            if (try? loader.writeBundledBinaryArchive(for: outDir.path, stageNames: rawBundle.manifest.allStageNames)) != nil {
                loaded = try loadLamp(directory: outDir.path)
            }
        }
        progress.finish(id: tid, detail: String(format: "%.0f ms · %d kernels", compileMs, loaded.kernels.count))
        var res = loaded.toDictionary()
        res["compileMs"] = compileMs
        return .json(res)
    }

    private func handleListKernels(_ args: [String: Any]) -> StageToolResult {
        let filter = args["bundle"] as? String
        var out: [String: Any] = [:]
        for b in loader.allBundles() {
            if let f = filter, b.name != f { continue }
            if let data = try? JSONEncoder().encode(b.manifest),
               let obj = try? JSONSerialization.jsonObject(with: data) {
                out[b.name] = obj
            }
        }
        var shaderOut: [String: Any] = [:]
        for s in shaderLamps.allShaderLamps() {
            if let f = filter, s.name != f { continue }
            shaderOut[s.name] = s.toDictionary()
        }
        return .json([
            "bundles": out,
            "shaderLamps": shaderOut,
            "plugins": listLoadedLamps().filter { filter == nil || $0.name == filter }.map { $0.toDictionary() },
        ])
    }

    private func handleRunKernel(_ args: [String: Any]) async throws -> StageToolResult {
        guard let bundle = args["bundle"] as? String,
              let kernel = args["kernel"] as? String else {
            throw LamHostError.invalidRequest("run_kernel requires 'bundle' and 'kernel'")
        }
        let backend = (args["backend"] as? String).flatMap(LamBackend.init(rawValue:)) ?? .metal
        var dims: [String: Int32] = [:]
        if let rawDims = args["dims"] as? [String: NSNumber] {
            for (k, v) in rawDims { dims[k] = v.int32Value }
        }
        let inputs = args["inputs"] as? [String: Any] ?? [:]
        let outBufs = args["out"] as? [String: String] ?? [:]
        let req = LamCallRequest(bundle: bundle, kernel: kernel, backend: backend, dims: dims, inputs: inputs, outBuffers: outBufs)
        let res = try await executor.call(req)
        views.markAllNeedsComposite()
        var bufInfos: [String: Any] = [:]
        for (k, v) in res.outputBufs { bufInfos[k] = encodeBufferInfo(v) }
        return .json([
            "outputs": res.outputs,
            "outputBufs": bufInfos,
            "gpuMs": res.gpuMs,
            "faultBits": Int(res.faultBits),
        ])
    }

    func handleOpenViewKernel(_ args: [String: Any]) throws -> StageToolResult {
        guard let bundle = args["bundle"] as? String,
              let kernel = args["kernel"] as? String else {
            throw LamHostError.invalidRequest("open_view_kernel requires 'bundle' and 'kernel'")
        }
        // Validate bundle & kernel before opening a window
        guard let b = loader.bundle(named: bundle) else {
            throw LamHostError.notFound("Bundle '\(bundle)' not loaded")
        }
        guard let kMeta = StageViewRenderer.lookupKernel(in: b.manifest, named: kernel) else {
            throw LamHostError.notFound("Kernel '\(kernel)' not found in bundle '\(bundle)'")
        }

        let bufs = args["buffers"] as? [String: String] ?? [:]
        let params = args["params"] as? [String: Any] ?? [:]
        var dims: [String: Int32] = [:]
        if let rawDims = args["dims"] as? [String: NSNumber] {
            for (k, v) in rawDims { dims[k] = v.int32Value }
        }
        var quality = LamViewportQuality()
        if let q = args["quality"] as? [String: Any] {
            quality = LamViewportQuality(
                interactiveScale: (q["interactiveScale"] as? NSNumber)?.doubleValue ?? 0.75,
                idleSamples: (q["idleSamples"] as? NSNumber)?.intValue ?? 8
            )
        }
        var renderOverride: LamViewportRenderConfig?
        if let ro = args["render"] as? [String: Any],
           let wp = ro["widthPath"] as? String,
           let hp = ro["heightPath"] as? String,
           let pd = ro["pixelDim"] as? String {
            renderOverride = LamViewportRenderConfig(
                format: (ro["format"] as? String) ?? "rgb32f",
                widthPath: wp,
                heightPath: hp,
                pixelDim: pd,
                jitterXPath: ro["jitterXPath"] as? String,
                jitterYPath: ro["jitterYPath"] as? String,
                outputLinearPath: ro["outputLinearPath"] as? String,
                fovPath: ro["fovPath"] as? String,
                toneMapCurve: (ro["toneMapCurve"] as? String) ?? "aces-narkowicz",
                toneMapExposure: (ro["toneMapExposure"] as? NSNumber)?.floatValue ?? 1.12
            )
        }
        guard renderOverride != nil || kMeta.render != nil else {
            throw LamHostError.invalidRequest("Kernel '\(kernel)' has no @render metadata; pass 'render' override")
        }

        let requestedId = args["id"] as? String
        var hud = parseHud(args["hud"] as? [String: Any])
        let explicitTitle = (args["title"] as? String) ?? hud?.title
        if let explicitTitle, !explicitTitle.isEmpty {
            if hud == nil { hud = StageHudSpec(title: explicitTitle) }
            else if hud!.title.isEmpty { hud!.title = explicitTitle }
        }
        let winTitle = explicitTitle ?? kernel
        let width = (args["width"] as? NSNumber)?.intValue
        let height = (args["height"] as? NSNumber)?.intValue
        let focus = (args["focus"] as? Bool) ?? false

        let (renderer, created) = try views.openOrGetView(
            id: requestedId,
            title: winTitle,
            width: width,
            height: height,
            stealFocus: focus
        )
        let binding = LamViewportBinding(
            bundle: bundle, kernel: kernel, buffers: bufs, params: params, dims: dims,
            renderOverride: renderOverride, quality: quality
        )
        try renderer.setKernel(
            binding: binding,
            camera: parseCamera(args["camera"] as? [String: Any]),
            cameraPaths: parseCameraPaths(args["camera_paths"] as? [String: Any]),
            hud: hud
        )
        return .json([
            "id": renderer.id,
            "created": created,
            "title": winTitle,
            "bundle": bundle,
            "kernel": kernel,
        ])
    }

    private func handleOpenViewShader(_ args: [String: Any]) throws -> StageToolResult {
        let bufferIDs = (args["buffers"] as? [String]) ?? []
        guard bufferIDs.count <= 28 else {
            throw LamHostError.invalidRequest("open_view_shader supports at most 28 bound buffers (got \(bufferIDs.count))")
        }
        for bid in bufferIDs { _ = try buffers.info(id: bid) }
        let requestedId = args["id"] as? String
        let explicitBundle = args["bundle"] as? String
        let explicitTitle = (args["title"] as? String) ?? (args["hud"] as? [String: Any])?["title"] as? String

        let loadedLamp: StageLoadedShaderLamp
        let uniforms: [Float]

        if let msl = args["msl"] as? String {
            let entry = (args["entry"] as? String) ?? "shade"
            let raw = (args["raw"] as? Bool) ?? false
            uniforms = ((args["uniforms"] as? [NSNumber]) ?? []).map { $0.floatValue }
            guard uniforms.count <= 1024 else {
                throw LamHostError.invalidRequest("open_view_shader 'uniforms' exceeds 1024-float (4 KB) Metal setBytes limit")
            }
            let toneMap = (args["tone_map"] as? String).flatMap(StageToneMapMode.init(rawValue:)) ?? .aces
            let exposure = (args["exposure"] as? NSNumber)?.floatValue ?? 1.0
            let animate = (args["animate"] as? Bool) ?? false
            let idleSamples = (args["idle_samples"] as? NSNumber)?.intValue ?? 8

            let rawBundleName = explicitBundle
                ?? requestedId
                ?? explicitTitle.map { sanitizeLampSlug($0) }
                ?? "shader_\(entry)"
            let bundleName = (try? validateBundleName(rawBundleName)) ?? sanitizeLampSlug(rawBundleName)
            let outDir = try resolveShaderLampOutDir(bundleName: bundleName, explicitOutPath: args["out_path"] as? String)
            let tid = "shader_\(bundleName)"
            _ = progress.start(id: tid, title: "Compiling \(bundleName).lamp", detail: "Metal MSL (\(entry))")
            do {
                // Compile into a .lamp bundle and load it BEFORE opening/modifying any window
                loadedLamp = try shaderLamps.compileAndLoadLamp(
                    bundleName: bundleName,
                    source: msl,
                    entry: entry,
                    raw: raw,
                    toneMap: toneMap,
                    exposure: exposure,
                    animate: animate,
                    idleSamples: idleSamples,
                    defaultUniforms: uniforms,
                    outDir: outDir
                )
                views.reloadShaderLamp(loadedLamp)
                progress.finish(id: tid, detail: String(format: "%.1f ms", loadedLamp.compiled.compileMs))
            } catch {
                progress.finish(id: tid, detail: "compile error", isError: true)
                throw error
            }
            refreshEnvironmentDiscovery()
        } else if let bundleName = explicitBundle, !bundleName.isEmpty {
            guard let existing = shaderLamps.shaderLamp(named: bundleName) else {
                throw LamHostError.notFound("Shader .lamp '\(bundleName)' is not loaded — compile it first with compile_shader or load_plugin")
            }
            loadedLamp = existing
            if let rawU = args["uniforms"] as? [NSNumber] {
                uniforms = rawU.map { $0.floatValue }
            } else {
                uniforms = existing.manifest.defaultUniforms
            }
            guard uniforms.count <= 1024 else {
                throw LamHostError.invalidRequest("open_view_shader 'uniforms' exceeds 1024-float (4 KB) Metal setBytes limit")
            }
        } else {
            throw LamHostError.invalidRequest("open_view_shader requires 'bundle' (loaded shader .lamp) or 'msl'")
        }

        var compiled = loadedLamp.compiled
        compiled.bufferIDs = bufferIDs
        compiled.uniforms = uniforms
        if let tmStr = args["tone_map"] as? String, let tm = StageToneMapMode(rawValue: tmStr) {
            compiled.toneMap = tm
        }
        if let exp = (args["exposure"] as? NSNumber)?.floatValue {
            compiled.exposure = exp
        }
        if let anim = args["animate"] as? Bool {
            compiled.animate = anim
        }
        if let idle = (args["idle_samples"] as? NSNumber)?.intValue {
            compiled.idleSamples = max(1, min(64, idle))
        }

        var hud = parseHud(args["hud"] as? [String: Any])
        if let explicitTitle, !explicitTitle.isEmpty {
            if hud == nil { hud = StageHudSpec(title: explicitTitle) }
            else if hud!.title.isEmpty { hud!.title = explicitTitle }
        }
        let winTitle = explicitTitle ?? loadedLamp.name
        let width = (args["width"] as? NSNumber)?.intValue
        let height = (args["height"] as? NSNumber)?.intValue
        let focus = (args["focus"] as? Bool) ?? false

        let (renderer, created) = try views.openOrGetView(
            id: requestedId,
            title: winTitle,
            width: width,
            height: height,
            stealFocus: focus
        )
        renderer.setShader(
            compiled,
            camera: parseCamera(args["camera"] as? [String: Any]),
            hud: hud
        )
        return .json([
            "id": renderer.id,
            "created": created,
            "title": winTitle,
            "bundle": loadedLamp.name,
            "pluginDir": loadedLamp.sourceDirectory,
            "entry": compiled.entry,
            "compileMs": compiled.compileMs,
            "animate": compiled.animate,
            "bufferCount": bufferIDs.count,
            "uniformCount": uniforms.count,
        ])
    }

    private func handleUpdateViewUniforms(_ args: [String: Any]) throws -> StageToolResult {
        guard let id = args["id"] as? String else {
            throw LamHostError.invalidRequest("update_view_uniforms requires 'id'")
        }
        let renderer = try views.renderer(id: id)
        let uniforms = (args["uniforms"] as? [NSNumber])?.map { $0.floatValue }
        if let u = uniforms, u.count > 1024 {
            throw LamHostError.invalidRequest("update_view_uniforms 'uniforms' exceeds 1024-float (4 KB) Metal setBytes limit")
        }
        let bufIDs = args["buffers"] as? [String]
        if let bids = bufIDs {
            guard bids.count <= 28 else {
                throw LamHostError.invalidRequest("update_view_uniforms supports at most 28 bound buffers (got \(bids.count))")
            }
            for bid in bids { _ = try buffers.info(id: bid) }
        }
        try renderer.updateShaderUniforms(uniforms: uniforms, bufferIDs: bufIDs)
        return .json(["id": id, "ok": true])
    }

    private func handleSetViewCamera(_ args: [String: Any]) throws -> StageToolResult {
        guard let id = args["id"] as? String else {
            throw LamHostError.invalidRequest("set_view_camera requires 'id'")
        }
        let renderer = try views.renderer(id: id)
        let cam = parseCamera(args, base: renderer.currentCamera()) ?? renderer.currentCamera()
        renderer.setCamera(cam, setAsDefault: true)
        views.propagateCamera(from: id, camera: cam, interactive: false)
        return .json(["id": id, "camera": cam.toDictionary()])
    }

    private func handleSetViewHud(_ args: [String: Any]) throws -> StageToolResult {
        guard let id = args["id"] as? String else {
            throw LamHostError.invalidRequest("set_view_hud requires 'id'")
        }
        let renderer = try views.renderer(id: id)
        let hud = parseHud(args) ?? StageHudSpec()
        renderer.setHud(hud)
        if !hud.title.isEmpty {
            views.updateWindowTitle(id: id, title: hud.title)
        }
        return .json(["id": id, "title": hud.title, "subtitle": hud.subtitle])
    }

    private func handleListViews() -> StageToolResult {
        .json(["views": views.listSummaries().map { $0.toDictionary() }])
    }

    private func handleCloseView(_ args: [String: Any]) throws -> StageToolResult {
        guard let id = args["id"] as? String else {
            throw LamHostError.invalidRequest("close_view requires 'id'")
        }
        return .json(["id": id, "closed": views.closeView(id: id)])
    }

    private func handleSnapshot(_ args: [String: Any]) async throws -> StageToolResult {
        let targetId: String
        if let explicit = args["id"] as? String, !explicit.isEmpty {
            targetId = explicit
        } else if let last = views.listSummaries().last?.id {
            targetId = last
        } else {
            throw LamHostError.notFound("No open views to snapshot; call open_view_shader or open_view_kernel first")
        }
        let renderer = try views.renderer(id: targetId)
        let width = (args["width"] as? NSNumber)?.intValue
        let height = (args["height"] as? NSNumber)?.intValue
        let ssaa = (args["ssaa"] as? NSNumber)?.intValue ?? 4
        let snap = try await renderer.snapshotPNG(width: width, height: height, ssaa: ssaa)

        var meta: [String: Any] = [
            "id": targetId,
            "width": snap.width,
            "height": snap.height,
            "byteLength": snap.data.count,
        ]
        let saveCapture = (args["save_capture"] as? Bool) ?? false
        if let outPath = args["out_path"] as? String {
            let resolved = try buffers.resolveApprovedPath(outPath)
            let url = URL(fileURLWithPath: resolved)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try snap.data.write(to: url, options: .atomic)
            meta["savedPath"] = resolved
            let item = captures.add(StageCaptureItem(
                kind: "photo",
                viewId: targetId,
                name: url.lastPathComponent,
                path: resolved,
                width: snap.width,
                height: snap.height,
                byteLength: snap.data.count
            ))
            meta["captureId"] = item.id
        } else if saveCapture {
            let url = captures.makeOutputURL(viewId: targetId, ext: "png")
            try snap.data.write(to: url, options: .atomic)
            let item = captures.add(StageCaptureItem(
                kind: "photo",
                viewId: targetId,
                name: url.lastPathComponent,
                path: url.path,
                width: snap.width,
                height: snap.height,
                byteLength: snap.data.count
            ))
            meta["savedPath"] = url.path
            meta["captureId"] = item.id
        }
        let metaText = (try? JSONSerialization.data(withJSONObject: meta, options: [.sortedKeys]))
            .flatMap { String(data: $0, encoding: .utf8) } ?? "{}"
        return StageToolResult(content: [.text(metaText), .png(snap.data)], isError: false)
    }

    private func resolveTargetViewId(_ explicit: String?, preferRecording: Bool = false) throws -> String {
        if let explicit, !explicit.isEmpty { return explicit }
        let list = views.listSummaries()
        if preferRecording, let rec = list.first(where: { $0.isRecording }) {
            return rec.id
        }
        if let last = list.last?.id { return last }
        throw LamHostError.notFound("No open views available; call open_view_shader, open_view_kernel, or open_view_mesh first")
    }

    private func handleCapturePhoto(_ args: [String: Any]) async throws -> StageToolResult {
        let targetId = try resolveTargetViewId(args["id"] as? String)
        let width = (args["width"] as? NSNumber)?.intValue
        let height = (args["height"] as? NSNumber)?.intValue
        let ssaa = (args["ssaa"] as? NSNumber)?.intValue ?? 4
        let outPath = args["out_path"] as? String
        let (item, png) = try await capturePhoto(viewId: targetId, width: width, height: height, ssaa: ssaa, outPath: outPath)
        let metaText = (try? JSONSerialization.data(withJSONObject: item.toDictionary(), options: [.sortedKeys]))
            .flatMap { String(data: $0, encoding: .utf8) } ?? "{}"
        return StageToolResult(content: [.text(metaText), .png(png)], isError: false)
    }

    private func handleStartRecording(_ args: [String: Any]) throws -> StageToolResult {
        let targetId = try resolveTargetViewId(args["id"] as? String)
        let fps = (args["fps"] as? NSNumber)?.intValue ?? 30
        let width = (args["width"] as? NSNumber)?.intValue
        let height = (args["height"] as? NSNumber)?.intValue
        let outPath = args["out_path"] as? String
        let (outURL, effFps) = try startLiveRecording(viewId: targetId, fps: fps, width: width, height: height, outPath: outPath)
        return .json([
            "recording": true,
            "viewId": targetId,
            "fps": effFps,
            "path": outURL.path,
        ])
    }

    private func handleStopRecording(_ args: [String: Any]) async throws -> StageToolResult {
        let targetId = try resolveTargetViewId(args["id"] as? String, preferRecording: true)
        let item = try await stopLiveRecording(viewId: targetId)
        return .json(item.toDictionary())
    }

    private func handleRecordVideo(_ args: [String: Any]) async throws -> StageToolResult {
        let targetId = try resolveTargetViewId(args["id"] as? String)
        let durationSec = (args["duration_sec"] as? NSNumber)?.doubleValue ?? 4.0
        let fps = (args["fps"] as? NSNumber)?.intValue ?? 30
        let width = (args["width"] as? NSNumber)?.intValue
        let height = (args["height"] as? NSNumber)?.intValue
        let ssaa = (args["ssaa"] as? NSNumber)?.intValue ?? 1
        let orbitTurns = (args["orbit_turns"] as? NSNumber)?.doubleValue ?? 0.0
        let outPath = args["out_path"] as? String
        let item = try await recordVideo(
            viewId: targetId,
            durationSec: durationSec,
            fps: fps,
            width: width,
            height: height,
            ssaa: ssaa,
            orbitTurns: orbitTurns,
            outPath: outPath
        )
        return .json(item.toDictionary())
    }

    private func handleListCaptures() -> StageToolResult {
        .json([
            "capturesDir": captures.capturesDir.path,
            "captures": captures.list().map { $0.toDictionary() },
        ])
    }

    private func handleOpenCapture(_ args: [String: Any]) throws -> StageToolResult {
        guard let id = args["id"] as? String, !id.isEmpty else {
            throw LamHostError.invalidRequest("open_capture requires 'id'")
        }
        guard let item = captures.item(id: id) else {
            throw LamHostError.notFound("Capture '\(id)' not found")
        }
        let opened = (onOpenCapture != nil)
        if let openCb = onOpenCapture {
            Task { @MainActor in
                openCb(item)
            }
        }
        return .json([
            "opened": opened,
            "capture": item.toDictionary(),
        ])
    }

    // MARK: - Helpers

    func encodeBufferInfo(_ info: LamBufferInfo) -> [String: Any] {
        [
            "id": info.id,
            "dtype": info.dtype,
            "elemBytes": info.elemBytes,
            "length": info.length,
            "byteLength": info.byteLength,
            "version": info.version,
        ]
    }

    private func parseCamera(_ dict: [String: Any]?, base: StageOrbitCamera = StageOrbitCamera()) -> StageOrbitCamera? {
        guard let d = dict else { return nil }
        var cam = base
        if let arr = d["target"] as? [NSNumber], arr.count == 3 {
            cam.target = SIMD3<Float>(arr[0].floatValue, arr[1].floatValue, arr[2].floatValue)
        }
        if let az = (d["azimuth"] as? NSNumber)?.floatValue { cam.azimuth = az }
        if let el = (d["elevation"] as? NSNumber)?.floatValue { cam.elevation = StageOrbitCamera.clampElevation(el) }
        if let dist = (d["distance"] as? NSNumber)?.floatValue { cam.distance = max(1e-3, dist) }
        if let fov = ((d["tan_half_fov"] ?? d["tanHalfFov"]) as? NSNumber)?.floatValue { cam.tanHalfFov = max(1e-3, fov) }
        return cam
    }

    private func parseCameraPaths(_ dict: [String: Any]?) -> StageCameraParamPaths? {
        guard let d = dict else { return nil }
        return StageCameraParamPaths(
            prefix: d["prefix"] as? String,
            eyeX: d["eyeX"] as? String,
            eyeY: d["eyeY"] as? String,
            eyeZ: d["eyeZ"] as? String,
            targetX: d["targetX"] as? String,
            targetY: d["targetY"] as? String,
            targetZ: d["targetZ"] as? String,
            tanHalfFov: d["tanHalfFov"] as? String
        )
    }

    private func parseHud(_ dict: [String: Any]?) -> StageHudSpec? {
        guard let d = dict else { return nil }
        var cb: StageColorbarSpec?
        if let rawCb = d["colorbar"] as? [String: Any] {
            cb = StageColorbarSpec(
                label: (rawCb["label"] as? String) ?? "",
                minVal: (rawCb["min"] as? NSNumber)?.doubleValue ?? 0,
                maxVal: (rawCb["max"] as? NSNumber)?.doubleValue ?? 1,
                colormap: (rawCb["colormap"] as? String) ?? "viridis"
            )
        }
        return StageHudSpec(
            title: (d["title"] as? String) ?? "",
            subtitle: (d["subtitle"] as? String) ?? "",
            metrics: (d["metrics"] as? [String]) ?? [],
            colorbar: cb,
            showStats: (d["show_stats"] as? Bool) ?? (d["showStats"] as? Bool) ?? true
        )
    }

    private func packScalarArray(values: [NSNumber], dtype: String) throws -> Data {
        switch dtype {
        case "f32":
            var arr = values.map { $0.floatValue }
            return Data(bytes: &arr, count: arr.count * 4)
        case "f64":
            var arr = values.map { $0.doubleValue }
            return Data(bytes: &arr, count: arr.count * 8)
        case "i32":
            var arr = values.map { $0.int32Value }
            return Data(bytes: &arr, count: arr.count * 4)
        case "u32":
            var arr = values.map { $0.uint32Value }
            return Data(bytes: &arr, count: arr.count * 4)
        case "u8", "bool":
            var arr = values.map { $0.uint8Value }
            return Data(bytes: &arr, count: arr.count)
        default:
            throw LamHostError.invalidRequest("write_buffer does not support inline packing for dtype '\(dtype)'")
        }
    }

    private func unpackScalarArray(data: Data, dtype: String) throws -> [Double] {
        switch dtype {
        case "f32": return data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)).map(Double.init) }
        case "f64": return data.withUnsafeBytes { Array($0.bindMemory(to: Double.self)) }
        case "i32": return data.withUnsafeBytes { Array($0.bindMemory(to: Int32.self)).map(Double.init) }
        case "u32": return data.withUnsafeBytes { Array($0.bindMemory(to: UInt32.self)).map(Double.init) }
        case "u8", "bool": return data.map(Double.init)
        default:
            throw LamHostError.invalidRequest("read_buffer does not support inline unpacking for dtype '\(dtype)'")
        }
    }

    private func resolveLamExecutable() -> (executable: String, prefixArgs: [String], workingDir: String?) {
        if let discovered = envInfo.lamBinary, FileManager.default.isExecutableFile(atPath: discovered) {
            return (discovered, [], nil)
        }
        if let explicit = config.lamBinary, !explicit.isEmpty {
            return (explicit, [], nil)
        }
        if let envBin = ProcessInfo.processInfo.environment["LAM_BIN"], !envBin.isEmpty {
            return (envBin, [], nil)
        }
        if let pathEnv = ProcessInfo.processInfo.environment["PATH"] {
            for dir in pathEnv.split(separator: ":") {
                let d = String(dir)
                if d == "/usr/bin" || d == "/bin" { continue }
                let candidate = d + "/lam"
                if FileManager.default.isExecutableFile(atPath: candidate) {
                    return (candidate, [], nil)
                }
            }
        }
        var probe = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
        for _ in 0..<5 {
            if FileManager.default.fileExists(atPath: probe.appendingPathComponent("cmd/lam/main.go").path) {
                return ("/usr/bin/env", ["go", "run", "./cmd/lam"], probe.path)
            }
            probe.deleteLastPathComponent()
        }
        return ("/usr/bin/env", ["lam"], nil)
    }

    private final class DataBox: @unchecked Sendable {
        var data = Data()
    }

    private func runSubprocess(executable: String, arguments: [String], currentDirectory: String?) async throws -> (Int32, String, String) {
        try await withCheckedThrowingContinuation { cont in
            DispatchQueue.global(qos: .userInitiated).async {
                let proc = Process()
                proc.executableURL = URL(fileURLWithPath: executable)
                proc.arguments = arguments
                if let cwd = currentDirectory {
                    proc.currentDirectoryURL = URL(fileURLWithPath: cwd)
                }
                let outPipe = Pipe()
                let errPipe = Pipe()
                proc.standardOutput = outPipe
                proc.standardError = errPipe
                do {
                    try proc.run()
                    // Drain stdout and stderr concurrently to avoid pipe-buffer deadlocks when >64 KB is emitted.
                    let outBox = DataBox()
                    let errBox = DataBox()
                    let group = DispatchGroup()
                    group.enter()
                    DispatchQueue.global(qos: .userInitiated).async {
                        outBox.data = outPipe.fileHandleForReading.readDataToEndOfFile()
                        group.leave()
                    }
                    group.enter()
                    DispatchQueue.global(qos: .userInitiated).async {
                        errBox.data = errPipe.fileHandleForReading.readDataToEndOfFile()
                        group.leave()
                    }
                    group.wait()
                    proc.waitUntilExit()
                    cont.resume(returning: (
                        proc.terminationStatus,
                        String(data: outBox.data, encoding: .utf8) ?? "",
                        String(data: errBox.data, encoding: .utf8) ?? ""
                    ))
                } catch {
                    cont.resume(throwing: error)
                }
            }
        }
    }
}
