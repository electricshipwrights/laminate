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
    public var cacheDir: URL
    public var socketPath: String
    public var guiEnabled: Bool

    public init(
        allowRoots: [String] = [],
        allowAllFiles: Bool = false,
        pluginPaths: [String] = [],
        pluginSearchDirs: [String] = [],
        autoDiscoverBundledPlugins: Bool = true,
        cacheDir: URL? = nil,
        socketPath: String = defaultStageSocketPath(),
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
        roots.append(baseCache.appendingPathComponent("captures", isDirectory: true).path)
        roots.append(baseCache.appendingPathComponent("plugins", isDirectory: true).path)
        self.allowRoots = roots
        self.allowAllFiles = allowAllFiles
        self.pluginPaths = pluginPaths
        self.pluginSearchDirs = pluginSearchDirs
        self.autoDiscoverBundledPlugins = autoDiscoverBundledPlugins
        self.socketPath = socketPath
        self.guiEnabled = guiEnabled
    }
}

public struct StageLoadedLampSummary: Sendable {
    public let name: String
    public let detail: String
    public let sourceDirectory: String?
    public let kernels: [String]
    public let stageCount: Int
    public let isPrecompiled: Bool

    public init(
        name: String,
        detail: String,
        sourceDirectory: String?,
        kernels: [String],
        stageCount: Int,
        isPrecompiled: Bool
    ) {
        self.name = name
        self.detail = detail
        self.sourceDirectory = sourceDirectory
        self.kernels = kernels
        self.stageCount = stageCount
        self.isPrecompiled = isPrecompiled
    }

    public func toDictionary() -> [String: Any] {
        var d: [String: Any] = [
            "bundle": name,
            "kind": "laminate",
            "detail": detail,
            "kernels": kernels,
            "stageCount": stageCount,
            "precompiled": isPrecompiled,
        ]
        if let sourceDirectory { d["pluginDir"] = sourceDirectory }
        return d
    }
}

/// Core viewer controller for `Lam Studio` (`lam-stage`), serving `lamx view` over a local Unix socket.
public final class StageController: @unchecked Sendable {
    public static let maxInlineBytes = 64 * 1024 // 64 KB cap for inline JSON buffer writes/reads

    public let config: StageConfig
    public let device: MTLDevice
    public let commandQueue: MTLCommandQueue
    public let loader: LamPluginLoader
    public let captures: StageCaptureStore
    public let buffers: LamBufferTable
    public let views: StageViewManager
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
        self.views = try StageViewManager(
            device: dev,
            commandQueue: queue,
            loader: loader,
            buffers: buffers,
            guiEnabled: config.guiEnabled
        )
        self.captures = StageCaptureStore(capturesDir: config.cacheDir.appendingPathComponent("captures", isDirectory: true))

        // Auto-discover bundled (.app/Contents/Resources/Plugins) & user-installed .lamp viewer plugins (e.g. sdf_raymarch.lamp).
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
                    _ = try self.loader.loadPlugin(directory: fullPath)
                } catch {
                    fputs("[lam-studio] warning: skipping plugin \(item): \(error.localizedDescription)\n", stderr)
                }
            }
        }

        // Explicit --plugin paths load last so they can override bundled plugins.
        for p in config.pluginPaths {
            _ = try self.loader.loadPlugin(directory: p)
        }
    }

    public func listLoadedLamps() -> [StageLoadedLampSummary] {
        loader.allBundles().map { b in
            let ks = b.manifest.kernelOrder
            let preview = ks.prefix(3).joined(separator: ", ") + (ks.count > 3 ? ", …" : "")
            return StageLoadedLampSummary(
                name: b.name,
                detail: "\(ks.count) kernel\(ks.count == 1 ? "" : "s")\(preview.isEmpty ? "" : " · \(preview)")",
                sourceDirectory: b.sourceDirectory,
                kernels: ks,
                stageCount: b.stageCount,
                isPrecompiled: b.isPrecompiled
            )
        }.sorted { $0.name.localizedCaseInsensitiveCompare($1.name) == .orderedAscending }
    }

    /// Opens an `.stl` or `.obj` mesh directly from a user-selected file in the GUI.
    public func openMeshFile(path: String, focus: Bool = true) throws {
        let canon = LamBufferTable.canonicalPath(path)
        let parent = URL(fileURLWithPath: canon).deletingLastPathComponent().path
        buffers.addApprovedRoot(parent)
        let mesh = try StageMeshLoader.load(path: canon, into: buffers)
        let title = URL(fileURLWithPath: canon).lastPathComponent
        let (renderer, _) = try views.openOrGetView(id: nil, title: title, width: 860, height: 640, stealFocus: focus)
        renderer.setMesh(mesh, camera: nil, hud: StageHudSpec(title: title))
    }

    // MARK: - Native Photo & Video Capture (View Menu)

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

    // MARK: - Socket Tool Dispatch (`lamx view` protocol)

    public func callTool(name: String, arguments args: [String: Any]) async -> StageToolResult {
        do {
            switch name {
            case "stage_info": return handleStageInfo()
            case "alloc_buffer": return try handleAllocBuffer(args)
            case "write_buffer": return try handleWriteBuffer(args)
            case "read_buffer": return try handleReadBuffer(args)
            case "dispose_buffer": return try handleDisposeBuffer(args)
            case "load_sdf_brick": return try handleLoadSdfBrick(args)
            case "open_view_mesh": return try handleOpenViewMesh(args)
            case "open_view_kernel": return try handleOpenViewKernel(args)
            case "open_view_plot": return try handleOpenViewPlot(args)
            case "snapshot": return try await handleSnapshot(args)
            case "list_views": return handleListViews()
            case "close_view": return try handleCloseView(args)
            case "close_all_views": return .json(["closed": views.closeAllViews()])
            case "tile_views": return .json(["tiled": views.tileViews()])
            default:
                return .error("Unknown view command '\(name)'")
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
            "liveBuffers": buffers.liveCount,
            "allowAllFiles": buffers.isAllowAllFiles(),
            "approvedRoots": buffers.currentApprovedRoots(),
        ])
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
            throw LamHostError.invalidRequest("write_buffer exceeds 64 KB inline cap (\(byteCount) bytes)")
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
            throw LamHostError.invalidRequest("read_buffer exceeds 64 KB inline cap; pass a smaller 'count'")
        }
        let data = try buffers.readBytes(id: id, offset: byteOffset, length: byteLen)
        let values = try unpackScalarArray(data: data, dtype: info.dtype)
        return .json(["id": id, "dtype": info.dtype, "offset": elemOff, "values": values])
    }

    private func handleDisposeBuffer(_ args: [String: Any]) throws -> StageToolResult {
        guard let id = args["id"] as? String else {
            throw LamHostError.invalidRequest("dispose_buffer requires 'id'")
        }
        return .json(["id": id, "disposed": buffers.dispose(id: id)])
    }

    private func handleLoadSdfBrick(_ args: [String: Any]) throws -> StageToolResult {
        guard let basePath = (args["base_path"] as? String) ?? (args["path"] as? String),
              !basePath.isEmpty else {
            throw LamHostError.invalidRequest("load_sdf_brick requires 'path' or 'base_path'")
        }
        return .json(try StageBrickLoader.loadTwoLevelBrick(basePath: basePath, buffers: buffers))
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
            let resolved = try buffers.resolveApprovedPath(path)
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

    private func handleOpenViewKernel(_ args: [String: Any]) throws -> StageToolResult {
        guard let bundle = args["bundle"] as? String,
              let kernel = args["kernel"] as? String else {
            throw LamHostError.invalidRequest("open_view_kernel requires 'bundle' and 'kernel'")
        }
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

    private func handleOpenViewPlot(_ args: [String: Any]) throws -> StageToolResult {
        var seriesList: [StagePlotSeries] = []

        if let rawSeries = args["series"] as? [[String: Any]] {
            for (idx, s) in rawSeries.enumerated() {
                let name = (s["name"] as? String) ?? "series_\(idx + 1)"
                let kind = (s["kind"] as? String) ?? "line"
                let y = ((s["y"] as? [NSNumber]) ?? []).map { $0.doubleValue }
                let x: [Double]
                if let rx = s["x"] as? [NSNumber] {
                    x = rx.map { $0.doubleValue }
                } else {
                    x = (0..<y.count).map(Double.init)
                }
                seriesList.append(StagePlotSeries(name: name, kind: kind, x: x, y: y, colorHex: s["color"] as? String))
            }
        }

        if let yBufID = args["y_buffer"] as? String, !yBufID.isEmpty {
            let ys = try readBufferAsDoubles(id: yBufID)
            let xs: [Double]
            if let xBufID = args["x_buffer"] as? String, !xBufID.isEmpty {
                xs = try readBufferAsDoubles(id: xBufID)
            } else {
                xs = (0..<ys.count).map(Double.init)
            }
            seriesList.append(StagePlotSeries(name: yBufID.prefix(8) + "…", kind: "line", x: xs, y: ys))
        }

        if let histBufID = args["histogram_buffer"] as? String, !histBufID.isEmpty {
            let vals = try readBufferAsDoubles(id: histBufID).filter { $0.isFinite }
            guard !vals.isEmpty else {
                throw LamHostError.invalidRequest("Histogram buffer '\(histBufID)' has no finite values")
            }
            let bins = max(2, min(256, (args["bins"] as? NSNumber)?.intValue ?? 32))
            let lo = vals.min()!
            let hi = vals.max()!
            let halfLo = lo * 0.5
            let halfHi = hi * 0.5
            let halfSpan = max(5e-13, halfHi - halfLo)
            var counts = [Double](repeating: 0, count: bins)
            for v in vals {
                let t = ((v * 0.5) - halfLo) / halfSpan
                guard t.isFinite else { continue }
                let clamped = min(Double(bins - 1), max(0.0, floor(t * Double(bins))))
                counts[Int(clamped)] += 1
            }
            let binWidth = (halfSpan / Double(bins)) * 2.0
            let centers: [Double] = (0..<bins).map { i in lo + (Double(i) + 0.5) * binWidth }
            seriesList.append(StagePlotSeries(name: "histogram", kind: "bar", x: centers, y: counts))
        }

        let title = (args["title"] as? String) ?? "Plot"
        let spec = StagePlotSpec(
            title: title,
            xLabel: (args["x_label"] as? String) ?? "",
            yLabel: (args["y_label"] as? String) ?? "",
            logX: (args["log_x"] as? Bool) ?? false,
            logY: (args["log_y"] as? Bool) ?? false,
            xMin: (args["x_min"] as? NSNumber)?.doubleValue,
            xMax: (args["x_max"] as? NSNumber)?.doubleValue,
            yMin: (args["y_min"] as? NSNumber)?.doubleValue,
            yMax: (args["y_max"] as? NSNumber)?.doubleValue,
            series: seriesList
        )

        let (renderer, created) = try views.openOrGetView(
            id: args["id"] as? String,
            title: title,
            width: (args["width"] as? NSNumber)?.intValue ?? 760,
            height: (args["height"] as? NSNumber)?.intValue ?? 500,
            stealFocus: (args["focus"] as? Bool) ?? false
        )
        renderer.setPlot(spec)
        return .json([
            "id": renderer.id,
            "created": created,
            "title": title,
            "seriesCount": seriesList.count,
        ])
    }

    private func handleSnapshot(_ args: [String: Any]) async throws -> StageToolResult {
        let targetId: String
        if let explicit = args["id"] as? String, !explicit.isEmpty {
            targetId = explicit
        } else if let last = views.listSummaries().last?.id {
            targetId = last
        } else {
            throw LamHostError.notFound("No open views to snapshot; open a mesh, SDF, or plot view first")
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

    private func handleListViews() -> StageToolResult {
        .json(["views": views.listSummaries().map { $0.toDictionary() }])
    }

    private func handleCloseView(_ args: [String: Any]) throws -> StageToolResult {
        guard let id = args["id"] as? String else {
            throw LamHostError.invalidRequest("close_view requires 'id'")
        }
        return .json(["id": id, "closed": views.closeView(id: id)])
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

    private func readBufferAsDoubles(id: String) throws -> [Double] {
        let info = try buffers.info(id: id)
        let data = try buffers.readBytes(id: id, offset: 0, length: nil)
        return try data.withUnsafeBytes { raw in
            switch info.dtype {
            case "f32":
                let n = raw.count / 4
                return (0..<n).map { Double(raw.loadUnaligned(fromByteOffset: $0 * 4, as: Float.self)) }
            case "f64":
                let n = raw.count / 8
                return (0..<n).map { raw.loadUnaligned(fromByteOffset: $0 * 8, as: Double.self) }
            case "i32":
                let n = raw.count / 4
                return (0..<n).map { Double(raw.loadUnaligned(fromByteOffset: $0 * 4, as: Int32.self)) }
            case "u32":
                let n = raw.count / 4
                return (0..<n).map { Double(raw.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self)) }
            case "i64":
                let n = raw.count / 8
                return (0..<n).map { Double(raw.loadUnaligned(fromByteOffset: $0 * 8, as: Int64.self)) }
            case "u64":
                let n = raw.count / 8
                return (0..<n).map { Double(raw.loadUnaligned(fromByteOffset: $0 * 8, as: UInt64.self)) }
            case "u8", "bool":
                return data.map(Double.init)
            default:
                throw LamHostError.invalidRequest("Cannot plot buffer dtype '\(info.dtype)' directly")
            }
        }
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
}
