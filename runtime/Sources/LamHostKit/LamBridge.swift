import AppKit
import Foundation
import WebKit

// MARK: - Origin & Token Policy (§3.4)

public struct LamSecurityPolicy: Sendable {
    public let allowedOrigin: String
    public let token: String

    public init(allowedOrigin: String, token: String? = nil) {
        self.allowedOrigin = Self.normalizeOrigin(allowedOrigin)
        self.token = token ?? (UUID().uuidString + UUID().uuidString).replacingOccurrences(of: "-", with: "").lowercased()
    }

    public static func normalizeOrigin(_ raw: String) -> String {
        guard let url = URL(string: raw), let scheme = url.scheme?.lowercased(), let host = url.host?.lowercased() else {
            return raw.lowercased()
        }
        if let port = url.port {
            return "\(scheme)://\(host):\(port)"
        }
        return "\(scheme)://\(host)"
    }

    public func isAllowed(url: URL?) -> Bool {
        guard let url = url else { return false }
        return Self.normalizeOrigin(url.absoluteString) == allowedOrigin
    }

    public func isAllowedOriginHeader(_ origin: String?) -> Bool {
        guard let origin = origin, !origin.isEmpty else { return false }
        return Self.normalizeOrigin(origin) == allowedOrigin
    }
}

// MARK: - Bulk Binary Scheme Handler (`lam-data://`)

public final class LamDataSchemeHandler: NSObject, WKURLSchemeHandler {
    public let policy: LamSecurityPolicy
    public let buffers: LamBufferTable
    public let snapshots: LamSnapshotStore

    public init(policy: LamSecurityPolicy, buffers: LamBufferTable, snapshots: LamSnapshotStore = LamSnapshotStore()) {
        self.policy = policy
        self.buffers = buffers
        self.snapshots = snapshots
    }

    private func respond(_ task: any WKURLSchemeTask, url: URL, status: Int, contentType: String = "text/plain", body: Data = Data()) {
        var headers: [String: String] = [
            "Access-Control-Allow-Origin": policy.allowedOrigin,
            "Access-Control-Allow-Methods": "GET, PUT, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type, X-Lam-Token",
            "Cache-Control": "no-store",
            "Content-Type": contentType,
            "Content-Length": "\(body.count)",
        ]
        if status == 204 {
            headers.removeValue(forKey: "Content-Type")
            headers.removeValue(forKey: "Content-Length")
        }
        let resp = HTTPURLResponse(url: url, statusCode: status, httpVersion: "HTTP/1.1", headerFields: headers)!
        task.didReceive(resp)
        if !body.isEmpty {
            task.didReceive(body)
        }
        task.didFinish()
    }

    public func webView(_ webView: WKWebView, start urlSchemeTask: any WKURLSchemeTask) {
        let req = urlSchemeTask.request
        let url = req.url ?? URL(string: "lam-data://invalid")!
        let method = (req.httpMethod ?? "GET").uppercased()
        let origin = req.value(forHTTPHeaderField: "Origin")
        let referer = req.value(forHTTPHeaderField: "Referer")

        // Enforce origin allowlist (check Origin header; fall back to Referer only for GET if Origin omitted)
        let originOK: Bool
        if let o = origin, !o.isEmpty {
            originOK = policy.isAllowedOriginHeader(o)
        } else if method == "GET", let r = referer, let rURL = URL(string: r) {
            originOK = policy.isAllowed(url: rURL)
        } else {
            originOK = false
        }

        if method == "OPTIONS" {
            if !originOK {
                respond(urlSchemeTask, url: url, status: 403, body: Data("forbidden origin".utf8))
                return
            }
            respond(urlSchemeTask, url: url, status: 204)
            return
        }

        // Require BOTH allowed origin AND per-launch X-Lam-Token on every GET and PUT (§3.4)
        guard originOK, req.value(forHTTPHeaderField: "X-Lam-Token") == policy.token else {
            respond(urlSchemeTask, url: url, status: 403, body: Data("forbidden".utf8))
            return
        }

        let host = url.host ?? ""
        let pathParts = url.pathComponents.filter { $0 != "/" }
        let comps = URLComponents(url: url, resolvingAgainstBaseURL: false)
        let qOffset: Int
        if let offStr = comps?.queryItems?.first(where: { $0.name == "offset" })?.value {
            guard let v = Int(offStr), v >= 0 else {
                respond(urlSchemeTask, url: url, status: 400, body: Data("invalid offset query parameter".utf8))
                return
            }
            qOffset = v
        } else {
            qOffset = 0
        }
        let qLen: Int?
        if let lenStr = comps?.queryItems?.first(where: { $0.name == "len" })?.value {
            guard let v = Int(lenStr), v >= 0 else {
                respond(urlSchemeTask, url: url, status: 400, body: Data("invalid len query parameter".utf8))
                return
            }
            qLen = v
        } else {
            qLen = nil
        }

        if host == "buf", let bufId = pathParts.first {
            do {
                if method == "GET" {
                    let data = try buffers.readBytes(id: bufId, offset: qOffset, length: qLen)
                    respond(urlSchemeTask, url: url, status: 200, contentType: "application/octet-stream", body: data)
                    return
                }
                if method == "PUT" {
                    let body: Data
                    if let direct = req.httpBody {
                        body = direct
                    } else if let stream = req.httpBodyStream {
                        stream.open()
                        defer { stream.close() }
                        var accum = Data()
                        var chunk = [UInt8](repeating: 0, count: 64 * 1024)
                        while true {
                            let n = stream.read(&chunk, maxLength: chunk.count)
                            if n > 0 {
                                accum.append(chunk, count: n)
                            } else if n == 0 {
                                break
                            } else {
                                respond(urlSchemeTask, url: url, status: 400, body: Data("failed to read request body stream".utf8))
                                return
                            }
                        }
                        body = accum
                    } else {
                        body = Data()
                    }
                    let ver = try buffers.writeBytes(id: bufId, offset: qOffset, data: body)
                    let js = (try? JSONSerialization.data(withJSONObject: ["version": ver])) ?? Data("{}".utf8)
                    respond(urlSchemeTask, url: url, status: 200, contentType: "application/json", body: js)
                    return
                }
                respond(urlSchemeTask, url: url, status: 405, body: Data("method not allowed".utf8))
            } catch let err as LamHostError {
                let code: Int = switch err {
                case .notFound: 404
                case .unauthorized: 403
                default: 400
                }
                respond(urlSchemeTask, url: url, status: code, body: Data(err.localizedDescription.utf8))
            } catch {
                respond(urlSchemeTask, url: url, status: 500, body: Data(error.localizedDescription.utf8))
            }
            return
        }

        if host == "snapshot", let tok = pathParts.first {
            guard method == "GET" else {
                respond(urlSchemeTask, url: url, status: 405, body: Data("method not allowed".utf8))
                return
            }
            guard let snap = snapshots.get(token: tok) else {
                respond(urlSchemeTask, url: url, status: 404, body: Data("snapshot not found".utf8))
                return
            }
            respond(urlSchemeTask, url: url, status: 200, contentType: snap.mime, body: snap.data)
            return
        }

        respond(urlSchemeTask, url: url, status: 404, body: Data("unknown resource".utf8))
    }

    public func webView(_ webView: WKWebView, stop urlSchemeTask: any WKURLSchemeTask) {}
}

// MARK: - Static Web Asset Scheme Handler (`lam-app://app/...`)

public final class LamAppSchemeHandler: NSObject, WKURLSchemeHandler {
    private let rootPath: String

    public init(rootDirectory: String) {
        self.rootPath = LamBufferTable.canonicalPath(rootDirectory)
    }

    private static func mimeType(for ext: String) -> String {
        switch ext.lowercased() {
        case "html", "htm": return "text/html; charset=utf-8"
        case "js", "mjs": return "application/javascript; charset=utf-8"
        case "css": return "text/css; charset=utf-8"
        case "json": return "application/json; charset=utf-8"
        case "svg": return "image/svg+xml"
        case "png": return "image/png"
        case "jpg", "jpeg": return "image/jpeg"
        case "wasm": return "application/wasm"
        default: return "application/octet-stream"
        }
    }

    public func webView(_ webView: WKWebView, start urlSchemeTask: any WKURLSchemeTask) {
        let url = urlSchemeTask.request.url ?? URL(string: "lam-app://app/")!
        guard url.host?.lowercased() == "app" else {
            let resp = HTTPURLResponse(url: url, statusCode: 404, httpVersion: "HTTP/1.1", headerFields: ["Content-Type": "text/plain"])!
            urlSchemeTask.didReceive(resp)
            urlSchemeTask.didReceive(Data("Not Found".utf8))
            urlSchemeTask.didFinish()
            return
        }
        var rel = url.path
        if rel.isEmpty || rel == "/" { rel = "/index.html" }
        let trimmed = rel.hasPrefix("/") ? String(rel.dropFirst()) : rel
        let candidate = URL(fileURLWithPath: rootPath).appendingPathComponent(trimmed).resolvingSymlinksInPath().standardizedFileURL.path
        guard candidate == rootPath || candidate.hasPrefix(rootPath + "/"),
              let data = FileManager.default.contents(atPath: candidate) else {
            let resp = HTTPURLResponse(url: url, statusCode: 404, httpVersion: "HTTP/1.1", headerFields: ["Content-Type": "text/plain"])!
            urlSchemeTask.didReceive(resp)
            urlSchemeTask.didReceive(Data("Not Found".utf8))
            urlSchemeTask.didFinish()
            return
        }
        let mime = Self.mimeType(for: URL(fileURLWithPath: candidate).pathExtension)
        let resp = HTTPURLResponse(url: url, statusCode: 200, httpVersion: "HTTP/1.1", headerFields: [
            "Content-Type": mime,
            "Content-Length": "\(data.count)",
            "Cache-Control": "no-store",
        ])!
        urlSchemeTask.didReceive(resp)
        urlSchemeTask.didReceive(data)
        urlSchemeTask.didFinish()
    }

    public func webView(_ webView: WKWebView, stop urlSchemeTask: any WKURLSchemeTask) {}
}

// MARK: - Control RPC Bridge (`WKScriptMessageHandlerWithReply` + `WKNavigationDelegate`)

@MainActor
public final class LamRPCBridge: NSObject, WKScriptMessageHandlerWithReply, WKNavigationDelegate {
    public let policy: LamSecurityPolicy
    public let executor: LamExecutor
    public let buffers: LamBufferTable
    public let loader: LamPluginLoader
    public let compositor: LamCompositor?
    public weak var webView: WKWebView?
    public var onCustomRPC: (@MainActor (_ method: String, _ params: [String: Any]) async throws -> Any?)?

    public init(
        policy: LamSecurityPolicy,
        executor: LamExecutor,
        buffers: LamBufferTable,
        loader: LamPluginLoader,
        compositor: LamCompositor? = nil
    ) {
        self.policy = policy
        self.executor = executor
        self.buffers = buffers
        self.loader = loader
        self.compositor = compositor
        super.init()
        executor.onProgress = { [weak self] jobId, step, gpuMs in
            Task { @MainActor in
                self?.emitEvent(name: "lam:progress", detail: ["jobId": jobId, "step": step, "gpuMs": gpuMs])
            }
        }
    }

    public func bootstrapUserScript() -> WKUserScript {
        let escapedToken = policy.token
        let src = """
        Object.defineProperty(window, "__LAM_HOST_TOKEN__", {
          value: "\(escapedToken)",
          writable: false,
          enumerable: false,
          configurable: false
        });
        """
        return WKUserScript(source: src, injectionTime: .atDocumentStart, forMainFrameOnly: true)
    }

    public func emitEvent(name: String, detail: [String: Any]) {
        guard let webView = webView,
              let data = try? JSONSerialization.data(withJSONObject: detail),
              let jsonStr = String(data: data, encoding: .utf8) else { return }
        let js = "window.dispatchEvent(new CustomEvent(\(String(reflecting: name)), { detail: \(jsonStr) }));"
        webView.evaluateJavaScript(js, completionHandler: nil)
    }

    // Enforce allowed origin on navigation (§3.4) for both main frames and subframes
    public func webView(_ webView: WKWebView, decidePolicyFor navigationAction: WKNavigationAction, decisionHandler: @escaping @MainActor @Sendable (WKNavigationActionPolicy) -> Void) {
        guard let url = navigationAction.request.url else {
            decisionHandler(.cancel)
            return
        }
        if navigationAction.targetFrame?.isMainFrame ?? true {
            if policy.isAllowed(url: url) {
                decisionHandler(.allow)
            } else {
                if let scheme = url.scheme?.lowercased(), scheme == "http" || scheme == "https" {
                    NSWorkspace.shared.open(url)
                }
                decisionHandler(.cancel)
            }
            return
        }
        // Restrict subframes (iframes) to the allowed origin or about:blank (§3.4)
        if url.absoluteString == "about:blank" || policy.isAllowed(url: url) {
            decisionHandler(.allow)
        } else {
            decisionHandler(.cancel)
        }
    }

    public func userContentController(
        _ userContentController: WKUserContentController,
        didReceive message: WKScriptMessage,
        replyHandler: @escaping @MainActor (Any?, String?) -> Void
    ) {
        // Security gate: main frame + allowed origin only (§3.4)
        guard message.frameInfo.isMainFrame,
              policy.isAllowed(url: message.frameInfo.request.url) else {
            replyHandler(nil, "Unauthorized origin or non-main frame")
            return
        }
        guard let payload = message.body as? [String: Any],
              let method = payload["method"] as? String else {
            replyHandler(nil, "Invalid RPC payload")
            return
        }
        let params = payload["params"] as? [String: Any] ?? payload

        Task { @MainActor in
            do {
                let res = try await self.dispatchRPC(method: method, params: params)
                replyHandler(res ?? ["ok": true], nil)
            } catch {
                replyHandler(nil, error.localizedDescription)
            }
        }
    }

    public func dispatchRPC(method: String, params: [String: Any]) async throws -> Any? {
        switch method {
        case "host.info":
            var bundlesOut: [String: Any] = [:]
            for b in loader.allBundles() {
                let enc = try JSONEncoder().encode(b.manifest)
                if let obj = try JSONSerialization.jsonObject(with: enc) as? [String: Any] {
                    bundlesOut[b.name] = obj
                }
            }
            return [
                "gpuName": executor.device.name,
                "allowedOrigin": policy.allowedOrigin,
                "bundles": bundlesOut,
            ]

        case "buffer.alloc":
            let dtype = params["dtype"] as? String ?? "f32"
            guard let length = (params["length"] as? NSNumber)?.intValue else {
                throw LamHostError.invalidRequest("buffer.alloc requires integer 'length'")
            }
            let elemBytes = (params["elemBytes"] as? NSNumber)?.intValue
            let info = try buffers.alloc(dtype: dtype, length: length, elemBytes: elemBytes)
            return [
                "id": info.id,
                "dtype": info.dtype,
                "elemBytes": info.elemBytes,
                "length": info.length,
                "byteLength": info.byteLength,
                "version": info.version,
            ]

        case "buffer.info":
            guard let id = params["id"] as? String else { throw LamHostError.invalidRequest("Missing buffer 'id'") }
            let info = try buffers.info(id: id)
            return [
                "id": info.id,
                "dtype": info.dtype,
                "elemBytes": info.elemBytes,
                "length": info.length,
                "byteLength": info.byteLength,
                "version": info.version,
            ]

        case "buffer.dispose":
            guard let id = params["id"] as? String else { throw LamHostError.invalidRequest("Missing buffer 'id'") }
            return ["disposed": buffers.dispose(id: id)]

        case "buffer.loadFile":
            guard let path = params["path"] as? String else { throw LamHostError.invalidRequest("Missing 'path'") }
            let dtype = params["dtype"] as? String ?? "f32"
            let offset = (params["offset"] as? NSNumber)?.intValue ?? 0
            let length = (params["length"] as? NSNumber)?.intValue
            let info = try buffers.loadFile(pathOrToken: path, dtype: dtype, byteOffset: offset, byteLength: length)
            return [
                "id": info.id,
                "dtype": info.dtype,
                "elemBytes": info.elemBytes,
                "length": info.length,
                "byteLength": info.byteLength,
                "version": info.version,
            ]

        case "kernel.call":
            let req = try parseCallRequest(params)
            let res = try await executor.call(req)
            return [
                "outputs": res.outputs,
                "outputBufs": Self.encodeBufferInfos(res.outputBufs),
                "gpuMs": res.gpuMs,
                "faultBits": Int(res.faultBits),
            ]

        case "kernel.batch":
            guard let rawOps = params["ops"] as? [[String: Any]] else {
                throw LamHostError.invalidRequest("kernel.batch requires 'ops' array")
            }
            let defaultBackend = (params["backend"] as? String).flatMap(LamBackend.init(rawValue:)) ?? .metal
            let jobId = params["jobId"] as? String
            let reqs = try rawOps.map { try parseCallRequest($0, defaultBackend: defaultBackend, defaultJobId: jobId) }
            let results = try await executor.batch(reqs, jobId: jobId)
            if let invIds = params["invalidateViewports"] as? [String], let comp = compositor {
                for vid in invIds { comp.invalidate(id: vid) }
            }
            let totalGpu = results.reduce(0.0) { $0 + $1.gpuMs }
            let orFault = results.reduce(UInt32(0)) { $0 | $1.faultBits }
            return [
                "results": results.map { [
                    "outputs": $0.outputs,
                    "outputBufs": Self.encodeBufferInfos($0.outputBufs),
                    "gpuMs": $0.gpuMs,
                    "faultBits": Int($0.faultBits),
                ] },
                "gpuMs": totalGpu,
                "faultBits": Int(orFault),
            ]

        case "kernel.fwd":
            let req = try parseCallRequest(params)
            let res = try await executor.callFwd(req)
            return [
                "outputs": res.outputs,
                "outputBufs": Self.encodeBufferInfos(res.outputBufs),
                "tapeId": res.tapeId,
                "gpuMs": res.gpuMs,
                "faultBits": Int(res.faultBits),
            ]

        case "kernel.bwd":
            guard let tapeId = params["tapeId"] as? String else {
                throw LamHostError.invalidRequest("kernel.bwd requires 'tapeId'")
            }
            let cots = params["cotangents"] as? [String: Any] ?? [:]
            let outBufs = params["outBuffers"] as? [String: String] ?? [:]
            let res = try await executor.callBwd(LamBwdRequest(tapeId: tapeId, cotangents: cots, outBuffers: outBufs))
            return [
                "grads": res.outputs,
                "gradBufs": Self.encodeBufferInfos(res.outputBufs),
                "gpuMs": res.gpuMs,
                "faultBits": Int(res.faultBits),
            ]

        case "tape.dispose":
            guard let tapeId = params["tapeId"] as? String else { throw LamHostError.invalidRequest("Missing 'tapeId'") }
            return ["disposed": executor.destroyTape(id: tapeId)]

        case "job.cancel":
            guard let jobId = params["jobId"] as? String else { throw LamHostError.invalidRequest("Missing 'jobId'") }
            executor.cancel(jobId: jobId)
            return ["ok": true]

        case "host.setClearColor":
            let r = (params["r"] as? NSNumber)?.doubleValue ?? 0.08
            let g = (params["g"] as? NSNumber)?.doubleValue ?? 0.09
            let b = (params["b"] as? NSNumber)?.doubleValue ?? 0.11
            let a = (params["a"] as? NSNumber)?.doubleValue ?? 1.0
            compositor?.setClearColor(r: r, g: g, b: b, a: a)
            return ["ok": true]

        case "viewport.create":
            guard let id = params["id"] as? String else { throw LamHostError.invalidRequest("Missing viewport 'id'") }
            compositor?.createViewport(id: id)
            return ["ok": true]

        case "viewport.dispose":
            guard let id = params["id"] as? String else { throw LamHostError.invalidRequest("Missing viewport 'id'") }
            compositor?.disposeViewport(id: id)
            return ["ok": true]

        case "viewport.setLayout":
            guard let rawRects = params["rects"] as? [[String: Any]] else {
                throw LamHostError.invalidRequest("viewport.setLayout requires 'rects' array")
            }
            let layouts: [LamViewportLayout] = rawRects.compactMap { r in
                guard let id = r["id"] as? String else { return nil }
                var clip: LamViewportClip? = nil
                if let c = r["clip"] as? [String: Any] {
                    clip = LamViewportClip(
                        x: (c["x"] as? NSNumber)?.doubleValue ?? 0,
                        y: (c["y"] as? NSNumber)?.doubleValue ?? 0,
                        w: (c["w"] as? NSNumber)?.doubleValue ?? 0,
                        h: (c["h"] as? NSNumber)?.doubleValue ?? 0
                    )
                }
                return LamViewportLayout(
                    id: id,
                    x: (r["x"] as? NSNumber)?.doubleValue ?? 0,
                    y: (r["y"] as? NSNumber)?.doubleValue ?? 0,
                    w: (r["w"] as? NSNumber)?.doubleValue ?? 0,
                    h: (r["h"] as? NSNumber)?.doubleValue ?? 0,
                    dpr: (r["dpr"] as? NSNumber)?.doubleValue ?? Double(webView?.window?.backingScaleFactor ?? 2.0),
                    clip: clip,
                    cornerRadius: (r["cornerRadius"] as? NSNumber)?.doubleValue ?? 0,
                    overscanCssPx: (r["overscan"] as? NSNumber)?.doubleValue ?? 0,
                    visible: (r["visible"] as? Bool) ?? true,
                    zIndex: (r["zIndex"] as? NSNumber)?.intValue ?? 0
                )
            }
            compositor?.setLayouts(layouts)
            return ["ok": true]

        case "viewport.bind":
            guard let comp = compositor else { throw LamHostError.metalFailure("Compositor unavailable") }
            guard let id = params["id"] as? String,
                  let bundle = params["bundle"] as? String,
                  let kernel = params["kernel"] as? String else {
                throw LamHostError.invalidRequest("viewport.bind requires 'id', 'bundle', 'kernel'")
            }
            let bufs = params["buffers"] as? [String: String] ?? [:]
            let pVals = params["params"] as? [String: Any] ?? [:]
            var dims: [String: Int32] = [:]
            if let rawDims = params["dims"] as? [String: NSNumber] {
                for (k, v) in rawDims { dims[k] = v.int32Value }
            }
            var quality = LamViewportQuality()
            if let q = params["quality"] as? [String: Any] {
                let fps = webView?.window?.screen?.maximumFramesPerSecond ?? 60
                let defBudget = fps > 60 ? 7.0 : 12.0
                quality = LamViewportQuality(
                    interactiveScale: (q["interactiveScale"] as? NSNumber)?.doubleValue ?? 0.75,
                    minInteractiveScale: (q["minInteractiveScale"] as? NSNumber)?.doubleValue ?? 0.35,
                    maxInteractiveScale: (q["maxInteractiveScale"] as? NSNumber)?.doubleValue ?? 1.0,
                    idleSamples: (q["idleSamples"] as? NSNumber)?.intValue ?? 8,
                    budgetMs: (q["budgetMs"] as? NSNumber)?.doubleValue ?? defBudget,
                    adaptiveScale: (q["adaptiveScale"] as? Bool) ?? true
                )
            }
            var renderOverride: LamViewportRenderConfig? = nil
            if let ro = params["render"] as? [String: Any],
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
            try comp.bind(id: id, binding: LamViewportBinding(
                bundle: bundle, kernel: kernel, buffers: bufs, params: pVals, dims: dims,
                renderOverride: renderOverride, quality: quality
            ))
            return ["ok": true]

        case "viewport.update":
            guard let comp = compositor else { throw LamHostError.metalFailure("Compositor unavailable") }
            guard let id = params["id"] as? String else { throw LamHostError.invalidRequest("Missing viewport 'id'") }
            try comp.update(
                id: id,
                params: params["params"] as? [String: Any],
                buffers: params["buffers"] as? [String: String],
                interactive: params["interactive"] as? Bool
            )
            return ["ok": true]

        case "viewport.invalidate":
            guard let id = params["id"] as? String else { throw LamHostError.invalidRequest("Missing viewport 'id'") }
            compositor?.invalidate(id: id)
            return ["ok": true]

        case "viewport.snapshot":
            guard let comp = compositor else { throw LamHostError.metalFailure("Compositor unavailable") }
            guard let id = params["id"] as? String else { throw LamHostError.invalidRequest("Missing viewport 'id'") }
            let w = (params["width"] as? NSNumber)?.intValue
            let h = (params["height"] as? NSNumber)?.intValue
            let ssaa = (params["ssaa"] as? NSNumber)?.intValue ?? 4
            let fmt = (params["format"] as? String) ?? "png"
            let res = try await comp.snapshotAsync(id: id, width: w, height: h, ssaa: ssaa, format: fmt)
            return [
                "token": res.token,
                "url": "lam-data://snapshot/\(res.token)",
                "width": res.width,
                "height": res.height,
                "byteLength": res.byteLength,
            ]

        case "host.openFileDialog":
            let panel = NSOpenPanel()
            panel.allowsMultipleSelection = (params["multiple"] as? Bool) ?? false
            panel.canChooseDirectories = (params["directories"] as? Bool) ?? false
            panel.canChooseFiles = true
            let resp = panel.runModal()
            guard resp == .OK else { return ["cancelled": true, "files": []] }
            let items: [[String: String]] = panel.urls.map { u in
                let tok = buffers.registerApprovedFile(u.path)
                return ["token": tok, "name": u.lastPathComponent]
            }
            return ["cancelled": false, "files": items]

        default:
            if let custom = onCustomRPC {
                return try await custom(method, params)
            }
            throw LamHostError.invalidRequest("Unknown RPC method '\(method)'")
        }
    }

    private static func encodeBufferInfos(_ infos: [String: LamBufferInfo]) -> [String: [String: Any]] {
        var out: [String: [String: Any]] = [:]
        out.reserveCapacity(infos.count)
        for (k, info) in infos {
            out[k] = [
                "id": info.id,
                "dtype": info.dtype,
                "elemBytes": info.elemBytes,
                "length": info.length,
                "byteLength": info.byteLength,
                "version": info.version,
            ]
        }
        return out
    }

    private func parseCallRequest(
        _ p: [String: Any],
        defaultBackend: LamBackend = .metal,
        defaultJobId: String? = nil
    ) throws -> LamCallRequest {
        guard let bundle = p["bundle"] as? String,
              let kernel = p["kernel"] as? String else {
            throw LamHostError.invalidRequest("kernel call requires 'bundle' and 'kernel'")
        }
        let backendStr = p["backend"] as? String
        let backend = backendStr.flatMap(LamBackend.init(rawValue:)) ?? defaultBackend
        var dims: [String: Int32] = [:]
        if let rawDims = p["dims"] as? [String: NSNumber] {
            for (k, v) in rawDims { dims[k] = v.int32Value }
        }
        let inputs = p["inputs"] as? [String: Any] ?? [:]
        let outBuffers = p["outBuffers"] as? [String: String] ?? [:]
        let jobId = (p["jobId"] as? String) ?? defaultJobId
        return LamCallRequest(bundle: bundle, kernel: kernel, backend: backend, dims: dims, inputs: inputs, outBuffers: outBuffers, jobId: jobId)
    }
}
