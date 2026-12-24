import AppKit
import Foundation
import Metal
import QuartzCore
import WebKit
import Darwin

// MARK: - Deterministic pattern verification

func makeTestPattern(size: Int) -> Data {
    var data = Data(count: size)
    data.withUnsafeMutableBytes { raw in
        let ptr = raw.bindMemory(to: UInt8.self)
        for i in 0..<size {
            ptr[i] = UInt8((i &* 131 &+ 17) & 0xFF)
        }
    }
    return data
}

func verifyTestPattern(_ data: Data, expectedSize: Int) -> Bool {
    guard data.count == expectedSize else { return false }
    return data.withUnsafeBytes { raw in
        let ptr = raw.bindMemory(to: UInt8.self)
        // Check first 4KB, last 4KB, and stride-sampled bytes for speed on 32MB buffers
        let head = min(expectedSize, 4096)
        for i in 0..<head {
            if ptr[i] != UInt8((i &* 131 &+ 17) & 0xFF) { return false }
        }
        if expectedSize > 4096 {
            let tailStart = max(head, expectedSize - 4096)
            for i in tailStart..<expectedSize {
                if ptr[i] != UInt8((i &* 131 &+ 17) & 0xFF) { return false }
            }
            let step = max(1, expectedSize / 8192)
            var i = head
            while i < tailStart {
                if ptr[i] != UInt8((i &* 131 &+ 17) & 0xFF) { return false }
                i += step
            }
        }
        return true
    }
}

// MARK: - Minimal POSIX Loopback HTTP Server

final class LoopbackHTTPServer: @unchecked Sendable {
    let port: UInt16
    private let listenFD: Int32
    private let queue = DispatchQueue(label: "lam.m0.http", attributes: .concurrent)
    private let handler: @Sendable (String, String, [String: String], Data) -> (Int, [String: String], Data)
    private var running = true

    init(handler: @escaping @Sendable (String, String, [String: String], Data) -> (Int, [String: String], Data)) throws {
        self.handler = handler
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { throw NSError(domain: "HTTP", code: Int(errno)) }
        var yes: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, socklen_t(MemoryLayout<Int32>.size))

        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = 0
        addr.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))

        let bindRes = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard bindRes == 0 else {
            close(fd)
            throw NSError(domain: "HTTP.bind", code: Int(errno))
        }
        var boundAddr = sockaddr_in()
        var len = socklen_t(MemoryLayout<sockaddr_in>.size)
        withUnsafeMutablePointer(to: &boundAddr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                _ = getsockname(fd, $0, &len)
            }
        }
        self.port = UInt16(bigEndian: boundAddr.sin_port)
        guard listen(fd, 64) == 0 else {
            close(fd)
            throw NSError(domain: "HTTP.listen", code: Int(errno))
        }
        self.listenFD = fd

        queue.async { [weak self] in
            self?.acceptLoop()
        }
    }

    func stop() {
        running = false
        close(listenFD)
    }

    private func acceptLoop() {
        while running {
            var clientAddr = sockaddr_in()
            var clientLen = socklen_t(MemoryLayout<sockaddr_in>.size)
            let cfd = withUnsafeMutablePointer(to: &clientAddr) {
                $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                    accept(listenFD, $0, &clientLen)
                }
            }
            if cfd < 0 { continue }
            var noSig: Int32 = 1
            setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &noSig, socklen_t(MemoryLayout<Int32>.size))
            var noDelay: Int32 = 1
            setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &noDelay, socklen_t(MemoryLayout<Int32>.size))
            queue.async { [handler] in
                Self.handleClient(cfd, handler: handler)
            }
        }
    }

    private static func readExact(_ fd: Int32, count: Int, into buf: inout Data) -> Bool {
        let initial = buf.count
        let need = count - initial
        if need <= 0 { return true }
        var tmp = [UInt8](repeating: 0, count: min(need, 262144))
        var remaining = need
        while remaining > 0 {
            let toRead = min(remaining, tmp.count)
            let n = recv(fd, &tmp, toRead, 0)
            if n <= 0 { return false }
            buf.append(contentsOf: tmp[0..<n])
            remaining -= n
        }
        return true
    }

    private static func writeAll(_ fd: Int32, data: Data) {
        data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            var sent = 0
            while sent < data.count {
                let n = send(fd, base.advanced(by: sent), data.count - sent, 0)
                if n <= 0 { break }
                sent += n
            }
        }
    }

    private static func handleClient(
        _ fd: Int32,
        handler: @Sendable (String, String, [String: String], Data) -> (Int, [String: String], Data)
    ) {
        defer { close(fd) }
        var headerBuf = Data()
        var tmp = [UInt8](repeating: 0, count: 8192)
        let sep = Data("\r\n\r\n".utf8)
        var headerRange: Range<Data.Index>?
        while headerRange == nil {
            let n = recv(fd, &tmp, tmp.count, 0)
            if n <= 0 { return }
            headerBuf.append(contentsOf: tmp[0..<n])
            headerRange = headerBuf.range(of: sep)
            if headerBuf.count > 131072 { return }
        }
        guard let range = headerRange else { return }
        let headStr = String(decoding: headerBuf[..<range.lowerBound], as: UTF8.self)
        let lines = headStr.components(separatedBy: "\r\n")
        guard let reqLine = lines.first else { return }
        let parts = reqLine.split(separator: " ")
        guard parts.count >= 2 else { return }
        let method = String(parts[0])
        let target = String(parts[1])

        var headers: [String: String] = [:]
        for line in lines.dropFirst() {
            if let colon = line.firstIndex(of: ":") {
                let k = line[..<colon].trimmingCharacters(in: .whitespaces).lowercased()
                let v = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
                headers[k] = v
            }
        }

        if headers["expect"]?.lowercased() == "100-continue" {
            writeAll(fd, data: Data("HTTP/1.1 100 Continue\r\n\r\n".utf8))
        }

        let contentLength = Int(headers["content-length"] ?? "0") ?? 0
        var body = Data(headerBuf[range.upperBound...])
        if contentLength > body.count {
            guard readExact(fd, count: contentLength, into: &body) else { return }
        }
        if body.count > contentLength {
            body = body.prefix(contentLength)
        }

        let (status, respHeaders, respBody) = handler(method, target, headers, body)
        let statusText: String = switch status {
            case 200: "OK"
            case 204: "No Content"
            case 403: "Forbidden"
            case 404: "Not Found"
            default: "Error"
        }
        var resp = "HTTP/1.1 \(status) \(statusText)\r\n"
        resp += "Content-Length: \(respBody.count)\r\n"
        resp += "Connection: close\r\n"
        for (k, v) in respHeaders {
            resp += "\(k): \(v)\r\n"
        }
        resp += "\r\n"
        writeAll(fd, data: Data(resp.utf8))
        if !respBody.isEmpty {
            writeAll(fd, data: respBody)
        }
    }
}

// MARK: - WKURLSchemeHandler for lam-data://

final class LamDataSchemeHandler: NSObject, WKURLSchemeHandler {
    let allowedOrigin: String
    let token: String
    private var cachedPatterns: [Int: Data] = [:]
    var putObservations: [[String: Any]] = []

    init(allowedOrigin: String, token: String) {
        self.allowedOrigin = allowedOrigin
        self.token = token
    }

    private func pattern(forSize size: Int) -> Data {
        if let existing = cachedPatterns[size] { return existing }
        let d = makeTestPattern(size: size)
        cachedPatterns[size] = d
        return d
    }

    func webView(_ webView: WKWebView, start urlSchemeTask: any WKURLSchemeTask) {
        let req = urlSchemeTask.request
        let method = req.httpMethod ?? "GET"
        let url = req.url ?? URL(string: "lam-data://invalid")!
        let comps = URLComponents(url: url, resolvingAgainstBaseURL: false)
        let sizeParam = Int(comps?.queryItems?.first(where: { $0.name == "size" })?.value ?? "0") ?? 0

        var headers: [String: String] = [
            "Access-Control-Allow-Origin": allowedOrigin,
            "Access-Control-Allow-Methods": "GET, PUT, POST, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type, X-Lam-Token",
            "Cache-Control": "no-store",
        ]

        if method == "OPTIONS" {
            putObservations.append([
                "event": "OPTIONS",
                "url": url.absoluteString,
                "origin": req.value(forHTTPHeaderField: "Origin") ?? "",
                "reqMethod": req.value(forHTTPHeaderField: "Access-Control-Request-Method") ?? "",
            ])
            let resp = HTTPURLResponse(url: url, statusCode: 204, httpVersion: "HTTP/1.1", headerFields: headers)!
            urlSchemeTask.didReceive(resp)
            urlSchemeTask.didFinish()
            return
        }

        if method == "GET" {
            let payload = pattern(forSize: sizeParam)
            headers["Content-Type"] = "application/octet-stream"
            headers["Content-Length"] = "\(payload.count)"
            let resp = HTTPURLResponse(url: url, statusCode: 200, httpVersion: "HTTP/1.1", headerFields: headers)!
            urlSchemeTask.didReceive(resp)
            urlSchemeTask.didReceive(payload)
            urlSchemeTask.didFinish()
            return
        }

        if method == "PUT" || method == "POST" {
            let hasBody = req.httpBody != nil
            let hasStream = req.httpBodyStream != nil
            var received = Data()
            if let b = req.httpBody {
                received = b
            } else if let stream = req.httpBodyStream {
                stream.open()
                var chunk = [UInt8](repeating: 0, count: 65536)
                while stream.hasBytesAvailable {
                    let n = stream.read(&chunk, maxLength: chunk.count)
                    if n <= 0 { break }
                    received.append(contentsOf: chunk[0..<n])
                }
                stream.close()
            }
            let ok = verifyTestPattern(received, expectedSize: sizeParam)
            let obs: [String: Any] = [
                "event": method,
                "url": url.absoluteString,
                "origin": req.value(forHTTPHeaderField: "Origin") ?? "",
                "referer": req.value(forHTTPHeaderField: "Referer") ?? "",
                "expectedBytes": sizeParam,
                "receivedBytes": received.count,
                "hasHttpBody": hasBody,
                "hasHttpBodyStream": hasStream,
                "tokenPresent": req.value(forHTTPHeaderField: "X-Lam-Token") == token,
                "patternOk": ok,
            ]
            putObservations.append(obs)
            let jsonData = (try? JSONSerialization.data(withJSONObject: obs)) ?? Data("{}".utf8)
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = "\(jsonData.count)"
            let resp = HTTPURLResponse(url: url, statusCode: 200, httpVersion: "HTTP/1.1", headerFields: headers)!
            urlSchemeTask.didReceive(resp)
            urlSchemeTask.didReceive(jsonData)
            urlSchemeTask.didFinish()
            return
        }

        let resp = HTTPURLResponse(url: url, statusCode: 405, httpVersion: "HTTP/1.1", headerFields: headers)!
        urlSchemeTask.didReceive(resp)
        urlSchemeTask.didFinish()
    }

    func webView(_ webView: WKWebView, stop urlSchemeTask: any WKURLSchemeTask) {}
}

// MARK: - Metal Underlay View

struct LayoutRect {
    var x: Double = 300
    var y: Double = 0
    var w: Double = 700
    var h: Double = 700
    var dpr: Double = 2.0
    var overscan: Double = 0
    var seq: Int = 0
    var hostRecvTime: CFTimeInterval = 0
}

@MainActor
final class MetalUnderlayView: NSView {
    let device: MTLDevice
    let commandQueue: MTLCommandQueue
    let metalLayer: CAMetalLayer
    let pipeline: MTLRenderPipelineState

    var currentRect = LayoutRect()
    var lastRenderedSeq: Int = -1
    var frameCount: Int = 0
    var displayLink: CADisplayLink?
    var displayTimestamps: [CFTimeInterval] = []
    var layoutToCommitMs: [Double] = []
    var layoutToCompleteMs: [Double] = []
    private var phase: Float = 0

    override init(frame frameRect: NSRect) {
        guard let dev = MTLCreateSystemDefaultDevice(),
              let q = dev.makeCommandQueue() else {
            fatalError("No Metal device")
        }
        self.device = dev
        self.commandQueue = q
        self.metalLayer = CAMetalLayer()

        let msl = """
        #include <metal_stdlib>
        using namespace metal;
        struct Uniforms {
            float2 vpSize;
            float4 rectPx;     // x, y, w, h in top-left physical pixels
            float  phase;
            float  overscanPx;
        };
        struct VOut { float4 pos [[position]]; float2 uv; };
        vertex VOut vs_main(uint vid [[vertex_id]]) {
            float2 p[3] = { float2(-1, -1), float2(3, -1), float2(-1, 3) };
            VOut o;
            o.pos = float4(p[vid], 0, 1);
            o.uv = p[vid] * 0.5 + 0.5;
            return o;
        }
        fragment float4 fs_main(VOut in [[stage_in]], constant Uniforms& u [[buffer(0)]]) {
            float2 px = in.pos.xy; // top-left pixel coordinates
            float2 rel = px - u.rectPx.xy;
            // Background clear color matching dark workspace
            if (rel.x < -u.overscanPx || rel.y < -u.overscanPx ||
                rel.x > u.rectPx.z + u.overscanPx || rel.y > u.rectPx.w + u.overscanPx) {
                return float4(0.08, 0.09, 0.11, 1.0);
            }
            // Vivid studio gradient + diagonal grid inside viewport
            float2 uv = rel / max(u.rectPx.zw, float2(1.0));
            float gx = step(0.95, fract(rel.x / 64.0 + u.phase * 0.05));
            float gy = step(0.95, fract(rel.y / 64.0));
            float3 base = mix(float3(0.11, 0.22, 0.38), float3(0.26, 0.44, 0.62), clamp(1.0 - uv.y, 0.0, 1.0));
            float3 col = mix(base, float3(0.85, 0.92, 1.0), max(gx, gy) * 0.22);
            // Bright cyan border inside exact rect edge (visible if overscan leaks or misaligned)
            float edgeDist = min(min(rel.x, u.rectPx.z - rel.x), min(rel.y, u.rectPx.w - rel.y));
            if (edgeDist >= 0.0 && edgeDist < 3.0) {
                col = float3(0.1, 0.9, 0.85);
            }
            return float4(col, 1.0);
        }
        """
        let lib = try! dev.makeLibrary(source: msl, options: nil)
        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction = lib.makeFunction(name: "vs_main")
        desc.fragmentFunction = lib.makeFunction(name: "fs_main")
        desc.colorAttachments[0].pixelFormat = .bgra8Unorm
        self.pipeline = try! dev.makeRenderPipelineState(descriptor: desc)

        super.init(frame: frameRect)
        wantsLayer = true
        metalLayer.device = dev
        metalLayer.pixelFormat = .bgra8Unorm
        metalLayer.framebufferOnly = true
        metalLayer.displaySyncEnabled = true
        metalLayer.isOpaque = true
        layer = metalLayer
    }

    required init?(coder: NSCoder) { fatalError() }

    override func layout() {
        super.layout()
        let scale = window?.backingScaleFactor ?? 2.0
        metalLayer.frame = bounds
        metalLayer.contentsScale = scale
        metalLayer.drawableSize = CGSize(width: max(1, bounds.width * scale), height: max(1, bounds.height * scale))
    }

    func startDisplayLink() {
        let dl = self.displayLink(target: self, selector: #selector(onTick(_:)))
        dl.add(to: .main, forMode: .common)
        self.displayLink = dl
    }

    func stopDisplayLink() {
        displayLink?.invalidate()
        displayLink = nil
    }

    @objc private func onTick(_ sender: CADisplayLink) {
        displayTimestamps.append(CACurrentMediaTime())
        renderNow()
    }

    func renderNow() {
        guard let drawable = metalLayer.nextDrawable(),
              let cb = commandQueue.makeCommandBuffer() else { return }
        let scale = Double(metalLayer.contentsScale)
        let rpd = MTLRenderPassDescriptor()
        rpd.colorAttachments[0].texture = drawable.texture
        rpd.colorAttachments[0].loadAction = .clear
        rpd.colorAttachments[0].clearColor = MTLClearColor(red: 0.08, green: 0.09, blue: 0.11, alpha: 1.0)
        rpd.colorAttachments[0].storeAction = .store

        struct Uniforms {
            var vpSize: SIMD2<Float>
            var rectPx: SIMD4<Float>
            var phase: Float
            var overscanPx: Float
        }
        phase += 0.016
        var u = Uniforms(
            vpSize: SIMD2(Float(drawable.texture.width), Float(drawable.texture.height)),
            rectPx: SIMD4(
                Float(currentRect.x * scale),
                Float(currentRect.y * scale),
                Float(currentRect.w * scale),
                Float(currentRect.h * scale)
            ),
            phase: phase,
            overscanPx: Float(currentRect.overscan * scale)
        )
        if let enc = cb.makeRenderCommandEncoder(descriptor: rpd) {
            enc.setRenderPipelineState(pipeline)
            enc.setFragmentBytes(&u, length: MemoryLayout<Uniforms>.size, index: 0)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            enc.endEncoding()
        }

        let seq = currentRect.seq
        let recvT = currentRect.hostRecvTime
        let trackLayout = seq > 0 && seq != lastRenderedSeq
        if trackLayout {
            lastRenderedSeq = seq
            let commitMs = (CACurrentMediaTime() - recvT) * 1000.0
            layoutToCommitMs.append(commitMs)
            cb.addCompletedHandler { [weak self] _ in
                let doneMs = (CACurrentMediaTime() - recvT) * 1000.0
                Task { @MainActor in
                    self?.layoutToCompleteMs.append(doneMs)
                }
            }
        }
        cb.present(drawable)
        cb.commit()
        frameCount += 1
    }
}

// MARK: - App Delegate & Test Harness

@MainActor
final class SpikeAppDelegate: NSObject, NSApplicationDelegate, WKScriptMessageHandlerWithReply, WKNavigationDelegate {
    let interactiveMode: Bool
    let headlessMode: Bool
    var window: NSWindow?
    var metalView: MetalUnderlayView?
    var webView: WKWebView!
    var pageServer: LoopbackHTTPServer!
    var binServer: LoopbackHTTPServer!
    var schemeHandler: LamDataSchemeHandler!
    let authToken = UUID().uuidString

    init(interactive: Bool, headless: Bool) {
        self.interactiveMode = interactive
        self.headlessMode = headless
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        print("[host] WKWebView didFinish: \(webView.url?.absoluteString ?? "nil")")
        fflush(stdout)
    }
    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        print("[host] WKWebView didFail: \(error)")
        fflush(stdout)
    }
    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        print("[host] WKWebView didFailProvisionalNavigation: \(error)")
        fflush(stdout)
    }
    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        print("[host] WKWebView webContentProcessDidTerminate!")
        fflush(stdout)
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        let token = self.authToken
        // Binary loopback fallback server
        binServer = try! LoopbackHTTPServer { method, target, headers, body in
            let origin = headers["origin"] ?? "*"
            var respHeaders: [String: String] = [
                "Access-Control-Allow-Origin": origin,
                "Access-Control-Allow-Methods": "GET, PUT, OPTIONS",
                "Access-Control-Allow-Headers": "Content-Type, X-Lam-Token",
                "Cache-Control": "no-store",
            ]
            if method == "OPTIONS" {
                return (204, respHeaders, Data())
            }
            guard headers["x-lam-token"] == token else {
                return (403, respHeaders, Data("bad token".utf8))
            }
            let comps = URLComponents(string: "http://localhost" + target)
            let size = Int(comps?.queryItems?.first(where: { $0.name == "size" })?.value ?? "0") ?? 0
            if method == "GET" {
                respHeaders["Content-Type"] = "application/octet-stream"
                return (200, respHeaders, makeTestPattern(size: size))
            }
            if method == "PUT" {
                let ok = verifyTestPattern(body, expectedSize: size)
                let res: [String: Any] = ["receivedBytes": body.count, "expectedBytes": size, "patternOk": ok]
                let data = (try? JSONSerialization.data(withJSONObject: res)) ?? Data("{}".utf8)
                respHeaders["Content-Type"] = "application/json"
                return (200, respHeaders, data)
            }
            return (404, respHeaders, Data())
        }

        let binPort = binServer.port
        let autoFlag = interactiveMode ? "false" : "true"
        let headlessFlag = headlessMode ? "true" : "false"

        // Page server (simulates Vite localhost dev server)
        pageServer = try! LoopbackHTTPServer { method, target, _, _ in
            let html = Self.makeTestHTML(binPort: binPort, token: token, autoRun: autoFlag, headless: headlessFlag)
            return (200, ["Content-Type": "text/html; charset=utf-8"], Data(html.utf8))
        }

        let allowedOrigin = "http://127.0.0.1:\(pageServer.port)"
        schemeHandler = LamDataSchemeHandler(allowedOrigin: allowedOrigin, token: token)

        let cfg = WKWebViewConfiguration()
        cfg.setURLSchemeHandler(schemeHandler, forURLScheme: "lam-data")
        cfg.userContentController.addScriptMessageHandler(self, contentWorld: .page, name: "lam")

        let rect = NSRect(x: 120, y: 120, width: 1100, height: 720)
        if headlessMode {
            webView = WKWebView(frame: NSRect(origin: .zero, size: rect.size), configuration: cfg)
            webView.setValue(false, forKey: "drawsBackground")
            webView.navigationDelegate = self
        } else {
            let win = NSWindow(
                contentRect: rect,
                styleMask: [.titled, .closable, .resizable, .miniaturizable],
                backing: .buffered,
                defer: false
            )
            win.title = "Laminate M0(a) WebKit + Metal Underlay Spike"
            win.isOpaque = false
            win.backgroundColor = .clear

            let container = NSView(frame: NSRect(origin: .zero, size: rect.size))
            container.autoresizingMask = [.width, .height]

            let mv = MetalUnderlayView(frame: container.bounds)
            mv.autoresizingMask = [.width, .height]
            container.addSubview(mv)
            self.metalView = mv

            webView = WKWebView(frame: container.bounds, configuration: cfg)
            webView.autoresizingMask = [.width, .height]
            webView.setValue(false, forKey: "drawsBackground")
            webView.isInspectable = true
            webView.navigationDelegate = self
            container.addSubview(webView)

            win.contentView = container
            win.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
            self.window = win

            mv.layout()
            mv.startDisplayLink()
        }

        let url = URL(string: "http://127.0.0.1:\(pageServer.port)/")!
        print("[host] Loading \(url.absoluteString) (binPort=\(binServer.port), headless=\(headlessMode))")
        fflush(stdout)
        webView.load(URLRequest(url: url))

        if !interactiveMode {
            DispatchQueue.main.asyncAfter(deadline: .now() + 25.0) { [weak self] in
                print("[host] WATCHDOG TIMEOUT after 25s — schemePutObservations=\(self?.schemeHandler.putObservations ?? [])")
                fflush(stdout)
                self?.metalView?.stopDisplayLink()
                self?.pageServer.stop()
                self?.binServer.stop()
                exit(2)
            }
        }
    }

    func userContentController(
        _ userContentController: WKUserContentController,
        didReceive message: WKScriptMessage,
        replyHandler: @escaping @MainActor (Any?, String?) -> Void
    ) {
        guard let body = message.body as? [String: Any],
              let method = body["method"] as? String else {
            replyHandler(nil, "invalid rpc")
            return
        }
        switch method {
        case "log":
            if let msg = body["msg"] as? String {
                print("[js] \(msg)")
                fflush(stdout)
            }
            replyHandler(["ok": true], nil)
        case "ping":
            replyHandler(["ok": true, "t": CACurrentMediaTime()], nil)
        case "setLayout":
            let r = LayoutRect(
                x: body["x"] as? Double ?? 0,
                y: body["y"] as? Double ?? 0,
                w: body["w"] as? Double ?? 100,
                h: body["h"] as? Double ?? 100,
                dpr: Double(window?.backingScaleFactor ?? 2.0),
                overscan: body["overscan"] as? Double ?? 0,
                seq: body["seq"] as? Int ?? 0,
                hostRecvTime: CACurrentMediaTime()
            )
            metalView?.currentRect = r
            if body["immediate"] as? Bool == true {
                metalView?.renderNow()
            }
            replyHandler(["ok": true], nil)
        case "finish":
            var report = body["report"] as? [String: Any] ?? [:]
            // Attach host-side displayLink stats & schemeHandler PUT observations
            let ts = metalView?.displayTimestamps ?? []
            let dts = zip(ts.dropFirst(), ts).map { ($0 - $1) * 1000.0 }
            let hostHz = dts.isEmpty ? 0.0 : 1000.0 / (dts.reduce(0, +) / Double(dts.count))
            report["host"] = [
                "headless": headlessMode,
                "backingScaleFactor": Double(window?.backingScaleFactor ?? 2.0),
                "screenMaxFPS": window?.screen?.maximumFramesPerSecond ?? 0,
                "displayLinkSamples": dts.count,
                "displayLinkMeanHz": hostHz,
                "displayLinkMedianMs": percentile(dts, 0.50),
                "displayLinkP95Ms": percentile(dts, 0.95),
                "layoutToCommitP50Ms": percentile(metalView?.layoutToCommitMs ?? [], 0.50),
                "layoutToCommitP95Ms": percentile(metalView?.layoutToCommitMs ?? [], 0.95),
                "layoutToCompleteP50Ms": percentile(metalView?.layoutToCompleteMs ?? [], 0.50),
                "layoutToCompleteP95Ms": percentile(metalView?.layoutToCompleteMs ?? [], 0.95),
                "schemePutObservations": schemeHandler.putObservations,
            ]
            if let data = try? JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]),
               let str = String(data: data, encoding: .utf8) {
                print("=== M0(a) WEBKIT SPIKE RESULTS ===")
                print(str)
                fflush(stdout)
            }
            if !interactiveMode {
                metalView?.stopDisplayLink()
                pageServer.stop()
                binServer.stop()
                exit(0)
            }
            replyHandler(["ok": true], nil)
        default:
            replyHandler(nil, "unknown method: \(method)")
        }
    }

    private func percentile(_ arr: [Double], _ p: Double) -> Double {
        guard !arr.isEmpty else { return 0 }
        let s = arr.sorted()
        let idx = min(s.count - 1, max(0, Int(Double(s.count - 1) * p)))
        return s[idx]
    }

    nonisolated static func makeTestHTML(binPort: UInt16, token: String, autoRun: String, headless: String) -> String {
        return """
        <!doctype html>
        <html>
        <head>
        <meta charset="utf-8">
        <style>
          * { box-sizing: border-box; margin: 0; padding: 0; }
          html, body { width: 100vw; height: 100vh; overflow: hidden; background: transparent; font: 13px/1.4 -apple-system, sans-serif; color: #e5e7eb; }
          #dock { display: flex; width: 100%; height: 100%; background: transparent; }
          #sidebar { width: 320px; min-width: 160px; max-width: 720px; background: #141820; border-right: 1px solid #2b3240; padding: 14px; overflow: auto; }
          #splitter { width: 6px; background: #263042; cursor: col-resize; flex: 0 0 6px; }
          #splitter:hover { background: #3b82f6; }
          #vp-panel { flex: 1; position: relative; background: transparent; }
          #viewport { position: absolute; inset: 0; background: transparent; }
          #hud { position: absolute; top: 12px; left: 12px; background: rgba(16, 20, 28, 0.82); backdrop-filter: blur(8px); border: 1px solid rgba(255,255,255,0.14); border-radius: 8px; padding: 8px 12px; pointer-events: auto; }
          #log { font: 11px/1.45 ui-monospace, Menlo, monospace; white-space: pre-wrap; margin-top: 10px; color: #9ca3af; }
        </style>
        </head>
        <body>
        <div id="dock">
          <div id="sidebar">
            <b>M0(a) WebKit + Metal Spike</b>
            <div id="log">Starting...</div>
          </div>
          <div id="splitter"></div>
          <div id="vp-panel">
            <div id="viewport"></div>
            <div id="hud">HTML HUD over Metal Underlay &middot; <span id="fps">--</span></div>
          </div>
        </div>
        <script>
        const BIN_PORT = \(binPort);
        const TOKEN = "\(token)";
        const AUTO_RUN = \(autoRun);
        const HEADLESS = \(headless);
        const logEl = document.getElementById("log");
        const sidebar = document.getElementById("sidebar");
        const splitter = document.getElementById("splitter");
        const vp = document.getElementById("viewport");
        const fpsEl = document.getElementById("fps");
        let seq = 0;

        function log(s) {
          logEl.textContent += "\\n" + s;
          try { window.webkit.messageHandlers.lam.postMessage({ method: "log", msg: s }); } catch (_) {}
        }
        window.addEventListener("error", e => log("WINDOW ERROR: " + e.message));
        window.addEventListener("unhandledrejection", e => log("UNHANDLED REJECTION: " + e.reason));
        async function fetchWithTimeout(url, opts = {}, timeoutMs = 4000) {
          const ctrl = new AbortController();
          const id = setTimeout(() => ctrl.abort(), timeoutMs);
          try {
            return await fetch(url, { ...opts, signal: ctrl.signal });
          } finally {
            clearTimeout(id);
          }
        }

        async function rpc(method, params = {}) {
          return await window.webkit.messageHandlers.lam.postMessage({ method, ...params });
        }

        function flushLayout(overscan = 0, immediate = false) {
          const r = vp.getBoundingClientRect();
          seq += 1;
          return rpc("setLayout", { x: r.left, y: r.top, w: r.width, h: r.height, overscan, immediate, seq });
        }

        // Interactive splitter drag
        let dragging = false;
        splitter.addEventListener("pointerdown", e => { dragging = true; splitter.setPointerCapture(e.pointerId); });
        splitter.addEventListener("pointermove", e => {
          if (!dragging) return;
          sidebar.style.width = Math.max(160, Math.min(720, e.clientX)) + "px";
          flushLayout(64, false);
        });
        splitter.addEventListener("pointerup", () => { dragging = false; flushLayout(0, false); });
        new ResizeObserver(() => flushLayout(dragging ? 64 : 0, false)).observe(vp);

        function makePattern(size) {
          const u8 = new Uint8Array(size);
          for (let i = 0; i < size; i++) u8[i] = ((i * 131 + 17) & 0xff);
          return u8;
        }
        function verifyPattern(u8, size) {
          if (u8.byteLength !== size) return false;
          const head = Math.min(size, 4096);
          for (let i = 0; i < head; i++) if (u8[i] !== ((i * 131 + 17) & 0xff)) return false;
          if (size > 4096) {
            const tail = Math.max(head, size - 4096);
            for (let i = tail; i < size; i++) if (u8[i] !== ((i * 131 + 17) & 0xff)) return false;
            const step = Math.max(1, (size / 8192) | 0);
            for (let i = head; i < tail; i += step) if (u8[i] !== ((i * 131 + 17) & 0xff)) return false;
          }
          return true;
        }
        function pct(arr, p) {
          if (!arr || !arr.length) return 0;
          const s = [...arr].sort((a, b) => a - b);
          return s[Math.min(s.length - 1, Math.max(0, Math.floor((s.length - 1) * p)))];
        }

        async function runSuite() {
          await flushLayout(0, true);
          const report = {};

          // 1. Control RPC ping latency (measure mean over 200 sequential calls for sub-ms precision)
          const pings = [];
          const pingT0 = performance.now();
          for (let i = 0; i < 200; i++) {
            const t0 = performance.now();
            await rpc("ping");
            pings.push(performance.now() - t0);
          }
          const pingTotalMs = performance.now() - pingT0;
          report.rpcPing = { n: pings.length, meanMs: +(pingTotalMs / pings.length).toFixed(4), p50Ms: +pct(pings, 0.5).toFixed(4), p95Ms: +pct(pings, 0.95).toFixed(4), maxMs: +Math.max(...pings).toFixed(4) };
          log("RPC ping mean=" + report.rpcPing.meanMs + "ms (total=" + pingTotalMs.toFixed(1) + "ms/200) p95=" + report.rpcPing.p95Ms + "ms");

          const sizes = [4096, 1024 * 1024, 10 * 1024 * 1024, 32 * 1024 * 1024];

          // 2. lam-data:// GET
          report.schemeGet = [];
          for (const sz of sizes) {
            try {
              const t0 = performance.now();
              const resp = await fetchWithTimeout(`lam-data://buf/1?size=${sz}`);
              const ab = await resp.arrayBuffer();
              const ms = performance.now() - t0;
              const ok = verifyPattern(new Uint8Array(ab), sz);
              const gbps = ms > 0 ? (sz / (1024 * 1024 * 1024)) / (ms / 1000) : 0;
              report.schemeGet.push({ bytes: sz, status: resp.status, ok, ms: +ms.toFixed(3), gbps: +gbps.toFixed(3) });
              log(`lam-data GET ${sz}B: ok=${ok} ${ms.toFixed(2)}ms (${gbps.toFixed(2)} GB/s)`);
            } catch (err) {
              report.schemeGet.push({ bytes: sz, error: String(err) });
              log(`lam-data GET ${sz}B ERR: ${err}`);
            }
          }

          // 3. lam-data:// PUT (cross-origin from http://127.0.0.1 -> triggers CORS preflight)
          report.schemePut = [];
          for (const sz of sizes) {
            const payload = makePattern(sz);
            try {
              const t0 = performance.now();
              const resp = await fetchWithTimeout(`lam-data://buf/1?size=${sz}`, {
                method: "PUT",
                headers: { "Content-Type": "application/octet-stream", "X-Lam-Token": TOKEN },
                body: payload
              });
              const js = await resp.json();
              const ms = performance.now() - t0;
              report.schemePut.push({ bytes: sz, status: resp.status, ms: +ms.toFixed(3), server: js });
              log(`lam-data PUT ${sz}B: recv=${js.receivedBytes} ok=${js.patternOk} body=${js.hasHttpBody} stream=${js.hasHttpBodyStream} ${ms.toFixed(2)}ms`);
            } catch (err) {
              report.schemePut.push({ bytes: sz, error: String(err) });
              log(`lam-data PUT ${sz}B ERR: ${err}`);
            }
          }

          // 3b. lam-data:// POST without custom headers (simple request test)
          try {
            const sz = 4096;
            const resp = await fetchWithTimeout(`lam-data://buf/1?size=${sz}`, { method: "POST", body: makePattern(sz) });
            const js = await resp.json();
            report.schemePostSimple = { status: resp.status, server: js };
            log(`lam-data POST(simple) 4KB: recv=${js.receivedBytes} ok=${js.patternOk}`);
          } catch (err) {
            report.schemePostSimple = { error: String(err) };
            log(`lam-data POST(simple) ERR: ${err}`);
          }

          // 4. Loopback 127.0.0.1 HTTP PUT + GET (bearer token + CORS)
          report.loopbackPut = [];
          report.loopbackGet = [];
          for (const sz of sizes) {
            const payload = makePattern(sz);
            try {
              const t0 = performance.now();
              const resp = await fetchWithTimeout(`http://127.0.0.1:${BIN_PORT}/buf/1?size=${sz}`, {
                method: "PUT",
                headers: { "Content-Type": "application/octet-stream", "X-Lam-Token": TOKEN },
                body: payload
              });
              const js = await resp.json();
              const ms = performance.now() - t0;
              const gbps = ms > 0 ? (sz / (1024 * 1024 * 1024)) / (ms / 1000) : 0;
              report.loopbackPut.push({ bytes: sz, status: resp.status, ok: js.patternOk, ms: +ms.toFixed(3), gbps: +gbps.toFixed(3) });
              log(`loopback PUT ${sz}B: ok=${js.patternOk} ${ms.toFixed(2)}ms (${gbps.toFixed(2)} GB/s)`);
            } catch (err) {
              report.loopbackPut.push({ bytes: sz, error: String(err) });
              log(`loopback PUT ${sz}B ERR: ${err}`);
            }
            try {
              const t0 = performance.now();
              const resp = await fetchWithTimeout(`http://127.0.0.1:${BIN_PORT}/buf/1?size=${sz}`, {
                method: "GET",
                headers: { "X-Lam-Token": TOKEN }
              });
              const ab = await resp.arrayBuffer();
              const ms = performance.now() - t0;
              const ok = verifyPattern(new Uint8Array(ab), sz);
              const gbps = ms > 0 ? (sz / (1024 * 1024 * 1024)) / (ms / 1000) : 0;
              report.loopbackGet.push({ bytes: sz, status: resp.status, ok, ms: +ms.toFixed(3), gbps: +gbps.toFixed(3) });
            } catch (err) {
              report.loopbackGet.push({ bytes: sz, error: String(err) });
            }
          }

          // 5. DOM rAF refresh rate (90 frames, max 3s timeout; skipped in headless)
          const rafDts = [];
          if (!HEADLESS) {
            await new Promise(resolve => {
              let last = 0, count = 0, done = false;
              const timer = setTimeout(() => { if (!done) { done = true; resolve(); } }, 3000);
              function step(ts) {
                if (done) return;
                if (last > 0) rafDts.push(ts - last);
                last = ts;
                count++;
                if (count <= 90) requestAnimationFrame(step);
                else { done = true; clearTimeout(timer); resolve(); }
              }
              requestAnimationFrame(step);
            });
          }
          const meanRafMs = rafDts.length ? (rafDts.reduce((a, b) => a + b, 0) / rafDts.length) : 0;
          report.domRaf = {
            samples: rafDts.length,
            meanHz: meanRafMs ? +(1000 / meanRafMs).toFixed(2) : 0,
            p50Ms: rafDts.length ? +pct(rafDts, 0.5).toFixed(3) : 0,
            p95Ms: rafDts.length ? +pct(rafDts, 0.95).toFixed(3) : 0,
            maxMs: rafDts.length ? +Math.max(...rafDts).toFixed(3) : 0,
          };
          fpsEl.textContent = report.domRaf.meanHz + " Hz rAF";
          log(`DOM rAF: ${report.domRaf.meanHz} Hz (p50=${report.domRaf.p50Ms}ms, p95=${report.domRaf.p95Ms}ms)`);

          // 6. Synthetic splitter drag sweep (60 frames at 12px/frame then back; skipped in headless)
          const dragRpcMs = [];
          if (!HEADLESS) {
            await new Promise(resolve => {
              let f = 0, done = false;
              const timer = setTimeout(() => { if (!done) { done = true; resolve(); } }, 3000);
              async function step() {
                if (done) return;
                const w = 220 + (f < 30 ? f * 12 : (60 - f) * 12);
                sidebar.style.width = w + "px";
                const t0 = performance.now();
                await flushLayout(64, false);
                dragRpcMs.push(performance.now() - t0);
                f++;
                if (f < 60) requestAnimationFrame(step);
                else { done = true; clearTimeout(timer); resolve(); }
              }
              requestAnimationFrame(step);
            });
          }
          await flushLayout(0, true);
          report.splitterDrag = {
            frames: dragRpcMs.length,
            rpcP50Ms: dragRpcMs.length ? +pct(dragRpcMs, 0.5).toFixed(3) : 0,
            rpcP95Ms: dragRpcMs.length ? +pct(dragRpcMs, 0.95).toFixed(3) : 0,
          };
          log(`Splitter drag RPC p50=${report.splitterDrag.rpcP50Ms}ms p95=${report.splitterDrag.rpcP95Ms}ms`);

          await rpc("finish", { report });
        }

        if (AUTO_RUN) {
          setTimeout(() => runSuite().catch(e => { log("FATAL: " + e); rpc("finish", { report: { fatal: String(e) } }); }), 300);
        } else {
          flushLayout(0, true);
          log("Interactive mode ready — drag splitter!");
        }
        </script>
        </body>
        </html>
        """
    }
}

// MARK: - Entry Point

let interactive = CommandLine.arguments.contains("--interactive")
let headless = CommandLine.arguments.contains("--headless")
let delegate = SpikeAppDelegate(interactive: interactive, headless: headless)
if headless {
    delegate.applicationDidFinishLaunching(Notification(name: NSApplication.didFinishLaunchingNotification))
    RunLoop.main.run()
} else {
    let app = NSApplication.shared
    app.setActivationPolicy(.regular)
    app.delegate = delegate
    app.run()
}
