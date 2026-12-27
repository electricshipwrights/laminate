import Darwin
import Foundation
import LamCore

/// Default cache directory for `lam-stage` runtime state (socket, session registry, PSO cache).
public func defaultStageCacheDir() -> URL {
    let base = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
        ?? URL(fileURLWithPath: "/tmp")
    return base.appendingPathComponent("lam-stage", isDirectory: true)
}

/// Default user-only Unix domain socket path (`chmod 0600`).
public func defaultStageSocketPath() -> String {
    if let env = ProcessInfo.processInfo.environment["LAM_STAGE_SOCKET"], !env.isEmpty {
        return env
    }
    let dir = defaultStageCacheDir()
    let candidate = dir.appendingPathComponent("stage.sock").path
    if candidate.utf8.count <= 96 {
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return candidate
    }
    return "/tmp/lam-stage-\(Darwin.getuid()).sock"
}

/// Unique per-session socket path when a second `lam-stage` instance launches alongside an existing one.
public func sessionStageSocketPath(code: String) -> String {
    let slug = StageSessionRegistry.normalizeCode(code).lowercased().replacingOccurrences(of: "-", with: "")
    let dir = defaultStageCacheDir()
    let candidate = dir.appendingPathComponent("stage-\(slug).sock").path
    if candidate.utf8.count <= 96 {
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return candidate
    }
    return "/tmp/lam-stage-\(slug).sock"
}

// MARK: - Pairing Code Session Registry

public struct StageSessionInfo: Codable, Sendable, Equatable {
    public let code: String
    public let socketPath: String
    public let pid: Int32
    public let cwd: String
    public let startedAt: Double

    public init(code: String, socketPath: String, pid: Int32, cwd: String, startedAt: Double = Date().timeIntervalSince1970) {
        self.code = code
        self.socketPath = socketPath
        self.pid = pid
        self.cwd = cwd
        self.startedAt = startedAt
    }
}

/// Tracks active local `lam-stage` GUI instances by short human-friendly pairing code (e.g. `K7M-429`),
/// allowing any MCP agent to connect to a specific Stage window via `connect_stage(code)` or `--code`.
public enum StageSessionRegistry {
    private static let alphabet = Array("ABCDEFGHJKLMNPQRSTUVWXYZ23456789")

    public static func defaultSessionsDir() -> URL {
        defaultStageCacheDir().appendingPathComponent("sessions", isDirectory: true)
    }

    public static func generateCode() -> String {
        var chars: [Character] = []
        chars.reserveCapacity(6)
        for _ in 0..<6 {
            let idx = Int.random(in: 0..<alphabet.count)
            chars.append(alphabet[idx])
        }
        return "\(String(chars[0..<3]))-\(String(chars[3..<6]))"
    }

    public static func normalizeCode(_ raw: String) -> String {
        let stripped = raw.uppercased().filter { $0.isLetter || $0.isNumber }
        if stripped.count == 6 {
            let i = stripped.index(stripped.startIndex, offsetBy: 3)
            return "\(stripped[..<i])-\(stripped[i...])"
        }
        return stripped
    }

    @discardableResult
    public static func register(
        code: String,
        socketPath: String,
        cwd: String = FileManager.default.currentDirectoryPath,
        sessionsDir: URL = defaultSessionsDir()
    ) throws -> StageSessionInfo {
        let fm = FileManager.default
        try fm.createDirectory(at: sessionsDir, withIntermediateDirectories: true)
        pruneDeadSessions(in: sessionsDir)

        let norm = normalizeCode(code)
        let info = StageSessionInfo(
            code: norm,
            socketPath: socketPath,
            pid: Darwin.getpid(),
            cwd: cwd
        )
        let url = sessionsDir.appendingPathComponent("\(norm).json")
        let data = try JSONEncoder().encode(info)
        try data.write(to: url, options: .atomic)
        _ = Darwin.chmod(url.path, 0o600)
        return info
    }

    public static func unregister(code: String, sessionsDir: URL = defaultSessionsDir()) {
        let norm = normalizeCode(code)
        let url = sessionsDir.appendingPathComponent("\(norm).json")
        try? FileManager.default.removeItem(at: url)
    }

    public static func lookup(code: String, sessionsDir: URL = defaultSessionsDir()) -> StageSessionInfo? {
        let norm = normalizeCode(code)
        guard !norm.isEmpty else { return nil }
        let url = sessionsDir.appendingPathComponent("\(norm).json")
        guard let data = try? Data(contentsOf: url),
              let info = try? JSONDecoder().decode(StageSessionInfo.self, from: data) else {
            return nil
        }
        guard isSessionAlive(info) else {
            try? FileManager.default.removeItem(at: url)
            return nil
        }
        return info
    }

    public static func listActive(sessionsDir: URL = defaultSessionsDir()) -> [StageSessionInfo] {
        let fm = FileManager.default
        guard let files = try? fm.contentsOfDirectory(at: sessionsDir, includingPropertiesForKeys: nil) else {
            return []
        }
        var active: [StageSessionInfo] = []
        for url in files where url.pathExtension == "json" {
            guard let data = try? Data(contentsOf: url),
                  let info = try? JSONDecoder().decode(StageSessionInfo.self, from: data) else {
                continue
            }
            if isSessionAlive(info) {
                active.append(info)
            } else {
                try? fm.removeItem(at: url)
            }
        }
        return active.sorted { $0.startedAt > $1.startedAt }
    }

    private static func pruneDeadSessions(in sessionsDir: URL) {
        _ = listActive(sessionsDir: sessionsDir)
    }

    private static func isSessionAlive(_ info: StageSessionInfo) -> Bool {
        if info.pid > 0 {
            let alive = (Darwin.kill(info.pid, 0) == 0) || (errno == EPERM)
            if !alive { return false }
        }
        return StageSocketClient(socketPath: info.socketPath).isReachable()
    }
}

// MARK: - Activity Telemetry for Hub Window

public struct StageActivityEvent: Sendable {
    public let timestamp: Date
    public let tool: String
    public let durationMs: Double
    public let isError: Bool
    public let detail: String?

    public init(timestamp: Date = Date(), tool: String, durationMs: Double, isError: Bool, detail: String? = nil) {
        self.timestamp = timestamp
        self.tool = tool
        self.durationMs = durationMs
        self.isError = isError
        self.detail = detail
    }
}

// MARK: - POSIX Unix Socket Helpers

private func makeSockAddrUn(_ path: String) throws -> (sockaddr_un, socklen_t) {
    var addr = sockaddr_un()
    addr.sun_family = sa_family_t(AF_UNIX)
    let utf8 = Array(path.utf8)
    let maxLen = MemoryLayout.size(ofValue: addr.sun_path) - 1
    guard utf8.count <= maxLen else {
        throw LamHostError.invalidRequest("Unix socket path too long (\(utf8.count) > \(maxLen)): \(path)")
    }
    withUnsafeMutableBytes(of: &addr.sun_path) { buf in
        buf.initializeMemory(as: UInt8.self, repeating: 0)
        for i in 0..<utf8.count { buf[i] = utf8[i] }
    }
    let len = socklen_t(MemoryLayout<sockaddr_un>.offset(of: \.sun_path)! + utf8.count + 1)
    return (addr, len)
}

private func writeAll(fd: Int32, data: Data) -> Bool {
    data.withUnsafeBytes { raw in
        guard let base = raw.baseAddress else { return true }
        var sent = 0
        while sent < data.count {
            let n = Darwin.write(fd, base.advanced(by: sent), data.count - sent)
            if n <= 0 {
                if errno == EINTR { continue }
                return false
            }
            sent += n
        }
        return true
    }
}

private let maxSocketLineBytes = 16 * 1024 * 1024 // 16 MB cap per RPC line

private func readLineData(fd: Int32, buffer: inout Data) -> Data? {
    var chunk = [UInt8](repeating: 0, count: 8192)
    while true {
        if let nl = buffer.firstIndex(of: 0x0A) {
            let line = buffer.prefix(upTo: nl)
            buffer.removeSubrange(buffer.startIndex...nl)
            return Data(line)
        }
        if buffer.count >= maxSocketLineBytes {
            buffer.removeAll()
            return nil
        }
        let n = Darwin.read(fd, &chunk, chunk.count)
        if n < 0 {
            if errno == EINTR { continue }
            return nil
        }
        if n == 0 {
            if !buffer.isEmpty {
                let rem = buffer
                buffer.removeAll()
                return rem
            }
            return nil
        }
        if buffer.count + n > maxSocketLineBytes {
            buffer.removeAll()
            return nil
        }
        buffer.append(contentsOf: chunk[0..<n])
    }
}

// MARK: - Unix Domain Socket Server (Hosted Inside `lam-stage` GUI)

public final class StageSocketServer: @unchecked Sendable {
    /// Hidden socket calls that serve MCP `resources/list` and `resources/read` from the running Stage, where the
    /// loaded plugins (and the guides they ship) live. An older Stage answers them with an unknown-tool error, and
    /// the client then falls back to the built-in guides.
    static let guideResourcesCall = "__guide_resources__"
    static let guideResourceReadCall = "__guide_resource__"

    public let socketPath: String
    public let controller: StageController
    public let sessionCode: String?

    private let stateLock = NSLock()
    private var _onClientConnected: (@Sendable (String?) -> Void)?
    private var _onActivity: (@Sendable (StageActivityEvent) -> Void)?
    private var listenFd: Int32 = -1
    private var stopped = false
    private let acceptQueue = DispatchQueue(label: "lam.stage.socket.accept", qos: .userInitiated)

    public var onClientConnected: (@Sendable (String?) -> Void)? {
        get { stateLock.lock(); defer { stateLock.unlock() }; return _onClientConnected }
        set { stateLock.lock(); _onClientConnected = newValue; stateLock.unlock() }
    }

    public var onActivity: (@Sendable (StageActivityEvent) -> Void)? {
        get { stateLock.lock(); defer { stateLock.unlock() }; return _onActivity }
        set { stateLock.lock(); _onActivity = newValue; stateLock.unlock() }
    }

    public init(socketPath: String, controller: StageController, sessionCode: String? = nil) {
        self.socketPath = socketPath
        self.controller = controller
        self.sessionCode = sessionCode
    }

    public func start() throws {
        let dir = URL(fileURLWithPath: socketPath).deletingLastPathComponent()
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        Darwin.unlink(socketPath)

        let fd = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else {
            throw LamHostError.metalFailure("socket(AF_UNIX) failed: errno=\(errno)")
        }
        var (addr, len) = try makeSockAddrUn(socketPath)
        // Create socket atomically with 0600 permissions (no chmod TOCTOU window).
        let oldMask = Darwin.umask(0o077)
        let bindRes = withUnsafePointer(to: &addr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sa in
                Darwin.bind(fd, sa, len)
            }
        }
        let bindErr = errno
        _ = Darwin.umask(oldMask)
        guard bindRes == 0 else {
            Darwin.close(fd)
            throw LamHostError.metalFailure("bind(\(socketPath)) failed: errno=\(bindErr)")
        }
        _ = Darwin.chmod(socketPath, 0o600)
        guard Darwin.listen(fd, 16) == 0 else {
            let err = errno
            Darwin.close(fd)
            throw LamHostError.metalFailure("listen(\(socketPath)) failed: errno=\(err)")
        }
        stateLock.lock()
        self.listenFd = fd
        self.stopped = false
        stateLock.unlock()

        acceptQueue.async { [weak self] in
            self?.acceptLoop()
        }
    }

    public func stop() {
        stateLock.lock()
        stopped = true
        let fd = listenFd
        listenFd = -1
        stateLock.unlock()
        if fd >= 0 {
            Darwin.close(fd)
        }
        Darwin.unlink(socketPath)
    }

    private func currentListenState() -> (stopped: Bool, fd: Int32) {
        stateLock.lock()
        defer { stateLock.unlock() }
        return (stopped, listenFd)
    }

    private func acceptLoop() {
        while true {
            let st = currentListenState()
            if st.stopped || st.fd < 0 { break }
            let clientFd = Darwin.accept(st.fd, nil, nil)
            if clientFd < 0 {
                if errno == EINTR { continue }
                break
            }
            // Dedicated thread per client avoids blocking GCD cooperative/global worker threads.
            Thread.detachNewThread { [weak self] in
                self?.handleClient(fd: clientFd)
            }
        }
    }

    private final class CallBox: @unchecked Sendable {
        let args: [String: Any]
        var result: [String: Any] = [:]
        var isError: Bool = false
        init(args: [String: Any]) { self.args = args }
    }

    private func handleClient(fd: Int32) {
        defer { Darwin.close(fd) }
        var buf = Data()
        while let line = readLineData(fd: fd, buffer: &buf) {
            if line.isEmpty { continue }
            guard let req = try? JSONSerialization.jsonObject(with: line) as? [String: Any],
                  let tool = req["tool"] as? String else {
                let errResp = StageToolResult.error("Malformed socket RPC request").toDictionary()
                sendJSONLine(fd: fd, obj: errResp)
                continue
            }
            let box = CallBox(args: req["arguments"] as? [String: Any] ?? [:])
            let sem = DispatchSemaphore(value: 0)
            let ctrl = self.controller
            let t0 = Date()
            let clientLabel = box.args["client"] as? String
            Task {
                if tool == "__instructions__" {
                    box.result = ["instructions": ctrl.dynamicMcpInstructions()]
                } else if tool == Self.guideResourcesCall {
                    box.result = ["resources": ctrl.guideResources()]
                } else if tool == Self.guideResourceReadCall {
                    if let text = ctrl.guideResourceText(uri: box.args["uri"] as? String ?? "") {
                        box.result = ["found": true, "text": text]
                    } else {
                        box.result = ["found": false]
                    }
                } else if tool == "__hello__" {
                    var info: [String: Any] = [
                        "ok": true,
                        "gpuName": ctrl.device.name,
                        "socketPath": self.socketPath,
                    ]
                    if let code = self.sessionCode { info["code"] = code }
                    box.result = info
                } else {
                    let res = await ctrl.callTool(name: tool, arguments: box.args)
                    box.isError = res.isError
                    box.result = res.toDictionary()
                }
                sem.signal()
            }
            sem.wait()
            let elapsedMs = Date().timeIntervalSince(t0) * 1000.0
            if tool == Self.guideResourcesCall || tool == Self.guideResourceReadCall {
                // Resource reads are bookkeeping, not tool calls: keep them out of the activity log.
                onClientConnected?(nil)
            } else if tool == "__hello__" || tool == "__instructions__" {
                onClientConnected?(clientLabel)
                if tool == "__hello__" {
                    onActivity?(StageActivityEvent(
                        tool: "connected",
                        durationMs: elapsedMs,
                        isError: false,
                        detail: clientLabel ?? "MCP client"
                    ))
                }
            } else {
                onClientConnected?(nil)
                let detail = (box.args["id"] as? String) ?? (box.args["bundle"] as? String) ?? (box.args["path"] as? String)
                onActivity?(StageActivityEvent(
                    tool: tool,
                    durationMs: elapsedMs,
                    isError: box.isError,
                    detail: detail
                ))
            }
            sendJSONLine(fd: fd, obj: box.result)
        }
    }

    private func sendJSONLine(fd: Int32, obj: [String: Any]) {
        guard var data = try? JSONSerialization.data(withJSONObject: obj) else { return }
        data.append(0x0A)
        _ = writeAll(fd: fd, data: data)
    }
}

// MARK: - Unix Domain Socket Client (Used by Stdio MCP Bridge)

public final class StageSocketClient: @unchecked Sendable {
    public let socketPath: String

    public init(socketPath: String) {
        self.socketPath = socketPath
    }

    public func isReachable() -> Bool {
        guard let fd = try? connectSocket() else { return false }
        Darwin.close(fd)
        return true
    }

    public func callTool(name: String, arguments: [String: Any]) throws -> [String: Any] {
        let fd = try connectSocket()
        defer { Darwin.close(fd) }

        let payload: [String: Any] = ["tool": name, "arguments": arguments]
        var reqData = try JSONSerialization.data(withJSONObject: payload)
        reqData.append(0x0A)
        guard writeAll(fd: fd, data: reqData) else {
            throw LamHostError.metalFailure("Failed writing to lam-stage socket \(socketPath)")
        }
        var buf = Data()
        guard let line = readLineData(fd: fd, buffer: &buf),
              let resp = try JSONSerialization.jsonObject(with: line) as? [String: Any] else {
            throw LamHostError.metalFailure("Connection closed while waiting for lam-stage response")
        }
        return resp
    }

    private func connectSocket() throws -> Int32 {
        let fd = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else {
            throw LamHostError.metalFailure("socket(AF_UNIX) failed: errno=\(errno)")
        }
        var (addr, len) = try makeSockAddrUn(socketPath)
        let res = withUnsafePointer(to: &addr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sa in
                Darwin.connect(fd, sa, len)
            }
        }
        guard res == 0 else {
            let err = errno
            Darwin.close(fd)
            throw LamHostError.notFound("Cannot connect to lam-stage at \(socketPath) (errno=\(err))")
        }
        return fd
    }
}
