import Darwin
import Foundation
import LamHostKit

/// Default user-only Unix domain socket path (`chmod 0600`).
public func defaultStageSocketPath() -> String {
    if let env = ProcessInfo.processInfo.environment["LAM_STAGE_SOCKET"], !env.isEmpty {
        return env
    }
    let base = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
        ?? URL(fileURLWithPath: "/tmp")
    let dir = base.appendingPathComponent("lam-stage", isDirectory: true)
    let candidate = dir.appendingPathComponent("stage.sock").path
    if candidate.utf8.count <= 96 {
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return candidate
    }
    return "/tmp/lam-stage-\(Darwin.getuid()).sock"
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

private func readLineData(fd: Int32, buffer: inout Data) -> Data? {
    var chunk = [UInt8](repeating: 0, count: 8192)
    while true {
        if let nl = buffer.firstIndex(of: 0x0A) {
            let line = buffer.prefix(upTo: nl)
            buffer.removeSubrange(buffer.startIndex...nl)
            return Data(line)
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
        buffer.append(contentsOf: chunk[0..<n])
    }
}

// MARK: - Unix Domain Socket Server (Hosted Inside `lam-stage` GUI)

public final class StageSocketServer: @unchecked Sendable {
    public let socketPath: String
    public let controller: StageController
    private var listenFd: Int32 = -1
    private let acceptQueue = DispatchQueue(label: "lam.stage.socket.accept", qos: .userInitiated)
    private var stopped = false

    public init(socketPath: String, controller: StageController) {
        self.socketPath = socketPath
        self.controller = controller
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
        let bindRes = withUnsafePointer(to: &addr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sa in
                Darwin.bind(fd, sa, len)
            }
        }
        guard bindRes == 0 else {
            let err = errno
            Darwin.close(fd)
            throw LamHostError.metalFailure("bind(\(socketPath)) failed: errno=\(err)")
        }
        // Restrict socket strictly to current user
        _ = Darwin.chmod(socketPath, 0o600)
        guard Darwin.listen(fd, 16) == 0 else {
            let err = errno
            Darwin.close(fd)
            throw LamHostError.metalFailure("listen(\(socketPath)) failed: errno=\(err)")
        }
        self.listenFd = fd

        acceptQueue.async { [weak self] in
            self?.acceptLoop()
        }
    }

    public func stop() {
        stopped = true
        if listenFd >= 0 {
            Darwin.close(listenFd)
            listenFd = -1
        }
        Darwin.unlink(socketPath)
    }

    private func acceptLoop() {
        while !stopped && listenFd >= 0 {
            let clientFd = Darwin.accept(listenFd, nil, nil)
            if clientFd < 0 {
                if errno == EINTR { continue }
                break
            }
            DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                self?.handleClient(fd: clientFd)
            }
        }
    }

    private final class CallBox: @unchecked Sendable {
        let args: [String: Any]
        var result: [String: Any] = [:]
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
            Task {
                if tool == "__instructions__" {
                    box.result = ["instructions": ctrl.dynamicMcpInstructions()]
                } else {
                    let res = await ctrl.callTool(name: tool, arguments: box.args)
                    box.result = res.toDictionary()
                }
                sem.signal()
            }
            sem.wait()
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
