import Darwin
import Foundation
import LamCore

/// Resolves the canonical filesystem path to the currently running executable,
/// handling invocations via `$PATH` where `CommandLine.arguments[0]` is a bare command name.
public func resolveCurrentExecutablePath() -> String {
    var size: UInt32 = 0
    _ = _NSGetExecutablePath(nil, &size)
    if size > 0 {
        var buf = [CChar](repeating: 0, count: Int(size))
        if _NSGetExecutablePath(&buf, &size) == 0 {
            let bytes = buf.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }
            let raw = String(decoding: bytes, as: UTF8.self)
            if !raw.isEmpty {
                return URL(fileURLWithPath: raw).resolvingSymlinksInPath().path
            }
        }
    }
    if let url = Bundle.main.executableURL {
        return url.resolvingSymlinksInPath().path
    }
    return URL(fileURLWithPath: CommandLine.arguments[0]).resolvingSymlinksInPath().path
}

/// Backend that executes MCP `tools/call` — either in-process (`StageController`) or over Unix socket (`StageSocketClient`).
public protocol StageMCPBackend: Sendable {
    func callTool(name: String, arguments: [String: Any]) async -> [String: Any]
    func mcpInstructions(clientName: String?) async -> String
    /// `resources/list`: the static resources plus a guide for each plugin loaded in the Stage.
    func guideResources() async -> [[String: Any]]
    /// `resources/read` for `studio://guides/*`: a loaded plugin's own `guide.md` when it ships one.
    func guideResourceText(uri: String) async -> String?
}

public extension StageMCPBackend {
    func mcpInstructions() async -> String {
        await mcpInstructions(clientName: nil)
    }

    // Without a live Stage to ask, only the built-in guides are known.
    func guideResources() async -> [[String: Any]] {
        StageSolverGuides.mcpResources()
    }

    func guideResourceText(uri: String) async -> String? {
        StageSolverGuides.readStaticResource(uri: uri)
    }
}

public final class InProcessStageBackend: StageMCPBackend {
    public let controller: StageController
    public init(controller: StageController) {
        self.controller = controller
    }
    public func callTool(name: String, arguments: [String: Any]) async -> [String: Any] {
        await controller.callTool(name: name, arguments: arguments).toDictionary()
    }
    public func mcpInstructions(clientName: String?) async -> String {
        controller.dynamicMcpInstructions()
    }
    public func guideResources() async -> [[String: Any]] {
        controller.guideResources()
    }
    public func guideResourceText(uri: String) async -> String? {
        controller.guideResourceText(uri: uri)
    }
}

public final class SocketStageBackend: StageMCPBackend, @unchecked Sendable {
    private let lock = NSLock()
    private var _client: StageSocketClient
    private let autoLaunchArgs: [String]?
    private let sessionsDir: URL
    private var clientName: String?

    public var client: StageSocketClient {
        lock.lock()
        defer { lock.unlock() }
        return _client
    }

    public init(
        client: StageSocketClient,
        autoLaunchArgs: [String]? = nil,
        sessionsDir: URL = StageSessionRegistry.defaultSessionsDir()
    ) {
        self._client = client
        self.autoLaunchArgs = autoLaunchArgs
        self.sessionsDir = sessionsDir
    }

    public func switchTarget(socketPath: String) {
        lock.lock()
        _client = StageSocketClient(socketPath: socketPath)
        lock.unlock()
    }

    private func setClientName(_ name: String) {
        lock.lock()
        self.clientName = name
        lock.unlock()
    }

    public func mcpInstructions(clientName: String?) async -> String {
        if let clientName, !clientName.isEmpty {
            setClientName(clientName)
        }
        let c = self.client
        if c.isReachable() {
            var helloArgs: [String: Any] = [:]
            if let name = clientName, !name.isEmpty { helloArgs["client"] = name }
            _ = try? c.callTool(name: "__hello__", arguments: helloArgs)
            if let resp = try? c.callTool(name: "__instructions__", arguments: [:]),
               let text = resp["instructions"] as? String {
                return text
            }
        }
        return StageController.mcpInstructions
    }

    // Guides are read from whichever Stage is already running. Listing or reading one never launches the GUI.
    public func guideResources() async -> [[String: Any]] {
        let c = self.client
        if c.isReachable(),
           let resp = try? c.callTool(name: StageSocketServer.guideResourcesCall, arguments: [:]),
           let list = resp["resources"] as? [[String: Any]] {
            return list
        }
        return StageSolverGuides.mcpResources()
    }

    public func guideResourceText(uri: String) async -> String? {
        let c = self.client
        if c.isReachable(),
           let resp = try? c.callTool(name: StageSocketServer.guideResourceReadCall, arguments: ["uri": uri]) {
            if let text = resp["text"] as? String { return text }
            if resp["found"] as? Bool == false { return nil }
        }
        return StageSolverGuides.readStaticResource(uri: uri)
    }

    public func callTool(name: String, arguments: [String: Any]) async -> [String: Any] {
        if name == "connect_stage" {
            return handleConnectStage(arguments)
        }
        var c = self.client
        if !c.isReachable() {
            // If default socket isn't running, check if a single live GUI session exists in the registry before auto-launching
            let active = StageSessionRegistry.listActive(sessionsDir: sessionsDir)
            if active.count == 1 {
                switchTarget(socketPath: active[0].socketPath)
                c = self.client
                _ = try? c.callTool(name: "__hello__", arguments: currentClientHelloArgs())
            } else if let launchArgs = autoLaunchArgs {
                do {
                    try await ensureDaemonRunning(launchArgs: launchArgs, target: c)
                    _ = try? c.callTool(name: "__hello__", arguments: currentClientHelloArgs())
                } catch {
                    return StageToolResult.error("Failed to auto-launch lam-stage GUI: \(error.localizedDescription)").toDictionary()
                }
            }
        }
        do {
            return try c.callTool(name: name, arguments: arguments)
        } catch {
            return StageToolResult.error(error.localizedDescription).toDictionary()
        }
    }

    private func currentClientHelloArgs() -> [String: Any] {
        lock.lock()
        let name = clientName
        lock.unlock()
        if let name, !name.isEmpty { return ["client": name] }
        return [:]
    }

    private func handleConnectStage(_ args: [String: Any]) -> [String: Any] {
        guard let rawCode = args["code"] as? String, !rawCode.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            let active = StageSessionRegistry.listActive(sessionsDir: sessionsDir)
            let codes = active.map { "\($0.code) (\($0.cwd))" }
            let hint = codes.isEmpty ? "No running lam-stage windows found." : "Active sessions: \(codes.joined(separator: ", "))"
            return StageToolResult.error("connect_stage requires 'code' (e.g. \"K7M-429\"). \(hint)").toDictionary()
        }
        let norm = StageSessionRegistry.normalizeCode(rawCode)
        guard let session = StageSessionRegistry.lookup(code: norm, sessionsDir: sessionsDir) else {
            let active = StageSessionRegistry.listActive(sessionsDir: sessionsDir)
            let codes = active.map(\.code)
            let hint = codes.isEmpty
                ? "No running lam-stage windows found — launch `lam-stage` first."
                : "Active codes: \(codes.joined(separator: ", "))."
            return StageToolResult.error("No active lam-stage session matches code '\(norm)'. \(hint)").toDictionary()
        }
        switchTarget(socketPath: session.socketPath)
        let c = self.client
        var helloArgs = currentClientHelloArgs()
        helloArgs["code"] = session.code
        let hello = (try? c.callTool(name: "__hello__", arguments: helloArgs)) ?? [:]
        let infoResp = try? c.callTool(name: "stage_info", arguments: [:])
        var payload: [String: Any] = [
            "connected": true,
            "code": session.code,
            "socketPath": session.socketPath,
            "cwd": session.cwd,
        ]
        if let gpu = hello["gpuName"] as? String { payload["gpuName"] = gpu }
        if let content = infoResp?["content"] as? [[String: Any]],
           let firstText = content.first?["text"] as? String,
           let parsed = try? JSONSerialization.jsonObject(with: Data(firstText.utf8)) {
            payload["stage"] = parsed
        }
        return StageToolResult.json(payload).toDictionary()
    }

    private func ensureDaemonRunning(launchArgs: [String], target: StageSocketClient) async throws {
        let exe = resolveCurrentExecutablePath()
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: exe)
        proc.arguments = launchArgs
        proc.standardInput = FileHandle.nullDevice
        proc.standardOutput = FileHandle.nullDevice
        proc.standardError = FileHandle.nullDevice
        try proc.run()

        // Wait up to 6 seconds for the GUI window's Unix socket to become reachable
        let deadline = Date().addingTimeInterval(6.0)
        while Date() < deadline {
            if target.isReachable() { return }
            try await Task.sleep(for: .milliseconds(100))
        }
        throw LamHostError.metalFailure("Timed out waiting for lam-stage socket \(target.socketPath)")
    }
}

/// Model Context Protocol (MCP) JSON-RPC 2.0 server over newline-delimited stdio.
/// stdout carries JSON-RPC frames exclusively; diagnostics go to stderr.
public final class StageMCPServer: @unchecked Sendable {
    public let backend: StageMCPBackend
    public let version: String

    public init(backend: StageMCPBackend, version: String = "0.1.0") {
        self.backend = backend
        self.version = version
    }

    /// Processes a single parsed JSON-RPC 2.0 request object and returns an optional response object
    /// (nil for JSON-RPC notifications that require no reply).
    public func handleMessage(_ msg: [String: Any]) async -> [String: Any]? {
        guard let method = msg["method"] as? String else {
            if let id = msg["id"] {
                return errorResponse(id: id, code: -32600, message: "Invalid Request: missing method")
            }
            return nil
        }
        let id = msg["id"]
        let params = msg["params"] as? [String: Any] ?? [:]

        switch method {
        case "initialize":
            let clientProto = (params["protocolVersion"] as? String) ?? "2024-11-05"
            let clientInfo = params["clientInfo"] as? [String: Any]
            let clientName = clientInfo?["name"] as? String
            let instructions = await backend.mcpInstructions(clientName: clientName)
            let res: [String: Any] = [
                "protocolVersion": clientProto,
                "capabilities": [
                    "tools": ["listChanged": false],
                    "resources": ["subscribe": false, "listChanged": false],
                    "prompts": ["listChanged": false],
                ],
                "serverInfo": [
                    "name": "lam-stage",
                    "version": version,
                ],
                "instructions": instructions,
            ]
            return id.map { okResponse(id: $0, result: res) }

        case "notifications/initialized", "notifications/cancelled":
            return nil

        case "ping":
            return id.map { okResponse(id: $0, result: [:]) }

        case "tools/list":
            let res: [String: Any] = ["tools": StageController.toolDefinitions()]
            return id.map { okResponse(id: $0, result: res) }

        case "tools/call":
            guard let id else { return nil }
            guard let toolName = params["name"] as? String else {
                return errorResponse(id: id, code: -32602, message: "tools/call requires 'name'")
            }
            let toolArgs = params["arguments"] as? [String: Any] ?? [:]
            let result = await backend.callTool(name: toolName, arguments: toolArgs)
            return okResponse(id: id, result: result)

        case "resources/list":
            guard let id else { return nil }
            return okResponse(id: id, result: ["resources": await backend.guideResources()])

        case "resources/read":
            guard let id else { return nil }
            guard let uri = params["uri"] as? String, !uri.isEmpty else {
                return errorResponse(id: id, code: -32602, message: "resources/read requires 'uri'")
            }
            if uri == "studio://session/context" {
                let text = await backend.mcpInstructions(clientName: nil)
                return okResponse(id: id, result: [
                    "contents": [[
                        "uri": uri,
                        "mimeType": "text/markdown",
                        "text": text,
                    ]],
                ])
            }
            if let text = await backend.guideResourceText(uri: uri) {
                return okResponse(id: id, result: [
                    "contents": [[
                        "uri": uri,
                        "mimeType": "text/markdown",
                        "text": text,
                    ]],
                ])
            }
            return errorResponse(id: id, code: -32002, message: "Resource not found: \(uri)")

        case "prompts/list":
            return id.map { okResponse(id: $0, result: ["prompts": StageSolverGuides.mcpPrompts()]) }

        case "prompts/get":
            guard let id else { return nil }
            guard let promptName = params["name"] as? String, !promptName.isEmpty else {
                return errorResponse(id: id, code: -32602, message: "prompts/get requires 'name'")
            }
            let promptArgs = params["arguments"] as? [String: Any] ?? [:]
            switch StageSolverGuides.renderPrompt(name: promptName, arguments: promptArgs) {
            case .ok(let description, let text):
                return okResponse(id: id, result: [
                    "description": description,
                    "messages": [[
                        "role": "user",
                        "content": [
                            "type": "text",
                            "text": text,
                        ],
                    ]],
                ])
            case .missingArguments(let p, let missing):
                return errorResponse(id: id, code: -32602, message: "Prompt '\(p)' missing required argument(s): \(missing.joined(separator: ", "))")
            case .unknownPrompt(let p):
                return errorResponse(id: id, code: -32602, message: "Unknown prompt: \(p)")
            }

        default:
            return id.map { errorResponse(id: $0, code: -32601, message: "Method not found: \(method)") }
        }
    }

    /// Runs the blocking stdio JSON-RPC loop until EOF on stdin.
    public func runStdio() async {
        let stdinHandle = FileHandle.standardInput
        let stdoutHandle = FileHandle.standardOutput
        var buffer = Data()

        while true {
            let chunk = stdinHandle.availableData
            if chunk.isEmpty { break }
            buffer.append(chunk)

            while let nl = buffer.firstIndex(of: 0x0A) {
                let lineData = Data(buffer.prefix(upTo: nl))
                buffer.removeSubrange(buffer.startIndex...nl)
                let trimmed = lineData.filter { $0 != 0x0D }
                if trimmed.isEmpty { continue }

                guard let obj = try? JSONSerialization.jsonObject(with: trimmed) as? [String: Any] else {
                    writeJSONLine(stdoutHandle, errorResponse(id: NSNull(), code: -32700, message: "Parse error"))
                    continue
                }
                if let reply = await handleMessage(obj) {
                    writeJSONLine(stdoutHandle, reply)
                }
            }
        }
    }

    private func okResponse(id: Any, result: [String: Any]) -> [String: Any] {
        ["jsonrpc": "2.0", "id": id, "result": result]
    }

    private func errorResponse(id: Any, code: Int, message: String) -> [String: Any] {
        [
            "jsonrpc": "2.0",
            "id": id,
            "error": ["code": code, "message": message],
        ]
    }

    private func writeJSONLine(_ handle: FileHandle, _ obj: [String: Any]) {
        guard var data = try? JSONSerialization.data(withJSONObject: obj) else { return }
        data.append(0x0A)
        try? handle.write(contentsOf: data)
    }
}
