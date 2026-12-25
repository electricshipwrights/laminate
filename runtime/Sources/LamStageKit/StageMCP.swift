import Foundation
import LamHostKit

/// Backend that executes MCP `tools/call` — either in-process (`StageController`) or over Unix socket (`StageSocketClient`).
public protocol StageMCPBackend: Sendable {
    func callTool(name: String, arguments: [String: Any]) async -> [String: Any]
    func mcpInstructions() async -> String
}

public final class InProcessStageBackend: StageMCPBackend {
    public let controller: StageController
    public init(controller: StageController) {
        self.controller = controller
    }
    public func callTool(name: String, arguments: [String: Any]) async -> [String: Any] {
        await controller.callTool(name: name, arguments: arguments).toDictionary()
    }
    public func mcpInstructions() async -> String {
        controller.dynamicMcpInstructions()
    }
}

public final class SocketStageBackend: StageMCPBackend {
    public let client: StageSocketClient
    private let autoLaunchArgs: [String]?

    public init(client: StageSocketClient, autoLaunchArgs: [String]? = nil) {
        self.client = client
        self.autoLaunchArgs = autoLaunchArgs
    }

    public func mcpInstructions() async -> String {
        if client.isReachable(),
           let resp = try? client.callTool(name: "__instructions__", arguments: [:]),
           let text = resp["instructions"] as? String {
            return text
        }
        return StageController.mcpInstructions
    }

    public func callTool(name: String, arguments: [String: Any]) async -> [String: Any] {
        if !client.isReachable(), let launchArgs = autoLaunchArgs {
            do {
                try ensureDaemonRunning(launchArgs: launchArgs)
            } catch {
                return StageToolResult.error("Failed to auto-launch lam-stage GUI: \(error.localizedDescription)").toDictionary()
            }
        }
        do {
            return try client.callTool(name: name, arguments: arguments)
        } catch {
            return StageToolResult.error(error.localizedDescription).toDictionary()
        }
    }

    private func ensureDaemonRunning(launchArgs: [String]) throws {
        let exe = CommandLine.arguments[0]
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
            if client.isReachable() { return }
            Thread.sleep(forTimeInterval: 0.1)
        }
        throw LamHostError.metalFailure("Timed out waiting for lam-stage socket \(client.socketPath)")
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
            let instructions = await backend.mcpInstructions()
            let res: [String: Any] = [
                "protocolVersion": clientProto,
                "capabilities": [
                    "tools": ["listChanged": false],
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
            return id.map { okResponse(id: $0, result: ["resources": []]) }

        case "prompts/list":
            return id.map { okResponse(id: $0, result: ["prompts": []]) }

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
