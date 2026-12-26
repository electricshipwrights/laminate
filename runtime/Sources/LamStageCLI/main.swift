import AppKit
import Foundation
import LamCore
import LamStageKit

func printUsage() {
    let msg = """
    Usage: lam-stage [gui | mcp] [options]

    Modes:
      gui (default)              Open the Laminate Stage Hub window (pairing code, MCP setup, open views,
                                 live activity) and listen for MCP clients on a user-only Unix socket.
                                 Each agent visualization opens in its own native macOS window.
      mcp                        Run the stdio MCP server (connects to the running Stage Hub, or pairs
                                 via --code / `connect_stage`, auto-launching the Hub unless --headless).

    Options:
      --socket <path>            Unix domain socket path (default: $LAM_STAGE_SOCKET or ~/Library/Caches/lam-stage/stage.sock)
      --code <XXX-XXX>           (mcp mode) Connect directly to the running Stage Hub showing this pairing code
      --allow-root <dir>         Approve directory for file reads/writes (repeatable; defaults to cwd + /tmp + cache)
      --allow-all-files          Allow reading/writing any local file accessible to the current user
      --plugin <dir.lamp>        Pre-load a compiled .lamp plugin bundle (repeatable)
      --lam-bin <path>           Path to `lam` compiler binary (auto-discovered or auto-built if omitted)
      --context <file-or-text>   Pre-load extra context into MCP instructions & session-context.md (repeatable)
      --background               (gui mode) Open the Stage Hub window without stealing keyboard focus
      --headless                 (mcp mode) Run in-process headless Metal without launching any GUI windows
      -h, --help                 Show this help
    """
    fputs(msg + "\n", stderr)
}

var mode = "gui"
var rawArgs = Array(CommandLine.arguments.dropFirst())
if let first = rawArgs.first, (first == "gui" || first == "mcp") {
    mode = first
    rawArgs.removeFirst()
}

var explicitSocketPath: String? = nil
var targetCode: String? = nil
var allowRoots: [String] = []
var allowAllFiles = false
var plugins: [String] = []
var lamBin: String? = nil
var contextRawArgs: [String] = []
var contextParts: [String] = []
var startInBackground = false
var headless = false

var i = 0
while i < rawArgs.count {
    let a = rawArgs[i]
    switch a {
    case "--socket":
        i += 1; if i < rawArgs.count { explicitSocketPath = rawArgs[i] }
    case "--code":
        i += 1; if i < rawArgs.count { targetCode = rawArgs[i] }
    case "--allow-root":
        i += 1; if i < rawArgs.count { allowRoots.append(rawArgs[i]) }
    case "--allow-all-files":
        allowAllFiles = true
    case "--plugin":
        i += 1; if i < rawArgs.count { plugins.append(rawArgs[i]) }
    case "--lam-bin":
        i += 1; if i < rawArgs.count { lamBin = rawArgs[i] }
    case "--context":
        i += 1
        if i < rawArgs.count {
            let val = rawArgs[i]
            contextRawArgs.append(val)
            if FileManager.default.fileExists(atPath: val),
               let content = try? String(contentsOfFile: val, encoding: .utf8) {
                contextParts.append(content)
            } else {
                contextParts.append(val)
            }
        }
    case "--background":
        startInBackground = true
    case "--headless":
        headless = true
    case "-h", "--help":
        printUsage()
        exit(0)
    default:
        // macOS LaunchServices passes -psn_0_... and Cocoa -NS* / -Apple* arguments when launching a .app bundle.
        if a.hasPrefix("-psn_") {
            break
        }
        if mode == "gui" && (a.hasPrefix("-NS") || a.hasPrefix("-Apple")) {
            if i + 1 < rawArgs.count && !rawArgs[i + 1].hasPrefix("-") {
                i += 1
            }
            break
        }
        fputs("Unknown argument: \(a)\n", stderr)
        printUsage()
        exit(2)
    }
    i += 1
}

// Keep this file free of top-level `await` so `NSApplication.run()` runs directly on the main thread
// without blocking main-queue GCD/MainActor deliveries.
func serveStdio(_ server: StageMCPServer) -> Never {
    Task {
        await server.runStdio()
        exit(0)
    }
    dispatchMain()
}

if mode == "mcp" {
    if headless {
        let socketPath = explicitSocketPath ?? defaultStageSocketPath()
        let stageCfg = StageConfig(
            allowRoots: allowRoots,
            allowAllFiles: allowAllFiles,
            pluginPaths: plugins,
            lamBinary: lamBin,
            socketPath: socketPath,
            extraContext: contextParts.isEmpty ? nil : contextParts.joined(separator: "\n\n"),
            guiEnabled: false
        )
        do {
            let controller = try StageController(config: stageCfg)
            let server = StageMCPServer(backend: InProcessStageBackend(controller: controller))
            serveStdio(server)
        } catch {
            fputs("lam-stage mcp --headless error: \(error)\n", stderr)
            exit(1)
        }
    } else {
        var resolvedSocket = explicitSocketPath ?? defaultStageSocketPath()
        if let code = targetCode, !code.isEmpty {
            if let session = StageSessionRegistry.lookup(code: code) {
                resolvedSocket = session.socketPath
            } else {
                fputs("lam-stage mcp: warning: no active session found for code '\(StageSessionRegistry.normalizeCode(code))'\n", stderr)
            }
        }

        // Auto-launch GUI Hub in the background (without stealing terminal focus) if no Stage is running.
        var launchArgs = ["gui", "--socket", resolvedSocket, "--background"]
        for r in allowRoots { launchArgs += ["--allow-root", r] }
        if allowAllFiles { launchArgs.append("--allow-all-files") }
        for p in plugins { launchArgs += ["--plugin", p] }
        if let lb = lamBin { launchArgs += ["--lam-bin", lb] }
        for c in contextRawArgs { launchArgs += ["--context", c] }

        let client = StageSocketClient(socketPath: resolvedSocket)
        let backend = SocketStageBackend(client: client, autoLaunchArgs: launchArgs)
        let server = StageMCPServer(backend: backend)
        serveStdio(server)
    }
} else {
    let sessionCode = StageSessionRegistry.generateCode()
    let socketPath: String
    if let explicit = explicitSocketPath {
        socketPath = explicit
    } else {
        let def = defaultStageSocketPath()
        // If another lam-stage instance is already listening on the default socket, give this window its own socket so both can coexist by pairing code.
        socketPath = StageSocketClient(socketPath: def).isReachable() ? sessionStageSocketPath(code: sessionCode) : def
    }

    let stageCfg = StageConfig(
        allowRoots: allowRoots,
        allowAllFiles: allowAllFiles,
        pluginPaths: plugins,
        lamBinary: lamBin,
        socketPath: socketPath,
        extraContext: contextParts.isEmpty ? nil : contextParts.joined(separator: "\n\n"),
        guiEnabled: true
    )

    do {
        let controller = try StageController(config: stageCfg)
        let sockServer = StageSocketServer(socketPath: socketPath, controller: controller, sessionCode: sessionCode)

        let exePath = resolveCurrentExecutablePath()
        let hubController = StageHubWindowController(
            controller: controller,
            sessionCode: sessionCode,
            socketPath: socketPath,
            executablePath: exePath,
            allowRootsForSnippet: allowRoots,
            allowAllFiles: allowAllFiles
        )
        sockServer.onClientConnected = { label in
            Task { @MainActor in
                hubController.recordClientConnected(label: label)
            }
        }
        sockServer.onActivity = { event in
            Task { @MainActor in
                hubController.recordActivity(event)
            }
        }

        // Start listening and register the session only after all Hub callbacks are wired.
        try sockServer.start()
        _ = try? StageSessionRegistry.register(code: sessionCode, socketPath: socketPath)
        fputs("[lam-stage] code: \(sessionCode)  socket: \(socketPath)\n", stderr)

        let cleanup: () -> Void = {
            controller.watcher.stop()
            StageSessionRegistry.unregister(code: sessionCode)
            sockServer.stop()
        }

        let appDelegate = StageAppDelegate(
            viewManager: controller.views,
            hubController: hubController,
            startInBackground: startInBackground,
            onWillTerminate: cleanup
        )
        withExtendedLifetime((appDelegate, hubController, sockServer, controller)) {
            appDelegate.runApp()
        }
        cleanup()
    } catch {
        StageSessionRegistry.unregister(code: sessionCode)
        fputs("lam-stage gui error: \(error)\n", stderr)
        exit(1)
    }
}
