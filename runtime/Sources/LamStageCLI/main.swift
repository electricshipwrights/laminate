import AppKit
import Foundation
import LamHostKit
import LamStageKit

func printUsage() {
    let msg = """
    Usage: lam-stage [gui | mcp] [options]

    Modes:
      gui (default)              Start the multi-window Metal stage daemon and listen for MCP clients
                                 on a user-only Unix socket. Each agent visualization opens in its own
                                 native macOS window that you can rearrange, tile, full-screen, or close.
      mcp                        Run the stdio MCP server (connects to the running GUI daemon,
                                 auto-launching it unless --headless is set).

    Options:
      --socket <path>            Unix domain socket path (default: $LAM_STAGE_SOCKET or ~/Library/Caches/lam-stage/stage.sock)
      --allow-root <dir>         Approve directory for file reads/writes (repeatable; defaults to cwd + /tmp + cache)
      --allow-all-files          Allow reading/writing any local file accessible to the current user
      --plugin <dir.lamplugin>   Pre-load a compiled .lamplugin bundle (repeatable)
      --lam-bin <path>           Path to `lam` compiler binary (auto-discovered or auto-built if omitted)
      --context <file-or-text>   Pre-load extra context into MCP instructions & session-context.md (repeatable)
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

var socketPath = defaultStageSocketPath()
var allowRoots: [String] = []
var allowAllFiles = false
var plugins: [String] = []
var lamBin: String? = nil
var contextRawArgs: [String] = []
var contextParts: [String] = []
var headless = false

var i = 0
while i < rawArgs.count {
    let a = rawArgs[i]
    switch a {
    case "--socket":
        i += 1; if i < rawArgs.count { socketPath = rawArgs[i] }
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
    case "--headless":
        headless = true
    case "-h", "--help":
        printUsage()
        exit(0)
    default:
        fputs("Unknown argument: \(a)\n", stderr)
        printUsage()
        exit(2)
    }
    i += 1
}

let stageCfg = StageConfig(
    allowRoots: allowRoots,
    allowAllFiles: allowAllFiles,
    pluginPaths: plugins,
    lamBinary: lamBin,
    socketPath: socketPath,
    extraContext: contextParts.isEmpty ? nil : contextParts.joined(separator: "\n\n"),
    guiEnabled: (mode != "mcp" && !headless)
)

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
        do {
            let controller = try StageController(config: stageCfg)
            let server = StageMCPServer(backend: InProcessStageBackend(controller: controller))
            serveStdio(server)
        } catch {
            fputs("lam-stage mcp --headless error: \(error)\n", stderr)
            exit(1)
        }
    } else {
        // Connect to running GUI daemon over Unix socket; auto-launch daemon if not running.
        var launchArgs = ["gui", "--socket", socketPath]
        for r in allowRoots { launchArgs += ["--allow-root", r] }
        if allowAllFiles { launchArgs.append("--allow-all-files") }
        for p in plugins { launchArgs += ["--plugin", p] }
        if let lb = lamBin { launchArgs += ["--lam-bin", lb] }
        for c in contextRawArgs { launchArgs += ["--context", c] }

        let client = StageSocketClient(socketPath: socketPath)
        let backend = SocketStageBackend(client: client, autoLaunchArgs: launchArgs)
        let server = StageMCPServer(backend: backend)
        serveStdio(server)
    }
} else {
    do {
        let controller = try StageController(config: stageCfg)
        let sockServer = StageSocketServer(socketPath: socketPath, controller: controller)
        try sockServer.start()
        fputs("[lam-stage] listening on \(socketPath)\n", stderr)

        let appDelegate = StageAppDelegate(viewManager: controller.views)
        withExtendedLifetime((appDelegate, sockServer, controller)) {
            appDelegate.runApp()
        }
        sockServer.stop()
    } catch {
        fputs("lam-stage gui error: \(error)\n", stderr)
        exit(1)
    }
}
