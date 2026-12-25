import AppKit
import Foundation
import LamHostKit
import LamStageKit

func printUsage() {
    let msg = """
    Usage: lam-stage [gui | mcp] [options]

    Modes:
      gui (default)              Open the native 4-pane Metal stage (+ collapsible SwiftTerm terminal)
                                 and listen for MCP clients on a user-only Unix socket.
      mcp                        Run the stdio MCP server (connects to the running GUI window,
                                 auto-launching it unless --headless is set).

    Options:
      --socket <path>            Unix domain socket path (default: $LAM_STAGE_SOCKET or ~/Library/Caches/lam-stage/stage.sock)
      --allow-root <dir>         Approve directory for file reads/writes (repeatable; defaults to cwd + /tmp + cache)
      --allow-all-files          Allow reading/writing any local file accessible to the current user
      --plugin <dir.lamplugin>   Pre-load a compiled .lamplugin bundle (repeatable)
      --lam-bin <path>           Path to `lam` compiler binary (auto-discovered or auto-built if omitted)
      --context <file-or-text>   Pre-load extra context into MCP instructions & $LAM_STAGE_CONTEXT_FILE (repeatable)
      --layout <mode>            Initial pane layout: 1, 2h, 2v, 1+2, 2x2 (default: 2x2)
      --title <text>             Window title (default: "Laminate Stage")
      --width <px>               Initial window width (default: 1500)
      --height <px>              Initial window height (default: 920)
      --no-terminal              Start with the embedded SwiftTerm pane hidden (toggle with Cmd+T)
      --cmd <command>            Command to run automatically inside the embedded terminal (e.g. "claude" or "agy")
      --headless                 (mcp mode) Run in-process headless Metal without launching a GUI window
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
var layoutMode: StageLayoutMode = .grid2x2
var title = "Laminate Stage"
var width = 1500
var height = 920
var showTerminal = true
var terminalCmd: String? = nil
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
    case "--layout":
        i += 1
        if i < rawArgs.count, let parsed = StageLayoutMode(rawValue: rawArgs[i]) {
            layoutMode = parsed
        }
    case "--title":
        i += 1; if i < rawArgs.count { title = rawArgs[i] }
    case "--width":
        i += 1; if i < rawArgs.count { width = Int(rawArgs[i]) ?? 1500 }
    case "--height":
        i += 1; if i < rawArgs.count { height = Int(rawArgs[i]) ?? 920 }
    case "--no-terminal":
        showTerminal = false
    case "--cmd":
        i += 1; if i < rawArgs.count { terminalCmd = rawArgs[i] }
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
    initialLayout: layoutMode,
    socketPath: socketPath,
    extraContext: contextParts.isEmpty ? nil : contextParts.joined(separator: "\n\n")
)

// Keep this file free of top-level `await`. It would make main async, so NSApplication.run() would
// execute inside a main-queue job, and that queue is not reentrant: SwiftTerm's output callbacks and
// every `Task { @MainActor }` would then never run, leaving the embedded terminal blank.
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
        // Connect to running GUI window over Unix socket; auto-launch GUI if not yet running.
        var launchArgs = ["gui", "--socket", socketPath, "--layout", layoutMode.rawValue, "--no-terminal"]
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

        let cwd = FileManager.default.currentDirectoryPath
        let winCtrl = StageWindowController(
            title: title,
            width: width,
            height: height,
            compositor: controller.compositor,
            socketPath: socketPath,
            workingDirectory: cwd,
            showTerminal: showTerminal,
            terminalCommand: terminalCmd,
            envInfo: controller.envInfo
        )
        // Keep winCtrl alive for the duration of NSApplication.run()
        withExtendedLifetime((winCtrl, sockServer)) {
            winCtrl.showAndRun()
        }
        sockServer.stop()
    } catch {
        fputs("lam-stage gui error: \(error)\n", stderr)
        exit(1)
    }
}
