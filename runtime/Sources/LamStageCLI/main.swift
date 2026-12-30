import AppKit
import Foundation
import LamCore
import LamStageKit

func printUsage() {
    let msg = """
    Usage: lam-stage [gui] [options]

    Launches the Lam Studio viewer (`lamx view` backend) and listens on a user-only Unix domain socket.
    Each visualization sent by `lamx view` opens in its own native Metal macOS window.

    Options:
      --socket <path>            Unix domain socket path (default: $LAM_STAGE_SOCKET or ~/Library/Caches/lam-stage/stage.sock)
      --allow-root <dir>         Approve directory for file reads/writes (repeatable; defaults to cwd + /tmp + cache)
      --allow-all-files          Allow reading/writing any local file accessible to the current user
      --plugin <dir.lamp>        Pre-load a compiled .lamp viewer bundle such as sdf_raymarch.lamp (repeatable)
      --background               Open the Hub window without stealing keyboard focus
      --headless                 Listen on the Unix socket without creating GUI windows (for automated tests)
      -h, --help                 Show this help
    """
    fputs(msg + "\n", stderr)
}

var rawArgs = Array(CommandLine.arguments.dropFirst())
if rawArgs.first == "gui" {
    rawArgs.removeFirst()
}

var explicitSocketPath: String? = nil
var allowRoots: [String] = []
var allowAllFiles = false
var plugins: [String] = []
var startInBackground = false
var headless = false

var i = 0
while i < rawArgs.count {
    let a = rawArgs[i]
    switch a {
    case "--socket":
        i += 1; if i < rawArgs.count { explicitSocketPath = rawArgs[i] }
    case "--allow-root":
        i += 1; if i < rawArgs.count { allowRoots.append(rawArgs[i]) }
    case "--allow-all-files":
        allowAllFiles = true
    case "--plugin":
        i += 1; if i < rawArgs.count { plugins.append(rawArgs[i]) }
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
        if !headless && (a.hasPrefix("-NS") || a.hasPrefix("-Apple")) {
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

let sessionCode = StageSessionRegistry.generateCode()
// Ignore SIGPIPE so a client disconnecting mid-render never terminates lam-stage.
signal(SIGPIPE, SIG_IGN)
let socketPath: String
if let explicit = explicitSocketPath {
    socketPath = explicit
} else {
    let def = defaultStageSocketPath()
    socketPath = StageSocketClient(socketPath: def).isReachable() ? sessionStageSocketPath(code: sessionCode) : def
}

// When launched as a desktop app (e.g. `open -a "Lam Studio"`) with no explicit `--allow-root`,
// allow local files from any directory readable by the current user (the Unix socket is chmod 0600).
let effectiveAllowAllFiles = allowAllFiles || (!headless && allowRoots.isEmpty)

let stageCfg = StageConfig(
    allowRoots: allowRoots,
    allowAllFiles: effectiveAllowAllFiles,
    pluginPaths: plugins,
    socketPath: socketPath,
    guiEnabled: !headless
)

if headless {
    do {
        let controller = try StageController(config: stageCfg)
        let sockServer = StageSocketServer(socketPath: socketPath, controller: controller, sessionCode: sessionCode)
        try sockServer.start()
        fputs("[lam-stage] headless socket: \(socketPath)\n", stderr)
        fflush(stderr)

        signal(SIGTERM, SIG_IGN)
        signal(SIGINT, SIG_IGN)
        let termSrc = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
        let intSrc = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
        let shutdown: () -> Void = {
            sockServer.stop()
            exit(0)
        }
        termSrc.setEventHandler(handler: shutdown)
        intSrc.setEventHandler(handler: shutdown)
        termSrc.resume()
        intSrc.resume()

        withExtendedLifetime((controller, sockServer, termSrc, intSrc)) {
            dispatchMain()
        }
    } catch {
        fputs("lam-stage --headless error: \(error)\n", stderr)
        exit(1)
    }
} else {
    do {
        let controller = try StageController(config: stageCfg)
        let sockServer = StageSocketServer(socketPath: socketPath, controller: controller, sessionCode: sessionCode)

        let hubController = StageHubWindowController(
            controller: controller,
            sessionCode: sessionCode,
            socketPath: socketPath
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

        try sockServer.start()
        _ = try? StageSessionRegistry.register(code: sessionCode, socketPath: socketPath)
        fputs("[lam-stage] code: \(sessionCode)  socket: \(socketPath)\n", stderr)

        let cleanup: () -> Void = {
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
