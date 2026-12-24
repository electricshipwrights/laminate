import Foundation
import LamHostKit

func printUsage() {
    let msg = """
    Usage: lam-app [options]
      --url <http://localhost:5173>   Load web UI from a dev server URL
      --web <dir>                     Serve static web UI from directory via lam-app://app/
      --plugin <dir.lamplugin>        Load compiled .lamplugin bundle (repeatable)
      --allow-root <dir>              Approve directory for buffer.loadFile (repeatable)
      --watch                         Watch .lamplugin dylibs and hot-reload on rebuild
      --title <text>                  Window title (default: "Laminate")
      --width <px>                    Initial window width (default: 1280)
      --height <px>                   Initial window height (default: 800)
      --headless                      Run WKWebView without creating a GUI window
    """
    fputs(msg + "\n", stderr)
}

var urlStr: String? = nil
var webDir: String? = nil
var plugins: [String] = []
var allowRoots: [String] = []
var watch = false
var headless = false
var title = "Laminate"
var width = 1280
var height = 800

let args = Array(CommandLine.arguments.dropFirst())
var i = 0
while i < args.count {
    let a = args[i]
    switch a {
    case "--url":
        i += 1; if i < args.count { urlStr = args[i] }
    case "--web":
        i += 1; if i < args.count { webDir = args[i] }
    case "--plugin":
        i += 1; if i < args.count { plugins.append(args[i]) }
    case "--allow-root":
        i += 1; if i < args.count { allowRoots.append(args[i]) }
    case "--title":
        i += 1; if i < args.count { title = args[i] }
    case "--width":
        i += 1; if i < args.count { width = Int(args[i]) ?? 1280 }
    case "--height":
        i += 1; if i < args.count { height = Int(args[i]) ?? 800 }
    case "--watch":
        watch = true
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

let source: LamWebSource
if let uStr = urlStr, let u = URL(string: uStr) {
    source = .url(u)
} else if let dir = webDir {
    source = .directory(dir)
} else {
    fputs("Error: specify either --url <url> or --web <dir>\n", stderr)
    printUsage()
    exit(2)
}

do {
    let cfg = LamHostConfig(
        title: title,
        width: width,
        height: height,
        webSource: source,
        pluginPaths: plugins,
        allowRoots: allowRoots,
        watchPlugins: watch,
        inspectable: true,
        headless: headless
    )
    let host = try await MainActor.run { try LamHostApp(config: cfg) }
    await MainActor.run { host.run() }
} catch {
    fputs("lam-app error: \(error)\n", stderr)
    exit(1)
}
