import AppKit
import CLamABI
import Foundation
import Metal
import WebKit

public enum LamWebSource: Sendable {
    case url(URL)
    case directory(String)
}

public struct LamHostConfig: Sendable {
    public var title: String
    public var width: Int
    public var height: Int
    public var webSource: LamWebSource
    public var pluginPaths: [String]
    public var allowRoots: [String]
    public var watchPlugins: Bool
    public var inspectable: Bool
    public var headless: Bool

    public init(
        title: String = "Laminate",
        width: Int = 1280,
        height: Int = 800,
        webSource: LamWebSource,
        pluginPaths: [String] = [],
        allowRoots: [String] = [],
        watchPlugins: Bool = false,
        inspectable: Bool = true,
        headless: Bool = false
    ) {
        self.title = title
        self.width = width
        self.height = height
        self.webSource = webSource
        self.pluginPaths = pluginPaths
        self.allowRoots = allowRoots
        self.watchPlugins = watchPlugins
        self.inspectable = inspectable
        self.headless = headless
    }
}

/// Reusable macOS host shell powering both `lam-app` (dev runner) and standalone `.app` bundles.
@MainActor
public final class LamHostApp: NSObject, NSApplicationDelegate {
    public let config: LamHostConfig
    public let device: MTLDevice
    public let commandQueue: MTLCommandQueue
    public let loader: LamPluginLoader
    public let buffers: LamBufferTable
    public let executor: LamExecutor
    public let snapshots: LamSnapshotStore
    public let compositor: LamCompositor
    public let policy: LamSecurityPolicy
    public let bridge: LamRPCBridge
    public let dataSchemeHandler: LamDataSchemeHandler
    public var appSchemeHandler: LamAppSchemeHandler?

    public private(set) var window: NSWindow?
    public private(set) var metalHostView: LamMetalHostView?
    public private(set) var webView: WKWebView?
    private var watchTimer: DispatchSourceTimer?
    private var pluginMtimes: [String: Date] = [:]

    public init(config: LamHostConfig) throws {
        guard let dev = MTLCreateSystemDefaultDevice(),
              let queue = dev.makeCommandQueue() else {
            throw LamHostError.metalFailure("MTLCreateSystemDefaultDevice failed")
        }
        self.config = config
        self.device = dev
        self.commandQueue = queue
        self.loader = LamPluginLoader(device: dev)
        self.buffers = LamBufferTable(device: dev, allowRoots: config.allowRoots)
        self.executor = try LamExecutor(device: dev, commandQueue: queue, loader: loader, buffers: buffers)
        self.snapshots = LamSnapshotStore()
        self.compositor = try LamCompositor(device: dev, commandQueue: queue, loader: loader, buffers: buffers, snapshots: snapshots)

        let origin: String
        switch config.webSource {
        case .url(let u):
            origin = LamSecurityPolicy.normalizeOrigin(u.absoluteString)
        case .directory:
            origin = "lam-app://app"
        }
        self.policy = LamSecurityPolicy(allowedOrigin: origin)
        self.dataSchemeHandler = LamDataSchemeHandler(policy: policy, buffers: buffers, snapshots: snapshots)
        self.bridge = LamRPCBridge(policy: policy, executor: executor, buffers: buffers, loader: loader, compositor: compositor)
        super.init()

        for p in config.pluginPaths {
            try loader.loadPlugin(directory: p)
            pluginMtimes[p] = Self.dylibModDate(p)
        }
    }

    public func registerStaticBundle(descriptor: UnsafePointer<LamBundleDesc>, metalSource: String) throws {
        try loader.registerStaticBundle(descriptor: descriptor, metalSource: metalSource)
    }

    private static func dylibModDate(_ pluginDir: String) -> Date? {
        let p = URL(fileURLWithPath: pluginDir).appendingPathComponent("libkernels.dylib").path
        return (try? FileManager.default.attributesOfItem(atPath: p)[.modificationDate]) as? Date
    }

    public func startWebView() {
        let wkCfg = WKWebViewConfiguration()
        wkCfg.setURLSchemeHandler(dataSchemeHandler, forURLScheme: "lam-data")
        if case .directory(let dir) = config.webSource {
            let appHandler = LamAppSchemeHandler(rootDirectory: dir)
            self.appSchemeHandler = appHandler
            wkCfg.setURLSchemeHandler(appHandler, forURLScheme: "lam-app")
        }
        wkCfg.userContentController.addUserScript(bridge.bootstrapUserScript())
        wkCfg.userContentController.addScriptMessageHandler(bridge, contentWorld: .page, name: "lam")

        let rect = NSRect(x: 100, y: 100, width: config.width, height: config.height)
        let wv = WKWebView(frame: NSRect(origin: .zero, size: rect.size), configuration: wkCfg)
        wv.setValue(false, forKey: "drawsBackground")
        wv.isInspectable = config.inspectable
        wv.navigationDelegate = bridge
        self.webView = wv
        bridge.webView = wv

        if !config.headless {
            let win = NSWindow(
                contentRect: rect,
                styleMask: [.titled, .closable, .resizable, .miniaturizable],
                backing: .buffered,
                defer: false
            )
            win.title = config.title
            win.isOpaque = false
            win.backgroundColor = .clear
            let container = NSView(frame: NSRect(origin: .zero, size: rect.size))
            container.autoresizingMask = [.width, .height]

            let mv = LamMetalHostView(frame: container.bounds, compositor: compositor)
            mv.autoresizingMask = [.width, .height]
            container.addSubview(mv)
            self.metalHostView = mv

            wv.autoresizingMask = [.width, .height]
            container.addSubview(wv)

            win.contentView = container
            win.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
            self.window = win

            mv.layout()
            mv.startDisplayLink()
        }

        let startURL: URL
        switch config.webSource {
        case .url(let u): startURL = u
        case .directory: startURL = URL(string: "lam-app://app/index.html")!
        }
        wv.load(URLRequest(url: startURL))

        if config.watchPlugins && !config.pluginPaths.isEmpty {
            startPluginWatcher()
        }
    }

    private func startPluginWatcher() {
        let timer = DispatchSource.makeTimerSource(queue: .main)
        timer.schedule(deadline: .now() + 0.5, repeating: 0.5)
        timer.setEventHandler { [weak self] in
            guard let self = self else { return }
            for p in self.config.pluginPaths {
                guard let mtime = Self.dylibModDate(p) else { continue }
                if self.pluginMtimes[p] != mtime {
                    self.pluginMtimes[p] = mtime
                    do {
                        let reloaded = try self.loader.loadPlugin(directory: p)
                        self.bridge.emitEvent(name: "lam:plugin-reloaded", detail: ["bundle": reloaded.name])
                    } catch {
                        fputs("[lam-app] plugin reload failed for \(p): \(error)\n", stderr)
                    }
                }
            }
        }
        timer.resume()
        self.watchTimer = timer
    }

    public func applicationDidFinishLaunching(_ notification: Notification) {
        startWebView()
    }

    public func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }

    public func run() {
        if config.headless {
            startWebView()
            RunLoop.main.run()
        } else {
            let app = NSApplication.shared
            app.setActivationPolicy(.regular)
            app.delegate = self
            app.run()
        }
    }
}
