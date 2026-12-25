import AppKit
import Foundation
import Metal
import QuartzCore
import SwiftTerm
import simd

// MARK: - Interactive 4-Pane Metal View

@MainActor
public final class StageMetalView: NSView {
    public let metalLayer: CAMetalLayer
    public let compositor: StageCompositor
    private var displayLink: CADisplayLink?
    private var trackingArea: NSTrackingArea?

    private enum DragAction {
        case none
        case orbit(pane: Int)
        case pan(pane: Int)
        case splitX
        case splitY
        case splitBoth
    }

    private var dragAction: DragAction = .none
    private var lastPoint: NSPoint = .zero
    private var activePane: Int = 0
    private var wheelEndTimer: Timer?

    public init(frame: NSRect, compositor: StageCompositor) {
        self.compositor = compositor
        self.metalLayer = CAMetalLayer()
        super.init(frame: frame)
        wantsLayer = true
        metalLayer.device = compositor.device
        metalLayer.pixelFormat = .bgra8Unorm
        metalLayer.framebufferOnly = true
        metalLayer.displaySyncEnabled = true
        metalLayer.isOpaque = true
        layer = metalLayer
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) not supported") }

    public override var acceptsFirstResponder: Bool { true }

    public override func updateTrackingAreas() {
        super.updateTrackingAreas()
        if let ta = trackingArea { removeTrackingArea(ta) }
        let ta = NSTrackingArea(
            rect: bounds,
            options: [.activeAlways, .mouseMoved, .mouseEnteredAndExited, .inVisibleRect],
            owner: self,
            userInfo: nil
        )
        addTrackingArea(ta)
        trackingArea = ta
    }

    public override func layout() {
        super.layout()
        let scale = window?.backingScaleFactor ?? 2.0
        metalLayer.frame = bounds
        metalLayer.contentsScale = scale
        let newSize = CGSize(
            width: max(1, bounds.width * scale),
            height: max(1, bounds.height * scale)
        )
        if metalLayer.drawableSize != newSize {
            metalLayer.drawableSize = newSize
            compositor.markNeedsComposite()
        }
    }

    public func startDisplayLink() {
        guard displayLink == nil else { return }
        let dl = self.displayLink(target: self, selector: #selector(onTick(_:)))
        dl.add(to: .main, forMode: .common)
        self.displayLink = dl
    }

    public func stopDisplayLink() {
        displayLink?.invalidate()
        displayLink = nil
    }

    @objc private func onTick(_ sender: CADisplayLink) {
        let scale = Double(window?.backingScaleFactor ?? 2.0)
        compositor.tick(layer: metalLayer, scale: scale)
    }

    // MARK: - Hit-Testing & Pointer Controls

    private func normalizedTopLeft(_ event: NSEvent) -> (u: Double, v: Double, pt: NSPoint) {
        let pt = convert(event.locationInWindow, from: nil)
        let u = Double(pt.x / max(1, bounds.width))
        let v = 1.0 - Double(pt.y / max(1, bounds.height))
        return (u, v, pt)
    }

    private func hitSplitter(u: Double, v: Double) -> DragAction {
        let (mode, sx, sy, _) = compositor.currentLayout()
        let tolX = 6.0 / max(1.0, Double(bounds.width))
        let tolY = 6.0 / max(1.0, Double(bounds.height))
        let nearX: Bool
        let nearY: Bool
        switch mode {
        case .single:
            nearX = false; nearY = false
        case .twoHorizontal:
            nearX = abs(u - sx) <= tolX; nearY = false
        case .twoVertical:
            nearX = false; nearY = abs(v - sy) <= tolY
        case .onePlusTwo:
            nearX = abs(u - sx) <= tolX
            nearY = u > sx && abs(v - sy) <= tolY
        case .grid2x2:
            nearX = abs(u - sx) <= tolX
            nearY = abs(v - sy) <= tolY
        }
        if nearX && nearY { return .splitBoth }
        if nearX { return .splitX }
        if nearY { return .splitY }
        return .none
    }

    private func paneAt(u: Double, v: Double) -> (pane: Int, localNdc: SIMD2<Float>)? {
        for r in compositor.visiblePaneRects() {
            if u >= r.x && u <= r.x + r.w && v >= r.y && v <= r.y + r.h {
                let lx = Float(((u - r.x) / max(1e-6, r.w)) * 2.0 - 1.0)
                let ly = Float(1.0 - ((v - r.y) / max(1e-6, r.h)) * 2.0)
                return (r.paneIndex, SIMD2<Float>(lx, ly))
            }
        }
        return nil
    }

    public override func mouseMoved(with event: NSEvent) {
        let (u, v, _) = normalizedTopLeft(event)
        let splitHit = hitSplitter(u: u, v: v)
        switch splitHit {
        case .splitX: NSCursor.resizeLeftRight.set()
        case .splitY: NSCursor.resizeUpDown.set()
        case .splitBoth: NSCursor.crosshair.set()
        default: NSCursor.arrow.set()
        }
        if let hit = paneAt(u: u, v: v) {
            compositor.setHoveredPane(hit.pane)
            compositor.updateMouseNdc(pane: hit.pane, ndc: hit.localNdc)
        }
    }

    public override func mouseExited(with event: NSEvent) {
        compositor.setHoveredPane(-1)
        NSCursor.arrow.set()
    }

    public override func mouseDown(with event: NSEvent) {
        window?.makeFirstResponder(self)
        let (u, v, pt) = normalizedTopLeft(event)
        lastPoint = pt

        let splitHit = hitSplitter(u: u, v: v)
        if case .none = splitHit {
            if let hit = paneAt(u: u, v: v) {
                activePane = hit.pane
                if event.clickCount == 2 {
                    if event.modifierFlags.contains(.shift) {
                        compositor.toggleSoloPane(hit.pane)
                    } else {
                        compositor.resetCamera(pane: hit.pane)
                    }
                    dragAction = .none
                    return
                }
                let panMod = event.modifierFlags.contains(.shift) || event.modifierFlags.contains(.option)
                dragAction = panMod ? .pan(pane: hit.pane) : .orbit(pane: hit.pane)
            }
        } else {
            dragAction = splitHit
        }
    }

    public override func rightMouseDown(with event: NSEvent) {
        window?.makeFirstResponder(self)
        let (u, v, pt) = normalizedTopLeft(event)
        lastPoint = pt
        if let hit = paneAt(u: u, v: v) {
            activePane = hit.pane
            dragAction = .pan(pane: hit.pane)
        }
    }

    public override func mouseDragged(with event: NSEvent) {
        handleDrag(event)
    }

    public override func rightMouseDragged(with event: NSEvent) {
        handleDrag(event)
    }

    private func handleDrag(_ event: NSEvent) {
        let (u, v, pt) = normalizedTopLeft(event)
        let dx = Float(pt.x - lastPoint.x)
        let dy = Float(-(pt.y - lastPoint.y)) // top-left screen dy
        lastPoint = pt

        switch dragAction {
        case .none:
            break
        case .splitX:
            let (mode, _, sy, _) = compositor.currentLayout()
            compositor.setLayout(mode: mode, splitX: u, splitY: sy)
        case .splitY:
            let (mode, sx, _, _) = compositor.currentLayout()
            compositor.setLayout(mode: mode, splitX: sx, splitY: v)
        case .splitBoth:
            let (mode, _, _, _) = compositor.currentLayout()
            compositor.setLayout(mode: mode, splitX: u, splitY: v)
        case .orbit(let pane):
            compositor.interactCamera(pane: pane, interactive: true) { $0.orbit(dxPx: dx, dyPx: dy) }
        case .pan(let pane):
            let paneH = Float(max(1.0, Double(bounds.height) * (compositor.visiblePaneRects().first(where: { $0.paneIndex == pane })?.h ?? 1.0)))
            compositor.interactCamera(pane: pane, interactive: true) { $0.pan(dxPx: dx, dyPx: dy, viewportHeightPx: paneH) }
        }
    }

    public override func mouseUp(with event: NSEvent) {
        endDrag()
    }

    public override func rightMouseUp(with event: NSEvent) {
        endDrag()
    }

    private func endDrag() {
        switch dragAction {
        case .orbit(let pane), .pan(let pane):
            compositor.setInteractive(pane: pane, interactive: false)
        default:
            break
        }
        dragAction = .none
    }

    public override func scrollWheel(with event: NSEvent) {
        let (u, v, _) = normalizedTopLeft(event)
        guard let hit = paneAt(u: u, v: v) else { return }
        activePane = hit.pane
        let dy = Float(event.scrollingDeltaY)
        guard abs(dy) > 1e-4 else { return }
        let scale: Float = event.hasPreciseScrollingDeltas ? 0.5 : 4.0
        compositor.interactCamera(pane: hit.pane, interactive: true) { $0.dolly(deltaY: -dy * scale) }
        wheelEndTimer?.invalidate()
        let pane = hit.pane
        wheelEndTimer = Timer.scheduledTimer(withTimeInterval: 0.14, repeats: false) { [weak self] _ in
            Task { @MainActor in
                self?.compositor.setInteractive(pane: pane, interactive: false)
            }
        }
    }

    public override func keyDown(with event: NSEvent) {
        guard let chars = event.charactersIgnoringModifiers?.lowercased() else {
            super.keyDown(with: event)
            return
        }
        switch chars {
        case "r":
            compositor.resetCamera(pane: activePane)
        case "f", " ":
            compositor.toggleSoloPane(activePane)
        case "1":
            compositor.setLayout(mode: .single, focusedPane: activePane)
        case "2":
            compositor.setLayout(mode: .twoHorizontal)
        case "3":
            compositor.setLayout(mode: .onePlusTwo)
        case "4":
            compositor.setLayout(mode: .grid2x2)
        default:
            super.keyDown(with: event)
        }
    }

    public var currentActivePane: Int { activePane }
}

// MARK: - Embedded SwiftTerm Panel

@MainActor
public final class StageTerminalContainer: NSView, LocalProcessTerminalViewDelegate {
    public let terminalView: LocalProcessTerminalView
    private let socketPath: String
    private let initialCommand: String?
    private let initialDirectory: String
    private let extraEnv: [String: String]
    private let extraPathDirs: [String]
    private var started = false
    private var pendingCommandTask: Task<Void, Never>?

    public init(
        frame: NSRect,
        socketPath: String,
        initialDirectory: String,
        initialCommand: String? = nil,
        extraEnv: [String: String] = [:],
        extraPathDirs: [String] = []
    ) {
        self.socketPath = socketPath
        self.initialDirectory = initialDirectory
        self.initialCommand = initialCommand
        self.extraEnv = extraEnv
        self.extraPathDirs = extraPathDirs
        self.terminalView = LocalProcessTerminalView(frame: NSRect(origin: .zero, size: frame.size))
        super.init(frame: frame)
        wantsLayer = true
        let bg = NSColor(calibratedRed: 0.06, green: 0.07, blue: 0.09, alpha: 1.0)
        let fg = NSColor(calibratedRed: 0.90, green: 0.93, blue: 0.97, alpha: 1.0)
        layer?.backgroundColor = bg.cgColor

        terminalView.autoresizingMask = [.width, .height]
        terminalView.font = NSFont.monospacedSystemFont(ofSize: 12.5, weight: .regular)
        terminalView.nativeForegroundColor = fg
        terminalView.nativeBackgroundColor = bg
        terminalView.layer?.backgroundColor = bg.cgColor
        terminalView.caretColor = NSColor(calibratedRed: 0.35, green: 0.78, blue: 0.98, alpha: 1.0)
        terminalView.processDelegate = self
        addSubview(terminalView)
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) not supported") }

    public override func layout() {
        super.layout()
        if terminalView.frame != bounds {
            terminalView.frame = bounds
        }
    }

    public func startShellIfNeeded() {
        guard !started else { return }
        started = true
        if terminalView.frame != bounds && bounds.width > 0 && bounds.height > 0 {
            terminalView.frame = bounds
        }

        let shell = ProcessInfo.processInfo.environment["SHELL"] ?? "/bin/zsh"
        var env = ProcessInfo.processInfo.environment
        env.removeValue(forKey: "CLAUDECODE")
        env.removeValue(forKey: "CLAUDE_CODE_ENTRYPOINT")
        env["TERM"] = "xterm-256color"
        env["COLORTERM"] = "truecolor"
        env["LAM_STAGE_SOCKET"] = socketPath
        for (k, v) in extraEnv { env[k] = v }
        if !extraPathDirs.isEmpty {
            let existing = env["PATH"] ?? "/usr/bin:/bin:/usr/sbin:/sbin"
            let prefix = extraPathDirs.joined(separator: ":")
            env["PATH"] = "\(prefix):\(existing)"
        }
        let envList = env.map { "\($0.key)=\($0.value)" }

        let execName = "-" + URL(fileURLWithPath: shell).lastPathComponent
        terminalView.startProcess(
            executable: shell,
            args: [],
            environment: envList,
            execName: execName,
            currentDirectory: initialDirectory
        )

        // Wait until the login shell has printed its prompt (up to 1.5s) before sending `--cmd`.
        if let cmd = initialCommand, !cmd.isEmpty {
            pendingCommandTask?.cancel()
            pendingCommandTask = Task { @MainActor [weak self] in
                let deadline = Date().addingTimeInterval(1.5)
                while !Task.isCancelled {
                    guard let self else { return }
                    let buf = String(data: self.terminalView.getTerminal().getBufferAsData(), encoding: .utf8) ?? ""
                    let hasOutput = !buf.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    if hasOutput || Date() >= deadline {
                        self.terminalView.send(txt: "\(cmd)\n")
                        self.pendingCommandTask = nil
                        return
                    }
                    try? await Task.sleep(for: .milliseconds(50))
                }
            }
        }
    }

    public nonisolated func sizeChanged(source: LocalProcessTerminalView, newCols: Int, newRows: Int) {}
    public nonisolated func setTerminalTitle(source: LocalProcessTerminalView, title: String) {}
    public nonisolated func hostCurrentDirectoryUpdate(source: TerminalView, directory: String?) {}
    public nonisolated func processTerminated(source: TerminalView, exitCode: Int32?) {
        fputs("[lam-stage] Embedded terminal exited (code=\(exitCode.map(String.init) ?? "nil"))\n", stderr)
        Task { @MainActor in
            self.started = false
            self.pendingCommandTask?.cancel()
            self.pendingCommandTask = nil
        }
    }
}

// MARK: - Native AppKit Window Hosting 4-Pane Metal Stage + Collapsible SwiftTerm Split

@MainActor
public final class StageWindowController: NSObject, NSApplicationDelegate, NSSplitViewDelegate {
    public let window: NSWindow
    public let splitView: NSSplitView
    public let metalView: StageMetalView
    public let terminalContainer: StageTerminalContainer
    private var terminalVisible: Bool
    private var savedTerminalWidth: CGFloat = 520

    public init(
        title: String,
        width: Int,
        height: Int,
        compositor: StageCompositor,
        socketPath: String,
        workingDirectory: String,
        showTerminal: Bool = true,
        terminalCommand: String? = nil,
        envInfo: StageEnvironmentInfo? = nil
    ) {
        self.terminalVisible = showTerminal
        let rect = NSRect(x: 80, y: 80, width: width, height: height)
        self.window = NSWindow(
            contentRect: rect,
            styleMask: [.titled, .closable, .resizable, .miniaturizable],
            backing: .buffered,
            defer: false
        )
        window.title = title
        window.appearance = NSAppearance(named: .darkAqua)
        window.collectionBehavior.insert(.fullScreenPrimary)
        window.backgroundColor = NSColor(calibratedRed: 0.05, green: 0.06, blue: 0.08, alpha: 1.0)

        self.splitView = NSSplitView(frame: NSRect(origin: .zero, size: rect.size))
        splitView.isVertical = true
        splitView.dividerStyle = .thin
        splitView.autoresizingMask = [.width, .height]

        let termW: CGFloat = showTerminal ? min(520, CGFloat(width) * 0.36) : 0
        self.savedTerminalWidth = max(320, termW)
        self.metalView = StageMetalView(
            frame: NSRect(x: 0, y: 0, width: max(200, CGFloat(width) - termW), height: CGFloat(height)),
            compositor: compositor
        )
        var extraEnv: [String: String] = [:]
        var extraPathDirs: [String] = []
        if let lamBin = envInfo?.lamBinary {
            extraEnv["LAM_BIN"] = lamBin
            extraPathDirs.append(URL(fileURLWithPath: lamBin).deletingLastPathComponent().path)
        }
        if let ctxFile = envInfo?.contextFilePath {
            extraEnv["LAM_STAGE_CONTEXT_FILE"] = ctxFile
        }
        if let phys = envInfo?.laminatePhysicsRepo {
            extraEnv["LAMINATE_PHYSICS_DIR"] = phys
        }
        self.terminalContainer = StageTerminalContainer(
            frame: NSRect(x: 0, y: 0, width: max(240, termW), height: CGFloat(height)),
            socketPath: socketPath,
            initialDirectory: workingDirectory,
            initialCommand: terminalCommand,
            extraEnv: extraEnv,
            extraPathDirs: extraPathDirs
        )

        super.init()
        splitView.delegate = self
        splitView.addArrangedSubview(metalView)
        if showTerminal {
            splitView.addArrangedSubview(terminalContainer)
        }
        window.contentView = splitView
        setupMenus()
    }

    private func setupMenus() {
        let mainMenu = NSMenu()

        // App menu
        let appItem = NSMenuItem()
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "Quit lam-stage", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appItem.submenu = appMenu
        mainMenu.addItem(appItem)

        // Edit menu (Copy/Paste/Select All for SwiftTerm)
        let editItem = NSMenuItem()
        let editMenu = NSMenu(title: "Edit")
        editMenu.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        editMenu.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editItem.submenu = editMenu
        mainMenu.addItem(editItem)

        // View menu (Toggle Terminal Cmd+T, Layouts Cmd+1..4)
        let viewItem = NSMenuItem()
        let viewMenu = NSMenu(title: "View")
        let termToggle = NSMenuItem(title: "Toggle Terminal", action: #selector(toggleTerminalAction), keyEquivalent: "t")
        termToggle.target = self
        viewMenu.addItem(termToggle)
        viewMenu.addItem(.separator())

        let l1 = NSMenuItem(title: "1 Pane (Active)", action: #selector(layout1Action), keyEquivalent: "1")
        l1.target = self
        let l2 = NSMenuItem(title: "2 Panes (Side by Side)", action: #selector(layout2HAction), keyEquivalent: "2")
        l2.target = self
        let l3 = NSMenuItem(title: "1 + 2 Panes", action: #selector(layout1Plus2Action), keyEquivalent: "3")
        l3.target = self
        let l4 = NSMenuItem(title: "4 Panes (2×2)", action: #selector(layout2x2Action), keyEquivalent: "4")
        l4.target = self
        viewMenu.addItem(l1)
        viewMenu.addItem(l2)
        viewMenu.addItem(l3)
        viewMenu.addItem(l4)
        viewMenu.addItem(.separator())

        let soloActive = NSMenuItem(title: "Toggle Solo Active Pane", action: #selector(soloActiveAction), keyEquivalent: "\r")
        soloActive.keyEquivalentModifierMask = [.command]
        soloActive.target = self
        viewMenu.addItem(soloActive)

        for idx in 0..<4 {
            let item = NSMenuItem(title: "Solo Pane \(idx)", action: #selector(soloPaneMenuAction(_:)), keyEquivalent: "\(idx + 1)")
            item.keyEquivalentModifierMask = [.command, .shift]
            item.tag = idx
            item.target = self
            viewMenu.addItem(item)
        }
        viewMenu.addItem(.separator())

        let fullScreen = NSMenuItem(title: "Toggle Full Screen", action: #selector(NSWindow.toggleFullScreen(_:)), keyEquivalent: "f")
        fullScreen.keyEquivalentModifierMask = [.control, .command]
        viewMenu.addItem(fullScreen)

        viewItem.submenu = viewMenu
        mainMenu.addItem(viewItem)

        NSApplication.shared.mainMenu = mainMenu
    }

    public func showAndRun() {
        let app = NSApplication.shared
        app.setActivationPolicy(.regular)
        app.delegate = self
        app.run()
    }

    public func applicationDidFinishLaunching(_ notification: Notification) {
        if terminalVisible {
            let totalW = splitView.bounds.width
            splitView.setPosition(max(240, totalW - savedTerminalWidth), ofDividerAt: 0)
        }
        window.layoutIfNeeded()
        window.makeKeyAndOrderFront(nil)
        NSApplication.shared.activate(ignoringOtherApps: true)
        metalView.startDisplayLink()
        if terminalVisible {
            terminalContainer.startShellIfNeeded()
            window.makeFirstResponder(terminalContainer.terminalView)
        }
    }

    public func toggleTerminal() {
        if terminalVisible {
            savedTerminalWidth = max(280, terminalContainer.frame.width)
            splitView.removeArrangedSubview(terminalContainer)
            terminalContainer.removeFromSuperview()
            terminalVisible = false
            window.makeFirstResponder(metalView)
        } else {
            splitView.addArrangedSubview(terminalContainer)
            terminalVisible = true
            let totalW = splitView.bounds.width
            let pos = max(240, totalW - savedTerminalWidth)
            splitView.setPosition(pos, ofDividerAt: 0)
            window.layoutIfNeeded()
            terminalContainer.startShellIfNeeded()
            window.makeFirstResponder(terminalContainer.terminalView)
        }
        metalView.compositor.markNeedsComposite()
    }

    @objc private func toggleTerminalAction() { toggleTerminal() }
    @objc private func layout1Action() { metalView.compositor.setLayout(mode: .single, focusedPane: metalView.currentActivePane) }
    @objc private func layout2HAction() { metalView.compositor.setLayout(mode: .twoHorizontal) }
    @objc private func layout1Plus2Action() { metalView.compositor.setLayout(mode: .onePlusTwo) }
    @objc private func layout2x2Action() { metalView.compositor.setLayout(mode: .grid2x2) }
    @objc private func soloActiveAction() { metalView.compositor.toggleSoloPane(metalView.currentActivePane) }
    @objc private func soloPaneMenuAction(_ sender: NSMenuItem) { metalView.compositor.toggleSoloPane(sender.tag) }

    public func splitView(_ splitView: NSSplitView, constrainMinCoordinate proposedMinimumPosition: CGFloat, ofSubviewAt dividerIndex: Int) -> CGFloat {
        240
    }

    public func splitView(_ splitView: NSSplitView, constrainMaxCoordinate proposedMaximumPosition: CGFloat, ofSubviewAt dividerIndex: Int) -> CGFloat {
        max(240, splitView.bounds.width - 240)
    }

    public func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}
