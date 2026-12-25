import AppKit
import Foundation
import LamCore
import Metal
import QuartzCore
import simd

// MARK: - Single-View Interactive Metal NSView

@MainActor
public final class StageMetalView: NSView {
    public let metalLayer: CAMetalLayer
    public let renderer: StageViewRenderer
    private var displayLink: CADisplayLink?
    private var trackingArea: NSTrackingArea?

    private enum DragMode { case none, orbit, pan }
    private var dragMode: DragMode = .none
    private var lastPoint: NSPoint = .zero
    private var wheelEndTimer: Timer?

    public init(frame: NSRect, renderer: StageViewRenderer) {
        self.renderer = renderer
        self.metalLayer = CAMetalLayer()
        super.init(frame: frame)
        wantsLayer = true
        metalLayer.device = renderer.device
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
            renderer.markNeedsComposite()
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
        renderer.tick(layer: metalLayer, scale: scale)
    }

    private func localNdc(_ event: NSEvent) -> SIMD2<Float> {
        let pt = convert(event.locationInWindow, from: nil)
        let u = Float(pt.x / max(1, bounds.width)) * 2.0 - 1.0
        let v = Float(pt.y / max(1, bounds.height)) * 2.0 - 1.0
        return SIMD2<Float>(u, v)
    }

    public override func mouseEntered(with event: NSEvent) {
        renderer.setHovered(true)
    }

    public override func mouseExited(with event: NSEvent) {
        renderer.setHovered(false)
    }

    public override func mouseMoved(with event: NSEvent) {
        renderer.setHovered(true)
        renderer.updateMouseNdc(localNdc(event))
    }

    public override func mouseDown(with event: NSEvent) {
        window?.makeFirstResponder(self)
        lastPoint = convert(event.locationInWindow, from: nil)
        if event.clickCount == 2 {
            renderer.resetCamera()
            dragMode = .none
            return
        }
        let panMod = event.modifierFlags.contains(.shift) || event.modifierFlags.contains(.option)
        dragMode = panMod ? .pan : .orbit
    }

    public override func rightMouseDown(with event: NSEvent) {
        window?.makeFirstResponder(self)
        lastPoint = convert(event.locationInWindow, from: nil)
        dragMode = .pan
    }

    public override func mouseDragged(with event: NSEvent) { handleDrag(event) }
    public override func rightMouseDragged(with event: NSEvent) { handleDrag(event) }

    private func handleDrag(_ event: NSEvent) {
        let pt = convert(event.locationInWindow, from: nil)
        let dx = Float(pt.x - lastPoint.x)
        let dy = Float(-(pt.y - lastPoint.y))
        lastPoint = pt
        switch dragMode {
        case .none:
            break
        case .orbit:
            renderer.interactCamera(interactive: true) { $0.orbit(dxPx: dx, dyPx: dy) }
        case .pan:
            let h = Float(max(1.0, bounds.height))
            renderer.interactCamera(interactive: true) { $0.pan(dxPx: dx, dyPx: dy, viewportHeightPx: h) }
        }
    }

    public override func mouseUp(with event: NSEvent) { endDrag() }
    public override func rightMouseUp(with event: NSEvent) { endDrag() }

    private func endDrag() {
        if dragMode != .none {
            renderer.setInteractive(false)
            dragMode = .none
        }
    }

    public override func scrollWheel(with event: NSEvent) {
        let dy = Float(event.scrollingDeltaY)
        guard abs(dy) > 1e-4 else { return }
        let scale: Float = event.hasPreciseScrollingDeltas ? 0.5 : 4.0
        renderer.interactCamera(interactive: true) { $0.dolly(deltaY: -dy * scale) }
        wheelEndTimer?.invalidate()
        let r = renderer
        wheelEndTimer = Timer.scheduledTimer(withTimeInterval: 0.14, repeats: false) { _ in
            r.setInteractive(false)
        }
    }

    public override func keyDown(with event: NSEvent) {
        if event.charactersIgnoringModifiers?.lowercased() == "r" {
            renderer.resetCamera()
            return
        }
        super.keyDown(with: event)
    }
}

// MARK: - Individual Native View Window

@MainActor
final class StageViewWindowController: NSObject, NSWindowDelegate {
    let id: String
    let window: NSWindow
    let metalView: StageMetalView
    private let onClosed: @MainActor (String) -> Void

    init(
        renderer: StageViewRenderer,
        title: String,
        frame: NSRect,
        onClosed: @escaping @MainActor (String) -> Void
    ) {
        self.id = renderer.id
        self.onClosed = onClosed
        self.window = NSWindow(
            contentRect: frame,
            styleMask: [.titled, .closable, .resizable, .miniaturizable],
            backing: .buffered,
            defer: false
        )
        window.title = title
        window.appearance = NSAppearance(named: .darkAqua)
        window.collectionBehavior.insert(.fullScreenPrimary)
        window.backgroundColor = NSColor(calibratedRed: 0.05, green: 0.06, blue: 0.08, alpha: 1.0)
        window.isReleasedWhenClosed = false

        self.metalView = StageMetalView(frame: NSRect(origin: .zero, size: frame.size), renderer: renderer)
        metalView.autoresizingMask = [.width, .height]
        super.init()
        window.delegate = self
        window.contentView = metalView
        metalView.startDisplayLink()
    }

    func show(stealFocus: Bool) {
        if stealFocus {
            window.makeKeyAndOrderFront(nil)
            NSApplication.shared.activate(ignoringOtherApps: true)
        } else {
            window.orderFront(nil)
        }
    }

    func closeProgrammatically() {
        metalView.stopDisplayLink()
        window.delegate = nil
        window.close()
    }

    func windowWillClose(_ notification: Notification) {
        metalView.stopDisplayLink()
        onClosed(id)
    }
}

// MARK: - Dynamic Multi-Window View Manager

/// Manages an arbitrary number of named Metal output windows (plus headless offscreen views in tests/CI).
public final class StageViewManager: @unchecked Sendable {
    public let device: MTLDevice
    public let commandQueue: MTLCommandQueue
    public let loader: LamPluginLoader
    public let buffers: LamBufferTable
    public let shaderEngine: StageShaderEngine
    public let pipelines: StageSharedPipelines
    public let guiEnabled: Bool

    private let lock = NSLock()
    private var renderers: [String: StageViewRenderer] = [:]
    private var order: [String] = []
    private var nextAutoId: Int = 1

    // MainActor-only window state
    @MainActor private var windows: [String: StageViewWindowController] = [:]
    @MainActor private var cascadeIndex: Int = 0
    @MainActor private weak var hubWindow: NSWindow?

    public init(
        device: MTLDevice,
        commandQueue: MTLCommandQueue,
        loader: LamPluginLoader,
        buffers: LamBufferTable,
        guiEnabled: Bool = false
    ) throws {
        self.device = device
        self.commandQueue = commandQueue
        self.loader = loader
        self.buffers = buffers
        self.shaderEngine = StageShaderEngine(device: device)
        self.pipelines = try StageSharedPipelines(device: device)
        self.guiEnabled = guiEnabled
    }

    @MainActor
    public func registerHubWindow(_ window: NSWindow?) {
        self.hubWindow = window
    }

    public func focusView(id: String) {
        guard guiEnabled else { return }
        Task { @MainActor in
            self.windows[id]?.show(stealFocus: true)
        }
    }

    @MainActor
    public func activeOrLastViewId() -> String? {
        if let key = NSApplication.shared.keyWindow {
            for (id, wc) in windows where wc.window === key {
                return id
            }
        }
        lock.lock()
        let last = order.last
        lock.unlock()
        return last
    }

    public func openOrGetView(
        id requestedId: String?,
        title: String?,
        width: Int? = nil,
        height: Int? = nil,
        stealFocus: Bool = false
    ) throws -> (renderer: StageViewRenderer, created: Bool) {
        let viewW = max(240, min(3840, width ?? 820))
        let viewH = max(180, min(2160, height ?? 620))

        lock.lock()
        let id: String
        if let req = requestedId, !req.isEmpty {
            id = req
        } else {
            id = "view_\(nextAutoId)"
            nextAutoId += 1
        }
        if let existing = renderers[id] {
            lock.unlock()
            if guiEnabled {
                let winTitle = title
                Task { @MainActor in
                    if let wc = self.windows[id] {
                        if let t = winTitle, !t.isEmpty { wc.window.title = t }
                        if stealFocus { wc.show(stealFocus: true) }
                    }
                }
            }
            return (existing, false)
        }
        let renderer = try StageViewRenderer(
            id: id,
            device: device,
            commandQueue: commandQueue,
            loader: loader,
            buffers: buffers,
            pipelines: pipelines,
            initialWidth: viewW,
            initialHeight: viewH
        )
        renderers[id] = renderer
        order.append(id)
        lock.unlock()

        if guiEnabled {
            let winTitle = (title?.isEmpty == false) ? title! : id
            Task { @MainActor in
                self.spawnWindowOnMain(renderer: renderer, title: winTitle, width: viewW, height: viewH, stealFocus: stealFocus)
            }
        }
        return (renderer, true)
    }

    public func renderer(id: String) throws -> StageViewRenderer {
        lock.lock()
        defer { lock.unlock() }
        guard let r = renderers[id] else {
            throw LamHostError.notFound("View '\(id)' is not open (open views: [\(order.joined(separator: ", "))])")
        }
        return r
    }

    public func listSummaries() -> [StageViewSummary] {
        lock.lock()
        let ordered = order.compactMap { renderers[$0] }
        lock.unlock()
        return ordered.map { $0.summary() }
    }

    public func invalidateAll() {
        lock.lock()
        let list = Array(renderers.values)
        lock.unlock()
        for r in list { r.invalidate() }
    }

    public func reloadShaderLamp(_ lamp: StageLoadedShaderLamp) {
        lock.lock()
        let list = Array(renderers.values)
        lock.unlock()
        for r in list { r.reloadShaderLampIfMatching(lamp) }
    }

    public func markAllNeedsComposite() {
        lock.lock()
        let list = Array(renderers.values)
        lock.unlock()
        for r in list { r.markNeedsComposite() }
    }

    @discardableResult
    public func closeView(id: String) -> Bool {
        lock.lock()
        let existed = renderers.removeValue(forKey: id) != nil
        order.removeAll { $0 == id }
        lock.unlock()
        if guiEnabled {
            Task { @MainActor in
                if let wc = self.windows.removeValue(forKey: id) {
                    wc.closeProgrammatically()
                }
            }
        }
        return existed
    }

    public func closeAllViews() -> Int {
        lock.lock()
        let ids = order
        renderers.removeAll()
        order.removeAll()
        lock.unlock()
        if guiEnabled {
            Task { @MainActor in
                for id in ids {
                    if let wc = self.windows.removeValue(forKey: id) {
                        wc.closeProgrammatically()
                    }
                }
            }
        }
        return ids.count
    }

    public func tileViews() -> Int {
        lock.lock()
        let ids = order
        lock.unlock()
        if guiEnabled {
            Task { @MainActor in
                self.tileWindowsOnMain(orderedIds: ids)
            }
        }
        return ids.count
    }

    public func updateWindowTitle(id: String, title: String) {
        guard guiEnabled, !title.isEmpty else { return }
        Task { @MainActor in
            self.windows[id]?.window.title = title
        }
    }

    // MARK: - MainActor Window Placement & Tiling

    @MainActor
    private func spawnWindowOnMain(
        renderer: StageViewRenderer,
        title: String,
        width: Int,
        height: Int,
        stealFocus: Bool
    ) {
        // Guard against race where closeView ran before MainActor spawned the window
        lock.lock()
        let stillOpen = renderers[renderer.id] != nil
        lock.unlock()
        guard stillOpen else { return }

        let screenFrame = (NSScreen.main ?? NSScreen.screens.first)?.visibleFrame
            ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        let workArea = availableAreaForViews(screenFrame: screenFrame)

        let w = min(CGFloat(width), max(320, workArea.width - 24))
        let h = min(CGFloat(height), max(240, workArea.height - 24))
        let step: CGFloat = 34
        let idx = cascadeIndex % 8
        cascadeIndex += 1
        let x = min(workArea.maxX - w, workArea.minX + 16 + CGFloat(idx) * step)
        let y = max(workArea.minY, workArea.maxY - h - 16 - CGFloat(idx) * step)

        let wc = StageViewWindowController(
            renderer: renderer,
            title: title,
            frame: NSRect(x: x, y: y, width: w, height: h)
        ) { [weak self] closedId in
            guard let self else { return }
            self.windows.removeValue(forKey: closedId)
            self.lock.lock()
            self.renderers.removeValue(forKey: closedId)
            self.order.removeAll { $0 == closedId }
            self.lock.unlock()
        }
        windows[renderer.id] = wc
        wc.show(stealFocus: stealFocus)
    }

    @MainActor
    private func availableAreaForViews(screenFrame: NSRect) -> NSRect {
        guard let hub = hubWindow, hub.isVisible, hub.frame.intersects(screenFrame) else {
            return screenFrame
        }
        let leftSpace = hub.frame.minX - screenFrame.minX
        let rightSpace = screenFrame.maxX - hub.frame.maxX
        if leftSpace >= 480 && leftSpace >= rightSpace {
            return NSRect(x: screenFrame.minX, y: screenFrame.minY, width: leftSpace - 10, height: screenFrame.height)
        }
        if rightSpace >= 480 {
            return NSRect(x: hub.frame.maxX + 10, y: screenFrame.minY, width: rightSpace - 10, height: screenFrame.height)
        }
        return screenFrame
    }

    @MainActor
    private func tileWindowsOnMain(orderedIds: [String]) {
        let openWCs = orderedIds.compactMap { windows[$0] }
        guard !openWCs.isEmpty else { return }
        let screenFrame = (NSScreen.main ?? NSScreen.screens.first)?.visibleFrame
            ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        let area = availableAreaForViews(screenFrame: screenFrame)
        let n = openWCs.count
        let cols = Int(ceil(sqrt(Double(n))))
        let rows = Int(ceil(Double(n) / Double(cols)))
        let gap: CGFloat = 8
        let cellW = max(240, (area.width - gap * CGFloat(cols + 1)) / CGFloat(cols))
        let cellH = max(180, (area.height - gap * CGFloat(rows + 1)) / CGFloat(rows))

        for (i, wc) in openWCs.enumerated() {
            let r = i / cols
            let c = i % cols
            let x = area.minX + gap + CGFloat(c) * (cellW + gap)
            let y = area.maxY - gap - CGFloat(r + 1) * cellH - CGFloat(r) * gap
            wc.window.setFrame(NSRect(x: x, y: y, width: cellW, height: cellH), display: true, animate: true)
            wc.window.orderFront(nil)
        }
    }
}

// MARK: - Native AppKit Application Delegate (Persistent Hub + Multi-Window Views)

@MainActor
public final class StageAppDelegate: NSObject, NSApplicationDelegate {
    public let viewManager: StageViewManager
    public let hubController: StageHubWindowController
    private let startInBackground: Bool

    public init(
        viewManager: StageViewManager,
        hubController: StageHubWindowController,
        startInBackground: Bool = false
    ) {
        self.viewManager = viewManager
        self.hubController = hubController
        self.startInBackground = startInBackground
        super.init()
        setupMenus()
    }

    private func setupMenus() {
        let mainMenu = NSMenu()

        let appItem = NSMenuItem()
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "Quit lam-stage", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appItem.submenu = appMenu
        mainMenu.addItem(appItem)

        let fileItem = NSMenuItem()
        let fileMenu = NSMenu(title: "File")
        let openFileItem = NSMenuItem(title: "Open File / 3D Model…", action: #selector(openFileMenuAction), keyEquivalent: "o")
        openFileItem.target = self
        fileMenu.addItem(openFileItem)
        let addFolderItem = NSMenuItem(title: "Add Project Folder…", action: #selector(addFolderMenuAction), keyEquivalent: "o")
        addFolderItem.keyEquivalentModifierMask = [.command, .shift]
        addFolderItem.target = self
        fileMenu.addItem(addFolderItem)
        fileMenu.addItem(.separator())
        fileMenu.addItem(withTitle: "Close Window", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        let closeAll = NSMenuItem(title: "Close All Views", action: #selector(closeAllViewsAction), keyEquivalent: "w")
        closeAll.keyEquivalentModifierMask = [.command, .shift]
        closeAll.target = self
        fileMenu.addItem(closeAll)
        fileItem.submenu = fileMenu
        mainMenu.addItem(fileItem)

        let viewItem = NSMenuItem()
        let viewMenu = NSMenu(title: "View")
        let showHub = NSMenuItem(title: "Show Stage Hub", action: #selector(showHubAction), keyEquivalent: "0")
        showHub.target = self
        viewMenu.addItem(showHub)
        let tile = NSMenuItem(title: "Tile Open Views", action: #selector(tileViewsAction), keyEquivalent: "t")
        tile.keyEquivalentModifierMask = [.command, .shift]
        tile.target = self
        viewMenu.addItem(tile)
        viewMenu.addItem(.separator())

        let capturePhoto = NSMenuItem(title: "Capture Photo of View", action: #selector(capturePhotoMenuAction), keyEquivalent: "p")
        capturePhoto.keyEquivalentModifierMask = [.command, .shift]
        capturePhoto.target = self
        viewMenu.addItem(capturePhoto)
        let toggleRec = NSMenuItem(title: "Start / Stop Video Recording", action: #selector(toggleRecordingMenuAction), keyEquivalent: "r")
        toggleRec.keyEquivalentModifierMask = [.command, .shift]
        toggleRec.target = self
        viewMenu.addItem(toggleRec)
        viewMenu.addItem(.separator())

        let fullScreen = NSMenuItem(title: "Toggle Full Screen", action: #selector(NSWindow.toggleFullScreen(_:)), keyEquivalent: "f")
        fullScreen.keyEquivalentModifierMask = [.control, .command]
        viewMenu.addItem(fullScreen)
        viewItem.submenu = viewMenu
        mainMenu.addItem(viewItem)

        let winItem = NSMenuItem()
        let winMenu = NSMenu(title: "Window")
        winMenu.addItem(withTitle: "Minimize", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
        winMenu.addItem(withTitle: "Zoom", action: #selector(NSWindow.performZoom(_:)), keyEquivalent: "")
        winItem.submenu = winMenu
        mainMenu.addItem(winItem)
        NSApplication.shared.windowsMenu = winMenu

        NSApplication.shared.mainMenu = mainMenu
    }

    public func runApp() {
        let app = NSApplication.shared
        app.setActivationPolicy(.regular)
        app.delegate = self
        app.run()
    }

    public func applicationDidFinishLaunching(_ notification: Notification) {
        viewManager.registerHubWindow(hubController.window)
        hubController.show(stealFocus: !startInBackground)
    }

    public func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        if !flag {
            hubController.show(stealFocus: true)
        }
        return true
    }

    // Keep stage alive even if windows are closed with Cmd+W; re-open Hub via Dock icon or Cmd+0, quit with Cmd+Q.
    public func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { false }

    @objc private func openFileMenuAction() {
        hubController.show(stealFocus: true)
        hubController.openFileAction()
    }
    @objc private func addFolderMenuAction() {
        hubController.show(stealFocus: true)
        hubController.addFolderAction()
    }
    @objc private func showHubAction() { hubController.show(stealFocus: true) }
    @objc private func tileViewsAction() { _ = viewManager.tileViews() }
    @objc private func closeAllViewsAction() { _ = viewManager.closeAllViews() }
    @objc private func capturePhotoMenuAction() {
        hubController.captureActiveViewPhoto()
    }
    @objc private func toggleRecordingMenuAction() {
        hubController.toggleActiveViewRecording()
    }
}
