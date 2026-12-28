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
    public var onCameraChanged: (@Sendable (String, StageOrbitCamera, Bool) -> Void)?
    private var displayLink: CADisplayLink?
    private var trackingArea: NSTrackingArea?

    private enum DragMode { case none, orbit, pan, wipe }
    private var dragMode: DragMode = .none
    private var lastPoint: NSPoint = .zero
    private var wheelEndTimer: Timer?

    public init(frame: NSRect, renderer: StageViewRenderer) {
        self.renderer = renderer
        self.metalLayer = CAMetalLayer()
        super.init(frame: frame)
        metalLayer.device = renderer.device
        metalLayer.pixelFormat = .bgra8Unorm
        metalLayer.framebufferOnly = true
        metalLayer.displaySyncEnabled = true
        metalLayer.isOpaque = true
        wantsLayer = true
    }

    public override func makeBackingLayer() -> CALayer {
        metalLayer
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

    public override func viewDidChangeBackingProperties() {
        super.viewDidChangeBackingProperties()
        needsLayout = true
        layout()
    }

    public override func setFrameSize(_ newSize: NSSize) {
        super.setFrameSize(newSize)
        syncMetalLayerGeometry()
    }

    public override func layout() {
        super.layout()
        syncMetalLayerGeometry()
    }

    private func syncMetalLayerGeometry() {
        let scale = window?.backingScaleFactor ?? 2.0
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        metalLayer.contentsScale = scale
        CATransaction.commit()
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
        let pt = convert(event.locationInWindow, from: nil)
        lastPoint = pt

        // Option-click drops a numbered probe marker (pixel color + plot data XY + 3D ray)
        if event.modifierFlags.contains(.option) && !event.modifierFlags.contains(.shift) {
            let nx = Double(pt.x / max(1, bounds.width))
            let ny = 1.0 - Double(pt.y / max(1, bounds.height))
            _ = renderer.dropProbe(normX: nx, normY: ny)
            dragMode = .none
            return
        }

        // In A/B wipe diff mode, dragging slides the split curtain
        if renderer.isWipeDiff {
            renderer.setWipeSplit(Double(pt.x / max(1, bounds.width)))
            dragMode = .wipe
            return
        }

        if event.clickCount == 2 {
            renderer.resetCamera()
            onCameraChanged?(renderer.id, renderer.currentCamera(), false)
            dragMode = .none
            return
        }
        let panMod = event.modifierFlags.contains(.shift)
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
        case .wipe:
            renderer.setWipeSplit(Double(pt.x / max(1, bounds.width)))
        case .orbit:
            renderer.interactCamera(interactive: true) { $0.orbit(dxPx: dx, dyPx: dy) }
            onCameraChanged?(renderer.id, renderer.currentCamera(), true)
        case .pan:
            let h = Float(max(1.0, bounds.height))
            renderer.interactCamera(interactive: true) { $0.pan(dxPx: dx, dyPx: dy, viewportHeightPx: h) }
            onCameraChanged?(renderer.id, renderer.currentCamera(), true)
        }
    }

    public override func mouseUp(with event: NSEvent) { endDrag() }
    public override func rightMouseUp(with event: NSEvent) { endDrag() }

    private func endDrag() {
        if dragMode != .none {
            let wasCam = (dragMode == .orbit || dragMode == .pan)
            renderer.setInteractive(false)
            if wasCam {
                onCameraChanged?(renderer.id, renderer.currentCamera(), false)
            }
            dragMode = .none
        }
    }

    public override func scrollWheel(with event: NSEvent) {
        let dy = Float(event.scrollingDeltaY)
        guard abs(dy) > 1e-4 else { return }
        let scale: Float = event.hasPreciseScrollingDeltas ? 0.5 : 4.0
        renderer.interactCamera(interactive: true) { $0.dolly(deltaY: -dy * scale) }
        onCameraChanged?(renderer.id, renderer.currentCamera(), true)
        wheelEndTimer?.invalidate()
        let r = renderer
        let cb = onCameraChanged
        wheelEndTimer = Timer.scheduledTimer(withTimeInterval: 0.14, repeats: false) { _ in
            r.setInteractive(false)
            Task { @MainActor in
                cb?(r.id, r.currentCamera(), false)
            }
        }
    }

    public override func keyDown(with event: NSEvent) {
        let chars = event.charactersIgnoringModifiers?.lowercased() ?? ""
        if chars == "r" && event.modifierFlags.intersection([.command, .control]).isEmpty {
            renderer.resetCamera()
            onCameraChanged?(renderer.id, renderer.currentCamera(), false)
            return
        }
        if chars == " " {
            renderer.togglePlayPause()
            return
        }
        if event.keyCode == 124 { // Right arrow -> step +1 frame
            renderer.stepPlayback(steps: 1)
            return
        }
        if event.keyCode == 123 { // Left arrow -> step -1 frame
            renderer.stepPlayback(steps: -1)
            return
        }
        if chars == "0" && event.modifierFlags.intersection([.command, .control]).isEmpty {
            renderer.resetPlayback()
            return
        }
        if event.keyCode == 51 && event.modifierFlags.contains(.option) { // Option+Delete clears probes
            renderer.clearProbes()
            return
        }
        super.keyDown(with: event)
    }
}

// MARK: - Per-View Bottom Controls & Playback Bar

@MainActor
private final class StageViewBottomBar: NSView {
    private let renderer: StageViewRenderer
    private let outerStack = NSStackView()
    private var stackTopConstraint: NSLayoutConstraint!
    private var stackBottomConstraint: NSLayoutConstraint!
    private var valueLabels: [String: NSTextField] = [:]
    private var timeLabel: NSTextField?
    private var playBtn: NSButton?
    private var timeRefreshTimer: Timer?

    init(renderer: StageViewRenderer) {
        self.renderer = renderer
        super.init(frame: .zero)
        wantsLayer = true
        clipsToBounds = true
        layer?.backgroundColor = NSColor(calibratedRed: 0.085, green: 0.098, blue: 0.125, alpha: 1.0).cgColor

        outerStack.orientation = .vertical
        outerStack.alignment = .leading
        outerStack.spacing = 6
        outerStack.translatesAutoresizingMaskIntoConstraints = false
        outerStack.setHuggingPriority(.required, for: .vertical)
        outerStack.setContentCompressionResistancePriority(.required, for: .vertical)
        addSubview(outerStack)
        stackTopConstraint = outerStack.topAnchor.constraint(equalTo: topAnchor, constant: 8)
        stackBottomConstraint = outerStack.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -8)
        NSLayoutConstraint.activate([
            outerStack.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 12),
            outerStack.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -12),
        ])
    }

    private func makeRowSpacer() -> NSView {
        let spacer = NSView()
        spacer.translatesAutoresizingMaskIntoConstraints = false
        spacer.heightAnchor.constraint(equalToConstant: 1).isActive = true
        spacer.setContentHuggingPriority(.defaultLow, for: .horizontal)
        spacer.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        return spacer
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) not supported") }

    func stopTimer() {
        timeRefreshTimer?.invalidate()
        timeRefreshTimer = nil
    }

    /// Rebuilds the bottom bar from the renderer's current controls & playback state. Returns `true` if visible.
    @discardableResult
    func rebuild() -> Bool {
        for v in outerStack.arrangedSubviews {
            outerStack.removeArrangedSubview(v)
            v.removeFromSuperview()
        }
        valueLabels.removeAll()
        timeLabel = nil
        playBtn = nil
        stopTimer()

        let ctrls = renderer.getControls()
        let pb = renderer.playbackState()
        let shouldShow = !ctrls.isEmpty || pb.showBar
        isHidden = !shouldShow
        stackTopConstraint.isActive = shouldShow
        stackBottomConstraint.isActive = shouldShow
        guard shouldShow else { return false }

        if pb.showBar {
            let row = NSStackView()
            row.orientation = .horizontal
            row.alignment = .centerY
            row.spacing = 6

            let pBtn = NSButton(title: pb.playing ? "⏸ Pause" : "▶ Play", target: self, action: #selector(togglePlayAction))
            pBtn.bezelStyle = .rounded
            pBtn.controlSize = .small
            self.playBtn = pBtn

            let stepBack = NSButton(title: "⏮", target: self, action: #selector(stepBackAction))
            stepBack.bezelStyle = .rounded
            stepBack.controlSize = .small
            let stepFwd = NSButton(title: "⏭", target: self, action: #selector(stepFwdAction))
            stepFwd.bezelStyle = .rounded
            stepFwd.controlSize = .small
            let rst = NSButton(title: "t=0", target: self, action: #selector(resetTimeAction))
            rst.bezelStyle = .rounded
            rst.controlSize = .small

            let tLbl = NSTextField(labelWithString: String(format: "t = %.2fs", pb.time))
            tLbl.font = NSFont.monospacedSystemFont(ofSize: 11, weight: .medium)
            tLbl.textColor = NSColor(calibratedWhite: 0.85, alpha: 1.0)
            self.timeLabel = tLbl

            let speedPopup = NSPopUpButton()
            speedPopup.controlSize = .small
            speedPopup.addItems(withTitles: ["0.25×", "0.5×", "1×", "2×", "4×"])
            let speeds = [0.25, 0.5, 1.0, 2.0, 4.0]
            if let closest = speeds.enumerated().min(by: { abs($0.element - pb.speed) < abs($1.element - pb.speed) })?.offset {
                speedPopup.selectItem(at: closest)
            }
            speedPopup.target = self
            speedPopup.action = #selector(speedChangedAction(_:))

            row.addArrangedSubview(pBtn)
            row.addArrangedSubview(stepBack)
            row.addArrangedSubview(stepFwd)
            row.addArrangedSubview(rst)
            row.addArrangedSubview(tLbl)
            row.addArrangedSubview(makeRowSpacer())
            row.addArrangedSubview(speedPopup)
            outerStack.addArrangedSubview(row)
            row.widthAnchor.constraint(equalTo: outerStack.widthAnchor).isActive = true

            timeRefreshTimer = Timer.scheduledTimer(withTimeInterval: 0.15, repeats: true) { [weak self] _ in
                Task { @MainActor in
                    guard let self else { return }
                    let s = self.renderer.playbackState()
                    self.timeLabel?.stringValue = String(format: "t = %.2fs", s.time)
                    self.playBtn?.title = s.playing ? "⏸ Pause" : "▶ Play"
                }
            }
        }

        for c in ctrls {
            let row = NSStackView()
            row.orientation = .horizontal
            row.alignment = .centerY
            row.spacing = 8

            let lbl = NSTextField(labelWithString: c.label)
            lbl.font = NSFont.systemFont(ofSize: 11, weight: .medium)
            lbl.textColor = NSColor(calibratedWhite: 0.86, alpha: 1.0)
            lbl.setContentHuggingPriority(.defaultHigh, for: .horizontal)
            lbl.widthAnchor.constraint(greaterThanOrEqualToConstant: 86).isActive = true
            row.addArrangedSubview(lbl)

            if c.kind == "toggle" {
                let sw = TaggedCheckbox(controlId: c.id, title: "", target: self, action: #selector(toggleChanged(_:)))
                sw.state = c.value >= 0.5 ? .on : .off
                row.addArrangedSubview(sw)
                row.addArrangedSubview(makeRowSpacer())
            } else if c.kind == "select" && !c.options.isEmpty {
                let pop = TaggedPopup(controlId: c.id, target: self, action: #selector(selectChanged(_:)))
                pop.controlSize = .small
                pop.addItems(withTitles: c.options)
                let rawIdx = c.value.isFinite ? Int(c.value.rounded()) : 0
                let idx = max(0, min(c.options.count - 1, rawIdx))
                pop.selectItem(at: idx)
                row.addArrangedSubview(pop)
                row.addArrangedSubview(makeRowSpacer())
            } else {
                let slider = TaggedSlider(controlId: c.id, min: c.minValue, max: c.maxValue, value: c.value, target: self, action: #selector(sliderChanged(_:)))
                slider.isContinuous = true
                let valLbl = NSTextField(labelWithString: String(format: "%.3g", c.value))
                valLbl.font = NSFont.monospacedSystemFont(ofSize: 10.5, weight: .regular)
                valLbl.textColor = NSColor(calibratedWhite: 0.72, alpha: 1.0)
                valLbl.alignment = .right
                valLbl.widthAnchor.constraint(equalToConstant: 56).isActive = true
                valueLabels[c.id] = valLbl
                row.addArrangedSubview(slider)
                row.addArrangedSubview(valLbl)
            }
            outerStack.addArrangedSubview(row)
            row.widthAnchor.constraint(equalTo: outerStack.widthAnchor).isActive = true
        }
        return true
    }

    @objc private func togglePlayAction() {
        renderer.togglePlayPause()
        let s = renderer.playbackState()
        playBtn?.title = s.playing ? "⏸ Pause" : "▶ Play"
    }
    @objc private func stepBackAction() { renderer.stepPlayback(steps: -1) }
    @objc private func stepFwdAction() { renderer.stepPlayback(steps: 1) }
    @objc private func resetTimeAction() { renderer.resetPlayback() }
    @objc private func speedChangedAction(_ sender: NSPopUpButton) {
        let speeds = [0.25, 0.5, 1.0, 2.0, 4.0]
        let idx = max(0, min(speeds.count - 1, sender.indexOfSelectedItem))
        renderer.setPlayback(speed: speeds[idx])
    }
    @objc private func sliderChanged(_ sender: TaggedSlider) {
        let v = sender.doubleValue
        renderer.updateControlValue(controlId: sender.controlId, value: v)
        valueLabels[sender.controlId]?.stringValue = String(format: "%.3g", v)
    }
    @objc private func toggleChanged(_ sender: TaggedCheckbox) {
        renderer.updateControlValue(controlId: sender.controlId, value: sender.state == .on ? 1.0 : 0.0)
    }
    @objc private func selectChanged(_ sender: TaggedPopup) {
        renderer.updateControlValue(controlId: sender.controlId, value: Double(sender.indexOfSelectedItem))
    }
}

private final class TaggedSlider: NSSlider {
    let controlId: String
    init(controlId: String, min: Double, max: Double, value: Double, target: AnyObject?, action: Selector?) {
        self.controlId = controlId
        super.init(frame: .zero)
        self.minValue = min
        self.maxValue = max
        self.doubleValue = value
        self.controlSize = .small
        self.target = target
        self.action = action
    }
    required init?(coder: NSCoder) { fatalError("init(coder:) not supported") }
}

private final class TaggedCheckbox: NSButton {
    let controlId: String
    init(controlId: String, title: String, target: AnyObject?, action: Selector?) {
        self.controlId = controlId
        super.init(frame: .zero)
        self.setButtonType(.switch)
        self.title = title
        self.controlSize = .small
        self.target = target
        self.action = action
    }
    required init?(coder: NSCoder) { fatalError("init(coder:) not supported") }
}

private final class TaggedPopup: NSPopUpButton {
    let controlId: String
    init(controlId: String, target: AnyObject?, action: Selector?) {
        self.controlId = controlId
        super.init(frame: .zero, pullsDown: false)
        self.target = target
        self.action = action
    }
    required init?(coder: NSCoder) { fatalError("init(coder:) not supported") }
}

// MARK: - Individual Native View Window

@MainActor
final class StageViewWindowController: NSObject, NSWindowDelegate {
    let id: String
    let window: NSWindow
    let metalView: StageMetalView
    private let bottomBar: StageViewBottomBar
    private let bottomBarHiddenHeight: NSLayoutConstraint
    private let onClosed: @MainActor (String) -> Void

    init(
        renderer: StageViewRenderer,
        title: String,
        frame: NSRect,
        onCameraChanged: @escaping @Sendable (String, StageOrbitCamera, Bool) -> Void,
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
        self.metalView.onCameraChanged = onCameraChanged
        self.metalView.translatesAutoresizingMaskIntoConstraints = false
        self.bottomBar = StageViewBottomBar(renderer: renderer)
        self.bottomBar.translatesAutoresizingMaskIntoConstraints = false
        self.bottomBarHiddenHeight = bottomBar.heightAnchor.constraint(equalToConstant: 0)

        super.init()
        window.delegate = self

        let root = NSView(frame: NSRect(origin: .zero, size: frame.size))
        root.addSubview(metalView)
        root.addSubview(bottomBar)
        let minMetalHeight = metalView.heightAnchor.constraint(greaterThanOrEqualToConstant: 120)
        minMetalHeight.priority = .defaultHigh
        NSLayoutConstraint.activate([
            metalView.topAnchor.constraint(equalTo: root.topAnchor),
            metalView.leadingAnchor.constraint(equalTo: root.leadingAnchor),
            metalView.trailingAnchor.constraint(equalTo: root.trailingAnchor),
            metalView.bottomAnchor.constraint(equalTo: bottomBar.topAnchor),
            minMetalHeight,
            bottomBar.leadingAnchor.constraint(equalTo: root.leadingAnchor),
            bottomBar.trailingAnchor.constraint(equalTo: root.trailingAnchor),
            bottomBar.bottomAnchor.constraint(equalTo: root.bottomAnchor),
        ])
        metalView.setContentHuggingPriority(.defaultLow, for: .vertical)
        metalView.setContentCompressionResistancePriority(.defaultLow, for: .vertical)

        window.contentView = root
        syncBottomBarLayout()
        renderer.onControlsOrTimelineChanged = { [weak self] in
            self?.syncBottomBarLayout()
        }
        metalView.startDisplayLink()
    }

    private func syncBottomBarLayout() {
        let visible = bottomBar.rebuild()
        bottomBarHiddenHeight.isActive = !visible
        window.contentView?.layoutSubtreeIfNeeded()
        metalView.needsLayout = true
        metalView.layout()
        metalView.renderer.markNeedsComposite()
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
        bottomBar.stopTimer()
        metalView.renderer.cancelLiveRecording()
        window.delegate = nil
        window.close()
    }

    func windowWillClose(_ notification: Notification) {
        metalView.stopDisplayLink()
        bottomBar.stopTimer()
        metalView.renderer.cancelLiveRecording()
        onClosed(id)
    }
}

// MARK: - Dynamic Multi-Window View Manager

/// Manages an arbitrary number of named Metal output windows (plus headless offscreen views in tests/CI)
/// and optional synchronized camera groups.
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
    private var viewToCameraGroup: [String: String] = [:]
    /// What each view shows, for the views that show a row of the Hub's file list.
    private var sources: [String: (source: StageViewSource, order: Int)] = [:]
    private var nextSourceOrder: Int = 1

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

    // MARK: - Synchronized Camera Link Groups

    @discardableResult
    public func linkCameras(viewIds: [String], group: String = "default") -> [String] {
        lock.lock()
        let valid = viewIds.filter { renderers[$0] != nil }
        for id in valid {
            viewToCameraGroup[id] = group
        }
        let firstCam = valid.first.flatMap { renderers[$0]?.currentCamera() }
        let peers = valid.dropFirst().compactMap { renderers[$0] }
        lock.unlock()
        if let cam = firstCam {
            for p in peers { p.setCamera(cam, setAsDefault: false) }
        }
        return valid
    }

    public func unlinkCameras(viewId: String? = nil) {
        lock.lock()
        if let id = viewId, !id.isEmpty {
            viewToCameraGroup.removeValue(forKey: id)
        } else {
            viewToCameraGroup.removeAll()
        }
        lock.unlock()
    }

    public func cameraGroup(for viewId: String) -> String? {
        lock.lock()
        defer { lock.unlock() }
        return viewToCameraGroup[viewId]
    }

    public func listCameraLinks() -> [String: [String]] {
        lock.lock()
        defer { lock.unlock() }
        var groups: [String: [String]] = [:]
        for id in order {
            if let g = viewToCameraGroup[id] {
                groups[g, default: []].append(id)
            }
        }
        return groups.filter { $0.value.count >= 2 }
    }

    public func propagateCamera(from sourceId: String, camera: StageOrbitCamera, interactive: Bool) {
        lock.lock()
        guard let group = viewToCameraGroup[sourceId] else {
            lock.unlock()
            return
        }
        let peers = order.compactMap { id -> StageViewRenderer? in
            guard id != sourceId, viewToCameraGroup[id] == group else { return nil }
            return renderers[id]
        }
        lock.unlock()
        for peer in peers {
            peer.interactCamera(interactive: interactive) { $0 = camera }
        }
    }

    // MARK: - What a view shows

    /// Records that `viewId` shows `source`, or with `nil` that it no longer shows a row.
    ///
    /// A view is bound by the viewer that drew it (`StageController.openDataView`). Anything else that takes
    /// the view over goes through `openOrGetView`, which unbinds it: the view then shows what it was given.
    /// `order` restores the place of a binding that `openOrGetView` has just cleared, for a view that is
    /// only being redrawn.
    public func bind(viewId: String, to source: StageViewSource?, order: Int? = nil) {
        lock.lock()
        defer { lock.unlock() }
        guard let source, renderers[viewId] != nil else {
            sources.removeValue(forKey: viewId)
            return
        }
        if let current = sources[viewId], current.source == source { return }
        let place = order ?? nextSourceOrder
        nextSourceOrder = max(nextSourceOrder, place) + 1
        sources[viewId] = (source, place)
    }

    /// What `viewId` shows and when it began to, or `nil` for a view that shows no row.
    public func binding(of viewId: String) -> (source: StageViewSource, order: Int)? {
        lock.lock()
        defer { lock.unlock() }
        return sources[viewId]
    }

    public func source(of viewId: String) -> StageViewSource? { binding(of: viewId)?.source }

    /// The open views that show the row `rowId`, the one bound most recently first.
    public func viewIds(showing rowId: String) -> [String] {
        viewIdsByRow()[rowId] ?? []
    }

    /// For every row that has open views, their ids, the one bound most recently first.
    public func viewIdsByRow() -> [String: [String]] {
        lock.lock()
        let bound = sources.filter { renderers[$0.key] != nil }
        lock.unlock()
        var out: [String: [String]] = [:]
        for (viewId, entry) in bound.sorted(by: { $0.value.order > $1.value.order }) {
            out[entry.source.rowId, default: []].append(viewId)
        }
        return out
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
        // Whoever asks for the view is about to give it something to show.
        sources.removeValue(forKey: id)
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
        renderer.resolveViewTexture = { [weak self] targetId in
            self?.resolveLiveTexture(for: targetId)
        }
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

    private func resolveLiveTexture(for targetId: String) -> MTLTexture? {
        lock.lock()
        let r = renderers[targetId]
        lock.unlock()
        return r?.liveDisplayTexture()
    }

    public func renderer(id: String) throws -> StageViewRenderer {
        lock.lock()
        defer { lock.unlock() }
        guard let r = renderers[id] else {
            throw LamHostError.notFound("View '\(id)' is not open (open views: [\(order.joined(separator: ", "))])")
        }
        return r
    }

    public func isOpen(id: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return renderers[id] != nil
    }

    /// Every buffer that an open view draws from.
    public func boundBufferIDs() -> Set<String> {
        lock.lock()
        let open = Array(renderers.values)
        lock.unlock()
        return open.reduce(into: Set<String>()) { $0.formUnion($1.boundBufferIDs()) }
    }

    public func listSummaries() -> [StageViewSummary] {
        lock.lock()
        let ordered = order.compactMap { renderers[$0] }
        let shown = sources
        lock.unlock()
        return ordered.map { renderer in
            var summary = renderer.summary()
            summary.source = shown[renderer.id]?.source
            return summary
        }
    }

    public func allWorkspaceRecords() -> [StageViewWorkspaceRecord] {
        lock.lock()
        let ordered = order.compactMap { renderers[$0] }
        lock.unlock()
        return ordered.map { $0.workspaceSnapshot() }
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
        viewToCameraGroup.removeValue(forKey: id)
        sources.removeValue(forKey: id)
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
        viewToCameraGroup.removeAll()
        sources.removeAll()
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
        lock.lock()
        let stillOpen = (renderers[renderer.id] === renderer)
        lock.unlock()
        guard stillOpen else { return }

        if let prev = windows.removeValue(forKey: renderer.id) {
            prev.closeProgrammatically()
        }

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
            frame: NSRect(x: x, y: y, width: w, height: h),
            onCameraChanged: { [weak self] srcId, cam, inter in
                self?.propagateCamera(from: srcId, camera: cam, interactive: inter)
            }
        ) { [weak self] closedId in
            guard let self else { return }
            self.windows.removeValue(forKey: closedId)
            self.lock.lock()
            self.renderers.removeValue(forKey: closedId)
            self.order.removeAll { $0 == closedId }
            self.viewToCameraGroup.removeValue(forKey: closedId)
            self.sources.removeValue(forKey: closedId)
            self.lock.unlock()
        }
        windows[renderer.id] = wc
        wc.show(stealFocus: stealFocus)
    }

    public static func availableAreaForViews(screenFrame: NSRect, hubFrame: NSRect?) -> NSRect {
        guard let hub = hubFrame, hub.intersects(screenFrame) else {
            return screenFrame
        }
        let gap: CGFloat = 10
        var candidates: [NSRect] = []
        let belowH = hub.minY - screenFrame.minY - gap
        if belowH >= 240 {
            candidates.append(NSRect(x: screenFrame.minX, y: screenFrame.minY, width: screenFrame.width, height: belowH))
        }
        let aboveH = screenFrame.maxY - hub.maxY - gap
        if aboveH >= 240 {
            candidates.append(NSRect(x: screenFrame.minX, y: hub.maxY + gap, width: screenFrame.width, height: aboveH))
        }
        let leftW = hub.minX - screenFrame.minX - gap
        if leftW >= 420 {
            candidates.append(NSRect(x: screenFrame.minX, y: screenFrame.minY, width: leftW, height: screenFrame.height))
        }
        let rightW = screenFrame.maxX - hub.maxX - gap
        if rightW >= 420 {
            candidates.append(NSRect(x: hub.maxX + gap, y: screenFrame.minY, width: rightW, height: screenFrame.height))
        }
        return candidates.max(by: { ($0.width * $0.height) < ($1.width * $1.height) }) ?? screenFrame
    }

    @MainActor
    private func availableAreaForViews(screenFrame: NSRect) -> NSRect {
        let hf = (hubWindow?.isVisible == true) ? hubWindow?.frame : nil
        return Self.availableAreaForViews(screenFrame: screenFrame, hubFrame: hf)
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
    private let onWillTerminate: (() -> Void)?

    public init(
        viewManager: StageViewManager,
        hubController: StageHubWindowController,
        startInBackground: Bool = false,
        onWillTerminate: (() -> Void)? = nil
    ) {
        self.viewManager = viewManager
        self.hubController = hubController
        self.startInBackground = startInBackground
        self.onWillTerminate = onWillTerminate
        super.init()
        setupMenus()
    }

    private func setupMenus() {
        let mainMenu = NSMenu()

        let appItem = NSMenuItem()
        let appMenu = NSMenu()
        let settingsItem = NSMenuItem(title: "Settings…", action: #selector(openSettingsMenuAction), keyEquivalent: ",")
        settingsItem.target = self
        appMenu.addItem(settingsItem)
        let checkUpdItem = NSMenuItem(title: "Check for Updates…", action: #selector(checkForUpdatesMenuAction), keyEquivalent: "")
        checkUpdItem.target = self
        appMenu.addItem(checkUpdItem)
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Quit Lam Studio", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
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
        let saveWsItem = NSMenuItem(title: "Save Workspace…", action: #selector(saveWorkspaceMenuAction), keyEquivalent: "s")
        saveWsItem.target = self
        fileMenu.addItem(saveWsItem)
        let loadWsItem = NSMenuItem(title: "Load Workspace…", action: #selector(loadWorkspaceMenuAction), keyEquivalent: "l")
        loadWsItem.keyEquivalentModifierMask = [.command, .shift]
        loadWsItem.target = self
        fileMenu.addItem(loadWsItem)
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
        let showHub = NSMenuItem(title: "Show Lam Studio Hub", action: #selector(showHubAction), keyEquivalent: "0")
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
        hubController.updater.onBeforeRelaunch = { [weak self] in
            self?.hubController.updater.stopBackgroundChecks()
            self?.onWillTerminate?()
        }
        hubController.updater.startBackgroundChecks()
    }

    public func application(_ application: NSApplication, open urls: [URL]) {
        hubController.show(stealFocus: true)
        hubController.openExternalURLs(urls)
    }

    public func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        if !flag {
            hubController.show(stealFocus: true)
        }
        return true
    }

    // Keep stage alive even if windows are closed with Cmd+W; re-open Hub via Dock icon or Cmd+0, quit with Cmd+Q.
    public func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { false }

    public func applicationWillTerminate(_ notification: Notification) {
        hubController.updater.stopBackgroundChecks()
        onWillTerminate?()
    }

    @objc private func openSettingsMenuAction() {
        hubController.openSettings()
    }

    @objc private func checkForUpdatesMenuAction() {
        hubController.checkForUpdatesAction()
    }

    @objc private func openFileMenuAction() {
        hubController.show(stealFocus: true)
        hubController.openFileAction()
    }
    @objc private func addFolderMenuAction() {
        hubController.show(stealFocus: true)
        hubController.addFolderAction()
    }
    @objc private func saveWorkspaceMenuAction() {
        hubController.show(stealFocus: true)
        hubController.saveWorkspaceAction()
    }
    @objc private func loadWorkspaceMenuAction() {
        hubController.show(stealFocus: true)
        hubController.loadWorkspaceAction()
    }
    @objc private func showHubAction() { hubController.show(stealFocus: true) }
    @objc private func tileViewsAction() { _ = viewManager.tileViews() }
    @objc private func closeAllViewsAction() { _ = viewManager.closeAllViews() }
    @objc private func capturePhotoMenuAction() { hubController.captureActiveViewPhoto() }
    @objc private func toggleRecordingMenuAction() { hubController.toggleActiveViewRecording() }
}
