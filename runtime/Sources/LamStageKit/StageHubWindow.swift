import AppKit
import Foundation
import LamCore
import UniformTypeIdentifiers

private final class FlippedDocumentView: NSView {
    override var isFlipped: Bool { true }
}

/// Minimal native macOS Hub window for Lam Studio (`lamx view` viewer backend).
/// Displays session pairing code, socket path, open Metal view windows, auto-updater controls,
/// and live `lamx view` activity.
@MainActor
public final class StageHubWindowController: NSObject, NSWindowDelegate {
    public let window: NSWindow
    public let updater: StageAppUpdater
    private let controller: StageController
    private let sessionCode: String
    private let socketPath: String

    private let statusLabel = NSTextField(labelWithString: "")
    private let codeLabel = NSTextField(labelWithString: "")
    private let socketLabel = NSTextField(labelWithString: "")
    private let updateRow = NSStackView()
    private let updateStatusLabel = NSTextField(labelWithString: "")
    private let installUpdateButton = NSButton(title: "Install & Relaunch", target: nil, action: nil)
    private var pendingUpdateManifest: StageUpdateManifest?
    private let viewsStack = NSStackView()
    private let activityStack = NSStackView()
    private var recentActivity: [StageActivityEvent] = []
    private var lastRenderedViewKeys: [String] = []
    private var refreshTask: Task<Void, Never>?

    public init(
        controller: StageController,
        sessionCode: String,
        socketPath: String
    ) {
        self.controller = controller
        self.sessionCode = sessionCode
        self.socketPath = socketPath
        self.updater = StageAppUpdater()

        let win = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 520, height: 540),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        win.title = "Lam Studio"
        win.minSize = NSSize(width: 420, height: 380)
        win.isReleasedWhenClosed = false
        win.center()
        self.window = win
        super.init()
        win.delegate = self

        buildUI()
        wireUpdater()
        refreshAll(forceViews: true)

        self.refreshTask = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 1_000_000_000)
                guard let self, !Task.isCancelled else { break }
                self.refreshViewsList(force: false)
            }
        }
    }

    deinit {
        refreshTask?.cancel()
    }

    public func show(stealFocus: Bool = true) {
        window.makeKeyAndOrderFront(nil)
        if stealFocus {
            NSApplication.shared.activate(ignoringOtherApps: true)
        }
        refreshAll(forceViews: false)
    }

    public func recordClientConnected(label: String?) {
        let who = label ?? "lamx view"
        statusLabel.stringValue = "Connected · \(who) · \(controller.device.name)"
    }

    public func recordActivity(_ event: StageActivityEvent) {
        recentActivity.insert(event, at: 0)
        if recentActivity.count > 24 {
            recentActivity.removeLast(recentActivity.count - 24)
        }
        refreshAll(forceViews: false)
    }

    public func openExternalURLs(_ urls: [URL]) {
        for url in urls {
            let ext = url.pathExtension.lowercased()
            if ext == "stl" || ext == "obj" {
                try? controller.openMeshFile(path: url.path, focus: true)
            }
        }
        refreshViewsList(force: true)
    }

    @objc public func openFileAction() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = true
        panel.allowedContentTypes = [
            UTType(filenameExtension: "stl") ?? .data,
            UTType(filenameExtension: "obj") ?? .data,
        ]
        if panel.runModal() == .OK {
            openExternalURLs(panel.urls)
        }
    }

    @objc public func checkForUpdatesAction() {
        Task { @MainActor in
            await updater.checkForUpdates(userInitiated: true)
        }
    }

    @objc private func installUpdateAction() {
        guard let manifest = pendingUpdateManifest else { return }
        installUpdateButton.isEnabled = false
        Task { @MainActor in
            await updater.downloadAndInstall(manifest)
        }
    }

    public func captureActiveViewPhoto() {
        guard let viewId = controller.views.activeOrLastViewId() else { return }
        Task {
            _ = try? await controller.capturePhoto(viewId: viewId)
        }
    }

    public func toggleActiveViewRecording() {
        guard let viewId = controller.views.activeOrLastViewId() else { return }
        let isRec = controller.views.listSummaries().first(where: { $0.id == viewId })?.isRecording ?? false
        if isRec {
            Task {
                _ = try? await controller.stopLiveRecording(viewId: viewId)
            }
        } else {
            _ = try? controller.startLiveRecording(viewId: viewId)
        }
    }

    // MARK: - UI Construction

    private func buildUI() {
        let root = NSStackView()
        root.orientation = .vertical
        root.alignment = .leading
        root.spacing = 12
        root.edgeInsets = NSEdgeInsets(top: 16, left: 16, bottom: 16, right: 16)
        root.translatesAutoresizingMaskIntoConstraints = false

        let header = NSTextField(labelWithString: "Lam Studio Viewer")
        header.font = NSFont.systemFont(ofSize: 18, weight: .semibold)
        root.addArrangedSubview(header)

        let bundles = controller.listLoadedLamps().map { $0.name }.joined(separator: ", ")
        let bundleText = bundles.isEmpty ? "no viewer plugins" : bundles
        statusLabel.stringValue = "Ready · \(controller.device.name) · \(bundleText)"
        statusLabel.font = NSFont.systemFont(ofSize: 12)
        statusLabel.textColor = .secondaryLabelColor
        root.addArrangedSubview(statusLabel)

        // Pairing code & viewer action row
        let connRow = NSStackView()
        connRow.orientation = .horizontal
        connRow.alignment = .centerY
        connRow.spacing = 8

        codeLabel.stringValue = "Code: \(sessionCode)"
        codeLabel.font = NSFont.monospacedSystemFont(ofSize: 13, weight: .medium)
        connRow.addArrangedSubview(codeLabel)

        let copyBtn = NSButton(title: "Copy Code", target: self, action: #selector(copyCodeAction))
        copyBtn.bezelStyle = .rounded
        connRow.addArrangedSubview(copyBtn)

        let openMeshBtn = NSButton(title: "Open STL/OBJ…", target: self, action: #selector(openFileAction))
        openMeshBtn.bezelStyle = .rounded
        connRow.addArrangedSubview(openMeshBtn)

        let tileBtn = NSButton(title: "Tile", target: self, action: #selector(tileAction))
        tileBtn.bezelStyle = .rounded
        connRow.addArrangedSubview(tileBtn)

        let closeAllBtn = NSButton(title: "Close All", target: self, action: #selector(closeAllAction))
        closeAllBtn.bezelStyle = .rounded
        connRow.addArrangedSubview(closeAllBtn)
        root.addArrangedSubview(connRow)

        socketLabel.stringValue = "Socket: \(socketPath)"
        socketLabel.font = NSFont.monospacedSystemFont(ofSize: 11, weight: .regular)
        socketLabel.textColor = .secondaryLabelColor
        socketLabel.lineBreakMode = .byTruncatingMiddle
        root.addArrangedSubview(socketLabel)

        updateRow.orientation = .horizontal
        updateRow.alignment = .centerY
        updateRow.spacing = 8
        updateStatusLabel.font = NSFont.systemFont(ofSize: 11)
        updateStatusLabel.textColor = .secondaryLabelColor
        installUpdateButton.target = self
        installUpdateButton.action = #selector(installUpdateAction)
        installUpdateButton.bezelStyle = .rounded
        installUpdateButton.isHidden = true
        updateRow.addArrangedSubview(updateStatusLabel)
        updateRow.addArrangedSubview(installUpdateButton)
        updateRow.isHidden = true
        root.addArrangedSubview(updateRow)

        let viewsHeader = NSTextField(labelWithString: "Open Views")
        viewsHeader.font = NSFont.systemFont(ofSize: 13, weight: .semibold)
        root.addArrangedSubview(viewsHeader)

        viewsStack.orientation = .vertical
        viewsStack.alignment = .leading
        viewsStack.spacing = 6
        root.addArrangedSubview(viewsStack)

        let actHeader = NSTextField(labelWithString: "Recent lamx view Activity")
        actHeader.font = NSFont.systemFont(ofSize: 13, weight: .semibold)
        root.addArrangedSubview(actHeader)

        activityStack.orientation = .vertical
        activityStack.alignment = .leading
        activityStack.spacing = 4
        root.addArrangedSubview(activityStack)

        let scroll = NSScrollView()
        scroll.hasVerticalScroller = true
        scroll.drawsBackground = false
        let docView = FlippedDocumentView()
        docView.translatesAutoresizingMaskIntoConstraints = false
        docView.addSubview(root)
        scroll.documentView = docView
        window.contentView = scroll

        NSLayoutConstraint.activate([
            root.topAnchor.constraint(equalTo: docView.topAnchor),
            root.leadingAnchor.constraint(equalTo: docView.leadingAnchor),
            root.trailingAnchor.constraint(equalTo: docView.trailingAnchor),
            root.bottomAnchor.constraint(equalTo: docView.bottomAnchor),
            docView.widthAnchor.constraint(equalTo: scroll.widthAnchor),
        ])
    }

    private func wireUpdater() {
        updater.onStateChanged = { [weak self] state in
            guard let self else { return }
            switch state {
            case .idle:
                self.pendingUpdateManifest = nil
                self.updateRow.isHidden = true
                self.installUpdateButton.isHidden = true
            case .checking:
                self.pendingUpdateManifest = nil
                self.updateRow.isHidden = false
                self.installUpdateButton.isHidden = true
                self.updateStatusLabel.stringValue = "Checking for updates…"
            case .upToDate(let v):
                self.pendingUpdateManifest = nil
                self.updateRow.isHidden = false
                self.installUpdateButton.isHidden = true
                self.updateStatusLabel.stringValue = "Up to date (v\(v))"
            case .available(let m):
                self.pendingUpdateManifest = m
                self.updateRow.isHidden = false
                self.installUpdateButton.isHidden = false
                self.installUpdateButton.isEnabled = true
                self.updateStatusLabel.stringValue = "Update available: v\(m.version) (build \(m.build))"
            case .downloading(let p, let m):
                self.updateRow.isHidden = false
                self.installUpdateButton.isHidden = true
                self.updateStatusLabel.stringValue = String(format: "Downloading v%@ (%.0f%%)…", m.version, p * 100)
            case .installing(let m):
                self.updateRow.isHidden = false
                self.installUpdateButton.isHidden = true
                self.updateStatusLabel.stringValue = "Installing v\(m.version)…"
            case .error(let msg):
                self.pendingUpdateManifest = nil
                self.updateRow.isHidden = false
                self.installUpdateButton.isHidden = true
                self.updateStatusLabel.stringValue = msg
            }
        }
    }

    private func refreshAll(forceViews: Bool) {
        refreshViewsList(force: forceViews)
        refreshActivityList()
    }

    private func refreshViewsList(force: Bool) {
        let summaries = controller.views.listSummaries()
        let keys = summaries.map { "\($0.id)|\($0.mode)|\($0.width)x\($0.height)" }
        if !force && keys == lastRenderedViewKeys && !viewsStack.arrangedSubviews.isEmpty {
            return
        }
        lastRenderedViewKeys = keys

        for v in viewsStack.arrangedSubviews {
            viewsStack.removeArrangedSubview(v)
            v.removeFromSuperview()
        }
        if summaries.isEmpty {
            let empty = NSTextField(labelWithString: "No open views. Run `lamx view mesh|sdf|play|plot ...` to open one.")
            empty.font = NSFont.systemFont(ofSize: 12)
            empty.textColor = .tertiaryLabelColor
            viewsStack.addArrangedSubview(empty)
            return
        }
        for s in summaries {
            let row = NSStackView()
            row.orientation = .horizontal
            row.alignment = .centerY
            row.spacing = 8

            let lbl = NSTextField(labelWithString: "\(s.id) — \(s.mode) (\(s.width)×\(s.height))")
            lbl.font = NSFont.monospacedSystemFont(ofSize: 12, weight: .regular)
            row.addArrangedSubview(lbl)

            let focusBtn = NSButton(title: "Focus", target: self, action: #selector(focusViewButton(_:)))
            focusBtn.bezelStyle = .rounded
            focusBtn.identifier = NSUserInterfaceItemIdentifier(s.id)
            row.addArrangedSubview(focusBtn)

            let closeBtn = NSButton(title: "Close", target: self, action: #selector(closeViewButton(_:)))
            closeBtn.bezelStyle = .rounded
            closeBtn.identifier = NSUserInterfaceItemIdentifier(s.id)
            row.addArrangedSubview(closeBtn)

            viewsStack.addArrangedSubview(row)
        }
    }

    private func refreshActivityList() {
        for v in activityStack.arrangedSubviews {
            activityStack.removeArrangedSubview(v)
            v.removeFromSuperview()
        }
        if recentActivity.isEmpty {
            let empty = NSTextField(labelWithString: "Waiting for `lamx view` commands…")
            empty.font = NSFont.systemFont(ofSize: 12)
            empty.textColor = .tertiaryLabelColor
            activityStack.addArrangedSubview(empty)
            return
        }
        for ev in recentActivity.prefix(12) {
            let detail = ev.detail.map { " (\($0))" } ?? ""
            let mark = ev.isError ? "✗" : "✓"
            let text = String(format: "%@ %@%@ · %.1f ms", mark, ev.tool, detail, ev.durationMs)
            let lbl = NSTextField(labelWithString: text)
            lbl.font = NSFont.monospacedSystemFont(ofSize: 11, weight: .regular)
            lbl.textColor = ev.isError ? .systemRed : .secondaryLabelColor
            activityStack.addArrangedSubview(lbl)
        }
    }

    @objc private func copyCodeAction() {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(sessionCode, forType: .string)
    }

    @objc private func tileAction() {
        _ = controller.views.tileViews()
    }

    @objc private func closeAllAction() {
        _ = controller.views.closeAllViews()
        refreshViewsList(force: true)
    }

    @objc private func focusViewButton(_ sender: NSButton) {
        guard let id = sender.identifier?.rawValue else { return }
        controller.views.focusView(id: id)
    }

    @objc private func closeViewButton(_ sender: NSButton) {
        guard let id = sender.identifier?.rawValue else { return }
        _ = controller.views.closeView(id: id)
        refreshViewsList(force: true)
    }
}
