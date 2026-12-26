import AppKit
import Foundation
import LamCore

// MARK: - Persistent Stage Hub Window (MCP Pairing, Project/Files, Open Views & Activity)

@MainActor
public final class StageHubWindowController: NSObject, NSWindowDelegate {
    public let window: NSWindow
    public let updater: StageAppUpdater
    private let controller: StageController
    private let sessionCode: String
    private let socketPath: String
    private let executablePath: String
    private let allowAllFiles: Bool
    private var pendingUpdateManifest: StageUpdateManifest?

    // Connection & activity state
    private var connectedClientLabel: String?
    private var lastActivityAt: Date?
    private var recentEvents: [StageActivityEvent] = []
    private var lastRenderedViewSignature: String = ""
    private var lastRenderedWorkspaceSignature: String = ""
    private var lastRenderedPluginsSignature: String = ""
    private var cachedFileProviderCounts: [String: Int] = [:]
    private var cachedFileProviderPluginSig: String = ""
    private var lastRenderedCapturesSignature: String = ""
    private var lastRenderedProgressSignature: String = ""
    private let capturePreview = StageCapturePreviewManager()

    // UI elements
    private let statusDot = NSView()
    private let statusLabel = NSTextField(labelWithString: "Waiting for agent")
    private var updateCard = NSView()
    private let updateTitleLabel = NSTextField(labelWithString: "")
    private var updateInstallBtn: NSButton?
    private var progressCard = NSView()
    private let progressStack = NSStackView()
    private let codeValueLabel = NSTextField(labelWithString: "")
    private let copyFeedbackLabel = NSTextField(labelWithString: "")
    private let workspaceHeaderLabel = NSTextField(labelWithString: "PROJECT & FILES")
    private let workspaceStack = NSStackView()
    private let pluginsHeaderLabel = NSTextField(labelWithString: ".LAMP PLUGINS (0)")
    private let pluginsStack = NSStackView()
    private let viewsHeaderLabel = NSTextField(labelWithString: "OPEN VIEWS (0)")
    private var linkCamsBtn: NSButton?
    private let viewsStack = NSStackView()
    private let capturesHeaderLabel = NSTextField(labelWithString: "CAPTURES (0)")
    private let capturesStack = NSStackView()
    private let runtimeSummaryLabel = NSTextField(labelWithString: "")
    private let latestActivityLabel = NSTextField(labelWithString: "")
    private var refreshTask: Task<Void, Never>?
    private var feedbackClearTask: Task<Void, Never>?

    private static let timeFormatter: DateFormatter = {
        let df = DateFormatter()
        df.dateFormat = "HH:mm:ss"
        return df
    }()

    public init(
        controller: StageController,
        sessionCode: String,
        socketPath: String,
        executablePath: String,
        allowRootsForSnippet: [String] = [],
        allowAllFiles: Bool = false,
        screenVisibleFrame: NSRect? = nil,
        updater: StageAppUpdater? = nil
    ) {
        self.controller = controller
        self.updater = updater ?? StageAppUpdater()
        self.sessionCode = sessionCode
        self.socketPath = socketPath
        self.executablePath = executablePath
        self.allowAllFiles = allowAllFiles

        for r in allowRootsForSnippet {
            controller.addProjectRoot(r)
        }

        let screen = screenVisibleFrame
            ?? (NSScreen.main ?? NSScreen.screens.first)?.visibleFrame
            ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        let styleMask: NSWindow.StyleMask = [.titled, .closable, .resizable, .miniaturizable]
        let margin: CGFloat = 12
        let maxAvailW = max(680, screen.width - margin * 2)
        let maxAvailH = max(210, screen.height - margin * 2)
        let outerW: CGFloat = min(1800, maxAvailW)
        let outerH: CGFloat = min(310, maxAvailH)
        let outerFrame = NSRect(
            x: screen.minX + floor((screen.width - outerW) * 0.5),
            y: max(screen.minY + margin, screen.maxY - outerH - margin),
            width: outerW,
            height: outerH
        )
        let contentRect = NSWindow.contentRect(forFrameRect: outerFrame, styleMask: styleMask)

        self.window = NSWindow(
            contentRect: contentRect,
            styleMask: styleMask,
            backing: .buffered,
            defer: false
        )
        window.title = "Lam Studio"
        window.appearance = NSAppearance(named: .darkAqua)
        window.backgroundColor = NSColor(calibratedRed: 0.07, green: 0.08, blue: 0.10, alpha: 1.0)
        window.minSize = NSSize(width: min(680, outerW), height: min(210, outerH))
        window.setFrame(outerFrame, display: false)
        window.isReleasedWhenClosed = false

        super.init()
        window.delegate = self
        controller.onOpenCapture = { [weak self] item in
            self?.capturePreview.open(item: item)
        }
        wireUpdaterCallbacks()
        buildUI()
        refreshNow(force: true)
        window.setFrame(outerFrame, display: false)
        startRefreshLoop()
    }

    private func wireUpdaterCallbacks() {
        let prog = controller.progress
        updater.onProgressUpdate = { tid, detail, frac in
            _ = prog.upsert(id: tid, title: "Updating Lam Studio", detail: detail, progress: frac, status: "running")
        }
        updater.onProgressFinish = { tid, detail, isErr in
            prog.finish(id: tid, detail: detail, isError: isErr)
        }
        updater.onStateChanged = { [weak self] newState in
            self?.applyUpdateState(newState)
        }
    }

    public func checkForUpdatesAction() {
        show(stealFocus: true)
        Task { @MainActor [weak self] in
            await self?.updater.checkForUpdates(userInitiated: true)
        }
    }

    public func openExternalURLs(_ urls: [URL]) {
        guard !urls.isEmpty else { return }
        handleDroppedOrSelectedURLs(urls)
    }

    private func applyUpdateState(_ state: StageUpdateState) {
        switch state {
        case .idle:
            pendingUpdateManifest = nil
            updateCard.isHidden = true
        case .checking:
            showFeedback("Checking for updates…")
        case .upToDate(let cur):
            pendingUpdateManifest = nil
            updateCard.isHidden = true
            showFeedback("Up to date (v\(cur))")
        case .available(let manifest):
            pendingUpdateManifest = manifest
            let sha = manifest.commit.map { " (\($0.prefix(7)))" } ?? ""
            updateTitleLabel.stringValue = "Update available · v\(manifest.version)\(sha)"
            updateInstallBtn?.isEnabled = true
            updateInstallBtn?.title = "Install & Relaunch"
            updateCard.isHidden = false
        case .downloading(let frac, let manifest):
            pendingUpdateManifest = manifest
            updateTitleLabel.stringValue = "Downloading v\(manifest.version) (\(Int((frac * 100).rounded()))%)…"
            updateInstallBtn?.isEnabled = false
            updateCard.isHidden = false
        case .installing(let manifest):
            pendingUpdateManifest = manifest
            updateTitleLabel.stringValue = "Installing v\(manifest.version)…"
            updateInstallBtn?.isEnabled = false
            updateCard.isHidden = false
        case .error(let msg):
            if let m = pendingUpdateManifest {
                updateTitleLabel.stringValue = "Update available · v\(m.version) (retry)"
                updateInstallBtn?.title = "Retry Install"
                updateCard.isHidden = false
            }
            updateInstallBtn?.isEnabled = true
            showFeedback(msg, isError: true)
        }
        refreshNow(force: false)
    }

    @objc private func installUpdateAction() {
        guard let manifest = pendingUpdateManifest else { return }
        Task { @MainActor [weak self] in
            await self?.updater.downloadAndInstall(manifest)
        }
    }

    @objc private func dismissUpdateAction() {
        updater.dismissAvailableUpdate()
    }

    public func show(stealFocus: Bool) {
        if stealFocus {
            window.makeKeyAndOrderFront(nil)
            NSApplication.shared.activate(ignoringOtherApps: true)
        } else {
            window.orderFront(nil)
        }
        refreshNow(force: true)
    }

    public func recordClientConnected(label: String?) {
        if let label, !label.isEmpty {
            connectedClientLabel = label
        } else if connectedClientLabel == nil {
            connectedClientLabel = "MCP Agent"
        }
        lastActivityAt = Date()
        updateConnectionBadge()
    }

    public func recordActivity(_ event: StageActivityEvent) {
        if connectedClientLabel == nil {
            connectedClientLabel = "MCP Agent"
        }
        lastActivityAt = event.timestamp
        recentEvents.insert(event, at: 0)
        if recentEvents.count > 8 {
            recentEvents.removeLast(recentEvents.count - 8)
        }
        refreshNow(force: false)
    }

    // MARK: - Public Picker Actions (Also Wired to File Menu)

    @objc public func addFolderAction() {
        let panel = NSOpenPanel()
        panel.title = "Add Project Folder"
        panel.message = "Grant Laminate Stage & connected MCP agents access to a project directory."
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = true
        panel.canCreateDirectories = true
        panel.beginSheetModal(for: window) { [weak self] resp in
            guard resp == .OK, let self else { return }
            for url in panel.urls {
                self.controller.addProjectRoot(url.path)
            }
            self.showFeedback("Added \(panel.urls.count) folder\(panel.urls.count == 1 ? "" : "s")")
            self.refreshNow(force: true)
        }
    }

    @objc public func openFileAction() {
        let panel = NSOpenPanel()
        panel.title = "Open File or 3D Model"
        panel.message = "Open .stl/.obj 3D models (instant Metal preview), .npy arrays, SDF bricks, .lamp plugins, .lay files, or any file to share with your agent."
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.treatsFilePackagesAsDirectories = false
        panel.allowsMultipleSelection = true
        panel.beginSheetModal(for: window) { [weak self] resp in
            guard resp == .OK, let self else { return }
            self.handleDroppedOrSelectedURLs(panel.urls)
        }
    }

    @objc public func loadLampAction() {
        let panel = NSOpenPanel()
        panel.title = "Load .lamp Plugin"
        panel.message = "Select a compiled .lamp plugin bundle directory."
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.treatsFilePackagesAsDirectories = false
        panel.allowsMultipleSelection = true
        panel.beginSheetModal(for: window) { [weak self] resp in
            guard resp == .OK, let self else { return }
            var loadedCount = 0
            var lastErr: String?
            for url in panel.urls {
                do {
                    _ = try self.controller.loadLamp(directory: url.path)
                    loadedCount += 1
                } catch {
                    lastErr = error.localizedDescription
                }
            }
            if let err = lastErr {
                self.showFeedback(err, isError: true)
            } else if loadedCount > 0 {
                self.showFeedback("Loaded \(loadedCount) .lamp plugin\(loadedCount == 1 ? "" : "s")")
            }
            self.refreshNow(force: true)
        }
    }

    @objc public func saveWorkspaceAction() {
        let panel = NSSavePanel()
        panel.title = "Save Stage Workspace"
        panel.nameFieldStringValue = "workspace.lamstage.json"
        panel.canCreateDirectories = true
        panel.beginSheetModal(for: window) { [weak self] resp in
            guard resp == .OK, let url = panel.url, let self else { return }
            self.controller.buffers.approveFile(url.path)
            do {
                _ = try self.controller.saveWorkspace(to: url.path)
                self.showFeedback("Saved workspace \(url.lastPathComponent)")
            } catch {
                self.showFeedback(error.localizedDescription, isError: true)
            }
        }
    }

    @objc public func loadWorkspaceAction() {
        let panel = NSOpenPanel()
        panel.title = "Load Stage Workspace"
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.beginSheetModal(for: window) { [weak self] resp in
            guard resp == .OK, let url = panel.url, let self else { return }
            Task { @MainActor in
                do {
                    _ = try await self.controller.loadWorkspace(from: url.path, trustWorkspaceFile: true)
                    self.showFeedback("Restored \(url.lastPathComponent)")
                    self.refreshNow(force: true)
                } catch {
                    self.showFeedback(error.localizedDescription, isError: true)
                }
            }
        }
    }

    private func handleDroppedOrSelectedURLs(_ urls: [URL]) {
        Task { @MainActor [weak self] in
            guard let self else { return }
            var openedCount = 0
            var lastErr: String?
            for url in urls {
                do {
                    _ = try await self.controller.openUserFileAsync(url.path)
                    openedCount += 1
                } catch {
                    lastErr = error.localizedDescription
                }
            }
            if let err = lastErr {
                self.showFeedback(err, isError: true)
            } else if openedCount > 0 {
                self.showFeedback("Opened \(openedCount) item\(openedCount == 1 ? "" : "s")")
            }
            self.refreshNow(force: true)
        }
    }

    // MARK: - UI Construction (Full-Width, Low-Profile 4-Column Layout)

    private func buildUI() {
        let root = HubDropRootView(frame: window.contentLayoutRect) { [weak self] urls in
            self?.handleDroppedOrSelectedURLs(urls)
        }
        root.appearance = NSAppearance(named: .darkAqua)
        root.wantsLayer = true
        root.layer?.backgroundColor = NSColor(calibratedRed: 0.07, green: 0.08, blue: 0.10, alpha: 1.0).cgColor
        root.autoresizingMask = [.width, .height]
        window.contentView = root

        let mainStack = NSStackView()
        mainStack.orientation = .vertical
        mainStack.alignment = .leading
        mainStack.spacing = 8
        mainStack.translatesAutoresizingMaskIntoConstraints = false
        root.addSubview(mainStack)

        NSLayoutConstraint.activate([
            mainStack.topAnchor.constraint(equalTo: root.topAnchor, constant: 8),
            mainStack.leadingAnchor.constraint(equalTo: root.leadingAnchor, constant: 10),
            mainStack.trailingAnchor.constraint(equalTo: root.trailingAnchor, constant: -10),
            mainStack.bottomAnchor.constraint(equalTo: root.bottomAnchor, constant: -8),
        ])

        // 1. Compact Top Bar: Brand + Pairing Code & MCP Copy Buttons + Connection Status
        let topBar = NSStackView()
        topBar.orientation = .horizontal
        topBar.alignment = .centerY
        topBar.spacing = 8
        topBar.translatesAutoresizingMaskIntoConstraints = false

        let appTitle = NSTextField(labelWithString: "Lam Studio")
        appTitle.font = NSFont.systemFont(ofSize: 14, weight: .semibold)
        appTitle.textColor = NSColor(calibratedWhite: 0.96, alpha: 1.0)
        appTitle.setContentCompressionResistancePriority(.defaultHigh, for: .horizontal)

        let verSuffix = updater.isAppBundle ? " · v\(updater.currentVersion)" : ""
        let gpuSubtitle = NSTextField(labelWithString: controller.device.name + verSuffix)
        gpuSubtitle.font = NSFont.monospacedSystemFont(ofSize: 10, weight: .regular)
        gpuSubtitle.textColor = NSColor(calibratedWhite: 0.56, alpha: 1.0)
        configureTruncating(gpuSubtitle, mode: .byTruncatingTail)

        let codeWell = makeCard(
            bg: NSColor(calibratedRed: 0.05, green: 0.06, blue: 0.08, alpha: 1.0),
            border: NSColor(calibratedRed: 0.28, green: 0.56, blue: 0.92, alpha: 0.45),
            radius: 6
        )
        codeValueLabel.stringValue = sessionCode
        codeValueLabel.font = NSFont.monospacedSystemFont(ofSize: 13, weight: .bold)
        codeValueLabel.textColor = NSColor(calibratedRed: 0.48, green: 0.82, blue: 1.0, alpha: 1.0)
        codeValueLabel.alignment = .center
        codeValueLabel.isSelectable = true
        codeValueLabel.toolTip = "Session pairing code for connect_stage(code)"
        codeValueLabel.translatesAutoresizingMaskIntoConstraints = false
        codeWell.addSubview(codeValueLabel)
        NSLayoutConstraint.activate([
            codeValueLabel.topAnchor.constraint(equalTo: codeWell.topAnchor, constant: 3),
            codeValueLabel.bottomAnchor.constraint(equalTo: codeWell.bottomAnchor, constant: -3),
            codeValueLabel.leadingAnchor.constraint(equalTo: codeWell.leadingAnchor, constant: 8),
            codeValueLabel.trailingAnchor.constraint(equalTo: codeWell.trailingAnchor, constant: -8),
        ])

        let copyCodeBtn = makeActionButton("Code", action: #selector(copyCodeAction), tip: "Copy 6-character pairing code")
        let copyPromptBtn = makeActionButton("Prompt", action: #selector(copyPromptAction), tip: "Copy agent pairing prompt")
        let copyClaudeBtn = makeActionButton("Claude", action: #selector(copyClaudeCmdAction), tip: "Copy `claude mcp add` command")
        let copyCodexBtn = makeActionButton("Codex", action: #selector(copyCodexCmdAction), tip: "Copy `codex mcp add` command")
        let copyJsonBtn = makeActionButton("JSON", action: #selector(copyJsonAction), tip: "Copy MCP JSON config")

        copyFeedbackLabel.font = NSFont.systemFont(ofSize: 10.5, weight: .medium)
        copyFeedbackLabel.textColor = NSColor(calibratedRed: 0.35, green: 0.85, blue: 0.56, alpha: 1.0)
        copyFeedbackLabel.stringValue = ""
        configureTruncating(copyFeedbackLabel, mode: .byTruncatingTail)

        let topSpacer = NSView()
        topSpacer.setContentHuggingPriority(.init(1), for: .horizontal)
        topSpacer.setContentCompressionResistancePriority(.init(1), for: .horizontal)

        let pill = makeCard(bg: NSColor(calibratedRed: 0.11, green: 0.13, blue: 0.16, alpha: 1.0), radius: 10)
        let pillStack = NSStackView()
        pillStack.orientation = .horizontal
        pillStack.alignment = .centerY
        pillStack.spacing = 5
        pillStack.translatesAutoresizingMaskIntoConstraints = false
        pill.addSubview(pillStack)
        NSLayoutConstraint.activate([
            pillStack.topAnchor.constraint(equalTo: pill.topAnchor, constant: 3),
            pillStack.bottomAnchor.constraint(equalTo: pill.bottomAnchor, constant: -3),
            pillStack.leadingAnchor.constraint(equalTo: pill.leadingAnchor, constant: 8),
            pillStack.trailingAnchor.constraint(equalTo: pill.trailingAnchor, constant: -8),
        ])

        statusDot.wantsLayer = true
        statusDot.layer?.cornerRadius = 3.5
        statusDot.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            statusDot.widthAnchor.constraint(equalToConstant: 7),
            statusDot.heightAnchor.constraint(equalToConstant: 7),
        ])

        statusLabel.font = NSFont.systemFont(ofSize: 10.5, weight: .medium)
        statusLabel.textColor = NSColor(calibratedWhite: 0.88, alpha: 1.0)
        configureTruncating(statusLabel, mode: .byTruncatingTail)
        pillStack.addArrangedSubview(statusDot)
        pillStack.addArrangedSubview(statusLabel)

        topBar.addArrangedSubview(appTitle)
        topBar.addArrangedSubview(gpuSubtitle)
        topBar.addArrangedSubview(codeWell)
        topBar.addArrangedSubview(copyCodeBtn)
        topBar.addArrangedSubview(copyPromptBtn)
        topBar.addArrangedSubview(copyClaudeBtn)
        topBar.addArrangedSubview(copyCodexBtn)
        topBar.addArrangedSubview(copyJsonBtn)
        topBar.addArrangedSubview(copyFeedbackLabel)
        topBar.addArrangedSubview(topSpacer)
        topBar.addArrangedSubview(pill)

        mainStack.addArrangedSubview(topBar)
        topBar.widthAnchor.constraint(equalTo: mainStack.widthAnchor).isActive = true

        // 1a. Auto-Update Banner (auto-hidden when up to date)
        updateCard = makeCard(
            bg: NSColor(calibratedRed: 0.08, green: 0.16, blue: 0.14, alpha: 1.0),
            border: NSColor(calibratedRed: 0.28, green: 0.84, blue: 0.58, alpha: 0.45),
            radius: 7
        )
        let updRow = NSStackView()
        updRow.orientation = .horizontal
        updRow.alignment = .centerY
        updRow.spacing = 6
        updRow.translatesAutoresizingMaskIntoConstraints = false
        updateTitleLabel.font = NSFont.systemFont(ofSize: 11, weight: .semibold)
        updateTitleLabel.textColor = NSColor(calibratedRed: 0.52, green: 0.94, blue: 0.72, alpha: 1.0)
        configureTruncating(updateTitleLabel, mode: .byTruncatingTail)
        let updSpacer = NSView()
        updSpacer.setContentHuggingPriority(.init(1), for: .horizontal)
        let installBtn = makeActionButton("Install & Relaunch", action: #selector(installUpdateAction))
        self.updateInstallBtn = installBtn
        let laterBtn = makeActionButton("Later", action: #selector(dismissUpdateAction))
        updRow.addArrangedSubview(updateTitleLabel)
        updRow.addArrangedSubview(updSpacer)
        updRow.addArrangedSubview(installBtn)
        updRow.addArrangedSubview(laterBtn)
        updateCard.addSubview(updRow)
        pin(updRow, inside: updateCard, inset: 6)
        updateCard.isHidden = true
        mainStack.addArrangedSubview(updateCard)
        updateCard.widthAnchor.constraint(equalTo: mainStack.widthAnchor).isActive = true

        // 1b. Live Progress Bars Strip (auto-hidden when idle)
        progressCard = makeCard(
            bg: NSColor(calibratedRed: 0.095, green: 0.125, blue: 0.175, alpha: 1.0),
            border: NSColor(calibratedRed: 0.32, green: 0.64, blue: 1.0, alpha: 0.35),
            radius: 7
        )
        progressStack.orientation = .vertical
        progressStack.alignment = .leading
        progressStack.spacing = 4
        progressStack.translatesAutoresizingMaskIntoConstraints = false
        progressCard.addSubview(progressStack)
        pin(progressStack, inside: progressCard, inset: 7)
        progressCard.isHidden = true
        mainStack.addArrangedSubview(progressCard)
        progressCard.widthAnchor.constraint(equalTo: mainStack.widthAnchor).isActive = true

        // 2. 4 Equal-Width Columns Filling the Body
        let columnsRow = NSStackView()
        columnsRow.orientation = .horizontal
        columnsRow.distribution = .fillEqually
        columnsRow.alignment = .top
        columnsRow.spacing = 8
        columnsRow.translatesAutoresizingMaskIntoConstraints = false
        columnsRow.setContentHuggingPriority(.defaultLow, for: .vertical)
        columnsRow.setContentCompressionResistancePriority(.defaultLow, for: .vertical)

        let wsCard = makeColumnCard(
            headerLabel: workspaceHeaderLabel,
            buttons: [
                makeActionButton("+Dir", action: #selector(addFolderAction), tip: "Add approved project folder (⌘⇧O)"),
                makeActionButton("Open", action: #selector(openFileAction), tip: "Open file or 3D model (⌘O)"),
            ],
            listStack: workspaceStack
        )
        let pluginsCard = makeColumnCard(
            headerLabel: pluginsHeaderLabel,
            buttons: [
                makeActionButton("+Load", action: #selector(loadLampAction), tip: "Load compiled .lamp plugin"),
            ],
            listStack: pluginsStack
        )
        let linkBtn = makeActionButton("Link", action: #selector(toggleLinkCamerasAction), tip: "Link / unlink cameras across open views")
        self.linkCamsBtn = linkBtn
        let viewsCard = makeColumnCard(
            headerLabel: viewsHeaderLabel,
            buttons: [
                linkBtn,
                makeActionButton("Tile", action: #selector(tileViewsAction), tip: "Tile open views (⌘⇧T)"),
                makeActionButton("Clear", action: #selector(closeAllViewsAction), tip: "Close all open views (⌘⇧W)"),
            ],
            listStack: viewsStack
        )
        let capCard = makeColumnCard(
            headerLabel: capturesHeaderLabel,
            buttons: [
                makeActionButton("Photo", action: #selector(captureActivePhotoBtnAction), tip: "Capture photo of active view (⌘⇧P)"),
                makeActionButton("Rec", action: #selector(toggleActiveRecBtnAction), tip: "Start / stop live MP4 recording (⌘⇧R)"),
                makeActionButton("Dir", action: #selector(revealCapturesDirAction), tip: "Open captures folder in Finder"),
            ],
            listStack: capturesStack
        )

        for col in [wsCard, viewsCard, capCard, pluginsCard] {
            columnsRow.addArrangedSubview(col)
            col.heightAnchor.constraint(equalTo: columnsRow.heightAnchor).isActive = true
        }

        mainStack.addArrangedSubview(columnsRow)
        columnsRow.widthAnchor.constraint(equalTo: mainStack.widthAnchor).isActive = true
        let colMinH = columnsRow.heightAnchor.constraint(greaterThanOrEqualToConstant: 80)
        colMinH.priority = .defaultLow
        colMinH.isActive = true

        // 3. Slim Bottom Status Strip (Runtime Summary + Latest MCP Activity)
        let footRow = NSStackView()
        footRow.orientation = .horizontal
        footRow.alignment = .centerY
        footRow.spacing = 10
        footRow.translatesAutoresizingMaskIntoConstraints = false

        runtimeSummaryLabel.font = NSFont.monospacedSystemFont(ofSize: 10, weight: .regular)
        runtimeSummaryLabel.textColor = NSColor(calibratedWhite: 0.62, alpha: 1.0)
        configureTruncating(runtimeSummaryLabel, mode: .byTruncatingTail)

        latestActivityLabel.font = NSFont.monospacedSystemFont(ofSize: 10, weight: .regular)
        latestActivityLabel.textColor = NSColor(calibratedWhite: 0.56, alpha: 1.0)
        latestActivityLabel.alignment = .right
        configureTruncating(latestActivityLabel, mode: .byTruncatingMiddle)

        footRow.addArrangedSubview(runtimeSummaryLabel)
        footRow.addArrangedSubview(latestActivityLabel)
        mainStack.addArrangedSubview(footRow)
        footRow.widthAnchor.constraint(equalTo: mainStack.widthAnchor).isActive = true
    }

    private func makeColumnCard(headerLabel: NSTextField, buttons: [NSButton], listStack: NSStackView) -> NSView {
        let card = makeCard()
        card.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        card.setContentCompressionResistancePriority(.defaultLow, for: .vertical)

        let cardStack = NSStackView()
        cardStack.orientation = .vertical
        cardStack.alignment = .leading
        cardStack.spacing = 6
        cardStack.translatesAutoresizingMaskIntoConstraints = false
        card.addSubview(cardStack)
        pin(cardStack, inside: card, inset: 8)

        let topRow = NSStackView()
        topRow.orientation = .horizontal
        topRow.alignment = .centerY
        topRow.spacing = 4
        topRow.translatesAutoresizingMaskIntoConstraints = false

        headerLabel.font = NSFont.systemFont(ofSize: 10, weight: .semibold)
        headerLabel.textColor = NSColor(calibratedWhite: 0.62, alpha: 1.0)
        configureTruncating(headerLabel, mode: .byTruncatingTail)

        let spacer = NSView()
        spacer.setContentHuggingPriority(.init(1), for: .horizontal)
        spacer.setContentCompressionResistancePriority(.init(1), for: .horizontal)

        topRow.addArrangedSubview(headerLabel)
        topRow.addArrangedSubview(spacer)
        for btn in buttons {
            btn.setContentCompressionResistancePriority(.defaultHigh, for: .horizontal)
            topRow.addArrangedSubview(btn)
        }
        cardStack.addArrangedSubview(topRow)
        topRow.widthAnchor.constraint(equalTo: cardStack.widthAnchor).isActive = true

        listStack.orientation = .vertical
        listStack.alignment = .leading
        listStack.spacing = 4
        listStack.translatesAutoresizingMaskIntoConstraints = false

        let scroll = makeScrollContainer(for: listStack)
        cardStack.addArrangedSubview(scroll)
        scroll.widthAnchor.constraint(equalTo: cardStack.widthAnchor).isActive = true
        return card
    }

    private func makeScrollContainer(for stack: NSStackView) -> NSScrollView {
        let scroll = NonPropagatingScrollView()
        scroll.drawsBackground = false
        scroll.hasVerticalScroller = true
        scroll.autohidesScrollers = true
        scroll.borderType = .noBorder
        scroll.translatesAutoresizingMaskIntoConstraints = false
        scroll.setContentHuggingPriority(.defaultLow, for: .vertical)
        scroll.setContentCompressionResistancePriority(.init(1), for: .vertical)
        scroll.setContentCompressionResistancePriority(.init(1), for: .horizontal)

        let clipDoc = FlippedContainerView()
        clipDoc.translatesAutoresizingMaskIntoConstraints = false
        clipDoc.addSubview(stack)
        NSLayoutConstraint.activate([
            stack.topAnchor.constraint(equalTo: clipDoc.topAnchor),
            stack.leadingAnchor.constraint(equalTo: clipDoc.leadingAnchor),
            stack.trailingAnchor.constraint(equalTo: clipDoc.trailingAnchor),
            stack.bottomAnchor.constraint(equalTo: clipDoc.bottomAnchor),
        ])
        scroll.documentView = clipDoc
        let matchW = clipDoc.widthAnchor.constraint(equalTo: scroll.contentView.widthAnchor)
        matchW.priority = .defaultHigh
        matchW.isActive = true
        return scroll
    }

    private func configureTruncating(_ lbl: NSTextField, mode: NSLineBreakMode = .byTruncatingTail) {
        lbl.usesSingleLineMode = true
        lbl.cell?.wraps = false
        lbl.cell?.isScrollable = false
        lbl.lineBreakMode = mode
        lbl.setContentCompressionResistancePriority(.init(1), for: .horizontal)
        lbl.setContentHuggingPriority(.init(1), for: .horizontal)
    }

    private func makeEmptyHint(_ text: String) -> NSTextField {
        let empty = AutoWrappingLabel(wrappingLabelWithString: text)
        empty.font = NSFont.systemFont(ofSize: 10.5)
        empty.textColor = NSColor(calibratedWhite: 0.48, alpha: 1.0)
        empty.setContentCompressionResistancePriority(.init(1), for: .horizontal)
        return empty
    }

    private func makeCard(
        bg: NSColor = NSColor(calibratedRed: 0.10, green: 0.115, blue: 0.145, alpha: 1.0),
        border: NSColor = NSColor(calibratedWhite: 1.0, alpha: 0.08),
        radius: CGFloat = 8
    ) -> NSView {
        let v = NSView()
        v.wantsLayer = true
        v.layer?.backgroundColor = bg.cgColor
        v.layer?.cornerRadius = radius
        v.layer?.borderWidth = 1
        v.layer?.borderColor = border.cgColor
        v.translatesAutoresizingMaskIntoConstraints = false
        return v
    }

    private func makeActionButton(_ title: String, action: Selector, tip: String? = nil) -> NSButton {
        let btn = NSButton(title: title, target: self, action: action)
        btn.bezelStyle = .rounded
        btn.controlSize = .mini
        btn.font = NSFont.systemFont(ofSize: 10.5, weight: .medium)
        if let tip { btn.toolTip = tip }
        return btn
    }

    private func pin(_ child: NSView, inside parent: NSView, inset: CGFloat) {
        NSLayoutConstraint.activate([
            child.topAnchor.constraint(equalTo: parent.topAnchor, constant: inset),
            child.bottomAnchor.constraint(equalTo: parent.bottomAnchor, constant: -inset),
            child.leadingAnchor.constraint(equalTo: parent.leadingAnchor, constant: inset),
            child.trailingAnchor.constraint(equalTo: parent.trailingAnchor, constant: -inset),
        ])
    }

    // MARK: - Live State Refresh

    private func startRefreshLoop() {
        refreshTask?.cancel()
        refreshTask = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(750))
                guard let self else { return }
                self.refreshNow(force: false)
            }
        }
    }

    public func refreshNow(force: Bool) {
        updateConnectionBadge()
        updateProgressBars(force: force)
        updateWorkspace(force: force)
        updateLoadedPlugins(force: force)
        updateOpenViews(force: force)
        updateCaptures(force: force)
        updateRuntimeAndActivity()
    }

    private func updateProgressBars(force: Bool) {
        let tasks = controller.progress.list(includeRecentlyFinishedSec: 6.0)
        progressCard.isHidden = tasks.isEmpty
        guard !tasks.isEmpty else {
            lastRenderedProgressSignature = ""
            return
        }
        let sig = tasks.map {
            let p = $0.progress.map { String(format: "%.3f", $0) } ?? "ind"
            return "\($0.id)|\($0.title)|\($0.detail)|\(p)|\($0.status)"
        }.joined(separator: ";")
        guard force || sig != lastRenderedProgressSignature else { return }
        lastRenderedProgressSignature = sig

        for v in progressStack.arrangedSubviews {
            progressStack.removeArrangedSubview(v)
            v.removeFromSuperview()
        }

        for t in tasks.prefix(2) {
            let block = NSStackView()
            block.orientation = .vertical
            block.alignment = .leading
            block.spacing = 2
            block.translatesAutoresizingMaskIntoConstraints = false

            let top = NSStackView()
            top.orientation = .horizontal
            top.alignment = .centerY
            top.spacing = 6

            let icon = t.status == "done" ? "✓" : (t.status == "error" ? "✗" : "◌")
            let titleLbl = NSTextField(labelWithString: "\(icon) \(t.title)")
            titleLbl.font = NSFont.systemFont(ofSize: 11, weight: .semibold)
            titleLbl.textColor = t.status == "error"
                ? NSColor(calibratedRed: 0.98, green: 0.48, blue: 0.48, alpha: 1.0)
                : (t.status == "done"
                    ? NSColor(calibratedRed: 0.42, green: 0.88, blue: 0.58, alpha: 1.0)
                    : NSColor(calibratedWhite: 0.94, alpha: 1.0))
            configureTruncating(titleLbl, mode: .byTruncatingTail)

            let pctText: String
            if let p = t.progress {
                pctText = "\(Int((p * 100.0).rounded()))%"
            } else {
                pctText = String(format: "%.1fs", t.elapsedSec)
            }
            let rightLbl = NSTextField(labelWithString: t.detail.isEmpty ? pctText : "\(t.detail)  ·  \(pctText)")
            rightLbl.font = NSFont.monospacedSystemFont(ofSize: 10, weight: .regular)
            rightLbl.textColor = NSColor(calibratedWhite: 0.68, alpha: 1.0)
            configureTruncating(rightLbl, mode: .byTruncatingMiddle)

            let sp = NSView()
            sp.setContentHuggingPriority(.init(1), for: .horizontal)
            top.addArrangedSubview(titleLbl)
            top.addArrangedSubview(sp)
            top.addArrangedSubview(rightLbl)
            block.addArrangedSubview(top)
            top.widthAnchor.constraint(equalTo: block.widthAnchor).isActive = true

            let bar = NSProgressIndicator()
            bar.style = .bar
            bar.controlSize = .small
            bar.minValue = 0.0
            bar.maxValue = 1.0
            if let p = t.progress {
                bar.isIndeterminate = false
                bar.doubleValue = p
            } else if t.status == "running" {
                bar.isIndeterminate = true
                bar.startAnimation(nil)
            } else {
                bar.isIndeterminate = false
                bar.doubleValue = 1.0
            }
            bar.translatesAutoresizingMaskIntoConstraints = false
            block.addArrangedSubview(bar)
            bar.widthAnchor.constraint(equalTo: block.widthAnchor).isActive = true

            progressStack.addArrangedSubview(block)
            block.widthAnchor.constraint(equalTo: progressStack.widthAnchor).isActive = true
        }
    }

    private func updateLoadedPlugins(force: Bool) {
        let lamps = controller.listLoadedLamps()
        pluginsHeaderLabel.stringValue = ".LAMP (\(lamps.count))"

        let sig = lamps.map { "\($0.name)|\($0.kind)|\($0.detail)|\($0.fileExtensions.joined(separator: ","))|\($0.sourceDirectory ?? "")" }.joined(separator: ";")
        guard force || sig != lastRenderedPluginsSignature else { return }
        lastRenderedPluginsSignature = sig

        for v in pluginsStack.arrangedSubviews {
            pluginsStack.removeArrangedSubview(v)
            v.removeFromSuperview()
        }

        if lamps.isEmpty {
            let empty = makeEmptyHint("No .lamp plugins loaded — compile a .lay or MSL shader via MCP, or load a .lamp.")
            pluginsStack.addArrangedSubview(empty)
            empty.widthAnchor.constraint(equalTo: pluginsStack.widthAnchor).isActive = true
            return
        }

        for lamp in lamps {
            let row = makePluginRow(lamp: lamp)
            pluginsStack.addArrangedSubview(row)
            row.widthAnchor.constraint(equalTo: pluginsStack.widthAnchor).isActive = true
        }
    }

    private func makePluginRow(lamp: StageLoadedLampSummary) -> NSView {
        let card = makeCard(
            bg: NSColor(calibratedRed: 0.125, green: 0.145, blue: 0.18, alpha: 1.0),
            border: NSColor(calibratedWhite: 1.0, alpha: 0.06),
            radius: 6
        )
        let row = NSStackView()
        row.orientation = .horizontal
        row.alignment = .centerY
        row.spacing = 6
        row.translatesAutoresizingMaskIntoConstraints = false
        card.addSubview(row)
        NSLayoutConstraint.activate([
            row.topAnchor.constraint(equalTo: card.topAnchor, constant: 4),
            row.bottomAnchor.constraint(equalTo: card.bottomAnchor, constant: -4),
            row.leadingAnchor.constraint(equalTo: card.leadingAnchor, constant: 6),
            row.trailingAnchor.constraint(equalTo: card.trailingAnchor, constant: -6),
        ])

        let isShader = (lamp.kind == "msl_shader")
        let isFileProvider = (lamp.kind == "file_provider")
        let badgeText = isShader ? "MSL" : (isFileProvider ? "EXT" : "LAY")
        let badgeColor = isShader
            ? NSColor(calibratedRed: 0.52, green: 0.85, blue: 1.0, alpha: 1.0)
            : (isFileProvider
                ? NSColor(calibratedRed: 0.96, green: 0.76, blue: 0.36, alpha: 1.0)
                : NSColor(calibratedRed: 0.56, green: 0.90, blue: 0.64, alpha: 1.0))
        let badge = makeBadge(badgeText, color: badgeColor)

        let infoStack = NSStackView()
        infoStack.orientation = .vertical
        infoStack.alignment = .leading
        infoStack.spacing = 1
        infoStack.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)

        let nameLbl = NSTextField(labelWithString: "\(lamp.name).lamp")
        nameLbl.font = NSFont.systemFont(ofSize: 11, weight: .medium)
        nameLbl.textColor = NSColor(calibratedWhite: 0.94, alpha: 1.0)
        nameLbl.toolTip = lamp.sourceDirectory
        configureTruncating(nameLbl, mode: .byTruncatingTail)

        let extSuffix: String = (!isFileProvider && !lamp.fileExtensions.isEmpty)
            ? " · \(lamp.fileExtensions.prefix(3).joined(separator: " "))"
            : ""
        let subText = (lamp.isPrecompiled ? "⚡ " : "") + lamp.detail + extSuffix
        let subLbl = NSTextField(labelWithString: subText)
        subLbl.font = NSFont.monospacedSystemFont(ofSize: 9.5, weight: .regular)
        subLbl.textColor = NSColor(calibratedWhite: 0.58, alpha: 1.0)
        configureTruncating(subLbl, mode: .byTruncatingTail)

        infoStack.addArrangedSubview(nameLbl)
        infoStack.addArrangedSubview(subLbl)

        row.addArrangedSubview(badge)
        row.addArrangedSubview(infoStack)
        if isShader {
            row.addArrangedSubview(TaggedActionButton(title: "View", payload: lamp.name, target: self, action: #selector(openShaderLampAction(_:))))
        }
        if let dir = lamp.sourceDirectory {
            row.addArrangedSubview(TaggedActionButton(title: "↻", payload: dir, target: self, action: #selector(reloadLampAction(_:)), tip: "Reload \(lamp.name).lamp"))
            row.addArrangedSubview(TaggedActionButton(title: "Show", payload: dir, target: self, action: #selector(revealPathAction(_:))))
        }
        return card
    }

    private func updateConnectionBadge() {
        if let label = connectedClientLabel {
            statusDot.layer?.backgroundColor = NSColor(calibratedRed: 0.25, green: 0.84, blue: 0.50, alpha: 1.0).cgColor
            statusLabel.stringValue = label
        } else {
            statusDot.layer?.backgroundColor = NSColor(calibratedRed: 0.94, green: 0.68, blue: 0.24, alpha: 1.0).cgColor
            statusLabel.stringValue = "Waiting"
        }
    }

    private func updateWorkspace(force: Bool) {
        let roots = controller.listUserProjectRoots()
        let files = controller.listOpenedFiles()
        workspaceHeaderLabel.stringValue = "FILES (\(roots.count + files.count))"

        if force || cachedFileProviderPluginSig != lastRenderedPluginsSignature {
            cachedFileProviderCounts.removeAll(keepingCapacity: true)
            cachedFileProviderPluginSig = lastRenderedPluginsSignature
        }
        let sig = roots.joined(separator: "|") + "::" + lastRenderedPluginsSignature + "::" + files.map { f in
            let pCount: Int
            if let cached = cachedFileProviderCounts[f.path] {
                pCount = cached
            } else {
                let n = controller.listFileProviders(path: f.path).count
                cachedFileProviderCounts[f.path] = n
                pCount = n
            }
            return "\(f.id)|\(f.path)|\(f.summary)|\(f.viewId ?? "")|\(pCount)"
        }.joined(separator: ";")
        guard force || sig != lastRenderedWorkspaceSignature else { return }
        lastRenderedWorkspaceSignature = sig

        for v in workspaceStack.arrangedSubviews {
            workspaceStack.removeArrangedSubview(v)
            v.removeFromSuperview()
        }

        if roots.isEmpty && files.isEmpty {
            let empty = makeEmptyHint("Drop folders or 3D models (.stl, .obj, .npy, .lay, .lamp) anywhere on this window.")
            workspaceStack.addArrangedSubview(empty)
            empty.widthAnchor.constraint(equalTo: workspaceStack.widthAnchor).isActive = true
            return
        }

        for r in roots {
            let row = makeProjectRootRow(path: r)
            workspaceStack.addArrangedSubview(row)
            row.widthAnchor.constraint(equalTo: workspaceStack.widthAnchor).isActive = true
        }
        for f in files {
            let row = makeOpenedFileRow(file: f)
            workspaceStack.addArrangedSubview(row)
            row.widthAnchor.constraint(equalTo: workspaceStack.widthAnchor).isActive = true
        }
    }

    private func makeProjectRootRow(path: String) -> NSView {
        let card = makeCard(
            bg: NSColor(calibratedRed: 0.125, green: 0.145, blue: 0.18, alpha: 1.0),
            border: NSColor(calibratedWhite: 1.0, alpha: 0.06),
            radius: 6
        )
        let row = NSStackView()
        row.orientation = .horizontal
        row.alignment = .centerY
        row.spacing = 6
        row.translatesAutoresizingMaskIntoConstraints = false
        card.addSubview(row)
        NSLayoutConstraint.activate([
            row.topAnchor.constraint(equalTo: card.topAnchor, constant: 4),
            row.bottomAnchor.constraint(equalTo: card.bottomAnchor, constant: -4),
            row.leadingAnchor.constraint(equalTo: card.leadingAnchor, constant: 6),
            row.trailingAnchor.constraint(equalTo: card.trailingAnchor, constant: -6),
        ])

        let badge = makeBadge("DIR", color: NSColor(calibratedRed: 0.95, green: 0.78, blue: 0.40, alpha: 1.0))

        let lbl = NSTextField(labelWithString: abbreviatePath(path))
        lbl.font = NSFont.monospacedSystemFont(ofSize: 10.5, weight: .regular)
        lbl.textColor = NSColor(calibratedWhite: 0.88, alpha: 1.0)
        lbl.toolTip = path
        configureTruncating(lbl, mode: .byTruncatingMiddle)

        let rmBtn = TaggedActionButton(title: "×", payload: path, target: self, action: #selector(removeRootAction(_:)))
        row.addArrangedSubview(badge)
        row.addArrangedSubview(lbl)
        row.addArrangedSubview(rmBtn)
        return card
    }

    private func makeOpenedFileRow(file: StageOpenedFile) -> NSView {
        let card = makeCard(
            bg: NSColor(calibratedRed: 0.125, green: 0.145, blue: 0.18, alpha: 1.0),
            border: NSColor(calibratedWhite: 1.0, alpha: 0.06),
            radius: 6
        )
        let row = NSStackView()
        row.orientation = .horizontal
        row.alignment = .centerY
        row.spacing = 6
        row.translatesAutoresizingMaskIntoConstraints = false
        card.addSubview(row)
        NSLayoutConstraint.activate([
            row.topAnchor.constraint(equalTo: card.topAnchor, constant: 4),
            row.bottomAnchor.constraint(equalTo: card.bottomAnchor, constant: -4),
            row.leadingAnchor.constraint(equalTo: card.leadingAnchor, constant: 6),
            row.trailingAnchor.constraint(equalTo: card.trailingAnchor, constant: -6),
        ])

        let (tag, col): (String, NSColor) = {
            switch file.kind {
            case "model_3d": return ("3D", NSColor(calibratedRed: 0.72, green: 0.62, blue: 1.0, alpha: 1.0))
            case "sdf_brick": return ("SDF", NSColor(calibratedRed: 0.48, green: 0.88, blue: 0.78, alpha: 1.0))
            case "npy": return ("NPY", NSColor(calibratedRed: 0.52, green: 0.82, blue: 1.0, alpha: 1.0))
            case "plugin", "lay": return ("LAM", NSColor(calibratedRed: 0.56, green: 0.90, blue: 0.64, alpha: 1.0))
            default: return ("FILE", NSColor(calibratedWhite: 0.78, alpha: 1.0))
            }
        }()
        let badge = makeBadge(tag, color: col)

        let infoStack = NSStackView()
        infoStack.orientation = .vertical
        infoStack.alignment = .leading
        infoStack.spacing = 1
        infoStack.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)

        let nameLbl = NSTextField(labelWithString: file.name)
        nameLbl.font = NSFont.systemFont(ofSize: 11, weight: .medium)
        nameLbl.textColor = NSColor(calibratedWhite: 0.94, alpha: 1.0)
        nameLbl.toolTip = file.path
        configureTruncating(nameLbl, mode: .byTruncatingMiddle)

        let subLbl = NSTextField(labelWithString: file.summary)
        subLbl.font = NSFont.monospacedSystemFont(ofSize: 9.5, weight: .regular)
        subLbl.textColor = NSColor(calibratedWhite: 0.58, alpha: 1.0)
        configureTruncating(subLbl, mode: .byTruncatingTail)

        infoStack.addArrangedSubview(nameLbl)
        infoStack.addArrangedSubview(subLbl)

        row.addArrangedSubview(badge)
        row.addArrangedSubview(infoStack)
        if let vid = file.viewId {
            row.addArrangedSubview(TaggedActionButton(title: "View", payload: vid, target: self, action: #selector(focusViewAction(_:))))
        }
        let matchingProviders = controller.listFileProviders(path: file.path)
        if !matchingProviders.isEmpty {
            row.addArrangedSubview(TaggedActionButton(
                title: "Run ▾",
                payload: file.path,
                target: self,
                action: #selector(showFileProvidersMenuAction(_:)),
                tip: "Run a .lamp file provider on \(file.name)"
            ))
        }
        row.addArrangedSubview(TaggedActionButton(title: "Path", payload: file.path, target: self, action: #selector(copyFilePathAction(_:))))
        row.addArrangedSubview(TaggedActionButton(title: "×", payload: file.id, target: self, action: #selector(removeFileAction(_:))))
        return card
    }

    private func makeBadge(_ text: String, color: NSColor) -> NSTextField {
        let badge = NSTextField(labelWithString: text)
        badge.font = NSFont.monospacedSystemFont(ofSize: 9.5, weight: .bold)
        badge.alignment = .center
        badge.textColor = color
        badge.wantsLayer = true
        badge.layer?.backgroundColor = NSColor(calibratedWhite: 1.0, alpha: 0.07).cgColor
        badge.layer?.cornerRadius = 4
        badge.translatesAutoresizingMaskIntoConstraints = false
        badge.widthAnchor.constraint(equalToConstant: 34).isActive = true
        return badge
    }

    private func abbreviatePath(_ path: String) -> String {
        let home = NSHomeDirectory()
        if path == home { return "~" }
        if path.hasPrefix(home + "/") {
            return "~" + String(path.dropFirst(home.count))
        }
        return path
    }

    private func updateOpenViews(force: Bool) {
        let summaries = controller.views.listSummaries()
        let links = controller.views.listCameraLinks()
        let isLinked = !links.isEmpty
        linkCamsBtn?.title = isLinked ? "Unlink" : "Link"
        viewsHeaderLabel.stringValue = "VIEWS (\(summaries.count))"

        let sig = summaries.map {
            "\($0.id)|\($0.title)|\($0.mode)|\($0.width)x\($0.height)|\($0.isRecording)|\(controller.views.cameraGroup(for: $0.id) ?? "")"
        }.joined(separator: ";")
        guard force || sig != lastRenderedViewSignature else { return }
        lastRenderedViewSignature = sig

        for v in viewsStack.arrangedSubviews {
            viewsStack.removeArrangedSubview(v)
            v.removeFromSuperview()
        }

        if summaries.isEmpty {
            let empty = makeEmptyHint("No views open yet — drop a 3D model or ask your agent to render.")
            viewsStack.addArrangedSubview(empty)
            empty.widthAnchor.constraint(equalTo: viewsStack.widthAnchor).isActive = true
            return
        }

        for s in summaries {
            let row = makeViewRow(summary: s)
            viewsStack.addArrangedSubview(row)
            row.widthAnchor.constraint(equalTo: viewsStack.widthAnchor).isActive = true
        }
    }

    private func makeViewRow(summary: StageViewSummary) -> NSView {
        let card = makeCard(
            bg: NSColor(calibratedRed: 0.13, green: 0.15, blue: 0.19, alpha: 1.0),
            border: NSColor(calibratedWhite: 1.0, alpha: 0.06),
            radius: 6
        )
        let row = NSStackView()
        row.orientation = .horizontal
        row.alignment = .centerY
        row.spacing = 5
        row.translatesAutoresizingMaskIntoConstraints = false
        card.addSubview(row)
        NSLayoutConstraint.activate([
            row.topAnchor.constraint(equalTo: card.topAnchor, constant: 4),
            row.bottomAnchor.constraint(equalTo: card.bottomAnchor, constant: -4),
            row.leadingAnchor.constraint(equalTo: card.leadingAnchor, constant: 6),
            row.trailingAnchor.constraint(equalTo: card.trailingAnchor, constant: -6),
        ])

        let (tag, col): (String, NSColor) = {
            switch summary.mode {
            case "shader": return ("MSL", NSColor(calibratedRed: 0.52, green: 0.85, blue: 1.0, alpha: 1.0))
            case "kernel": return ("LAM", NSColor(calibratedRed: 0.56, green: 0.90, blue: 0.64, alpha: 1.0))
            case "mesh": return ("3D", NSColor(calibratedRed: 0.72, green: 0.62, blue: 1.0, alpha: 1.0))
            case "plot": return ("PLT", NSColor(calibratedRed: 0.98, green: 0.80, blue: 0.36, alpha: 1.0))
            case "diff": return ("DIF", NSColor(calibratedRed: 0.98, green: 0.54, blue: 0.74, alpha: 1.0))
            default: return ("—", NSColor(calibratedWhite: 0.70, alpha: 1.0))
            }
        }()
        let badge = makeBadge(tag, color: col)

        let infoStack = NSStackView()
        infoStack.orientation = .vertical
        infoStack.alignment = .leading
        infoStack.spacing = 1
        infoStack.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)

        let titleLbl = NSTextField(labelWithString: summary.title.isEmpty ? summary.id : summary.title)
        titleLbl.font = NSFont.systemFont(ofSize: 11, weight: .medium)
        titleLbl.textColor = NSColor(calibratedWhite: 0.94, alpha: 1.0)
        configureTruncating(titleLbl, mode: .byTruncatingTail)

        let grpTag = controller.views.cameraGroup(for: summary.id).map { " · 🔗\($0)" } ?? ""
        let subLbl = NSTextField(labelWithString: "\(summary.id) · \(summary.width)×\(summary.height)\(grpTag)")
        subLbl.font = NSFont.monospacedSystemFont(ofSize: 9.5, weight: .regular)
        subLbl.textColor = NSColor(calibratedWhite: 0.58, alpha: 1.0)
        configureTruncating(subLbl, mode: .byTruncatingTail)

        infoStack.addArrangedSubview(titleLbl)
        infoStack.addArrangedSubview(subLbl)

        row.addArrangedSubview(badge)
        row.addArrangedSubview(infoStack)
        row.addArrangedSubview(TaggedActionButton(title: "📷", payload: summary.id, target: self, action: #selector(captureViewPhotoAction(_:)), tip: "Capture PNG photo"))
        let recBtn = TaggedActionButton(
            title: summary.isRecording ? "■" : "●",
            payload: summary.id,
            target: self,
            action: #selector(toggleViewRecAction(_:)),
            tip: summary.isRecording ? "Stop recording" : "Record live MP4"
        )
        if summary.isRecording {
            recBtn.contentTintColor = NSColor(calibratedRed: 1.0, green: 0.36, blue: 0.36, alpha: 1.0)
        }
        row.addArrangedSubview(recBtn)
        row.addArrangedSubview(TaggedActionButton(title: "Focus", payload: summary.id, target: self, action: #selector(focusViewAction(_:))))
        row.addArrangedSubview(TaggedActionButton(title: "×", payload: summary.id, target: self, action: #selector(closeViewAction(_:))))
        return card
    }

    private func updateCaptures(force: Bool) {
        let items = controller.captures.list()
        capturesHeaderLabel.stringValue = "CAPTURES (\(items.count))"

        let sig = items.map { "\($0.id)|\($0.name)|\($0.byteLength)" }.joined(separator: ";")
        guard force || sig != lastRenderedCapturesSignature else { return }
        lastRenderedCapturesSignature = sig

        for v in capturesStack.arrangedSubviews {
            capturesStack.removeArrangedSubview(v)
            v.removeFromSuperview()
        }

        if items.isEmpty {
            let empty = makeEmptyHint("No captures yet — press ⌘⇧P for a photo or ⌘⇧R to record MP4.")
            capturesStack.addArrangedSubview(empty)
            empty.widthAnchor.constraint(equalTo: capturesStack.widthAnchor).isActive = true
            return
        }

        for item in items {
            let row = makeCaptureRow(item: item)
            capturesStack.addArrangedSubview(row)
            row.widthAnchor.constraint(equalTo: capturesStack.widthAnchor).isActive = true
        }
    }

    private func makeCaptureRow(item: StageCaptureItem) -> NSView {
        let card = makeCard(
            bg: NSColor(calibratedRed: 0.125, green: 0.145, blue: 0.18, alpha: 1.0),
            border: NSColor(calibratedWhite: 1.0, alpha: 0.06),
            radius: 6
        )
        let row = NSStackView()
        row.orientation = .horizontal
        row.alignment = .centerY
        row.spacing = 6
        row.translatesAutoresizingMaskIntoConstraints = false
        card.addSubview(row)
        NSLayoutConstraint.activate([
            row.topAnchor.constraint(equalTo: card.topAnchor, constant: 4),
            row.bottomAnchor.constraint(equalTo: card.bottomAnchor, constant: -4),
            row.leadingAnchor.constraint(equalTo: card.leadingAnchor, constant: 6),
            row.trailingAnchor.constraint(equalTo: card.trailingAnchor, constant: -6),
        ])

        let isVideo = (item.kind == "video")
        let badge = makeBadge(
            isVideo ? "VID" : "IMG",
            color: isVideo
                ? NSColor(calibratedRed: 1.0, green: 0.52, blue: 0.44, alpha: 1.0)
                : NSColor(calibratedRed: 0.48, green: 0.86, blue: 0.98, alpha: 1.0)
        )

        let infoStack = NSStackView()
        infoStack.orientation = .vertical
        infoStack.alignment = .leading
        infoStack.spacing = 1
        infoStack.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)

        let nameLbl = NSTextField(labelWithString: item.name)
        nameLbl.font = NSFont.systemFont(ofSize: 11, weight: .medium)
        nameLbl.textColor = NSColor(calibratedWhite: 0.94, alpha: 1.0)
        nameLbl.toolTip = item.path
        configureTruncating(nameLbl, mode: .byTruncatingMiddle)

        let sizeStr = ByteCountFormatter.string(fromByteCount: Int64(item.byteLength), countStyle: .file)
        let detail: String
        if let dur = item.durationSec {
            detail = String(format: "%d×%d · %.1fs · %@", item.width, item.height, dur, sizeStr)
        } else if item.width > 0 && item.height > 0 {
            detail = "\(item.width)×\(item.height) · \(sizeStr)"
        } else {
            detail = sizeStr
        }
        let subLbl = NSTextField(labelWithString: detail)
        subLbl.font = NSFont.monospacedSystemFont(ofSize: 9.5, weight: .regular)
        subLbl.textColor = NSColor(calibratedWhite: 0.58, alpha: 1.0)
        configureTruncating(subLbl, mode: .byTruncatingTail)

        infoStack.addArrangedSubview(nameLbl)
        infoStack.addArrangedSubview(subLbl)

        row.addArrangedSubview(badge)
        row.addArrangedSubview(infoStack)
        row.addArrangedSubview(TaggedActionButton(title: "View", payload: item.id, target: self, action: #selector(openCaptureAction(_:))))
        row.addArrangedSubview(TaggedActionButton(title: "Show", payload: item.path, target: self, action: #selector(revealPathAction(_:))))
        row.addArrangedSubview(TaggedActionButton(title: "×", payload: item.id, target: self, action: #selector(deleteCaptureAction(_:))))
        return card
    }

    private func updateRuntimeAndActivity() {
        let lamStatus = controller.envInfo.lamBinary != nil ? "lam ✓" : "lam —"
        let plugins = controller.listLoadedLamps().count
        let watches = controller.watcher.list().count
        let bufs = controller.buffers.listInfos()
        let totalMB = Double(bufs.reduce(0) { $0 + $1.byteLength }) / (1024.0 * 1024.0)
        runtimeSummaryLabel.stringValue = String(
            format: "%@ · %d .lamp · %d watch · %d buf (%.1f MB)",
            lamStatus, plugins, watches, bufs.count, totalMB
        )

        if let ev = recentEvents.first {
            let ts = Self.timeFormatter.string(from: ev.timestamp)
            let mark = ev.isError ? "✗" : "✓"
            let extra = ev.detail.map { " (\($0))" } ?? ""
            latestActivityLabel.stringValue = String(format: "%@  %@%@  %.0fms  %@", ts, ev.tool, extra, ev.durationMs, mark)
            latestActivityLabel.textColor = ev.isError
                ? NSColor(calibratedRed: 0.96, green: 0.48, blue: 0.48, alpha: 1.0)
                : NSColor(calibratedWhite: 0.68, alpha: 1.0)
        } else {
            latestActivityLabel.stringValue = "Listening on \(URL(fileURLWithPath: socketPath).lastPathComponent)"
            latestActivityLabel.textColor = NSColor(calibratedWhite: 0.48, alpha: 1.0)
        }
    }

    // MARK: - Copy Helpers & Actions

    private func mcpCliArgs() -> [String] {
        var args = ["mcp"]
        if allowAllFiles {
            args.append("--allow-all-files")
        } else {
            let roots = controller.listUserProjectRoots()
            let effective = roots.isEmpty ? [FileManager.default.currentDirectoryPath] : roots
            for r in effective {
                args += ["--allow-root", r]
            }
        }
        return args
    }

    private func shellQuote(_ s: String) -> String {
        if s.isEmpty { return "''" }
        let safe = CharacterSet(charactersIn: "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_./:-")
        if s.unicodeScalars.allSatisfy({ safe.contains($0) }) { return s }
        return "'" + s.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }

    private func showFeedback(_ msg: String, isError: Bool = false) {
        copyFeedbackLabel.textColor = isError
            ? NSColor(calibratedRed: 0.96, green: 0.48, blue: 0.48, alpha: 1.0)
            : NSColor(calibratedRed: 0.35, green: 0.85, blue: 0.56, alpha: 1.0)
        copyFeedbackLabel.stringValue = msg
        feedbackClearTask?.cancel()
        feedbackClearTask = Task { @MainActor [weak self] in
            try? await Task.sleep(for: .seconds(2.5))
            guard !Task.isCancelled else { return }
            self?.copyFeedbackLabel.stringValue = ""
        }
    }

    private func copyToPasteboard(_ text: String, feedback: String) {
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(text, forType: .string)
        showFeedback(feedback)
    }

    @objc private func copyCodeAction() {
        copyToPasteboard(sessionCode, feedback: "Copied code!")
    }

    @objc private func copyPromptAction() {
        let prompt = "Connect to my Lam Studio window using the lam-stage MCP tool `connect_stage` with code \"\(sessionCode)\"."
        copyToPasteboard(prompt, feedback: "Copied prompt!")
    }

    @objc private func copyClaudeCmdAction() {
        let parts = ["claude", "mcp", "add", "--scope", "user", "lam-stage", "--", shellQuote(executablePath)] + mcpCliArgs().map(shellQuote)
        copyToPasteboard(parts.joined(separator: " "), feedback: "Copied claude command!")
    }

    @objc private func copyCodexCmdAction() {
        let parts = ["codex", "mcp", "add", "lam-stage", "--", shellQuote(executablePath)] + mcpCliArgs().map(shellQuote)
        copyToPasteboard(parts.joined(separator: " "), feedback: "Copied codex command!")
    }

    @objc private func copyJsonAction() {
        let obj: [String: Any] = [
            "mcpServers": [
                "lam-stage": [
                    "command": executablePath,
                    "args": mcpCliArgs(),
                ],
            ],
        ]
        if let data = try? JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted, .sortedKeys]),
           let str = String(data: data, encoding: .utf8) {
            copyToPasteboard(str, feedback: "Copied MCP JSON!")
        }
    }

    @objc private func tileViewsAction() { _ = controller.views.tileViews() }

    @objc private func toggleLinkCamerasAction() {
        if !controller.views.listCameraLinks().isEmpty {
            controller.views.unlinkCameras()
            showFeedback("Unlinked cameras")
        } else {
            let ids = controller.views.listSummaries().map(\.id)
            if ids.count < 2 {
                showFeedback("Open 2+ views to link cameras", isError: true)
            } else {
                _ = controller.views.linkCameras(viewIds: ids)
                showFeedback("Linked \(ids.count) cameras")
            }
        }
        refreshNow(force: true)
    }

    @objc private func closeAllViewsAction() {
        _ = controller.views.closeAllViews()
        refreshNow(force: true)
    }

    @objc private func focusViewAction(_ sender: TaggedActionButton) {
        controller.views.focusView(id: sender.payload)
    }

    @objc private func closeViewAction(_ sender: TaggedActionButton) {
        _ = controller.views.closeView(id: sender.payload)
        refreshNow(force: true)
    }

    @objc private func removeRootAction(_ sender: TaggedActionButton) {
        controller.removeProjectRoot(sender.payload)
        refreshNow(force: true)
    }

    @objc private func removeFileAction(_ sender: TaggedActionButton) {
        controller.removeOpenedFile(id: sender.payload)
        refreshNow(force: true)
    }

    @objc private func copyFilePathAction(_ sender: TaggedActionButton) {
        copyToPasteboard(sender.payload, feedback: "Copied path!")
    }

    @objc private func showFileProvidersMenuAction(_ sender: TaggedActionButton) {
        let path = sender.payload
        let providers = controller.listFileProviders(path: path)
        guard !providers.isEmpty else {
            showFeedback("No .lamp providers match this file", isError: true)
            return
        }
        let menu = NSMenu(title: "Providers")
        for p in providers {
            for cap in p.association.provides {
                let title = "\(p.association.label)  →  \(cap)  [\(p.bundleName)]"
                let item = NSMenuItem(title: title, action: #selector(runFileProviderMenuItemAction(_:)), keyEquivalent: "")
                item.target = self
                item.representedObject = [
                    "path": path,
                    "bundle": p.bundleName,
                    "providerId": p.association.id,
                    "provides": cap,
                    "label": p.association.label,
                ]
                menu.addItem(item)
            }
        }
        menu.popUp(positioning: nil, at: NSPoint(x: 0, y: sender.bounds.height + 2), in: sender)
    }

    @objc private func runFileProviderMenuItemAction(_ sender: NSMenuItem) {
        guard let info = sender.representedObject as? [String: String],
              let path = info["path"],
              let bundle = info["bundle"],
              let providerId = info["providerId"],
              let provides = info["provides"] else { return }
        let label = info["label"] ?? providerId
        Task { @MainActor [weak self] in
            guard let self else { return }
            do {
                let summary = try await self.controller.provideFromFileSummary(
                    path: path,
                    provides: provides,
                    bundle: bundle,
                    providerId: providerId,
                    openView: (provides == "view_3d" || provides == "view_2d" || provides == "mesh" || provides == "field"),
                    focus: true
                )
                if let vid = summary.viewId {
                    self.showFeedback("\(label) → opened \(vid)")
                } else {
                    self.showFeedback("\(label) → \(provides) ready")
                }
                self.refreshNow(force: true)
            } catch {
                self.showFeedback(error.localizedDescription, isError: true)
            }
        }
    }

    @objc private func reloadLampAction(_ sender: TaggedActionButton) {
        do {
            let loaded = try controller.loadLamp(directory: sender.payload)
            showFeedback("Reloaded \(loaded.name).lamp")
        } catch {
            showFeedback(error.localizedDescription, isError: true)
        }
        refreshNow(force: true)
    }

    @objc private func openShaderLampAction(_ sender: TaggedActionButton) {
        do {
            try controller.openShaderLampView(bundleName: sender.payload)
        } catch {
            showFeedback(error.localizedDescription, isError: true)
        }
        refreshNow(force: true)
    }

    @objc private func revealPathAction(_ sender: TaggedActionButton) {
        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: sender.payload)])
    }

    @objc private func revealCapturesDirAction() {
        NSWorkspace.shared.open(controller.captures.capturesDir)
    }

    public func captureActiveViewPhoto() {
        guard let vid = controller.views.activeOrLastViewId() else {
            showFeedback("No open view to photograph", isError: true)
            return
        }
        capturePhotoForView(id: vid)
    }

    public func toggleActiveViewRecording() {
        guard let vid = controller.views.activeOrLastViewId() else {
            showFeedback("No open view to record", isError: true)
            return
        }
        toggleRecordingForView(id: vid)
    }

    @objc private func captureActivePhotoBtnAction() { captureActiveViewPhoto() }
    @objc private func toggleActiveRecBtnAction() { toggleActiveViewRecording() }

    @objc private func captureViewPhotoAction(_ sender: TaggedActionButton) {
        capturePhotoForView(id: sender.payload)
    }

    @objc private func toggleViewRecAction(_ sender: TaggedActionButton) {
        toggleRecordingForView(id: sender.payload)
    }

    private func capturePhotoForView(id: String) {
        Task { @MainActor [weak self] in
            guard let self else { return }
            do {
                let (item, _) = try await self.controller.capturePhoto(viewId: id)
                self.showFeedback("Saved photo \(item.name)")
                self.refreshNow(force: true)
            } catch {
                self.showFeedback(error.localizedDescription, isError: true)
            }
        }
    }

    private func toggleRecordingForView(id: String) {
        if let r = try? controller.views.renderer(id: id), r.isRecording {
            Task { @MainActor [weak self] in
                guard let self else { return }
                do {
                    let item = try await self.controller.stopLiveRecording(viewId: id)
                    self.showFeedback("Saved video \(item.name)")
                    self.refreshNow(force: true)
                } catch {
                    self.showFeedback(error.localizedDescription, isError: true)
                }
            }
        } else {
            do {
                _ = try controller.startLiveRecording(viewId: id, fps: 30)
                showFeedback("Recording \(id)…")
                refreshNow(force: true)
            } catch {
                showFeedback(error.localizedDescription, isError: true)
            }
        }
    }

    @objc private func openCaptureAction(_ sender: TaggedActionButton) {
        guard let item = controller.captures.item(id: sender.payload) else { return }
        capturePreview.open(item: item)
    }

    @objc private func deleteCaptureAction(_ sender: TaggedActionButton) {
        _ = controller.captures.remove(id: sender.payload, deleteFile: true)
        refreshNow(force: true)
    }
}

private final class HubDropRootView: NSView {
    private let onDropURLs: ([URL]) -> Void
    private var isDragHighlighted = false {
        didSet {
            wantsLayer = true
            layer?.borderWidth = isDragHighlighted ? 2 : 0
            layer?.borderColor = NSColor(calibratedRed: 0.40, green: 0.74, blue: 1.0, alpha: 0.85).cgColor
        }
    }

    init(frame: NSRect, onDropURLs: @escaping ([URL]) -> Void) {
        self.onDropURLs = onDropURLs
        super.init(frame: frame)
        registerForDraggedTypes([.fileURL])
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) not supported") }

    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation {
        if extractURLs(sender).isEmpty { return [] }
        isDragHighlighted = true
        return .copy
    }

    override func draggingExited(_ sender: NSDraggingInfo?) {
        isDragHighlighted = false
    }

    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        isDragHighlighted = false
        let urls = extractURLs(sender)
        guard !urls.isEmpty else { return false }
        onDropURLs(urls)
        return true
    }

    private func extractURLs(_ sender: NSDraggingInfo) -> [URL] {
        guard let items = sender.draggingPasteboard.readObjects(forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true]) as? [URL] else {
            return []
        }
        return items
    }
}

private final class FlippedContainerView: NSView {
    override var isFlipped: Bool { true }
}

private final class NonPropagatingScrollView: NSScrollView {
    override var intrinsicContentSize: NSSize {
        NSSize(width: NSView.noIntrinsicMetric, height: NSView.noIntrinsicMetric)
    }
}

private final class AutoWrappingLabel: NSTextField {
    override var intrinsicContentSize: NSSize {
        var s = super.intrinsicContentSize
        s.width = NSView.noIntrinsicMetric
        return s
    }
}

private final class TaggedActionButton: NSButton {
    let payload: String
    init(title: String, payload: String, target: AnyObject?, action: Selector?, tip: String? = nil) {
        self.payload = payload
        super.init(frame: .zero)
        self.title = title
        self.target = target
        self.action = action
        self.bezelStyle = .rounded
        self.controlSize = .mini
        self.font = NSFont.systemFont(ofSize: 10, weight: .medium)
        self.setContentCompressionResistancePriority(.defaultHigh, for: .horizontal)
        if let tip { self.toolTip = tip }
    }
    required init?(coder: NSCoder) { fatalError("init(coder:) not supported") }
}
