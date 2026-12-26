import AppKit
import Foundation
import LamCore

// MARK: - Tabbed macOS Settings Window (⌘,)

public enum StageSettingsTab: Int, CaseIterable, Sendable {
    case mcp = 0
    case plugins = 1
    case folders = 2
    case general = 3

    public var title: String {
        switch self {
        case .mcp: return "MCP"
        case .plugins: return "Plugins (.lamp)"
        case .folders: return "Folders"
        case .general: return "General"
        }
    }
}

@MainActor
public final class StageSettingsWindowController: NSObject, NSWindowDelegate {
    public let window: NSWindow
    private let controller: StageController
    private let updater: StageAppUpdater
    private let sessionCode: String
    private let socketPath: String
    private let executablePath: String
    private let allowAllFiles: Bool

    public var onAddFolder: (() -> Void)?
    public var onLoadLamp: (() -> Void)?
    public var onCheckForUpdates: (() -> Void)?
    public var onInstallUpdate: (() -> Void)?
    public var onStateMutated: (() -> Void)?

    private var activeTab: StageSettingsTab = .mcp
    private var connectedClientLabel: String?
    private var updateStatusText: String = "Automatic updates enabled"
    private var hasPendingUpdate: Bool = false

    private var lastPluginsSig: String = ""
    private var lastFoldersSig: String = ""
    private var feedbackClearTask: Task<Void, Never>?

    // Shared chrome
    private let tabControl = NSSegmentedControl(
        labels: StageSettingsTab.allCases.map(\.title),
        trackingMode: .selectOne,
        target: nil,
        action: nil
    )
    private let feedbackLabel = NSTextField(labelWithString: "")
    private let contentHost = NSView()
    private var tabViews: [StageSettingsTab: NSView] = [:]

    // MCP tab views
    private let mcpStatusDot = NSView()
    private let mcpStatusLabel = NSTextField(labelWithString: "Waiting for agent")
    private let mcpCodeLabel = NSTextField(labelWithString: "")
    private let claudePreviewLabel = NSTextField(labelWithString: "")
    private let codexPreviewLabel = NSTextField(labelWithString: "")
    private let jsonPreviewLabel = NSTextField(labelWithString: "")
    private let socketLabel = NSTextField(labelWithString: "")

    // Plugins tab views
    private let pluginsHeaderLabel = NSTextField(labelWithString: ".LAMP PLUGINS (0)")
    private let pluginsStack = NSStackView()

    // Folders tab views
    private let foldersHeaderLabel = NSTextField(labelWithString: "APPROVED FOLDERS (0)")
    private let foldersStack = NSStackView()

    // General tab views
    private let versionValueLabel = NSTextField(labelWithString: "")
    private let gpuValueLabel = NSTextField(labelWithString: "")
    private let lamBinValueLabel = NSTextField(labelWithString: "")
    private let runtimeStatsLabel = NSTextField(labelWithString: "")
    private let updateStatusLabel = NSTextField(labelWithString: "")
    private var installUpdateBtn: NSButton?

    public init(
        controller: StageController,
        updater: StageAppUpdater,
        sessionCode: String,
        socketPath: String,
        executablePath: String,
        allowAllFiles: Bool
    ) {
        self.controller = controller
        self.updater = updater
        self.sessionCode = sessionCode
        self.socketPath = socketPath
        self.executablePath = executablePath
        self.allowAllFiles = allowAllFiles

        let styleMask: NSWindow.StyleMask = [.titled, .closable, .resizable, .miniaturizable]
        let rect = NSRect(x: 0, y: 0, width: 700, height: 450)
        self.window = NSWindow(
            contentRect: rect,
            styleMask: styleMask,
            backing: .buffered,
            defer: false
        )
        window.title = "Lam Studio Settings"
        window.appearance = NSAppearance(named: .darkAqua)
        window.backgroundColor = NSColor(calibratedRed: 0.08, green: 0.09, blue: 0.115, alpha: 1.0)
        window.minSize = NSSize(width: 560, height: 360)
        window.isReleasedWhenClosed = false
        window.center()

        super.init()
        window.delegate = self
        buildUI()
        selectTab(.mcp)
        refresh(force: true)
    }

    public func show(tab: StageSettingsTab? = nil) {
        if let tab {
            selectTab(tab)
        }
        refresh(force: true)
        window.makeKeyAndOrderFront(nil)
        NSApplication.shared.activate(ignoringOtherApps: true)
    }

    public func setConnectionStatus(clientLabel: String?) {
        connectedClientLabel = clientLabel
        updateMcpTab()
    }

    public func setUpdateStatus(text: String, canInstall: Bool) {
        updateStatusText = text
        hasPendingUpdate = canInstall
        updateGeneralTab()
    }

    public func refresh(force: Bool = false) {
        updateMcpTab()
        updatePluginsTab(force: force)
        updateFoldersTab(force: force)
        updateGeneralTab()
    }

    // MARK: - UI Construction

    private func buildUI() {
        let root = NSView(frame: window.contentLayoutRect)
        root.appearance = NSAppearance(named: .darkAqua)
        root.wantsLayer = true
        root.layer?.backgroundColor = NSColor(calibratedRed: 0.08, green: 0.09, blue: 0.115, alpha: 1.0).cgColor
        root.autoresizingMask = [.width, .height]
        window.contentView = root

        let outer = NSStackView()
        outer.orientation = .vertical
        outer.alignment = .leading
        outer.spacing = 10
        outer.translatesAutoresizingMaskIntoConstraints = false
        root.addSubview(outer)
        NSLayoutConstraint.activate([
            outer.topAnchor.constraint(equalTo: root.topAnchor, constant: 12),
            outer.leadingAnchor.constraint(equalTo: root.leadingAnchor, constant: 14),
            outer.trailingAnchor.constraint(equalTo: root.trailingAnchor, constant: -14),
            outer.bottomAnchor.constraint(equalTo: root.bottomAnchor, constant: -12),
        ])

        // Top tab bar + feedback toast
        let topRow = NSStackView()
        topRow.orientation = .horizontal
        topRow.alignment = .centerY
        topRow.spacing = 10
        topRow.translatesAutoresizingMaskIntoConstraints = false

        tabControl.segmentStyle = .rounded
        tabControl.controlSize = .regular
        tabControl.selectedSegment = 0
        tabControl.target = self
        tabControl.action = #selector(tabChangedAction(_:))

        feedbackLabel.font = NSFont.systemFont(ofSize: 11, weight: .medium)
        feedbackLabel.textColor = NSColor(calibratedRed: 0.35, green: 0.85, blue: 0.56, alpha: 1.0)
        feedbackLabel.alignment = .right
        configureTruncating(feedbackLabel, mode: .byTruncatingTail)

        let spacer = NSView()
        spacer.setContentHuggingPriority(.init(1), for: .horizontal)
        spacer.setContentCompressionResistancePriority(.init(1), for: .horizontal)

        topRow.addArrangedSubview(tabControl)
        topRow.addArrangedSubview(spacer)
        topRow.addArrangedSubview(feedbackLabel)
        outer.addArrangedSubview(topRow)
        topRow.widthAnchor.constraint(equalTo: outer.widthAnchor).isActive = true

        contentHost.translatesAutoresizingMaskIntoConstraints = false
        contentHost.setContentHuggingPriority(.defaultLow, for: .vertical)
        contentHost.setContentCompressionResistancePriority(.defaultLow, for: .vertical)
        outer.addArrangedSubview(contentHost)
        contentHost.widthAnchor.constraint(equalTo: outer.widthAnchor).isActive = true

        let mcpView = buildMcpTabView()
        let pluginsView = buildPluginsTabView()
        let foldersView = buildFoldersTabView()
        let generalView = buildGeneralTabView()
        tabViews = [
            .mcp: mcpView,
            .plugins: pluginsView,
            .folders: foldersView,
            .general: generalView,
        ]
        for v in tabViews.values {
            v.translatesAutoresizingMaskIntoConstraints = false
            contentHost.addSubview(v)
            NSLayoutConstraint.activate([
                v.topAnchor.constraint(equalTo: contentHost.topAnchor),
                v.leadingAnchor.constraint(equalTo: contentHost.leadingAnchor),
                v.trailingAnchor.constraint(equalTo: contentHost.trailingAnchor),
                v.bottomAnchor.constraint(equalTo: contentHost.bottomAnchor),
            ])
        }
    }

    private func buildMcpTabView() -> NSView {
        let stack = NSStackView()
        stack.orientation = .vertical
        stack.alignment = .leading
        stack.spacing = 10

        // 1. Pairing & Status Card
        let pairCard = makeCard()
        let pairStack = NSStackView()
        pairStack.orientation = .vertical
        pairStack.alignment = .leading
        pairStack.spacing = 8
        pairStack.translatesAutoresizingMaskIntoConstraints = false
        pairCard.addSubview(pairStack)
        pin(pairStack, inside: pairCard, inset: 12)

        let hdrRow = NSStackView()
        hdrRow.orientation = .horizontal
        hdrRow.alignment = .centerY
        hdrRow.spacing = 8

        let secTitle = makeSectionTitle("PAIRING & CONNECTION")
        mcpStatusDot.wantsLayer = true
        mcpStatusDot.layer?.cornerRadius = 4
        mcpStatusDot.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            mcpStatusDot.widthAnchor.constraint(equalToConstant: 8),
            mcpStatusDot.heightAnchor.constraint(equalToConstant: 8),
        ])
        mcpStatusLabel.font = NSFont.systemFont(ofSize: 11, weight: .medium)
        mcpStatusLabel.textColor = NSColor(calibratedWhite: 0.88, alpha: 1.0)
        configureTruncating(mcpStatusLabel, mode: .byTruncatingTail)

        let sp1 = makeFlexSpacer()
        hdrRow.addArrangedSubview(secTitle)
        hdrRow.addArrangedSubview(sp1)
        hdrRow.addArrangedSubview(mcpStatusDot)
        hdrRow.addArrangedSubview(mcpStatusLabel)
        pairStack.addArrangedSubview(hdrRow)
        hdrRow.widthAnchor.constraint(equalTo: pairStack.widthAnchor).isActive = true

        let codeRow = NSStackView()
        codeRow.orientation = .horizontal
        codeRow.alignment = .centerY
        codeRow.spacing = 8

        let codeWell = makeCard(
            bg: NSColor(calibratedRed: 0.05, green: 0.06, blue: 0.08, alpha: 1.0),
            border: NSColor(calibratedRed: 0.28, green: 0.56, blue: 0.92, alpha: 0.45),
            radius: 6
        )
        mcpCodeLabel.stringValue = sessionCode
        mcpCodeLabel.font = NSFont.monospacedSystemFont(ofSize: 15, weight: .bold)
        mcpCodeLabel.textColor = NSColor(calibratedRed: 0.48, green: 0.82, blue: 1.0, alpha: 1.0)
        mcpCodeLabel.isSelectable = true
        mcpCodeLabel.translatesAutoresizingMaskIntoConstraints = false
        codeWell.addSubview(mcpCodeLabel)
        NSLayoutConstraint.activate([
            mcpCodeLabel.topAnchor.constraint(equalTo: codeWell.topAnchor, constant: 4),
            mcpCodeLabel.bottomAnchor.constraint(equalTo: codeWell.bottomAnchor, constant: -4),
            mcpCodeLabel.leadingAnchor.constraint(equalTo: codeWell.leadingAnchor, constant: 10),
            mcpCodeLabel.trailingAnchor.constraint(equalTo: codeWell.trailingAnchor, constant: -10),
        ])

        let hintLbl = makeHintLabel("Share this pairing code if you have multiple Lam Studio windows open.")
        codeRow.addArrangedSubview(codeWell)
        codeRow.addArrangedSubview(makeButton("Copy Code", action: #selector(copyCodeAction)))
        codeRow.addArrangedSubview(makeButton("Copy Prompt", action: #selector(copyPromptAction)))
        codeRow.addArrangedSubview(makeFlexSpacer())
        pairStack.addArrangedSubview(codeRow)
        codeRow.widthAnchor.constraint(equalTo: pairStack.widthAnchor).isActive = true
        pairStack.addArrangedSubview(hintLbl)
        hintLbl.widthAnchor.constraint(equalTo: pairStack.widthAnchor).isActive = true

        stack.addArrangedSubview(pairCard)
        pairCard.widthAnchor.constraint(equalTo: stack.widthAnchor).isActive = true

        // 2. Client Setup Snippets Card
        let setupCard = makeCard()
        let setupStack = NSStackView()
        setupStack.orientation = .vertical
        setupStack.alignment = .leading
        setupStack.spacing = 8
        setupStack.translatesAutoresizingMaskIntoConstraints = false
        setupCard.addSubview(setupStack)
        pin(setupStack, inside: setupCard, inset: 12)

        setupStack.addArrangedSubview(makeSectionTitle("CONNECT YOUR AI AGENT (MCP)"))
        setupStack.addArrangedSubview(makeSnippetRow(
            title: "Claude Code",
            previewLabel: claudePreviewLabel,
            buttonTitle: "Copy Command",
            action: #selector(copyClaudeCmdAction)
        ))
        setupStack.addArrangedSubview(makeSnippetRow(
            title: "Codex CLI",
            previewLabel: codexPreviewLabel,
            buttonTitle: "Copy Command",
            action: #selector(copyCodexCmdAction)
        ))
        setupStack.addArrangedSubview(makeSnippetRow(
            title: "JSON (agy, Cursor, Gemini CLI)",
            previewLabel: jsonPreviewLabel,
            buttonTitle: "Copy JSON",
            action: #selector(copyJsonAction)
        ))
        for sub in setupStack.arrangedSubviews.dropFirst() {
            sub.widthAnchor.constraint(equalTo: setupStack.widthAnchor).isActive = true
        }

        socketLabel.font = NSFont.monospacedSystemFont(ofSize: 10, weight: .regular)
        socketLabel.textColor = NSColor(calibratedWhite: 0.52, alpha: 1.0)
        configureTruncating(socketLabel, mode: .byTruncatingMiddle)
        setupStack.addArrangedSubview(socketLabel)
        socketLabel.widthAnchor.constraint(equalTo: setupStack.widthAnchor).isActive = true

        stack.addArrangedSubview(setupCard)
        setupCard.widthAnchor.constraint(equalTo: stack.widthAnchor).isActive = true
        stack.addArrangedSubview(NSView())
        return stack
    }

    private func makeSnippetRow(title: String, previewLabel: NSTextField, buttonTitle: String, action: Selector) -> NSView {
        let card = makeCard(
            bg: NSColor(calibratedRed: 0.125, green: 0.145, blue: 0.18, alpha: 1.0),
            border: NSColor(calibratedWhite: 1.0, alpha: 0.06),
            radius: 6
        )
        let row = NSStackView()
        row.orientation = .horizontal
        row.alignment = .centerY
        row.spacing = 8
        row.translatesAutoresizingMaskIntoConstraints = false
        card.addSubview(row)
        pin(row, inside: card, inset: 8)

        let info = NSStackView()
        info.orientation = .vertical
        info.alignment = .leading
        info.spacing = 2
        info.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)

        let titleLbl = NSTextField(labelWithString: title)
        titleLbl.font = NSFont.systemFont(ofSize: 11.5, weight: .semibold)
        titleLbl.textColor = NSColor(calibratedWhite: 0.94, alpha: 1.0)
        configureTruncating(titleLbl, mode: .byTruncatingTail)

        previewLabel.font = NSFont.monospacedSystemFont(ofSize: 10, weight: .regular)
        previewLabel.textColor = NSColor(calibratedWhite: 0.62, alpha: 1.0)
        configureTruncating(previewLabel, mode: .byTruncatingMiddle)

        info.addArrangedSubview(titleLbl)
        info.addArrangedSubview(previewLabel)

        let btn = makeButton(buttonTitle, action: action)
        row.addArrangedSubview(info)
        row.addArrangedSubview(makeFlexSpacer())
        row.addArrangedSubview(btn)
        return card
    }

    private func buildPluginsTabView() -> NSView {
        let card = makeCard()
        let outer = NSStackView()
        outer.orientation = .vertical
        outer.alignment = .leading
        outer.spacing = 8
        outer.translatesAutoresizingMaskIntoConstraints = false
        card.addSubview(outer)
        pin(outer, inside: card, inset: 12)

        let hdr = NSStackView()
        hdr.orientation = .horizontal
        hdr.alignment = .centerY
        hdr.spacing = 8
        pluginsHeaderLabel.font = NSFont.systemFont(ofSize: 10.5, weight: .semibold)
        pluginsHeaderLabel.textColor = NSColor(calibratedWhite: 0.66, alpha: 1.0)
        configureTruncating(pluginsHeaderLabel, mode: .byTruncatingTail)
        hdr.addArrangedSubview(pluginsHeaderLabel)
        hdr.addArrangedSubview(makeFlexSpacer())
        hdr.addArrangedSubview(makeButton("+ Load .lamp…", action: #selector(loadLampBtnAction)))
        outer.addArrangedSubview(hdr)
        hdr.widthAnchor.constraint(equalTo: outer.widthAnchor).isActive = true

        let scroll = makeScrollableList(stack: pluginsStack)
        outer.addArrangedSubview(scroll)
        scroll.widthAnchor.constraint(equalTo: outer.widthAnchor).isActive = true
        return card
    }

    private func buildFoldersTabView() -> NSView {
        let card = makeCard()
        let outer = NSStackView()
        outer.orientation = .vertical
        outer.alignment = .leading
        outer.spacing = 8
        outer.translatesAutoresizingMaskIntoConstraints = false
        card.addSubview(outer)
        pin(outer, inside: card, inset: 12)

        let hdr = NSStackView()
        hdr.orientation = .horizontal
        hdr.alignment = .centerY
        hdr.spacing = 8
        foldersHeaderLabel.font = NSFont.systemFont(ofSize: 10.5, weight: .semibold)
        foldersHeaderLabel.textColor = NSColor(calibratedWhite: 0.66, alpha: 1.0)
        configureTruncating(foldersHeaderLabel, mode: .byTruncatingTail)
        hdr.addArrangedSubview(foldersHeaderLabel)
        hdr.addArrangedSubview(makeFlexSpacer())
        hdr.addArrangedSubview(makeButton("+ Add Folder…", action: #selector(addFolderBtnAction)))
        outer.addArrangedSubview(hdr)
        hdr.widthAnchor.constraint(equalTo: outer.widthAnchor).isActive = true

        let noteText = allowAllFiles
            ? "Unrestricted file access (--allow-all-files) is active for this session."
            : "Connected MCP agents can only read and write files inside these approved folders (plus individual files dropped onto the Hub)."
        let note = makeHintLabel(noteText)
        outer.addArrangedSubview(note)
        note.widthAnchor.constraint(equalTo: outer.widthAnchor).isActive = true

        let scroll = makeScrollableList(stack: foldersStack)
        outer.addArrangedSubview(scroll)
        scroll.widthAnchor.constraint(equalTo: outer.widthAnchor).isActive = true
        return card
    }

    private func buildGeneralTabView() -> NSView {
        let stack = NSStackView()
        stack.orientation = .vertical
        stack.alignment = .leading
        stack.spacing = 10

        // Runtime Info Card
        let envCard = makeCard()
        let envStack = NSStackView()
        envStack.orientation = .vertical
        envStack.alignment = .leading
        envStack.spacing = 6
        envStack.translatesAutoresizingMaskIntoConstraints = false
        envCard.addSubview(envStack)
        pin(envStack, inside: envCard, inset: 12)

        envStack.addArrangedSubview(makeSectionTitle("RUNTIME & HARDWARE"))
        envStack.addArrangedSubview(makeKeyValueRow(key: "Version", valueLabel: versionValueLabel))
        envStack.addArrangedSubview(makeKeyValueRow(key: "Metal GPU", valueLabel: gpuValueLabel))
        envStack.addArrangedSubview(makeKeyValueRow(key: "lam Compiler", valueLabel: lamBinValueLabel))
        envStack.addArrangedSubview(makeKeyValueRow(key: "Session", valueLabel: runtimeStatsLabel))
        for sub in envStack.arrangedSubviews.dropFirst() {
            sub.widthAnchor.constraint(equalTo: envStack.widthAnchor).isActive = true
        }
        stack.addArrangedSubview(envCard)
        envCard.widthAnchor.constraint(equalTo: stack.widthAnchor).isActive = true

        // Updates Card
        let updCard = makeCard()
        let updStack = NSStackView()
        updStack.orientation = .vertical
        updStack.alignment = .leading
        updStack.spacing = 8
        updStack.translatesAutoresizingMaskIntoConstraints = false
        updCard.addSubview(updStack)
        pin(updStack, inside: updCard, inset: 12)

        updStack.addArrangedSubview(makeSectionTitle("SOFTWARE UPDATES"))
        let updRow = NSStackView()
        updRow.orientation = .horizontal
        updRow.alignment = .centerY
        updRow.spacing = 8
        updateStatusLabel.font = NSFont.systemFont(ofSize: 11.5, weight: .regular)
        updateStatusLabel.textColor = NSColor(calibratedWhite: 0.84, alpha: 1.0)
        configureTruncating(updateStatusLabel, mode: .byTruncatingTail)

        let installBtn = makeButton("Install & Relaunch", action: #selector(installUpdateBtnAction))
        installBtn.isHidden = true
        self.installUpdateBtn = installBtn

        updRow.addArrangedSubview(updateStatusLabel)
        updRow.addArrangedSubview(makeFlexSpacer())
        updRow.addArrangedSubview(installBtn)
        updRow.addArrangedSubview(makeButton("Check for Updates…", action: #selector(checkUpdatesBtnAction)))
        updStack.addArrangedSubview(updRow)
        updRow.widthAnchor.constraint(equalTo: updStack.widthAnchor).isActive = true

        stack.addArrangedSubview(updCard)
        updCard.widthAnchor.constraint(equalTo: stack.widthAnchor).isActive = true
        stack.addArrangedSubview(NSView())
        return stack
    }

    private func makeKeyValueRow(key: String, valueLabel: NSTextField) -> NSView {
        let row = NSStackView()
        row.orientation = .horizontal
        row.alignment = .centerY
        row.spacing = 10

        let k = NSTextField(labelWithString: key)
        k.font = NSFont.systemFont(ofSize: 11, weight: .medium)
        k.textColor = NSColor(calibratedWhite: 0.58, alpha: 1.0)
        k.translatesAutoresizingMaskIntoConstraints = false
        k.widthAnchor.constraint(equalToConstant: 96).isActive = true

        valueLabel.font = NSFont.monospacedSystemFont(ofSize: 11, weight: .regular)
        valueLabel.textColor = NSColor(calibratedWhite: 0.90, alpha: 1.0)
        valueLabel.isSelectable = true
        configureTruncating(valueLabel, mode: .byTruncatingMiddle)

        row.addArrangedSubview(k)
        row.addArrangedSubview(valueLabel)
        return row
    }

    // MARK: - Refresh Logic

    public func selectTab(_ tab: StageSettingsTab) {
        activeTab = tab
        tabControl.selectedSegment = tab.rawValue
        for (t, v) in tabViews {
            v.isHidden = (t != tab)
        }
    }

    @objc private func tabChangedAction(_ sender: NSSegmentedControl) {
        if let tab = StageSettingsTab(rawValue: sender.selectedSegment) {
            selectTab(tab)
            refresh(force: false)
        }
    }

    private func updateMcpTab() {
        if let client = connectedClientLabel {
            mcpStatusDot.layer?.backgroundColor = NSColor(calibratedRed: 0.25, green: 0.84, blue: 0.50, alpha: 1.0).cgColor
            mcpStatusLabel.stringValue = "Connected · \(client)"
        } else {
            mcpStatusDot.layer?.backgroundColor = NSColor(calibratedRed: 0.94, green: 0.68, blue: 0.24, alpha: 1.0).cgColor
            mcpStatusLabel.stringValue = "Waiting for agent"
        }
        mcpCodeLabel.stringValue = sessionCode
        claudePreviewLabel.stringValue = claudeCommand()
        codexPreviewLabel.stringValue = codexCommand()
        jsonPreviewLabel.stringValue = "\"command\": \"\(abbreviatePath(executablePath))\", \"args\": [\(mcpCliArgs().map { "\"\($0)\"" }.joined(separator: ", "))]"
        socketLabel.stringValue = "Socket: \(abbreviatePath(socketPath))"
    }

    private func updatePluginsTab(force: Bool) {
        let lamps = controller.listLoadedLamps()
        pluginsHeaderLabel.stringValue = ".LAMP PLUGINS (\(lamps.count))"

        let sig = lamps.map { "\($0.name)|\($0.kind)|\($0.detail)|\($0.fileExtensions.joined(separator: ","))|\($0.sourceDirectory ?? "")" }.joined(separator: ";")
        guard force || sig != lastPluginsSig else { return }
        lastPluginsSig = sig

        for v in pluginsStack.arrangedSubviews {
            pluginsStack.removeArrangedSubview(v)
            v.removeFromSuperview()
        }
        if lamps.isEmpty {
            let empty = makeHintLabel("No .lamp plugins loaded — compile a .lay or MSL shader via MCP, or click + Load .lamp…")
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

    private func updateFoldersTab(force: Bool) {
        let roots = controller.listUserProjectRoots()
        foldersHeaderLabel.stringValue = "APPROVED FOLDERS (\(roots.count))"

        let sig = roots.joined(separator: "|")
        guard force || sig != lastFoldersSig else { return }
        lastFoldersSig = sig

        for v in foldersStack.arrangedSubviews {
            foldersStack.removeArrangedSubview(v)
            v.removeFromSuperview()
        }
        if roots.isEmpty {
            let empty = makeHintLabel("No project folders approved yet — click + Add Folder… or drop a folder onto the Hub.")
            foldersStack.addArrangedSubview(empty)
            empty.widthAnchor.constraint(equalTo: foldersStack.widthAnchor).isActive = true
            return
        }
        for r in roots {
            let row = makeFolderRow(path: r)
            foldersStack.addArrangedSubview(row)
            row.widthAnchor.constraint(equalTo: foldersStack.widthAnchor).isActive = true
        }
    }

    private func updateGeneralTab() {
        let ver = updater.isAppBundle ? "v\(updater.currentVersion) (build \(updater.currentBuild))" : "dev CLI binary"
        versionValueLabel.stringValue = ver
        gpuValueLabel.stringValue = controller.device.name
        lamBinValueLabel.stringValue = controller.envInfo.lamBinary.map(abbreviatePath) ?? "not found"
        let lamps = controller.listLoadedLamps().count
        let watches = controller.watcher.list().count
        let bufs = controller.buffers.listInfos()
        let totalMB = Double(bufs.reduce(0) { $0 + $1.byteLength }) / (1024.0 * 1024.0)
        runtimeStatsLabel.stringValue = String(format: "%d .lamp plugins · %d GPU buffers (%.1f MB) · %d watches", lamps, bufs.count, totalMB, watches)
        updateStatusLabel.stringValue = updateStatusText
        installUpdateBtn?.isHidden = !hasPendingUpdate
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
        pin(row, inside: card, inset: 6)

        let isShader = (lamp.kind == "msl_shader")
        let isFileProvider = (lamp.kind == "file_provider")
        let badgeText = isShader ? "MSL" : (isFileProvider ? "EXT" : "LAY")
        let badgeColor = isShader
            ? NSColor(calibratedRed: 0.52, green: 0.85, blue: 1.0, alpha: 1.0)
            : (isFileProvider
                ? NSColor(calibratedRed: 0.96, green: 0.76, blue: 0.36, alpha: 1.0)
                : NSColor(calibratedRed: 0.56, green: 0.90, blue: 0.64, alpha: 1.0))
        let badge = makeBadge(badgeText, color: badgeColor)

        let info = NSStackView()
        info.orientation = .vertical
        info.alignment = .leading
        info.spacing = 1
        info.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)

        let nameLbl = NSTextField(labelWithString: "\(lamp.name).lamp")
        nameLbl.font = NSFont.systemFont(ofSize: 11.5, weight: .medium)
        nameLbl.textColor = NSColor(calibratedWhite: 0.94, alpha: 1.0)
        nameLbl.toolTip = lamp.sourceDirectory
        configureTruncating(nameLbl, mode: .byTruncatingTail)

        let extSuffix: String = (!isFileProvider && !lamp.fileExtensions.isEmpty)
            ? " · \(lamp.fileExtensions.joined(separator: " "))"
            : ""
        let subLbl = NSTextField(labelWithString: (lamp.isPrecompiled ? "⚡ " : "") + lamp.detail + extSuffix)
        subLbl.font = NSFont.monospacedSystemFont(ofSize: 10, weight: .regular)
        subLbl.textColor = NSColor(calibratedWhite: 0.60, alpha: 1.0)
        configureTruncating(subLbl, mode: .byTruncatingTail)

        info.addArrangedSubview(nameLbl)
        info.addArrangedSubview(subLbl)

        row.addArrangedSubview(badge)
        row.addArrangedSubview(info)
        row.addArrangedSubview(makeFlexSpacer())
        if isShader {
            row.addArrangedSubview(StageTaggedButton(title: "View", payload: lamp.name, target: self, action: #selector(openShaderLampAction(_:))))
        }
        if let dir = lamp.sourceDirectory {
            row.addArrangedSubview(StageTaggedButton(title: "↻", payload: dir, target: self, action: #selector(reloadLampAction(_:)), tip: "Reload \(lamp.name).lamp"))
            row.addArrangedSubview(StageTaggedButton(title: "Show", payload: dir, target: self, action: #selector(revealPathAction(_:))))
        }
        return card
    }

    private func makeFolderRow(path: String) -> NSView {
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
        pin(row, inside: card, inset: 6)

        let badge = makeBadge("DIR", color: NSColor(calibratedRed: 0.95, green: 0.78, blue: 0.40, alpha: 1.0))
        let lbl = NSTextField(labelWithString: abbreviatePath(path))
        lbl.font = NSFont.monospacedSystemFont(ofSize: 11, weight: .regular)
        lbl.textColor = NSColor(calibratedWhite: 0.90, alpha: 1.0)
        lbl.toolTip = path
        configureTruncating(lbl, mode: .byTruncatingMiddle)

        row.addArrangedSubview(badge)
        row.addArrangedSubview(lbl)
        row.addArrangedSubview(makeFlexSpacer())
        row.addArrangedSubview(StageTaggedButton(title: "Show", payload: path, target: self, action: #selector(revealPathAction(_:))))
        row.addArrangedSubview(StageTaggedButton(title: "×", payload: path, target: self, action: #selector(removeRootAction(_:))))
        return card
    }

    // MARK: - Actions & Snippets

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

    private func claudeCommand() -> String {
        let parts = ["claude", "mcp", "add", "--scope", "user", "lam-stage", "--", shellQuote(executablePath)] + mcpCliArgs().map(shellQuote)
        return parts.joined(separator: " ")
    }

    private func codexCommand() -> String {
        let parts = ["codex", "mcp", "add", "lam-stage", "--", shellQuote(executablePath)] + mcpCliArgs().map(shellQuote)
        return parts.joined(separator: " ")
    }

    private func showFeedback(_ msg: String, isError: Bool = false) {
        feedbackLabel.textColor = isError
            ? NSColor(calibratedRed: 0.96, green: 0.48, blue: 0.48, alpha: 1.0)
            : NSColor(calibratedRed: 0.35, green: 0.85, blue: 0.56, alpha: 1.0)
        feedbackLabel.stringValue = msg
        feedbackClearTask?.cancel()
        feedbackClearTask = Task { @MainActor [weak self] in
            try? await Task.sleep(for: .seconds(2.5))
            guard !Task.isCancelled else { return }
            self?.feedbackLabel.stringValue = ""
        }
    }

    private func copyToPasteboard(_ text: String, feedback: String) {
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(text, forType: .string)
        showFeedback(feedback)
    }

    @objc private func copyCodeAction() { copyToPasteboard(sessionCode, feedback: "Copied code!") }
    @objc private func copyPromptAction() {
        let prompt = "Connect to my Lam Studio window using the lam-stage MCP tool `connect_stage` with code \"\(sessionCode)\"."
        copyToPasteboard(prompt, feedback: "Copied prompt!")
    }
    @objc private func copyClaudeCmdAction() { copyToPasteboard(claudeCommand(), feedback: "Copied Claude command!") }
    @objc private func copyCodexCmdAction() { copyToPasteboard(codexCommand(), feedback: "Copied Codex command!") }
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

    @objc private func addFolderBtnAction() { onAddFolder?() }
    @objc private func loadLampBtnAction() { onLoadLamp?() }
    @objc private func checkUpdatesBtnAction() { onCheckForUpdates?() }
    @objc private func installUpdateBtnAction() { onInstallUpdate?() }

    @objc private func reloadLampAction(_ sender: StageTaggedButton) {
        do {
            let loaded = try controller.loadLamp(directory: sender.payload)
            showFeedback("Reloaded \(loaded.name).lamp")
        } catch {
            showFeedback(error.localizedDescription, isError: true)
        }
        refresh(force: true)
        onStateMutated?()
    }

    @objc private func openShaderLampAction(_ sender: StageTaggedButton) {
        do {
            try controller.openShaderLampView(bundleName: sender.payload)
        } catch {
            showFeedback(error.localizedDescription, isError: true)
        }
        onStateMutated?()
    }

    @objc private func removeRootAction(_ sender: StageTaggedButton) {
        controller.removeProjectRoot(sender.payload)
        refresh(force: true)
        onStateMutated?()
    }

    @objc private func revealPathAction(_ sender: StageTaggedButton) {
        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: sender.payload)])
    }

    // MARK: - Small UI Helpers

    private func makeSectionTitle(_ text: String) -> NSTextField {
        let lbl = NSTextField(labelWithString: text)
        lbl.font = NSFont.systemFont(ofSize: 10, weight: .semibold)
        lbl.textColor = NSColor(calibratedWhite: 0.62, alpha: 1.0)
        return lbl
    }

    private func makeHintLabel(_ text: String) -> NSTextField {
        let lbl = StageAutoWrappingLabel(wrappingLabelWithString: text)
        lbl.font = NSFont.systemFont(ofSize: 11, weight: .regular)
        lbl.textColor = NSColor(calibratedWhite: 0.56, alpha: 1.0)
        lbl.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        return lbl
    }

    private func makeButton(_ title: String, action: Selector) -> NSButton {
        let b = NSButton(title: title, target: self, action: action)
        b.bezelStyle = .rounded
        b.controlSize = .small
        b.font = NSFont.systemFont(ofSize: 11, weight: .medium)
        b.setContentHuggingPriority(.required, for: .horizontal)
        b.setContentCompressionResistancePriority(.defaultHigh, for: .horizontal)
        return b
    }

    private func makeFlexSpacer() -> NSView {
        let v = NSView()
        v.setContentHuggingPriority(.init(1), for: .horizontal)
        v.setContentCompressionResistancePriority(.init(1), for: .horizontal)
        return v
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

    private func makeCard(
        bg: NSColor = NSColor(calibratedRed: 0.105, green: 0.12, blue: 0.15, alpha: 1.0),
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

    private func makeScrollableList(stack: NSStackView) -> NSScrollView {
        stack.orientation = .vertical
        stack.alignment = .leading
        stack.spacing = 4
        stack.translatesAutoresizingMaskIntoConstraints = false

        let scroll = StageNonPropagatingScrollView()
        scroll.drawsBackground = false
        scroll.hasVerticalScroller = true
        scroll.hasHorizontalScroller = false
        scroll.autohidesScrollers = true
        scroll.borderType = .noBorder
        scroll.translatesAutoresizingMaskIntoConstraints = false
        scroll.setContentHuggingPriority(.defaultLow, for: .vertical)
        scroll.setContentCompressionResistancePriority(.defaultLow, for: .vertical)

        let clipDoc = StageFlippedContainerView()
        clipDoc.translatesAutoresizingMaskIntoConstraints = false
        clipDoc.addSubview(stack)
        scroll.documentView = clipDoc

        NSLayoutConstraint.activate([
            clipDoc.topAnchor.constraint(equalTo: scroll.contentView.topAnchor),
            clipDoc.leadingAnchor.constraint(equalTo: scroll.contentView.leadingAnchor),
            clipDoc.trailingAnchor.constraint(equalTo: scroll.contentView.trailingAnchor),
            clipDoc.widthAnchor.constraint(equalTo: scroll.contentView.widthAnchor),
            stack.topAnchor.constraint(equalTo: clipDoc.topAnchor),
            stack.leadingAnchor.constraint(equalTo: clipDoc.leadingAnchor),
            stack.trailingAnchor.constraint(equalTo: clipDoc.trailingAnchor),
            stack.bottomAnchor.constraint(equalTo: clipDoc.bottomAnchor),
        ])
        return scroll
    }

    private func pin(_ child: NSView, inside parent: NSView, inset: CGFloat) {
        NSLayoutConstraint.activate([
            child.topAnchor.constraint(equalTo: parent.topAnchor, constant: inset),
            child.bottomAnchor.constraint(equalTo: parent.bottomAnchor, constant: -inset),
            child.leadingAnchor.constraint(equalTo: parent.leadingAnchor, constant: inset),
            child.trailingAnchor.constraint(equalTo: parent.trailingAnchor, constant: -inset),
        ])
    }

    private func configureTruncating(_ label: NSTextField, mode: NSLineBreakMode) {
        label.usesSingleLineMode = true
        label.maximumNumberOfLines = 1
        label.lineBreakMode = mode
        label.cell?.truncatesLastVisibleLine = true
        label.setContentCompressionResistancePriority(.init(1), for: .horizontal)
    }

    private func abbreviatePath(_ path: String) -> String {
        let home = NSHomeDirectory()
        if path == home { return "~" }
        if path.hasPrefix(home + "/") {
            return "~" + String(path.dropFirst(home.count))
        }
        return path
    }
}

// MARK: - Shared Internal AppKit Helpers (Hub + Settings)

final class StageFlippedContainerView: NSView {
    override var isFlipped: Bool { true }
}

final class StageNonPropagatingScrollView: NSScrollView {
    override var intrinsicContentSize: NSSize {
        NSSize(width: NSView.noIntrinsicMetric, height: NSView.noIntrinsicMetric)
    }
}

final class StageAutoWrappingLabel: NSTextField {
    override var intrinsicContentSize: NSSize {
        var s = super.intrinsicContentSize
        s.width = NSView.noIntrinsicMetric
        return s
    }
}

final class StageTaggedButton: NSButton {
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
