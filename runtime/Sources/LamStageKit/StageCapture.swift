import AVFoundation
import AVKit
import AppKit
import CoreMedia
import CoreVideo
import Foundation
import LamCore

// MARK: - Capture Metadata Model

public struct StageCaptureItem: Codable, Sendable, Equatable {
    public let id: String
    public let kind: String // "photo" | "video"
    public let viewId: String
    public let name: String
    public let path: String
    public let width: Int
    public let height: Int
    public let durationSec: Double?
    public let frameCount: Int?
    public let byteLength: Int
    public let createdAt: Double

    public init(
        id: String = UUID().uuidString.prefix(8).lowercased(),
        kind: String,
        viewId: String,
        name: String,
        path: String,
        width: Int,
        height: Int,
        durationSec: Double? = nil,
        frameCount: Int? = nil,
        byteLength: Int,
        createdAt: Double = Date().timeIntervalSince1970
    ) {
        self.id = id
        self.kind = kind
        self.viewId = viewId
        self.name = name
        self.path = path
        self.width = width
        self.height = height
        self.durationSec = durationSec
        self.frameCount = frameCount
        self.byteLength = byteLength
        self.createdAt = createdAt
    }

    public func toDictionary() -> [String: Any] {
        var d: [String: Any] = [
            "id": id,
            "kind": kind,
            "viewId": viewId,
            "name": name,
            "path": path,
            "width": width,
            "height": height,
            "byteLength": byteLength,
            "createdAt": createdAt,
        ]
        if let durationSec { d["durationSec"] = durationSec }
        if let frameCount { d["frameCount"] = frameCount }
        return d
    }
}

// MARK: - Capture Store

public final class StageCaptureStore: @unchecked Sendable {
    public let capturesDir: URL
    private let lock = NSLock()
    private var items: [StageCaptureItem] = []

    private static let filenameDateFormatter: DateFormatter = {
        let df = DateFormatter()
        df.dateFormat = "yyyyMMdd_HHmmss"
        return df
    }()

    public init(capturesDir: URL) {
        self.capturesDir = capturesDir
        try? FileManager.default.createDirectory(at: capturesDir, withIntermediateDirectories: true)
        scanExistingCaptures()
    }

    public func makeOutputURL(viewId: String, ext: String) -> URL {
        let cleanView = viewId.lowercased().map { ($0.isLetter || $0.isNumber || $0 == "_" || $0 == "-") ? $0 : "_" }
        let stem = String(cleanView).trimmingCharacters(in: CharacterSet(charactersIn: "_-"))
        let prefix = stem.isEmpty ? "view" : String(stem.prefix(24))
        lock.lock()
        let ts = Self.filenameDateFormatter.string(from: Date())
        lock.unlock()
        let suffix = UUID().uuidString.prefix(4).lowercased()
        return capturesDir.appendingPathComponent("\(prefix)_\(ts)_\(suffix).\(ext)")
    }

    @discardableResult
    public func add(_ item: StageCaptureItem) -> StageCaptureItem {
        lock.lock()
        items.removeAll { $0.path == item.path }
        items.insert(item, at: 0)
        lock.unlock()
        return item
    }

    public func list() -> [StageCaptureItem] {
        let fm = FileManager.default
        lock.lock()
        items.removeAll { !fm.fileExists(atPath: $0.path) }
        let out = items
        lock.unlock()
        return out
    }

    public func item(id: String) -> StageCaptureItem? {
        lock.lock()
        defer { lock.unlock() }
        return items.first { $0.id == id }
    }

    @discardableResult
    public func remove(id: String, deleteFile: Bool = false) -> Bool {
        lock.lock()
        guard let idx = items.firstIndex(where: { $0.id == id }) else {
            lock.unlock()
            return false
        }
        let removed = items.remove(at: idx)
        lock.unlock()
        if deleteFile {
            try? FileManager.default.removeItem(atPath: removed.path)
        }
        return true
    }

    private func scanExistingCaptures() {
        let fm = FileManager.default
        guard let urls = try? fm.contentsOfDirectory(
            at: capturesDir,
            includingPropertiesForKeys: [.fileSizeKey, .creationDateKey, .contentModificationDateKey],
            options: [.skipsHiddenFiles]
        ) else {
            return
        }
        var found: [StageCaptureItem] = []
        for url in urls {
            let ext = url.pathExtension.lowercased()
            guard ext == "png" || ext == "mp4" || ext == "mov" else { continue }
            let vals = try? url.resourceValues(forKeys: [.fileSizeKey, .contentModificationDateKey])
            let size = vals?.fileSize ?? 0
            guard size > 0 else { continue }
            let mtime = vals?.contentModificationDate?.timeIntervalSince1970 ?? Date().timeIntervalSince1970
            let kind = (ext == "png") ? "photo" : "video"
            var w = 0
            var h = 0
            if kind == "photo", let rep = NSBitmapImageRep(data: (try? Data(contentsOf: url)) ?? Data()) {
                w = rep.pixelsWide
                h = rep.pixelsHigh
            }
            let viewGuess = url.deletingPathExtension().lastPathComponent.split(separator: "_").first.map(String.init) ?? "view"
            found.append(StageCaptureItem(
                kind: kind,
                viewId: viewGuess,
                name: url.lastPathComponent,
                path: url.path,
                width: w,
                height: h,
                durationSec: nil,
                frameCount: nil,
                byteLength: size,
                createdAt: mtime
            ))
        }
        found.sort { $0.createdAt > $1.createdAt }
        lock.lock()
        items = found
        lock.unlock()
    }
}

// MARK: - Native H.264 MP4 Video Recorder (AVAssetWriter)

public final class StageVideoRecorder: @unchecked Sendable {
    public let outputURL: URL
    public let width: Int
    public let height: Int
    public let fps: Int

    private let writer: AVAssetWriter
    private let input: AVAssetWriterInput
    private let adaptor: AVAssetWriterInputPixelBufferAdaptor
    private let queue = DispatchQueue(label: "lam.stage.video.writer", qos: .userInitiated)
    private var started = false
    private var finished = false
    private var frameCount = 0
    private var firstPts: Double?
    private var lastPts: Double = 0
    private var lastTick: Int64 = -1
    private var lastError: Error?

    public init(outputURL: URL, width: Int, height: Int, fps: Int = 30) throws {
        // H.264 requires even dimensions >= 16
        let evenW = max(16, (width / 2) * 2)
        let evenH = max(16, (height / 2) * 2)
        let clampedFps = max(1, min(60, fps))

        self.outputURL = outputURL
        self.width = evenW
        self.height = evenH
        self.fps = clampedFps

        let fm = FileManager.default
        try fm.createDirectory(at: outputURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        if fm.fileExists(atPath: outputURL.path) {
            try fm.removeItem(at: outputURL)
        }

        let writer = try AVAssetWriter(outputURL: outputURL, fileType: .mp4)
        let bitrate = max(1_500_000, evenW * evenH * 6)
        let videoSettings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: evenW,
            AVVideoHeightKey: evenH,
            AVVideoCompressionPropertiesKey: [
                AVVideoAverageBitRateKey: bitrate,
                AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
            ],
        ]
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
        input.expectsMediaDataInRealTime = false

        let pixelAttrs: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32BGRA),
            kCVPixelBufferWidthKey as String: evenW,
            kCVPixelBufferHeightKey as String: evenH,
            kCVPixelBufferIOSurfacePropertiesKey as String: [:],
        ]
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(
            assetWriterInput: input,
            sourcePixelBufferAttributes: pixelAttrs
        )

        guard writer.canAdd(input) else {
            throw LamHostError.metalFailure("AVAssetWriter cannot add video input for \(evenW)x\(evenH)")
        }
        writer.add(input)

        self.writer = writer
        self.input = input
        self.adaptor = adaptor
    }

    public func start() throws {
        try queue.sync {
            guard !started else { return }
            guard writer.startWriting() else {
                throw LamHostError.metalFailure("AVAssetWriter startWriting failed: \(writer.error?.localizedDescription ?? "unknown")")
            }
            writer.startSession(atSourceTime: .zero)
            started = true
        }
    }

    /// Appends a BGRA8 frame (`srcWidth x srcHeight`, top-down rows) at presentation time `ptsSeconds`.
    public func appendBGRA(
        bytes: [UInt8],
        srcWidth: Int,
        srcHeight: Int,
        ptsSeconds: Double,
        waitUntilReady: Bool = false
    ) {
        queue.sync {
            guard started && !finished && lastError == nil && writer.status == .writing else { return }
            guard srcWidth > 0 && srcHeight > 0 else { return }
            let copyRows = min(height, srcHeight)
            let copyRowBytes = min(width, srcWidth) * 4
            let srcStride = srcWidth * 4
            guard copyRows > 0 && copyRowBytes > 0,
                  bytes.count >= (copyRows - 1) * srcStride + copyRowBytes else {
                return
            }

            if waitUntilReady {
                let deadline = Date().addingTimeInterval(2.0)
                while !input.isReadyForMoreMediaData && writer.status == .writing && Date() < deadline {
                    Thread.sleep(forTimeInterval: 0.002)
                }
            }
            guard writer.status == .writing && input.isReadyForMoreMediaData else { return }

            var pbOut: CVPixelBuffer?
            if let pool = adaptor.pixelBufferPool {
                CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &pbOut)
            } else {
                CVPixelBufferCreate(
                    kCFAllocatorDefault,
                    width,
                    height,
                    kCVPixelFormatType_32BGRA,
                    [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary,
                    &pbOut
                )
            }
            guard let pb = pbOut else { return }

            CVPixelBufferLockBaseAddress(pb, [])
            defer { CVPixelBufferUnlockBaseAddress(pb, []) }
            guard let dstBase = CVPixelBufferGetBaseAddress(pb) else { return }
            let dstStride = CVPixelBufferGetBytesPerRow(pb)
            guard copyRowBytes <= dstStride else { return }
            if srcWidth < width || srcHeight < height {
                memset(dstBase, 0, dstStride * height)
            }

            bytes.withUnsafeBytes { raw in
                guard let srcBase = raw.baseAddress else { return }
                for y in 0..<copyRows {
                    memcpy(dstBase.advanced(by: y * dstStride), srcBase.advanced(by: y * srcStride), copyRowBytes)
                }
            }

            let timescale: Int32 = 600
            let tick: Int64
            if let f = firstPts {
                let relSec = max(0.0, ptsSeconds - f)
                let targetTick = Int64((relSec * Double(timescale)).rounded())
                tick = max(lastTick + 1, targetTick)
            } else {
                firstPts = ptsSeconds
                tick = 0
            }
            let cmTime = CMTime(value: tick, timescale: timescale)
            if adaptor.append(pb, withPresentationTime: cmTime) {
                frameCount += 1
                lastTick = tick
                lastPts = Double(tick) / Double(timescale)
            } else if let err = writer.error {
                lastError = err
            }
        }
    }

    public func cancel() {
        queue.sync {
            guard !finished else { return }
            finished = true
            if started {
                writer.cancelWriting()
            }
            try? FileManager.default.removeItem(at: outputURL)
        }
    }

    public func finish() async throws -> (durationSec: Double, frameCount: Int, byteLength: Int) {
        try await withCheckedThrowingContinuation { cont in
            queue.async { [self] in
                guard started && !finished else {
                    cont.resume(throwing: LamHostError.invalidRequest("Video recorder not active"))
                    return
                }
                finished = true
                if let err = lastError {
                    writer.cancelWriting()
                    cont.resume(throwing: err)
                    return
                }
                if writer.status != .writing {
                    let msg = writer.error?.localizedDescription ?? "AVAssetWriter is not writing (status \(writer.status.rawValue))"
                    writer.cancelWriting()
                    cont.resume(throwing: LamHostError.metalFailure(msg))
                    return
                }
                if frameCount == 0 {
                    writer.cancelWriting()
                    cont.resume(throwing: LamHostError.invalidRequest("No video frames were captured"))
                    return
                }
                input.markAsFinished()
                let finalFrames = frameCount
                let finalDuration = max(lastPts + (1.0 / Double(fps)), Double(finalFrames) / Double(fps))
                let outURL = outputURL
                writer.finishWriting {
                    if self.writer.status == .completed {
                        let attrs = try? FileManager.default.attributesOfItem(atPath: outURL.path)
                        let size = (attrs?[.size] as? NSNumber)?.intValue ?? 0
                        cont.resume(returning: (finalDuration, finalFrames, size))
                    } else {
                        let msg = self.writer.error?.localizedDescription ?? "AVAssetWriter failed with status \(self.writer.status.rawValue)"
                        cont.resume(throwing: LamHostError.metalFailure(msg))
                    }
                }
            }
        }
    }
}

// MARK: - Native Photo & Video Preview Window

@MainActor
public final class StageCapturePreviewManager: NSObject, NSWindowDelegate {
    private var openWindows: [String: NSWindow] = [:]
    private var players: [String: AVPlayer] = [:]

    public override init() {
        super.init()
    }

    public func open(item: StageCaptureItem) {
        if let existing = openWindows[item.id] {
            existing.makeKeyAndOrderFront(nil)
            NSApplication.shared.activate(ignoringOtherApps: true)
            players[item.id]?.play()
            return
        }

        let screen = (NSScreen.main ?? NSScreen.screens.first)?.visibleFrame
            ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        let targetW = min(max(CGFloat(item.width > 0 ? item.width : 820), 480), screen.width * 0.78)
        let targetH = min(max(CGFloat(item.height > 0 ? item.height : 580) + 42, 360), screen.height * 0.78)
        let rect = NSRect(
            x: screen.midX - targetW * 0.5,
            y: screen.midY - targetH * 0.5,
            width: targetW,
            height: targetH
        )

        let win = NSWindow(
            contentRect: rect,
            styleMask: [.titled, .closable, .resizable, .miniaturizable],
            backing: .buffered,
            defer: false
        )
        win.title = "\(item.kind == "video" ? "Video" : "Photo") — \(item.name)"
        win.appearance = NSAppearance(named: .darkAqua)
        win.backgroundColor = NSColor(calibratedRed: 0.06, green: 0.07, blue: 0.09, alpha: 1.0)
        win.collectionBehavior.insert(.fullScreenPrimary)
        win.isReleasedWhenClosed = false
        win.identifier = NSUserInterfaceItemIdentifier(item.id)
        win.delegate = self

        let root = NSView(frame: NSRect(origin: .zero, size: rect.size))
        win.contentView = root

        let mediaView: NSView
        if item.kind == "video" {
            let player = AVPlayer(url: URL(fileURLWithPath: item.path))
            let pv = AVPlayerView()
            pv.player = player
            pv.controlsStyle = .inline
            pv.showsFullScreenToggleButton = true
            pv.translatesAutoresizingMaskIntoConstraints = false
            players[item.id] = player
            mediaView = pv
            player.play()
        } else {
            let iv = NSImageView()
            iv.image = NSImage(contentsOfFile: item.path)
            iv.imageScaling = .scaleProportionallyUpOrDown
            iv.imageAlignment = .alignCenter
            iv.translatesAutoresizingMaskIntoConstraints = false
            mediaView = iv
        }

        let bar = NSView()
        bar.wantsLayer = true
        bar.layer?.backgroundColor = NSColor(calibratedRed: 0.09, green: 0.105, blue: 0.13, alpha: 1.0).cgColor
        bar.translatesAutoresizingMaskIntoConstraints = false

        let metaText: String
        let sizeStr = ByteCountFormatter.string(fromByteCount: Int64(item.byteLength), countStyle: .file)
        if let dur = item.durationSec {
            metaText = String(format: "%@  ·  %d×%d  ·  %.1fs  ·  %@", item.name, item.width, item.height, dur, sizeStr)
        } else if item.width > 0 && item.height > 0 {
            metaText = "\(item.name)  ·  \(item.width)×\(item.height)  ·  \(sizeStr)"
        } else {
            metaText = "\(item.name)  ·  \(sizeStr)"
        }
        let metaLbl = NSTextField(labelWithString: metaText)
        metaLbl.font = NSFont.monospacedSystemFont(ofSize: 10.5, weight: .regular)
        metaLbl.textColor = NSColor(calibratedWhite: 0.72, alpha: 1.0)
        metaLbl.lineBreakMode = .byTruncatingMiddle

        let revealBtn = CapturePathButton(title: "Reveal in Finder", path: item.path, target: self, action: #selector(revealAction(_:)))
        let openExtBtn = CapturePathButton(title: "Open External", path: item.path, target: self, action: #selector(openExternalAction(_:)))

        let barStack = NSStackView(views: [metaLbl, NSView(), revealBtn, openExtBtn])
        barStack.orientation = .horizontal
        barStack.alignment = .centerY
        barStack.spacing = 8
        barStack.translatesAutoresizingMaskIntoConstraints = false
        bar.addSubview(barStack)
        NSLayoutConstraint.activate([
            barStack.leadingAnchor.constraint(equalTo: bar.leadingAnchor, constant: 12),
            barStack.trailingAnchor.constraint(equalTo: bar.trailingAnchor, constant: -12),
            barStack.centerYAnchor.constraint(equalTo: bar.centerYAnchor),
        ])

        root.addSubview(mediaView)
        root.addSubview(bar)
        NSLayoutConstraint.activate([
            mediaView.topAnchor.constraint(equalTo: root.topAnchor),
            mediaView.leadingAnchor.constraint(equalTo: root.leadingAnchor),
            mediaView.trailingAnchor.constraint(equalTo: root.trailingAnchor),
            mediaView.bottomAnchor.constraint(equalTo: bar.topAnchor),
            bar.leadingAnchor.constraint(equalTo: root.leadingAnchor),
            bar.trailingAnchor.constraint(equalTo: root.trailingAnchor),
            bar.bottomAnchor.constraint(equalTo: root.bottomAnchor),
            bar.heightAnchor.constraint(equalToConstant: 36),
        ])

        openWindows[item.id] = win
        win.makeKeyAndOrderFront(nil)
        NSApplication.shared.activate(ignoringOtherApps: true)
    }

    public func windowWillClose(_ notification: Notification) {
        guard let win = notification.object as? NSWindow,
              let id = win.identifier?.rawValue else { return }
        players[id]?.pause()
        players.removeValue(forKey: id)
        openWindows.removeValue(forKey: id)
    }

    @objc private func revealAction(_ sender: CapturePathButton) {
        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: sender.path)])
    }

    @objc private func openExternalAction(_ sender: CapturePathButton) {
        NSWorkspace.shared.open(URL(fileURLWithPath: sender.path))
    }
}

private final class CapturePathButton: NSButton {
    let path: String
    init(title: String, path: String, target: AnyObject?, action: Selector?) {
        self.path = path
        super.init(frame: .zero)
        self.title = title
        self.target = target
        self.action = action
        self.bezelStyle = .rounded
        self.controlSize = .small
        self.font = NSFont.systemFont(ofSize: 11, weight: .medium)
    }
    required init?(coder: NSCoder) { fatalError("init(coder:) not supported") }
}
