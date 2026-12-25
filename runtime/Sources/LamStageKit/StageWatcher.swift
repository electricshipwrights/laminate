import Foundation
import LamCore

public struct StageWatchEntry: Codable, Sendable, Equatable {
    public let path: String
    /// `"lay" | "lamp" | "mesh" | "buffer"`
    public let kind: String
    public let bundleName: String?
    public let bufferID: String?
    public let dtype: String?
    public let viewID: String?

    public func toDictionary() -> [String: Any] {
        var d: [String: Any] = ["path": path, "kind": kind]
        if let bundleName { d["bundle"] = bundleName }
        if let bufferID { d["bufferId"] = bufferID }
        if let dtype { d["dtype"] = dtype }
        if let viewID { d["viewId"] = viewID }
        return d
    }
}

/// Lightweight atomic-save-safe file/bundle watcher (polls mtime+size every 400ms so vim/VSCode/agent
/// atomic renames and `.lamp` bundle directories always trigger reliably).
public final class StageFileWatcher: @unchecked Sendable {
    private struct Tracked {
        var entry: StageWatchEntry
        var signature: String
    }

    private let lock = NSLock()
    private var tracked: [String: Tracked] = [:]
    private var timer: DispatchSourceTimer?
    private let queue = DispatchQueue(label: "lam.stage.watcher", qos: .utility)
    private var _onChange: (@Sendable (StageWatchEntry) -> Void)?

    public var onChange: (@Sendable (StageWatchEntry) -> Void)? {
        get { lock.lock(); defer { lock.unlock() }; return _onChange }
        set { lock.lock(); _onChange = newValue; lock.unlock() }
    }

    public init() {}

    public func start() {
        lock.lock()
        guard timer == nil else { lock.unlock(); return }
        let t = DispatchSource.makeTimerSource(queue: queue)
        t.schedule(deadline: .now() + .milliseconds(400), repeating: .milliseconds(400))
        t.setEventHandler { [weak self] in
            self?.pollOnce()
        }
        timer = t
        lock.unlock()
        t.resume()
    }

    public func stop() {
        lock.lock()
        let t = timer
        timer = nil
        lock.unlock()
        t?.cancel()
    }

    public func watch(_ entry: StageWatchEntry) {
        let canon = LamBufferTable.canonicalPath(entry.path)
        let norm = StageWatchEntry(
            path: canon,
            kind: entry.kind,
            bundleName: entry.bundleName,
            bufferID: entry.bufferID,
            dtype: entry.dtype,
            viewID: entry.viewID
        )
        let sig = Self.signatureForPath(canon)
        lock.lock()
        tracked[canon] = Tracked(entry: norm, signature: sig)
        lock.unlock()
        start()
    }

    @discardableResult
    public func unwatch(path: String? = nil) -> Int {
        lock.lock()
        let removed: Int
        if let path, !path.isEmpty {
            let canon = LamBufferTable.canonicalPath(path)
            removed = tracked.removeValue(forKey: canon) != nil ? 1 : 0
        } else {
            removed = tracked.count
            tracked.removeAll()
        }
        let timerToStop: DispatchSourceTimer?
        if tracked.isEmpty {
            timerToStop = timer
            timer = nil
        } else {
            timerToStop = nil
        }
        lock.unlock()
        timerToStop?.cancel()
        return removed
    }

    public func list() -> [StageWatchEntry] {
        lock.lock()
        defer { lock.unlock() }
        return tracked.values.map(\.entry).sorted { $0.path < $1.path }
    }

    public func pollOnce() {
        lock.lock()
        let snapshot = Array(tracked)
        let cb = _onChange
        lock.unlock()
        guard let cb else { return }

        var changed: [(String, StageWatchEntry, String)] = []
        for (path, item) in snapshot {
            let newSig = Self.signatureForPath(path)
            if !newSig.isEmpty && newSig != item.signature {
                changed.append((path, item.entry, newSig))
            }
        }
        guard !changed.isEmpty else { return }

        lock.lock()
        for (path, _, newSig) in changed {
            tracked[path]?.signature = newSig
        }
        lock.unlock()

        for (_, entry, _) in changed {
            cb(entry)
        }
    }

    private static func signatureForPath(_ path: String) -> String {
        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: path, isDirectory: &isDir) else { return "" }
        if isDir.boolValue {
            let watchedFiles = ["manifest.json", "kernels.metal", "kernels.metallib", "libkernels.dylib"]
            var parts: [String] = []
            for f in watchedFiles {
                let p = path + "/" + f
                if let attrs = try? fm.attributesOfItem(atPath: p) {
                    let mt = (attrs[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
                    let sz = (attrs[.size] as? NSNumber)?.intValue ?? 0
                    parts.append("\(f):\(Int64(mt * 1000)):\(sz)")
                }
            }
            return parts.joined(separator: "|")
        } else if let attrs = try? fm.attributesOfItem(atPath: path) {
            let mt = (attrs[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
            let sz = (attrs[.size] as? NSNumber)?.intValue ?? 0
            return "\(Int64(mt * 1000)):\(sz)"
        }
        return ""
    }
}
