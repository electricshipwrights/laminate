import Foundation

public struct StageProgressTask: Codable, Sendable, Equatable {
    public let id: String
    public var title: String
    public var detail: String
    /// `0.0...1.0` for determinate bar; `nil` for indeterminate spinner/pulse.
    public var progress: Double?
    /// `"running" | "done" | "error"`
    public var status: String
    public let startedAt: Double
    public var updatedAt: Double

    public var elapsedSec: Double {
        max(0, updatedAt - startedAt)
    }

    public func toDictionary() -> [String: Any] {
        var d: [String: Any] = [
            "id": id,
            "title": title,
            "detail": detail,
            "status": status,
            "startedAt": startedAt,
            "updatedAt": updatedAt,
            "elapsedSec": elapsedSec,
        ]
        if let progress { d["progress"] = progress }
        return d
    }
}

/// Thread-safe progress tracker surfaced in the Stage Hub progress bar strip and via MCP.
public final class StageProgressTracker: @unchecked Sendable {
    private let lock = NSLock()
    private var tasks: [String: StageProgressTask] = [:]
    private var order: [String] = []

    public init() {}

    @discardableResult
    public func upsert(
        id: String,
        title: String? = nil,
        detail: String? = nil,
        progress: Double? = nil,
        clearProgress: Bool = false,
        status: String? = nil
    ) -> StageProgressTask {
        let now = Date().timeIntervalSince1970
        lock.lock()
        defer { lock.unlock() }
        if var existing = tasks[id] {
            if let title { existing.title = title }
            if let detail { existing.detail = detail }
            if clearProgress {
                existing.progress = nil
            } else if let progress {
                existing.progress = min(1.0, max(0.0, progress))
            }
            if let status { existing.status = status }
            existing.updatedAt = now
            tasks[id] = existing
            return existing
        } else {
            let clamped = progress.map { min(1.0, max(0.0, $0)) }
            let task = StageProgressTask(
                id: id,
                title: title ?? id,
                detail: detail ?? "",
                progress: clamped,
                status: status ?? "running",
                startedAt: now,
                updatedAt: now
            )
            tasks[id] = task
            order.insert(id, at: 0)
            pruneOldCompletedLocked(now: now)
            return task
        }
    }

    @discardableResult
    public func start(id: String? = nil, title: String, detail: String = "", progress: Double? = nil) -> StageProgressTask {
        let tid = id ?? "task_\(UUID().uuidString.prefix(8).lowercased())"
        return upsert(id: tid, title: title, detail: detail, progress: progress, status: "running")
    }

    public func finish(id: String, detail: String? = nil, isError: Bool = false) {
        _ = upsert(
            id: id,
            detail: detail,
            progress: isError ? nil : 1.0,
            status: isError ? "error" : "done"
        )
    }

    public func clear(id: String? = nil) -> Int {
        lock.lock()
        defer { lock.unlock() }
        if let id, !id.isEmpty {
            let existed = tasks.removeValue(forKey: id) != nil
            order.removeAll { $0 == id }
            return existed ? 1 : 0
        }
        let toRemove = order.filter { tasks[$0]?.status != "running" }
        for k in toRemove { tasks.removeValue(forKey: k) }
        order.removeAll { toRemove.contains($0) }
        return toRemove.count
    }

    /// Returns running tasks plus recently finished/errored tasks (kept visible briefly so users see completion).
    public func list(includeRecentlyFinishedSec: Double = 8.0) -> [StageProgressTask] {
        let now = Date().timeIntervalSince1970
        lock.lock()
        defer { lock.unlock() }
        pruneOldCompletedLocked(now: now, keepSec: max(includeRecentlyFinishedSec, 15.0))
        return order.compactMap { id -> StageProgressTask? in
            guard let t = tasks[id] else { return nil }
            if t.status == "running" { return t }
            if (now - t.updatedAt) <= includeRecentlyFinishedSec { return t }
            return nil
        }
    }

    public func listAll() -> [StageProgressTask] {
        lock.lock()
        defer { lock.unlock() }
        return order.compactMap { tasks[$0] }
    }

    private func pruneOldCompletedLocked(now: Double, keepSec: Double = 30.0) {
        let stale = order.filter { id in
            guard let t = tasks[id] else { return true }
            return t.status != "running" && (now - t.updatedAt) > keepSec
        }
        for id in stale { tasks.removeValue(forKey: id) }
        order.removeAll { stale.contains($0) }
        while order.count > 20 {
            if let last = order.popLast() { tasks.removeValue(forKey: last) }
        }
    }
}
