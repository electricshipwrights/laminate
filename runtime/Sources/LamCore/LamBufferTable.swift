import Foundation
import Metal

public struct LamBufferInfo: Sendable {
    public let id: String
    public let dtype: String
    public let elemBytes: Int
    public let length: Int
    public let byteLength: Int
    public let version: UInt64
}

/// Manages GPU-resident `MTLBuffer` handles (`storageModeShared` on Apple Silicon) with:
/// - unguessable random IDs
/// - version tracking & copy-on-write double buffering when writers overlap with active readers
/// - deferred disposal until in-flight GPU work completes
/// - symlink-resolved `--allow-root` + file-dialog token path validation for direct disk->GPU loading
public final class LamBufferTable: @unchecked Sendable {
    private final class Entry {
        let id: String
        let dtype: String
        let elemBytes: Int
        let length: Int
        let byteLength: Int
        let writeLock = NSLock() // serializes partial writeBytes without blocking concurrent readers
        var current: MTLBuffer
        var version: UInt64 = 1
        var activeReaders: Int = 0
        var activeWriters: Int = 0
        var pendingDispose: Bool = false

        init(id: String, dtype: String, elemBytes: Int, length: Int, byteLength: Int, buffer: MTLBuffer) {
            self.id = id
            self.dtype = dtype
            self.elemBytes = elemBytes
            self.length = length
            self.byteLength = byteLength
            self.current = buffer
        }
    }

    public let device: MTLDevice
    private let lock = NSLock()
    private var entries: [String: Entry] = [:]
    private var approvedRoots: [String] = []
    private var approvedFiles: Set<String> = []
    private var allowAllFiles: Bool = false
    private var fileTokens: [String: String] = [:] // opaque token -> resolved path

    public init(device: MTLDevice, allowRoots: [String] = [], allowAllFiles: Bool = false) {
        self.device = device
        self.approvedRoots = allowRoots.map { Self.canonicalPath($0) }
        self.allowAllFiles = allowAllFiles
    }

    public func currentApprovedRoots() -> [String] {
        lock.lock()
        defer { lock.unlock() }
        return approvedRoots
    }

    public func isAllowAllFiles() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return allowAllFiles
    }

    public func addApprovedRoot(_ path: String) {
        let canon = Self.canonicalPath(path)
        lock.lock()
        if !approvedRoots.contains(canon) {
            approvedRoots.append(canon)
        }
        lock.unlock()
    }

    public func removeApprovedRoot(_ path: String) {
        let canon = Self.canonicalPath(path)
        lock.lock()
        approvedRoots.removeAll { $0 == canon }
        lock.unlock()
    }

    public func approveFile(_ path: String) {
        let canon = Self.canonicalPath(path)
        lock.lock()
        approvedFiles.insert(canon)
        lock.unlock()
    }

    public func removeApprovedFile(_ path: String) {
        let canon = Self.canonicalPath(path)
        lock.lock()
        approvedFiles.remove(canon)
        lock.unlock()
    }

    public func currentApprovedFiles() -> [String] {
        lock.lock()
        defer { lock.unlock() }
        return approvedFiles.sorted()
    }

    public static func canonicalPath(_ path: String) -> String {
        let fm = FileManager.default
        var cur = URL(fileURLWithPath: path).standardizedFileURL
        var tail: [String] = []
        var hops = 0
        while hops < 32 {
            if fm.fileExists(atPath: cur.path) {
                break
            }
            // If `cur` itself is a dangling symlink (`stat` failed but `readlink` succeeds),
            // follow its destination so a broken symlink cannot mask an outside target.
            if let dest = try? fm.destinationOfSymbolicLink(atPath: cur.path) {
                hops += 1
                let nextURL: URL
                if dest.hasPrefix("/") {
                    nextURL = URL(fileURLWithPath: dest).standardizedFileURL
                } else {
                    nextURL = cur.deletingLastPathComponent().appendingPathComponent(dest).standardizedFileURL
                }
                cur = nextURL
                continue
            }
            let parent = cur.deletingLastPathComponent()
            if parent.path == cur.path { break }
            tail.append(cur.lastPathComponent)
            cur = parent
        }
        var resolved = cur.resolvingSymlinksInPath().standardizedFileURL
        for comp in tail.reversed() {
            resolved.appendPathComponent(comp)
        }
        return resolved.standardizedFileURL.path
    }

    public static func elemBytesForDtype(_ dtype: String) throws -> Int {
        switch dtype {
        case "f32", "i32", "u32": return 4
        case "f64", "i64", "u64": return 8
        case "u8", "i8", "bool": return 1
        case "vec3f32": return 12
        case "vec4f32": return 16
        case "vec3f64": return 24
        default:
            if let n = Int(dtype), n > 0 { return n }
            throw LamHostError.invalidRequest("Unsupported buffer dtype '\(dtype)'")
        }
    }

    private static func makeUnguessableID() -> String {
        (UUID().uuidString + UUID().uuidString).replacingOccurrences(of: "-", with: "").lowercased()
    }

    public func registerApprovedFile(_ path: String) -> String {
        let canon = Self.canonicalPath(path)
        let tok = "ftok_" + Self.makeUnguessableID()
        lock.lock()
        fileTokens[tok] = canon
        lock.unlock()
        return tok
    }

    public func resolveApprovedPath(_ pathOrToken: String) throws -> String {
        lock.lock()
        let tokPath = fileTokens[pathOrToken]
        let roots = approvedRoots
        let files = approvedFiles
        let allowAll = allowAllFiles
        lock.unlock()

        if let p = tokPath { return p }
        let resolved = Self.canonicalPath(pathOrToken)
        if allowAll { return resolved }
        if files.contains(resolved) { return resolved }
        for root in roots {
            if root == "/" || resolved == root || resolved.hasPrefix(root + "/") {
                return resolved
            }
        }
        throw LamHostError.unauthorized("Path '\(pathOrToken)' is outside approved roots")
    }

    public func alloc(dtype: String, length: Int, elemBytes overrideBytes: Int? = nil) throws -> LamBufferInfo {
        guard length >= 0 else {
            throw LamHostError.invalidRequest("Negative buffer length \(length)")
        }
        let eBytes = try overrideBytes ?? Self.elemBytesForDtype(dtype)
        guard eBytes > 0 else {
            throw LamHostError.invalidRequest("Invalid element byte size \(eBytes)")
        }
        let (byteLen, overflow) = length.multipliedReportingOverflow(by: eBytes)
        guard !overflow else {
            throw LamHostError.invalidRequest("Buffer byte size overflow for length \(length) * \(eBytes)")
        }
        let allocBytes = max(4, byteLen)
        guard let buf = device.makeBuffer(length: allocBytes, options: .storageModeShared) else {
            throw LamHostError.metalFailure("Failed to allocate MTLBuffer of \(allocBytes) bytes")
        }
        memset(buf.contents(), 0, allocBytes)
        let id = Self.makeUnguessableID()
        let entry = Entry(id: id, dtype: dtype, elemBytes: eBytes, length: length, byteLength: byteLen, buffer: buf)
        lock.lock()
        entries[id] = entry
        lock.unlock()
        return LamBufferInfo(id: id, dtype: dtype, elemBytes: eBytes, length: length, byteLength: byteLen, version: 1)
    }

    public func loadFile(pathOrToken: String, dtype: String, byteOffset: Int = 0, byteLength: Int? = nil) throws -> LamBufferInfo {
        let resolved = try resolveApprovedPath(pathOrToken)
        let eBytes = try Self.elemBytesForDtype(dtype)
        guard let data = FileManager.default.contents(atPath: resolved) else {
            throw LamHostError.notFound("Could not read file at '\(resolved)'")
        }
        guard byteOffset >= 0 && byteOffset <= data.count else {
            throw LamHostError.invalidRequest("File offset \(byteOffset) out of bounds (\(data.count) bytes)")
        }
        let maxAvail = data.count - byteOffset
        let lenBytes = byteLength ?? maxAvail
        guard lenBytes >= 0 && lenBytes <= maxAvail else {
            throw LamHostError.invalidRequest("File slice offset=\(byteOffset), length=\(lenBytes) out of bounds (\(data.count) bytes)")
        }
        guard lenBytes % eBytes == 0 else {
            throw LamHostError.invalidRequest("File slice length \(lenBytes) is not a multiple of \(eBytes)-byte dtype '\(dtype)'")
        }
        let count = lenBytes / eBytes
        let allocBytes = max(4, lenBytes)
        guard let buf = device.makeBuffer(length: allocBytes, options: .storageModeShared) else {
            throw LamHostError.metalFailure("Failed to allocate MTLBuffer for file load")
        }
        if lenBytes > 0 {
            // `copyBytes`, not a `withUnsafeBytes` closure around `memcpy`: see `writeBytes`.
            let first = data.startIndex + byteOffset
            data.copyBytes(to: buf.contents().assumingMemoryBound(to: UInt8.self), from: first..<(first + lenBytes))
        } else {
            memset(buf.contents(), 0, allocBytes)
        }
        let id = Self.makeUnguessableID()
        let entry = Entry(id: id, dtype: dtype, elemBytes: eBytes, length: count, byteLength: lenBytes, buffer: buf)
        lock.lock()
        entries[id] = entry
        lock.unlock()
        return LamBufferInfo(id: id, dtype: dtype, elemBytes: eBytes, length: count, byteLength: lenBytes, version: 1)
    }

    public func listInfos() -> [LamBufferInfo] {
        lock.lock()
        defer { lock.unlock() }
        return entries.values
            .filter { !$0.pendingDispose }
            .map { LamBufferInfo(id: $0.id, dtype: $0.dtype, elemBytes: $0.elemBytes, length: $0.length, byteLength: $0.byteLength, version: $0.version) }
            .sorted { $0.id < $1.id }
    }

    public func info(id: String) throws -> LamBufferInfo {
        lock.lock()
        defer { lock.unlock() }
        guard let e = entries[id], !e.pendingDispose else {
            throw LamHostError.notFound("Buffer '\(id)' not found")
        }
        return LamBufferInfo(id: e.id, dtype: e.dtype, elemBytes: e.elemBytes, length: e.length, byteLength: e.byteLength, version: e.version)
    }

    /// Acquires a read-pinned `MTLBuffer` snapshot. Caller MUST pair with `releaseReader(id:)`.
    public func acquireReader(id: String) throws -> (buffer: MTLBuffer, byteLength: Int, version: UInt64) {
        lock.lock()
        defer { lock.unlock() }
        guard let e = entries[id], !e.pendingDispose else {
            throw LamHostError.notFound("Buffer '\(id)' not found")
        }
        e.activeReaders += 1
        return (e.current, e.byteLength, e.version)
    }

    public func releaseReader(id: String) {
        lock.lock()
        defer { lock.unlock() }
        guard let e = entries[id] else { return }
        e.activeReaders = max(0, e.activeReaders - 1)
        if e.pendingDispose && e.activeReaders == 0 && e.activeWriters == 0 {
            entries.removeValue(forKey: id)
        }
    }

    /// Acquires a writable `MTLBuffer`. Published `e.current` snapshots are strictly immutable so any concurrent
    /// or subsequent `acquireReader` never observes torn in-place writes; each writer receives a fresh COW buffer
    /// (copying `e.current` when `partial == true`) and atomically swaps it in on `commitWriter`.
    /// Caller MUST pair with either `commitWriter(id:buffer:didSwap:)` or `abortWriter(id:)`.
    public func acquireWriter(id: String, partial: Bool = false) throws -> (buffer: MTLBuffer, byteLength: Int, didSwap: Bool) {
        lock.lock()
        guard let e = entries[id], !e.pendingDispose else {
            lock.unlock()
            throw LamHostError.notFound("Buffer '\(id)' not found")
        }
        let byteLen = e.byteLength
        let snapshotCurrent = e.current
        e.activeWriters += 1
        lock.unlock()

        let allocBytes = max(4, byteLen)
        guard let fresh = device.makeBuffer(length: allocBytes, options: .storageModeShared) else {
            abortWriter(id: id)
            throw LamHostError.metalFailure("COW buffer allocation failed")
        }
        if partial && byteLen > 0 {
            memcpy(fresh.contents(), snapshotCurrent.contents(), byteLen)
        }
        return (fresh, byteLen, true)
    }

    /// Commits a completed writer, atomically publishing `buffer` and bumping `version`.
    /// Returns the new buffer version (or `0` if the entry was already disposed).
    @discardableResult
    public func commitWriter(id: String, buffer: MTLBuffer, didSwap: Bool) -> UInt64 {
        lock.lock()
        defer { lock.unlock() }
        guard let e = entries[id] else { return 0 }
        if didSwap {
            e.current = buffer
        }
        e.version &+= 1
        let newVersion = e.version
        e.activeWriters = max(0, e.activeWriters - 1)
        if e.pendingDispose && e.activeReaders == 0 && e.activeWriters == 0 {
            entries.removeValue(forKey: id)
        }
        return newVersion
    }

    /// Aborts an uncommitted writer without mutating `current` or bumping `version`.
    public func abortWriter(id: String) {
        lock.lock()
        defer { lock.unlock() }
        guard let e = entries[id] else { return }
        e.activeWriters = max(0, e.activeWriters - 1)
        if e.pendingDispose && e.activeReaders == 0 && e.activeWriters == 0 {
            entries.removeValue(forKey: id)
        }
    }

    public func readBytes(id: String, offset: Int, length: Int?) throws -> Data {
        let (buf, total, _) = try acquireReader(id: id)
        defer { releaseReader(id: id) }
        guard offset >= 0 && offset <= total else {
            throw LamHostError.invalidRequest("Read offset \(offset) out of bounds (\(total))")
        }
        let avail = total - offset
        let len = length ?? avail
        guard len >= 0 && len <= avail else {
            throw LamHostError.invalidRequest("Read slice offset=\(offset), length=\(len) out of bounds (\(total))")
        }
        if len == 0 { return Data() }
        return Data(bytes: buf.contents().advanced(by: offset), count: len)
    }

    public func writeBytes(id: String, offset: Int, data: Data) throws -> UInt64 {
        lock.lock()
        guard let entry = entries[id], !entry.pendingDispose else {
            lock.unlock()
            throw LamHostError.notFound("Buffer '\(id)' not found")
        }
        let byteLen = entry.byteLength
        lock.unlock()

        guard offset >= 0 && offset <= byteLen && data.count <= byteLen - offset else {
            throw LamHostError.invalidRequest("Write slice offset=\(offset), length=\(data.count) out of bounds (\(byteLen))")
        }
        let isPartial = !(offset == 0 && data.count == byteLen)
        // Serialize partial writes on the entry without blocking concurrent readers.
        entry.writeLock.lock()
        defer { entry.writeLock.unlock() }
        let (buf, _, swapped) = try acquireWriter(id: id, partial: isPartial)
        if !data.isEmpty {
            // Not `data.withUnsafeBytes { memcpy(...) }`. In an optimised build Swift 6.1 compiled that
            // closure to return through `memcpy` with the error register still holding the buffer's
            // address, so every caller saw a successful write as a thrown error that was not an error
            // object, and crashed reading it. `scripts/smoke_test_stage.py` checks a release build for this.
            data.copyBytes(to: buf.contents().advanced(by: offset).assumingMemoryBound(to: UInt8.self), count: data.count)
        }
        return commitWriter(id: id, buffer: buf, didSwap: swapped)
    }

    /// Marks buffer for disposal; frees immediately if no work is in flight, otherwise defers until completion.
    public func dispose(id: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard let e = entries[id] else { return false }
        e.pendingDispose = true
        if e.activeReaders == 0 && e.activeWriters == 0 {
            entries.removeValue(forKey: id)
        }
        return true
    }

    public var liveCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return entries.count
    }
}
