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
    private var fileTokens: [String: String] = [:] // opaque token -> resolved path

    public init(device: MTLDevice, allowRoots: [String] = []) {
        self.device = device
        self.approvedRoots = allowRoots.map { Self.canonicalPath($0) }
    }

    public static func canonicalPath(_ path: String) -> String {
        URL(fileURLWithPath: path).resolvingSymlinksInPath().standardizedFileURL.path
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
        lock.unlock()

        if let p = tokPath { return p }
        let resolved = Self.canonicalPath(pathOrToken)
        for root in roots {
            if resolved == root || resolved.hasPrefix(root + "/") {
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
        let byteLen = length * eBytes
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
            throw LamHostError.invalidRequest("File slice [\(byteOffset)..<\(byteOffset + lenBytes)] out of bounds (\(data.count) bytes)")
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
            data.withUnsafeBytes { raw in
                if let base = raw.baseAddress {
                    memcpy(buf.contents(), base.advanced(by: byteOffset), lenBytes)
                }
            }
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

    /// Acquires a writable `MTLBuffer`. If any reader holds the current version (e.g. an active viewport),
    /// allocates a fresh backing buffer (copying current contents if `partial == true`) so readers see one consistent version.
    /// Caller MUST pair with `commitWriter(id:buffer:didSwap:)`.
    public func acquireWriter(id: String, partial: Bool = false) throws -> (buffer: MTLBuffer, byteLength: Int, didSwap: Bool) {
        lock.lock()
        defer { lock.unlock() }
        guard let e = entries[id], !e.pendingDispose else {
            throw LamHostError.notFound("Buffer '\(id)' not found")
        }
        e.activeWriters += 1
        if e.activeReaders > 0 {
            let allocBytes = max(4, e.byteLength)
            guard let fresh = device.makeBuffer(length: allocBytes, options: .storageModeShared) else {
                e.activeWriters -= 1
                throw LamHostError.metalFailure("COW buffer allocation failed")
            }
            if partial && e.byteLength > 0 {
                memcpy(fresh.contents(), e.current.contents(), e.byteLength)
            }
            return (fresh, e.byteLength, true)
        }
        return (e.current, e.byteLength, false)
    }

    public func commitWriter(id: String, buffer: MTLBuffer, didSwap: Bool) {
        lock.lock()
        defer { lock.unlock() }
        guard let e = entries[id] else { return }
        if didSwap {
            e.current = buffer
        }
        e.version &+= 1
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
        let len = length ?? (total - offset)
        guard len >= 0 && offset + len <= total else {
            throw LamHostError.invalidRequest("Read slice [\(offset)..<\(offset + len)] out of bounds (\(total))")
        }
        if len == 0 { return Data() }
        return Data(bytes: buf.contents().advanced(by: offset), count: len)
    }

    public func writeBytes(id: String, offset: Int, data: Data) throws -> UInt64 {
        let info = try self.info(id: id)
        guard offset >= 0 && offset + data.count <= info.byteLength else {
            throw LamHostError.invalidRequest("Write slice [\(offset)..<\(offset + data.count)] out of bounds (\(info.byteLength))")
        }
        let isPartial = !(offset == 0 && data.count == info.byteLength)
        let (buf, _, swapped) = try acquireWriter(id: id, partial: isPartial)
        if data.count > 0 {
            data.withUnsafeBytes { raw in
                if let base = raw.baseAddress {
                    memcpy(buf.contents().advanced(by: offset), base, data.count)
                }
            }
        }
        commitWriter(id: id, buffer: buf, didSwap: swapped)
        return (try? self.info(id: id).version) ?? 0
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
