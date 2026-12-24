import Foundation

// MARK: - Manifest JSON Schema (matches `lam compile -target web` schemaVersion 1)

public struct LamManifest: Codable, Sendable {
    public let schemaVersion: Int
    public let bundleName: String
    public let allStageNames: [String]
    public let structs: [String: LamManifestStruct]
    public let kernels: [String: LamManifestKernel]
    public let kernelOrder: [String]
}

public struct LamManifestField: Codable, Sendable {
    public let name: String
    public let type: String
    public let metalOffset: Int
    public let cOffset: Int
}

public struct LamManifestStruct: Codable, Sendable {
    public let kind: String // "struct" | "tuple" | "array"
    public let metalSize: Int
    public let metalAlign: Int
    public let cSize: Int
    public let cAlign: Int
    public let fields: [LamManifestField]?
    public let elem: String?
    public let len: Int?
    public let metalStride: Int?
    public let cStride: Int?
}

public struct LamManifestParam: Codable, Sendable {
    public let name: String
    public let label: String
    public let kind: String // "buf" | "val"
    public let type: String
    public let dimExpr: String?
    public let metalSize: Int
    public let cSize: Int
    public let bufIndex: Int?
    public let valIndex: Int?
    public let hostOffset: Int?

    /// Canonical JS/TS property key matching `kernels.d.ts` (`sanitizeABIIdent(label || name)`).
    public var jsKey: String {
        let raw = label.isEmpty ? name : label
        return String(raw.unicodeScalars.map { s in
            let v = s.value
            let ok = (v >= 0x61 && v <= 0x7A) || (v >= 0x41 && v <= 0x5A) || (v >= 0x30 && v <= 0x39)
            return ok ? Character(s) : "_"
        })
    }
}

public struct LamManifestToneMap: Codable, Sendable {
    public let curve: String
    public let exposure: Double?
}

public struct LamManifestRender: Codable, Sendable {
    public let format: String
    public let widthPath: String
    public let heightPath: String
    public let pixelDim: String
    public let jitterXPath: String?
    public let jitterYPath: String?
    public let outputLinearPath: String?
    public let toneMap: LamManifestToneMap?
}

public struct LamManifestGrad: Codable, Sendable {
    public let fwdHostBytes: Int
    public let fwdHostSync: Bool
    public let bwdHostBytes: Int
    public let bwdHostSync: Bool
    public let tapeBufCount: Int
    public let tapeScalarCount: Int
    public let primalOutputs: [LamManifestParam]
    public let cotInputs: [LamManifestParam]
    public let gradOutputs: [LamManifestParam]
}

public struct LamManifestKernel: Codable, Sendable {
    public let index: Int
    public let selector: String
    public let package: String
    public let hasGrad: Bool
    public let hostSync: Bool
    public let hostBytes: Int
    public let dims: [String]
    public let psoNames: [String]
    public let inputs: [LamManifestParam]
    public let outputs: [LamManifestParam]
    public let render: LamManifestRender?
    public let grad: LamManifestGrad?
}

// MARK: - Runtime Error

public enum LamHostError: Error, LocalizedError, Sendable {
    case invalidRequest(String)
    case unauthorized(String)
    case notFound(String)
    case abiMismatch(String)
    case metalFailure(String)
    case kernelError(Int32, String)
    case cancelled(String)

    public var errorDescription: String? {
        switch self {
        case .invalidRequest(let s): return "Invalid request: \(s)"
        case .unauthorized(let s): return "Unauthorized: \(s)"
        case .notFound(let s): return "Not found: \(s)"
        case .abiMismatch(let s): return "ABI mismatch: \(s)"
        case .metalFailure(let s): return "Metal failure: \(s)"
        case .kernelError(let code, let s): return "Kernel error (\(code)): \(s)"
        case .cancelled(let id): return "Job cancelled: \(id)"
        }
    }
}

// MARK: - Backend Target

public enum LamBackend: String, Sendable {
    case metal
    case c
}

// MARK: - Struct / Value Packer & Unpacker (Metal and C99 layouts)

public enum LamValueCodec {
    public static func byteSize(of typeName: String, structs: [String: LamManifestStruct], backend: LamBackend) throws -> Int {
        switch typeName {
        case "zero": return 0
        case "f32": return backend == .metal ? 4 : 8
        case "f64": return 8
        case "i32": return 4
        case "bool": return 1
        default:
            guard let st = structs[typeName] else {
                throw LamHostError.invalidRequest("Unknown manifest type '\(typeName)'")
            }
            return backend == .metal ? st.metalSize : st.cSize
        }
    }

    public static func pack(_ value: Any?, typeName: String, structs: [String: LamManifestStruct], backend: LamBackend) throws -> Data {
        let size = try byteSize(of: typeName, structs: structs, backend: backend)
        var data = Data(count: max(1, size))
        if size > 0 {
            try data.withUnsafeMutableBytes { raw in
                guard let base = raw.baseAddress else { return }
                try packInto(value, typeName: typeName, structs: structs, backend: backend, base: base, offset: 0)
            }
        }
        return data
    }

    private static func asDouble(_ value: Any?) throws -> Double {
        if let n = value as? NSNumber { return n.doubleValue }
        if let d = value as? Double { return d }
        if let f = value as? Float { return Double(f) }
        if let i = value as? Int { return Double(i) }
        throw LamHostError.invalidRequest("Expected numeric value, got \(String(describing: value))")
    }

    private static func asInt32(_ value: Any?) throws -> Int32 {
        if let n = value as? NSNumber { return n.int32Value }
        if let i = value as? Int { return Int32(i) }
        if let i = value as? Int32 { return i }
        throw LamHostError.invalidRequest("Expected integer value, got \(String(describing: value))")
    }

    private static func asBool(_ value: Any?) throws -> UInt8 {
        if let b = value as? Bool { return b ? 1 : 0 }
        if let n = value as? NSNumber { return n.boolValue ? 1 : 0 }
        throw LamHostError.invalidRequest("Expected boolean value, got \(String(describing: value))")
    }

    public static func packInto(
        _ value: Any?,
        typeName: String,
        structs: [String: LamManifestStruct],
        backend: LamBackend,
        base: UnsafeMutableRawPointer,
        offset: Int
    ) throws {
        switch typeName {
        case "zero":
            return
        case "f32":
            let d = try asDouble(value)
            if backend == .metal {
                var f = Float(d)
                memcpy(base.advanced(by: offset), &f, 4)
            } else {
                var v = d
                memcpy(base.advanced(by: offset), &v, 8)
            }
        case "f64":
            var v = try asDouble(value)
            memcpy(base.advanced(by: offset), &v, 8)
        case "i32":
            var v = try asInt32(value)
            memcpy(base.advanced(by: offset), &v, 4)
        case "bool":
            var v = try asBool(value)
            memcpy(base.advanced(by: offset), &v, 1)
        default:
            guard let st = structs[typeName] else {
                throw LamHostError.invalidRequest("Unknown manifest type '\(typeName)'")
            }
            switch st.kind {
            case "struct", "tuple":
                guard let fields = st.fields else { return }
                if let dict = value as? [String: Any] {
                    for f in fields {
                        let fOff = backend == .metal ? f.metalOffset : f.cOffset
                        try packInto(dict[f.name], typeName: f.type, structs: structs, backend: backend, base: base, offset: offset + fOff)
                    }
                } else if st.kind == "tuple", let arr = value as? [Any], arr.count == fields.count {
                    for (i, f) in fields.enumerated() {
                        let fOff = backend == .metal ? f.metalOffset : f.cOffset
                        try packInto(arr[i], typeName: f.type, structs: structs, backend: backend, base: base, offset: offset + fOff)
                    }
                } else {
                    throw LamHostError.invalidRequest("Expected object for '\(typeName)'")
                }
            case "array":
                guard let elem = st.elem, let len = st.len else {
                    throw LamHostError.invalidRequest("Malformed array manifest '\(typeName)'")
                }
                guard let arr = value as? [Any], arr.count == len else {
                    throw LamHostError.invalidRequest("Expected array of length \(len) for '\(typeName)'")
                }
                let stride: Int
                if let s = (backend == .metal ? st.metalStride : st.cStride) {
                    stride = s
                } else {
                    stride = try byteSize(of: elem, structs: structs, backend: backend)
                }
                for i in 0..<len {
                    try packInto(arr[i], typeName: elem, structs: structs, backend: backend, base: base, offset: offset + i * stride)
                }
            default:
                throw LamHostError.invalidRequest("Unsupported struct kind '\(st.kind)'")
            }
        }
    }

    public static func unpack(
        from base: UnsafeRawPointer,
        offset: Int,
        typeName: String,
        structs: [String: LamManifestStruct],
        backend: LamBackend
    ) throws -> Any {
        switch typeName {
        case "zero":
            return NSNull()
        case "f32":
            if backend == .metal {
                var f: Float = 0
                memcpy(&f, base.advanced(by: offset), 4)
                return Double(f)
            } else {
                var d: Double = 0
                memcpy(&d, base.advanced(by: offset), 8)
                return d
            }
        case "f64":
            var d: Double = 0
            memcpy(&d, base.advanced(by: offset), 8)
            return d
        case "i32":
            var v: Int32 = 0
            memcpy(&v, base.advanced(by: offset), 4)
            return Int(v)
        case "bool":
            var v: UInt8 = 0
            memcpy(&v, base.advanced(by: offset), 1)
            return v != 0
        default:
            guard let st = structs[typeName] else {
                throw LamHostError.invalidRequest("Unknown manifest type '\(typeName)'")
            }
            switch st.kind {
            case "struct", "tuple":
                var out: [String: Any] = [:]
                for f in st.fields ?? [] {
                    let fOff = backend == .metal ? f.metalOffset : f.cOffset
                    out[f.name] = try unpack(from: base, offset: offset + fOff, typeName: f.type, structs: structs, backend: backend)
                }
                return out
            case "array":
                guard let elem = st.elem, let len = st.len else { return [] }
                let stride: Int
                if let s = (backend == .metal ? st.metalStride : st.cStride) {
                    stride = s
                } else {
                    stride = try byteSize(of: elem, structs: structs, backend: backend)
                }
                var out: [Any] = []
                out.reserveCapacity(len)
                for i in 0..<len {
                    out.append(try unpack(from: base, offset: offset + i * stride, typeName: elem, structs: structs, backend: backend))
                }
                return out
            default:
                throw LamHostError.invalidRequest("Unsupported struct kind '\(st.kind)'")
            }
        }
    }

    public static func evalDimExpr(_ expr: String?, dims: [String: Int32]) throws -> Int {
        guard let raw = expr?.trimmingCharacters(in: .whitespaces), !raw.isEmpty else { return 0 }
        let atoms = raw.split(separator: "*").map { $0.trimmingCharacters(in: .whitespaces) }
        var prod: Int64 = 1
        for a in atoms {
            let v: Int64
            if let lit = Int64(a) {
                v = lit
            } else if let dv = dims[a] {
                v = Int64(dv)
            } else {
                throw LamHostError.invalidRequest("Missing dimension '\(a)' for dimExpr '\(raw)'")
            }
            if v < 0 {
                throw LamHostError.invalidRequest("Negative dimension '\(a)' = \(v)")
            }
            prod = prod &* v
            if prod > Int64(Int32.max) {
                throw LamHostError.invalidRequest("Dimension product overflow for '\(raw)'")
            }
        }
        return Int(prod)
    }
}
