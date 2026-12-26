import Foundation
import LamCore
import Metal

// MARK: - NumPy .npy (v1.0 / v2.0) Reader & Writer

public struct StageNpyHeader: Sendable {
    public let dtype: String        // LamBufferTable dtype: "f32", "f64", "i32", "u32", "i64", "u64", "u8", "i8", "bool"
    public let descr: String        // NumPy descr e.g. "<f4"
    public let shape: [Int]
    public let fortranOrder: Bool
    public let dataOffset: Int
    public let elementCount: Int
}

public enum StageNpy {
    private static let magic: [UInt8] = [0x93, 0x4E, 0x55, 0x4D, 0x50, 0x59] // \x93NUMPY

    public static func isNpy(_ data: Data) -> Bool {
        data.count >= 10 && Array(data.prefix(6)) == magic
    }

    public static func parseHeader(_ data: Data) throws -> StageNpyHeader {
        guard data.count >= 10, Array(data.prefix(6)) == magic else {
            throw LamHostError.invalidRequest("Not a valid .npy file (bad magic)")
        }
        let major = data[6]
        let minor = data[7]
        let headerLen: Int
        let headerStart: Int
        if major == 1 && minor == 0 {
            headerLen = Int(UInt16(data[8]) | (UInt16(data[9]) << 8))
            headerStart = 10
        } else if major == 2 && minor == 0 {
            guard data.count >= 12 else {
                throw LamHostError.invalidRequest("Truncated .npy v2 header")
            }
            headerLen = Int(
                UInt32(data[8])
                    | (UInt32(data[9]) << 8)
                    | (UInt32(data[10]) << 16)
                    | (UInt32(data[11]) << 24)
            )
            headerStart = 12
        } else {
            throw LamHostError.invalidRequest("Unsupported .npy version \(major).\(minor)")
        }
        let dataOffset = headerStart + headerLen
        guard dataOffset <= data.count else {
            throw LamHostError.invalidRequest("Truncated .npy header (\(dataOffset) > \(data.count))")
        }
        guard let headerStr = String(data: data.subdata(in: headerStart..<dataOffset), encoding: .utf8) else {
            throw LamHostError.invalidRequest("Invalid UTF-8 in .npy header")
        }

        let descr = try extractQuotedField("descr", from: headerStr)
        let fortran = isFortranOrdered(headerStr)
        guard !fortran else {
            throw LamHostError.invalidRequest("Fortran-ordered .npy arrays ('fortran_order': True) are not supported; save as C-contiguous")
        }
        let shape = try extractShape(from: headerStr)
        let dtype = try lamDtype(forNumpyDescr: descr)
        var count = 1
        for dim in shape {
            let (next, ov) = count.multipliedReportingOverflow(by: dim)
            guard !ov else {
                throw LamHostError.invalidRequest("Overflow computing .npy element count for shape \(shape)")
            }
            count = next
        }
        let elemBytes = try LamBufferTable.elemBytesForDtype(dtype)
        let (expectedBytes, byteOv) = count.multipliedReportingOverflow(by: elemBytes)
        guard !byteOv else {
            throw LamHostError.invalidRequest("Overflow computing .npy byte length (\(count) * \(elemBytes))")
        }
        guard data.count - dataOffset >= expectedBytes else {
            throw LamHostError.invalidRequest(
                "Truncated .npy payload: expected \(expectedBytes) bytes, found \(data.count - dataOffset)"
            )
        }
        return StageNpyHeader(
            dtype: dtype,
            descr: descr,
            shape: shape,
            fortranOrder: fortran,
            dataOffset: dataOffset,
            elementCount: count
        )
    }

    public static func encode(bytes: Data, dtype: String, shape: [Int]? = nil) throws -> Data {
        let descr = try numpyDescr(forLamDtype: dtype)
        let elemBytes = try LamBufferTable.elemBytesForDtype(dtype)
        guard bytes.count % elemBytes == 0 else {
            throw LamHostError.invalidRequest("Byte count \(bytes.count) not divisible by \(elemBytes) for '\(dtype)'")
        }
        let count = bytes.count / elemBytes
        let effectiveShape = shape ?? [count]
        let shapeStr: String
        if effectiveShape.count == 1 {
            shapeStr = "(\(effectiveShape[0]),)"
        } else {
            shapeStr = "(" + effectiveShape.map(String.init).joined(separator: ", ") + ")"
        }
        let baseDict = "{'descr': '\(descr)', 'fortran_order': False, 'shape': \(shapeStr), }"
        let rawLen = baseDict.utf8.count + 1
        let useV2 = (rawLen + 64) > Int(UInt16.max)
        let prefixLen = useV2 ? 12 : 10
        let pad = (64 - ((prefixLen + rawLen) % 64)) % 64
        let dict = baseDict + String(repeating: " ", count: pad) + "\n"
        let headerBytes = Data(dict.utf8)

        var out = Data()
        out.append(contentsOf: magic)
        if !useV2 {
            out.append(contentsOf: [1, 0])
            let len = UInt16(headerBytes.count).littleEndian
            withUnsafeBytes(of: len) { out.append(contentsOf: $0) }
        } else {
            out.append(contentsOf: [2, 0])
            let len = UInt32(headerBytes.count).littleEndian
            withUnsafeBytes(of: len) { out.append(contentsOf: $0) }
        }
        out.append(headerBytes)
        out.append(bytes)
        return out
    }

    public static func lamDtype(forNumpyDescr descr: String) throws -> String {
        switch descr {
        case "<f4", "=f4", "f4": return "f32"
        case "<f8", "=f8", "f8": return "f64"
        case "<i4", "=i4", "i4": return "i32"
        case "<u4", "=u4", "u4": return "u32"
        case "<i8", "=i8", "i8": return "i64"
        case "<u8", "=u8", "u8": return "u64"
        case "|u1", "<u1", "u1": return "u8"
        case "|i1", "<i1", "i1": return "i8"
        case "|b1", "b1": return "bool"
        default:
            throw LamHostError.invalidRequest("Unsupported NumPy dtype '\(descr)' (little-endian scalar dtypes supported)")
        }
    }

    public static func numpyDescr(forLamDtype dtype: String) throws -> String {
        switch dtype {
        case "f32": return "<f4"
        case "f64": return "<f8"
        case "i32": return "<i4"
        case "u32": return "<u4"
        case "i64": return "<i8"
        case "u64": return "<u8"
        case "u8": return "|u1"
        case "i8": return "|i1"
        case "bool": return "|b1"
        default:
            throw LamHostError.invalidRequest("Cannot encode dtype '\(dtype)' as .npy")
        }
    }

    private static func isFortranOrdered(_ header: String) -> Bool {
        let pat = "['\"]fortran_order['\"]\\s*:\\s*True\\b"
        guard let rx = try? NSRegularExpression(pattern: pat) else { return false }
        return rx.firstMatch(in: header, range: NSRange(header.startIndex..., in: header)) != nil
    }

    private static func extractQuotedField(_ key: String, from header: String) throws -> String {
        let patterns = ["'\(key)'\\s*:\\s*'([^']+)'", "\"\(key)\"\\s*:\\s*\"([^\"]+)\""]
        for pat in patterns {
            if let rx = try? NSRegularExpression(pattern: pat),
               let m = rx.firstMatch(in: header, range: NSRange(header.startIndex..., in: header)),
               let r = Range(m.range(at: 1), in: header) {
                return String(header[r])
            }
        }
        throw LamHostError.invalidRequest("Missing '\(key)' in .npy header")
    }

    private static func extractShape(from header: String) throws -> [Int] {
        let pat = "['\"]shape['\"]\\s*:\\s*\\(([^)]*)\\)"
        guard let rx = try? NSRegularExpression(pattern: pat),
              let m = rx.firstMatch(in: header, range: NSRange(header.startIndex..., in: header)),
              let r = Range(m.range(at: 1), in: header) else {
            throw LamHostError.invalidRequest("Missing 'shape' in .npy header")
        }
        let body = header[r].trimmingCharacters(in: .whitespacesAndNewlines)
        if body.isEmpty { return [] }
        return try body.split(separator: ",").compactMap { part -> Int? in
            let s = part.trimmingCharacters(in: .whitespacesAndNewlines)
            if s.isEmpty { return nil }
            guard let n = Int(s), n >= 0 else {
                throw LamHostError.invalidRequest("Invalid shape dimension '\(s)' in .npy header")
            }
            return n
        }
    }
}

// MARK: - Buffer Statistics (Direct MTLBuffer Scan)

public struct StageBufferStats: Sendable {
    public let id: String
    public let dtype: String
    public let length: Int
    public let byteLength: Int
    public let finiteCount: Int
    public let nanCount: Int
    public let infCount: Int
    public let nonzeroCount: Int
    public let min: Double
    public let max: Double
    public let mean: Double
    public let std: Double
    public let p5: Double
    public let p50: Double
    public let p95: Double

    public func toDictionary() -> [String: Any] {
        [
            "id": id,
            "dtype": dtype,
            "length": length,
            "byteLength": byteLength,
            "finiteCount": finiteCount,
            "nanCount": nanCount,
            "infCount": infCount,
            "nonzeroCount": nonzeroCount,
            "min": min.isFinite ? min : 0,
            "max": max.isFinite ? max : 0,
            "mean": mean.isFinite ? mean : 0,
            "std": std.isFinite ? std : 0,
            "p5": p5.isFinite ? p5 : 0,
            "p50": p50.isFinite ? p50 : 0,
            "p95": p95.isFinite ? p95 : 0,
        ]
    }
}

public enum StageBufferInspector {
    public static func computeStats(buffers: LamBufferTable, id: String) throws -> StageBufferStats {
        let info = try buffers.info(id: id)
        let (mtlBuf, byteLen, _) = try buffers.acquireReader(id: id)
        defer { buffers.releaseReader(id: id) }

        let count = info.length
        let rawBuf = UnsafeRawBufferPointer(start: mtlBuf.contents(), count: byteLen)
        let totalScalars: Int
        switch info.dtype {
        case "f32", "vec3f32", "vec4f32": totalScalars = byteLen / 4
        case "f64", "vec3f64": totalScalars = byteLen / 8
        case "i32", "u32": totalScalars = min(count, byteLen / 4)
        case "i64", "u64": totalScalars = min(count, byteLen / 8)
        case "u8", "bool", "i8": totalScalars = min(count, byteLen)
        default:
            throw LamHostError.invalidRequest("buffer_stats does not support dtype '\(info.dtype)'")
        }

        var finiteCount = 0
        var nanCount = 0
        var infCount = 0
        var nonzeroCount = 0
        var minVal = Double.greatestFiniteMagnitude
        var maxVal = -Double.greatestFiniteMagnitude
        // Welford's online algorithm for numerically stable mean & variance
        var mean = 0.0
        var m2 = 0.0

        // Sample up to 65,536 elements uniformly for fast quantiles even on 10M-element bricks
        let sampleCap = 65_536
        let stride = max(1, totalScalars / sampleCap)
        var samples: [Double] = []
        samples.reserveCapacity(min(totalScalars, sampleCap))

        func visit(_ v: Double, index: Int) {
            if v.isNaN {
                nanCount += 1
                return
            }
            if v.isInfinite {
                infCount += 1
                return
            }
            finiteCount += 1
            if v != 0 { nonzeroCount += 1 }
            if v < minVal { minVal = v }
            if v > maxVal { maxVal = v }
            let delta = v - mean
            mean += delta / Double(finiteCount)
            let delta2 = v - mean
            m2 += delta * delta2
            if index % stride == 0 {
                samples.append(v)
            }
        }

        switch info.dtype {
        case "f32", "vec3f32", "vec4f32":
            for i in 0..<totalScalars { visit(Double(rawBuf.loadUnaligned(fromByteOffset: i * 4, as: Float.self)), index: i) }
        case "f64", "vec3f64":
            for i in 0..<totalScalars { visit(rawBuf.loadUnaligned(fromByteOffset: i * 8, as: Double.self), index: i) }
        case "i32":
            for i in 0..<totalScalars { visit(Double(rawBuf.loadUnaligned(fromByteOffset: i * 4, as: Int32.self)), index: i) }
        case "u32":
            for i in 0..<totalScalars { visit(Double(rawBuf.loadUnaligned(fromByteOffset: i * 4, as: UInt32.self)), index: i) }
        case "i64":
            for i in 0..<totalScalars { visit(Double(rawBuf.loadUnaligned(fromByteOffset: i * 8, as: Int64.self)), index: i) }
        case "u64":
            for i in 0..<totalScalars { visit(Double(rawBuf.loadUnaligned(fromByteOffset: i * 8, as: UInt64.self)), index: i) }
        case "u8", "bool":
            for i in 0..<totalScalars { visit(Double(rawBuf[i]), index: i) }
        case "i8":
            for i in 0..<totalScalars { visit(Double(Int8(bitPattern: rawBuf[i])), index: i) }
        default:
            break
        }

        let variance = finiteCount > 0 ? max(0, m2 / Double(finiteCount)) : 0
        samples.sort()
        func quantile(_ q: Double) -> Double {
            guard !samples.isEmpty else { return 0 }
            let idx = min(samples.count - 1, max(0, Int(Double(samples.count - 1) * q)))
            return samples[idx]
        }

        return StageBufferStats(
            id: info.id,
            dtype: info.dtype,
            length: info.length,
            byteLength: info.byteLength,
            finiteCount: finiteCount,
            nanCount: nanCount,
            infCount: infCount,
            nonzeroCount: nonzeroCount,
            min: finiteCount > 0 ? minVal : 0,
            max: finiteCount > 0 ? maxVal : 0,
            mean: mean,
            std: sqrt(variance),
            p5: quantile(0.05),
            p50: quantile(0.50),
            p95: quantile(0.95)
        )
    }
}

// MARK: - Format-v2 laminate-physics SDF Brick Loader

public enum StageBrickLoader {
    public static func loadTwoLevelBrick(basePath rawPath: String, jsonPathOverride: String? = nil, buffers: LamBufferTable) throws -> [String: Any] {
        let base = rawPath.hasSuffix(".json") ? String(rawPath.dropLast(5)) : rawPath
        let jsonPath = try buffers.resolveApprovedPath(jsonPathOverride ?? (base + ".json"))
        guard let metaData = FileManager.default.contents(atPath: jsonPath),
              let meta = try JSONSerialization.jsonObject(with: metaData) as? [String: Any] else {
            throw LamHostError.notFound("Could not read SDF brick metadata at '\(jsonPath)'")
        }
        guard (meta["formatVersion"] as? NSNumber)?.intValue == 2,
              let dimsArr = meta["dims"] as? [NSNumber], dimsArr.count == 3,
              let originArr = meta["origin"] as? [NSNumber], originArr.count == 3,
              let spacingArr = meta["spacing"] as? [NSNumber], spacingArr.count == 3,
              let blockDimsArr = meta["blockDims"] as? [NSNumber], blockDimsArr.count == 3,
              let coarse = meta["coarse"] as? [String: Any],
              let cDimsArr = coarse["dims"] as? [NSNumber], cDimsArr.count == 3,
              let cOriginArr = coarse["origin"] as? [NSNumber], cOriginArr.count == 3,
              let cSpacingArr = coarse["spacing"] as? [NSNumber], cSpacingArr.count == 3 else {
            throw LamHostError.invalidRequest("'\(jsonPath)' is not a valid format-v2 two-level SDF brick")
        }

        let poolInfo = try buffers.loadFile(pathOrToken: base + ".pool.bin", dtype: "f32")
        let slotsInfo = try buffers.loadFile(pathOrToken: base + ".blocks.bin", dtype: "i32")
        let coarseInfo = try buffers.loadFile(pathOrToken: base + ".coarse.bin", dtype: "f32")
        let dPoolInfo = try buffers.alloc(dtype: "f32", length: 1)
        let dCoarseInfo = try buffers.alloc(dtype: "f32", length: 1)
        let waveEtaInfo = try buffers.alloc(dtype: "f32", length: 1)

        let nx = dimsArr[0].intValue, ny = dimsArr[1].intValue, nz = dimsArr[2].intValue
        let ox = originArr[0].doubleValue, oy = originArr[1].doubleValue, oz = originArr[2].doubleValue
        let hx = spacingArr[0].doubleValue, hy = spacingArr[1].doubleValue, hz = spacingArr[2].doubleValue
        let symAxis = (meta["symAxis"] as? NSNumber)?.intValue ?? 1
        let symValue = (meta["symValue"] as? NSNumber)?.doubleValue ?? 0.0
        let blockSize = (meta["blockSize"] as? NSNumber)?.intValue ?? 8
        let fineBand = (meta["band"] as? NSNumber)?.doubleValue ?? 0.0
        let hFine = max(hx, max(hy, hz))
        let epsSdf = (meta["epsSdf"] as? NSNumber)?.doubleValue ?? (1.7 * hFine)

        let ref = meta["reference"] as? [String: Any] ?? [:]
        let name = (ref["name"] as? String) ?? URL(fileURLWithPath: base).lastPathComponent
        let defaultDemi: Double
        if let spacingM = (ref["spacing_m"] as? NSNumber)?.doubleValue {
            defaultDemi = 0.5 * spacingM
        } else if name.contains("catamaran") {
            defaultDemi = 0.36
        } else {
            defaultDemi = 0.0
        }

        var bmin = [ox, oy, oz]
        var bmax = [ox + Double(nx - 1) * hx, oy + Double(ny - 1) * hy, oz + Double(nz - 1) * hz]
        if symAxis >= 0 && symAxis <= 2 {
            let halfSpan = max(bmax[symAxis] - symValue, 0.0)
            bmin[symAxis] = symValue - halfSpan - defaultDemi
            bmax[symAxis] = symValue + halfSpan + defaultDemi
        }
        let span = [bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]]
        let center = [0.5 * (bmin[0] + bmax[0]), 0.5 * (bmin[1] + bmax[1]), 0.5 * (bmin[2] + bmax[2])]

        let dimsDict: [String: Any] = [
            "nx": nx, "ny": ny, "nz": nz,
            "blockSize": blockSize,
            "bdx": blockDimsArr[0].intValue,
            "bdy": blockDimsArr[1].intValue,
            "bdz": blockDimsArr[2].intValue,
            "cnx": cDimsArr[0].intValue,
            "cny": cDimsArr[1].intValue,
            "cnz": cDimsArr[2].intValue,
            "symAxis": symAxis,
        ]
        let geomDict: [String: Any] = [
            "fineOrigin": ["x": ox, "y": oy, "z": oz],
            "fineSpacing": ["x": hx, "y": hy, "z": hz],
            "coarseOrigin": ["x": cOriginArr[0].doubleValue, "y": cOriginArr[1].doubleValue, "z": cOriginArr[2].doubleValue],
            "coarseSpacing": ["x": cSpacingArr[0].doubleValue, "y": cSpacingArr[1].doubleValue, "z": cSpacingArr[2].doubleValue],
            "symValue": symValue,
        ]

        return [
            "name": name,
            "buffers": [
                "pool": poolInfo.id,
                "slots": slotsInfo.id,
                "coarse": coarseInfo.id,
                "dPool": dPoolInfo.id,
                "dCoarse": dCoarseInfo.id,
                "waveEta": waveEtaInfo.id,
            ],
            "bufferLengths": [
                "pool": poolInfo.length,
                "slots": slotsInfo.length,
                "coarse": coarseInfo.length,
            ],
            "dims": dimsDict,
            "geom": geomDict,
            "bodyMin": bmin,
            "bodyMax": bmax,
            "center": center,
            "span": span,
            "sceneScale": max(span[0], 0.25),
            "fineBand": fineBand,
            "epsSdf": epsSdf,
            "defaultDemihullOffset": defaultDemi,
            "reference": ref,
        ]
    }
}
