import Foundation
import LamCore
import simd

public struct StageMeshAsset: Sendable {
    public let positionsBufferID: String
    public let normalsBufferID: String
    public let vertexCount: Int
    public let triangleCount: Int
    public let boundsMin: SIMD3<Float>
    public let boundsMax: SIMD3<Float>
    public let sourcePath: String

    public var center: SIMD3<Float> {
        (boundsMin + boundsMax) * 0.5
    }

    public var radius: Float {
        max(1e-3, simd_length(boundsMax - boundsMin) * 0.5)
    }

    public func toDictionary() -> [String: Any] {
        [
            "sourcePath": sourcePath,
            "vertexCount": vertexCount,
            "triangleCount": triangleCount,
            "boundsMin": [Double(boundsMin.x), Double(boundsMin.y), Double(boundsMin.z)],
            "boundsMax": [Double(boundsMax.x), Double(boundsMax.y), Double(boundsMax.z)],
            "buffers": [
                "positions": positionsBufferID,
                "normals": normalsBufferID,
            ],
        ]
    }
}

/// Lightweight pure-Swift loader for `.stl` (binary & ASCII) and `.obj` 3D meshes,
/// uploading triangle positions & normals directly into `LamBufferTable` (`vec3f32` Metal buffers).
public enum StageMeshLoader {
    public static let meshExtensions: Set<String> = ["stl", "obj"]
    public static let model3DExtensions: Set<String> = [
        "stl", "obj", "ply", "glb", "gltf", "usdz", "usd", "usda", "usdc", "step", "stp", "iges", "igs", "3mf", "dae", "fbx",
    ]

    public static func canPreviewNatively(path: String) -> Bool {
        meshExtensions.contains(URL(fileURLWithPath: path).pathExtension.lowercased())
    }

    public static func load(path: String, into buffers: LamBufferTable) throws -> StageMeshAsset {
        let ext = URL(fileURLWithPath: path).pathExtension.lowercased()
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        let (positions, normals): ([Float], [Float])
        switch ext {
        case "stl":
            (positions, normals) = try parseSTL(data)
        case "obj":
            (positions, normals) = try parseOBJ(data)
        default:
            throw LamHostError.invalidRequest("Native mesh preview supports .stl and .obj (got .\(ext))")
        }
        let vertexCount = positions.count / 3
        guard vertexCount >= 3 && vertexCount % 3 == 0 else {
            throw LamHostError.invalidRequest("Mesh '\(path)' contains no triangles")
        }

        var bMin = SIMD3<Float>(repeating: Float.greatestFiniteMagnitude)
        var bMax = SIMD3<Float>(repeating: -Float.greatestFiniteMagnitude)
        for i in stride(from: 0, to: positions.count, by: 3) {
            let x = positions[i], y = positions[i + 1], z = positions[i + 2]
            guard x.isFinite && y.isFinite && z.isFinite else {
                throw LamHostError.invalidRequest("Mesh '\(path)' contains non-finite vertex coordinates")
            }
            let p = SIMD3<Float>(x, y, z)
            bMin = simd_min(bMin, p)
            bMax = simd_max(bMax, p)
        }
        guard bMin.x.isFinite && bMax.x.isFinite else {
            throw LamHostError.invalidRequest("Mesh '\(path)' has invalid bounding box")
        }

        let posInfo = try buffers.alloc(dtype: "vec3f32", length: vertexCount)
        let nrmInfo = try buffers.alloc(dtype: "vec3f32", length: vertexCount)
        _ = try positions.withUnsafeBytes { raw in
            try buffers.writeBytes(id: posInfo.id, offset: 0, data: Data(raw))
        }
        _ = try normals.withUnsafeBytes { raw in
            try buffers.writeBytes(id: nrmInfo.id, offset: 0, data: Data(raw))
        }
        return StageMeshAsset(
            positionsBufferID: posInfo.id,
            normalsBufferID: nrmInfo.id,
            vertexCount: vertexCount,
            triangleCount: vertexCount / 3,
            boundsMin: bMin,
            boundsMax: bMax,
            sourcePath: path
        )
    }

    // MARK: - STL (Binary + ASCII)

    private static func parseSTL(_ data: Data) throws -> ([Float], [Float]) {
        if data.count >= 84 {
            let triCount = data.withUnsafeBytes { raw -> UInt32 in
                raw.loadUnaligned(fromByteOffset: 80, as: UInt32.self).littleEndian
            }
            let expectedSize = 84 + Int(triCount) * 50
            if triCount > 0 && expectedSize == data.count {
                return parseBinarySTL(data, triCount: Int(triCount))
            }
        }
        return try parseASCIISTL(data)
    }

    private static func parseBinarySTL(_ data: Data, triCount: Int) -> ([Float], [Float]) {
        var pos: [Float] = []
        var nrm: [Float] = []
        pos.reserveCapacity(triCount * 9)
        nrm.reserveCapacity(triCount * 9)

        data.withUnsafeBytes { raw in
            for t in 0..<triCount {
                let off = 84 + t * 50
                let readF = { (delta: Int) -> Float in
                    Float(bitPattern: raw.loadUnaligned(fromByteOffset: off + delta, as: UInt32.self).littleEndian)
                }
                let fn = SIMD3<Float>(readF(0), readF(4), readF(8))
                let v0 = SIMD3<Float>(readF(12), readF(16), readF(20))
                let v1 = SIMD3<Float>(readF(24), readF(28), readF(32))
                let v2 = SIMD3<Float>(readF(36), readF(40), readF(44))
                let n = computeNormal(v0: v0, v1: v1, v2: v2, fallback: fn)
                appendTri(v0: v0, v1: v1, v2: v2, n0: n, n1: n, n2: n, pos: &pos, nrm: &nrm)
            }
        }
        return (pos, nrm)
    }

    private static func parseASCIISTL(_ data: Data) throws -> ([Float], [Float]) {
        guard let text = String(data: data, encoding: .utf8) ?? String(data: data, encoding: .ascii) else {
            throw LamHostError.invalidRequest("Could not decode STL file")
        }
        var pos: [Float] = []
        var nrm: [Float] = []
        var curNormal = SIMD3<Float>(0, 0, 1)
        var verts: [SIMD3<Float>] = []
        verts.reserveCapacity(3)

        for rawLine in text.split(whereSeparator: \.isNewline) {
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            let parts = line.split(whereSeparator: \.isWhitespace)
            guard !parts.isEmpty else { continue }
            let kw = parts[0].lowercased()
            if kw == "facet", parts.count >= 5, parts[1].lowercased() == "normal" {
                if let x = Float(parts[2]), let y = Float(parts[3]), let z = Float(parts[4]),
                   x.isFinite && y.isFinite && z.isFinite {
                    curNormal = SIMD3<Float>(x, y, z)
                }
                verts.removeAll(keepingCapacity: true)
            } else if kw == "vertex", parts.count >= 4 {
                if let x = Float(parts[1]), let y = Float(parts[2]), let z = Float(parts[3]),
                   x.isFinite && y.isFinite && z.isFinite {
                    verts.append(SIMD3<Float>(x, y, z))
                }
                if verts.count == 3 {
                    let n = computeNormal(v0: verts[0], v1: verts[1], v2: verts[2], fallback: curNormal)
                    appendTri(v0: verts[0], v1: verts[1], v2: verts[2], n0: n, n1: n, n2: n, pos: &pos, nrm: &nrm)
                    verts.removeAll(keepingCapacity: true)
                }
            }
        }
        return (pos, nrm)
    }

    // MARK: - Wavefront OBJ

    private static func parseOBJ(_ data: Data) throws -> ([Float], [Float]) {
        guard let text = String(data: data, encoding: .utf8) ?? String(data: data, encoding: .ascii) else {
            throw LamHostError.invalidRequest("Could not decode OBJ file")
        }
        var verts: [SIMD3<Float>] = []
        var norms: [SIMD3<Float>] = []
        var pos: [Float] = []
        var nrm: [Float] = []

        func resolveIndex(_ idx: Int, count: Int) -> Int? {
            let r = idx > 0 ? idx - 1 : count + idx
            return (r >= 0 && r < count) ? r : nil
        }

        for rawLine in text.split(whereSeparator: \.isNewline) {
            let noComment = rawLine.split(separator: "#", maxSplits: 1, omittingEmptySubsequences: false).first ?? ""
            let line = noComment.trimmingCharacters(in: .whitespaces)
            if line.isEmpty { continue }
            if line.hasPrefix("v ") || line.hasPrefix("v\t") {
                let p = line.split(whereSeparator: \.isWhitespace)
                if p.count >= 4, let x = Float(p[1]), let y = Float(p[2]), let z = Float(p[3]),
                   x.isFinite && y.isFinite && z.isFinite {
                    verts.append(SIMD3<Float>(x, y, z))
                }
            } else if line.hasPrefix("vn ") || line.hasPrefix("vn\t") {
                let p = line.split(whereSeparator: \.isWhitespace)
                if p.count >= 4, let x = Float(p[1]), let y = Float(p[2]), let z = Float(p[3]),
                   x.isFinite && y.isFinite && z.isFinite {
                    let v = SIMD3<Float>(x, y, z)
                    let l = simd_length(v)
                    norms.append(l > 1e-8 ? v / l : SIMD3<Float>(0, 0, 1))
                }
            } else if line.hasPrefix("f ") || line.hasPrefix("f\t") {
                let tokens = line.split(whereSeparator: \.isWhitespace).dropFirst()
                var faceV: [SIMD3<Float>] = []
                var faceN: [SIMD3<Float>?] = []
                for tok in tokens {
                    let comps = tok.split(separator: "/", omittingEmptySubsequences: false)
                    guard let viRaw = Int(comps[0]), let vi = resolveIndex(viRaw, count: verts.count) else { continue }
                    faceV.append(verts[vi])
                    if comps.count >= 3, !comps[2].isEmpty,
                       let niRaw = Int(comps[2]), let ni = resolveIndex(niRaw, count: norms.count) {
                        faceN.append(norms[ni])
                    } else {
                        faceN.append(nil)
                    }
                }
                guard faceV.count >= 3 else { continue }
                for k in 1..<(faceV.count - 1) {
                    let v0 = faceV[0], v1 = faceV[k], v2 = faceV[k + 1]
                    let fn = computeNormal(v0: v0, v1: v1, v2: v2, fallback: SIMD3<Float>(0, 0, 1))
                    appendTri(
                        v0: v0, v1: v1, v2: v2,
                        n0: faceN[0] ?? fn, n1: faceN[k] ?? fn, n2: faceN[k + 1] ?? fn,
                        pos: &pos, nrm: &nrm
                    )
                }
            }
        }
        return (pos, nrm)
    }

    private static func computeNormal(v0: SIMD3<Float>, v1: SIMD3<Float>, v2: SIMD3<Float>, fallback: SIMD3<Float>) -> SIMD3<Float> {
        let c = simd_cross(v1 - v0, v2 - v0)
        let l = simd_length(c)
        if l > 1e-10 { return c / l }
        let fl = simd_length(fallback)
        return fl > 1e-10 ? fallback / fl : SIMD3<Float>(0, 0, 1)
    }

    private static func appendTri(
        v0: SIMD3<Float>, v1: SIMD3<Float>, v2: SIMD3<Float>,
        n0: SIMD3<Float>, n1: SIMD3<Float>, n2: SIMD3<Float>,
        pos: inout [Float], nrm: inout [Float]
    ) {
        pos.append(contentsOf: [v0.x, v0.y, v0.z, v1.x, v1.y, v1.z, v2.x, v2.y, v2.z])
        nrm.append(contentsOf: [n0.x, n0.y, n0.z, n1.x, n1.y, n1.z, n2.x, n2.y, n2.z])
    }
}
