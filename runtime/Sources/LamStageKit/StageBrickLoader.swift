import Foundation
import LamCore

// MARK: - Format-v2 laminate-physics SDF Brick Loader

public enum StageBrickLoader {
    public static func loadTwoLevelBrick(
        basePath rawPath: String,
        jsonPathOverride: String? = nil,
        buffers: LamBufferTable
    ) throws -> [String: Any] {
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

        let nx = dimsArr[0].intValue, ny = dimsArr[1].intValue, nz = dimsArr[2].intValue
        let ox = originArr[0].doubleValue, oy = originArr[1].doubleValue, oz = originArr[2].doubleValue
        let hx = spacingArr[0].doubleValue, hy = spacingArr[1].doubleValue, hz = spacingArr[2].doubleValue
        let bdx = blockDimsArr[0].intValue, bdy = blockDimsArr[1].intValue, bdz = blockDimsArr[2].intValue
        let cnx = cDimsArr[0].intValue, cny = cDimsArr[1].intValue, cnz = cDimsArr[2].intValue
        let chx = cSpacingArr[0].doubleValue, chy = cSpacingArr[1].doubleValue, chz = cSpacingArr[2].doubleValue
        let symAxis = (meta["symAxis"] as? NSNumber)?.intValue ?? 1
        let symValue = (meta["symValue"] as? NSNumber)?.doubleValue ?? 0.0
        let blockSize = (meta["blockSize"] as? NSNumber)?.intValue ?? 8

        guard nx > 0, ny > 0, nz > 0,
              hx > 0, hy > 0, hz > 0, hx.isFinite, hy.isFinite, hz.isFinite,
              blockSize > 0, bdx > 0, bdy > 0, bdz > 0,
              cnx > 0, cny > 0, cnz > 0,
              chx > 0, chy > 0, chz > 0, chx.isFinite, chy.isFinite, chz.isFinite else {
            throw LamHostError.invalidRequest("'\(jsonPath)' has non-positive or non-finite SDF brick dimensions/spacing")
        }

        var allocated: [String] = []
        var succeeded = false
        defer {
            if !succeeded {
                for id in allocated { _ = buffers.dispose(id: id) }
            }
        }

        let poolInfo = try buffers.loadFile(pathOrToken: base + ".pool.bin", dtype: "f32")
        allocated.append(poolInfo.id)
        let slotsInfo = try buffers.loadFile(pathOrToken: base + ".blocks.bin", dtype: "i32")
        allocated.append(slotsInfo.id)
        let coarseInfo = try buffers.loadFile(pathOrToken: base + ".coarse.bin", dtype: "f32")
        allocated.append(coarseInfo.id)
        let dPoolInfo = try buffers.alloc(dtype: "f32", length: 1)
        allocated.append(dPoolInfo.id)
        let dCoarseInfo = try buffers.alloc(dtype: "f32", length: 1)
        allocated.append(dCoarseInfo.id)
        let waveEtaInfo = try buffers.alloc(dtype: "f32", length: 1)
        allocated.append(waveEtaInfo.id)
        succeeded = true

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
