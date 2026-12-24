import AppKit
import Foundation
import Metal
import QuartzCore
import simd

// MARK: - Brick Loader (format v2)

struct BrickJSON: Decodable {
    struct Coarse: Decodable {
        let dims: [Int32]
        let origin: [Float]
        let spacing: [Float]
        let nCoeffs: Int
    }
    let dims: [Int32]
    let origin: [Float]
    let spacing: [Float]
    let symAxis: Int32
    let symValue: Float
    let band: Float
    let blockSize: Int32
    let blockDims: [Int32]
    let epsSdf: Float
    let coarse: Coarse
}

struct LoadedBrick {
    let json: BrickJSON
    let poolBuf: MTLBuffer
    let slotsBuf: MTLBuffer
    let coarseBuf: MTLBuffer
    let dPoolBuf: MTLBuffer
    let dCoarseBuf: MTLBuffer
    let waveBuf: MTLBuffer
    let P: Int
    let S: Int
    let C: Int
    let dims: SdfRaymarchKernels.SdfTwoLevelDims
    let geom: SdfRaymarchKernels.SdfTwoLevelGeom_F32
    let pose: SdfRaymarchKernels.SdfPose_F32
    let wcfg: WaveFieldCfg
    let bmin: SIMD3<Float>
    let bmax: SIMD3<Float>
    let sceneScale: Float
}

func loadMTLBuffer(device: MTLDevice, path: String) throws -> (MTLBuffer, Int) {
    guard let data = FileManager.default.contents(atPath: path) else {
        throw LaminateRuntimeError.metalAllocationFailed("read(\(path))")
    }
    guard let buf = device.makeBuffer(length: max(4, data.count), options: .storageModeShared) else {
        throw LaminateRuntimeError.metalAllocationFailed("makeBuffer(\(path))")
    }
    data.withUnsafeBytes { raw in
        if let base = raw.baseAddress, data.count > 0 {
            memcpy(buf.contents(), base, data.count)
        }
    }
    return (buf, data.count / 4)
}

func loadBrick(device: MTLDevice, prefix: String) throws -> LoadedBrick {
    guard let jsonData = FileManager.default.contents(atPath: prefix + ".json") else {
        throw LaminateRuntimeError.metalAllocationFailed("read(\(prefix).json)")
    }
    guard let obj = try JSONSerialization.jsonObject(with: jsonData) as? [String: Any],
          let dimsArr = obj["dims"] as? [NSNumber],
          let origArr = obj["origin"] as? [NSNumber],
          let spArr = obj["spacing"] as? [NSNumber],
          let bdimsArr = obj["blockDims"] as? [NSNumber],
          let coarseObj = obj["coarse"] as? [String: Any],
          let cdimsArr = coarseObj["dims"] as? [NSNumber],
          let corigArr = coarseObj["origin"] as? [NSNumber],
          let cspArr = coarseObj["spacing"] as? [NSNumber] else {
        throw LaminateRuntimeError.metalAllocationFailed("invalid brick json")
    }
    let b = BrickJSON(
        dims: dimsArr.map { $0.int32Value },
        origin: origArr.map { $0.floatValue },
        spacing: spArr.map { $0.floatValue },
        symAxis: (obj["symAxis"] as? NSNumber)?.int32Value ?? -1,
        symValue: (obj["symValue"] as? NSNumber)?.floatValue ?? 0,
        band: (obj["band"] as? NSNumber)?.floatValue ?? 0,
        blockSize: (obj["blockSize"] as? NSNumber)?.int32Value ?? 8,
        blockDims: bdimsArr.map { $0.int32Value },
        epsSdf: (obj["epsSdf"] as? NSNumber)?.floatValue ?? 0.02,
        coarse: .init(
            dims: cdimsArr.map { $0.int32Value },
            origin: corigArr.map { $0.floatValue },
            spacing: cspArr.map { $0.floatValue },
            nCoeffs: (coarseObj["nCoeffs"] as? NSNumber)?.intValue ?? 0
        )
    )
    let (poolBuf, P) = try loadMTLBuffer(device: device, path: prefix + ".pool.bin")
    let (slotsBuf, S) = try loadMTLBuffer(device: device, path: prefix + ".blocks.bin")
    let (coarseBuf, C) = try loadMTLBuffer(device: device, path: prefix + ".coarse.bin")
    let dPoolBuf = device.makeBuffer(length: 4, options: .storageModeShared)!
    let dCoarseBuf = device.makeBuffer(length: 4, options: .storageModeShared)!
    let waveBuf = device.makeBuffer(length: 4, options: .storageModeShared)!
    memset(dPoolBuf.contents(), 0, 4)
    memset(dCoarseBuf.contents(), 0, 4)
    memset(waveBuf.contents(), 0, 4)

    let dims = SdfRaymarchKernels.SdfTwoLevelDims(
        nx: b.dims[0], ny: b.dims[1], nz: b.dims[2],
        blockSize: b.blockSize,
        bdx: b.blockDims[0], bdy: b.blockDims[1], bdz: b.blockDims[2],
        cnx: b.coarse.dims[0], cny: b.coarse.dims[1], cnz: b.coarse.dims[2],
        symAxis: b.symAxis
    )
    let geom = SdfRaymarchKernels.SdfTwoLevelGeom_F32(
        fineOrigin: .init(x: b.origin[0], y: b.origin[1], z: b.origin[2]),
        fineSpacing: .init(x: b.spacing[0], y: b.spacing[1], z: b.spacing[2]),
        coarseOrigin: .init(x: b.coarse.origin[0], y: b.coarse.origin[1], z: b.coarse.origin[2]),
        coarseSpacing: .init(x: b.coarse.spacing[0], y: b.coarse.spacing[1], z: b.coarse.spacing[2]),
        symValue: b.symValue
    )

    var bmin = SIMD3<Float>(b.origin[0], b.origin[1], b.origin[2])
    var bmax = SIMD3<Float>(
        b.origin[0] + Float(b.dims[0] - 1) * b.spacing[0],
        b.origin[1] + Float(b.dims[1] - 1) * b.spacing[1],
        b.origin[2] + Float(b.dims[2] - 1) * b.spacing[2]
    )
    if b.symAxis >= 0 && b.symAxis <= 2 {
        let ax = Int(b.symAxis)
        let halfSpan = max(bmax[ax] - b.symValue, 0)
        bmin[ax] = b.symValue - halfSpan
        bmax[ax] = b.symValue + halfSpan
    }
    let ctr = (bmin + bmax) * 0.5
    let span = bmax - bmin
    let sceneScale = max(span.x, max(span.y, span.z))

    let pose = SdfRaymarchKernels.SdfPose_F32(
        cg: .init(x: ctr.x, y: ctr.y, z: ctr.z),
        pivot: .init(x: ctr.x, y: ctr.y, z: ctr.z),
        quat: .init(wx: .init(re: 1, im: 0), yz: .init(re: 0, im: 0)),
        demihullOffset: 0
    )
    let wcfg = WaveFieldCfg(nx: 0, ny: 0, originX: 0, originY: 0, dx: 1, dy: 1, maxAmp: 0, ampScale: 1, symY: false, active: false)
    return LoadedBrick(
        json: b, poolBuf: poolBuf, slotsBuf: slotsBuf, coarseBuf: coarseBuf,
        dPoolBuf: dPoolBuf, dCoarseBuf: dCoarseBuf, waveBuf: waveBuf,
        P: P, S: S, C: C, dims: dims, geom: geom, pose: pose, wcfg: wcfg,
        bmin: bmin, bmax: bmax, sceneScale: sceneScale
    )
}

func frameCamera(bmin: SIMD3<Float>, bmax: SIMD3<Float>, viewDir: SIMD3<Float>, aspect: Float, tanFov: Float, fill: Float = 0.78) -> (SIMD3<Float>, SIMD3<Float>) {
    let look = (bmin + bmax) * 0.5
    let vdir = normalize(viewDir)
    let fwd = -vdir
    let upHint = SIMD3<Float>(0, 0, 1)
    var right = cross(fwd, upHint)
    if length(right) < 1e-6 { right = cross(fwd, SIMD3<Float>(0, 1, 0)) }
    right = normalize(right)
    let camUp = cross(right, fwd)

    let tanX = tanFov * aspect * fill
    let tanY = tanFov * fill
    var reqD: Float = 0.1
    for x in [bmin.x, bmax.x] {
        for y in [bmin.y, bmax.y] {
            for z in [bmin.z, bmax.z] {
                let r = SIMD3<Float>(x, y, z) - look
                let zDepth = -dot(r, fwd)
                let xProj = abs(dot(r, right))
                let yProj = abs(dot(r, camUp))
                reqD = max(reqD, max(zDepth + xProj / tanX, zDepth + yProj / tanY))
            }
        }
    }
    return (look + vdir * reqD, look)
}

func makeRenderCfg(brick: LoadedBrick, width: Int32, height: Int32, mode: Int32, showWater: Bool, outputLinear: Bool = true, jx: Float = 0.5, jy: Float = 0.5) -> SdfRenderCfg {
    let aspect = Float(width) / Float(height)
    let tanFov = tanf(Float.pi / 12.0) // 30 deg vertical FOV (same as render_sdf_craft.py)
    let (eye, look) = frameCamera(bmin: brick.bmin, bmax: brick.bmax, viewDir: SIMD3<Float>(-1.05, 1.35, 0.42), aspect: aspect, tanFov: tanFov)
    let pad = SIMD3<Float>(repeating: 0.05 * brick.sceneScale)
    let boxMin = brick.bmin - pad
    let boxMax = brick.bmax + pad
    return SdfRenderCfg(
        width: width, height: height, mode: mode,
        eye: .init(x: eye.x, y: eye.y, z: eye.z),
        lookAt: .init(x: look.x, y: look.y, z: look.z),
        upHint: .init(x: 0, y: 0, z: 1),
        tanHalfFov: tanFov,
        boxMin: .init(x: boxMin.x, y: boxMin.y, z: boxMin.z),
        boxMax: .init(x: boxMax.x, y: boxMax.y, z: boxMax.z),
        dx: brick.json.spacing[0],
        epsSdf: brick.json.epsSdf,
        sliceNormal: .init(x: 1, y: 0, z: 0),
        sliceOffset: look.x,
        sceneScale: brick.sceneScale,
        fineBand: brick.json.band,
        jitterX: jx, jitterY: jy,
        showWater: showWater,
        showLines: false,
        lineSpacing: 0.25,
        showFloor: !showWater,
        floorZ: brick.bmin.z - 0.02 * brick.sceneScale,
        adjScale: 1.0,
        outputLinear: outputLinear
    )
}

// MARK: - Pooled Scratch & Per-Stage Profiler on RenderTwoLevelSdfKernel

final class RaymarchScratchPool {
    let device: MTLDevice
    let storageOptions: MTLResourceOptions
    let hostBuf: MTLBuffer
    let faultBuf: MTLBuffer
    var capacityPixels: Int = 0
    var bufs: [MTLBuffer] = [] // 8 scratch buffers: 16, 32, 12, 12, 12, 20, 20, 20 bytes/px = 144 B/px
    static let strides = [16, 32, 12, 12, 12, 20, 20, 20]

    init(device: MTLDevice, storageOptions: MTLResourceOptions) {
        self.device = device
        self.storageOptions = storageOptions
        self.hostBuf = device.makeBuffer(length: 3532, options: .storageModeShared)!
        self.faultBuf = device.makeBuffer(length: 4, options: .storageModeShared)!
    }

    func ensureCapacity(pixels: Int) throws {
        let need = max(1, pixels)
        if need <= capacityPixels && bufs.count == 8 { return }
        bufs = try Self.strides.map { stride in
            guard let b = device.makeBuffer(length: need * stride, options: storageOptions) else {
                throw LaminateRuntimeError.metalAllocationFailed("scratch \(need * stride)")
            }
            return b
        }
        capacityPixels = need
    }
}

extension SdfRaymarchKernels.RenderTwoLevelSdfKernel {
    static let stageLabels: [String] = [
        "00:dinit_1 (host1)",
        "01:host_2 (host1)",
        "02:s3 (Stage1 sphere-trace)",
        "03:host_4 (host1)",
        "04:s5 (Stage2 bisect+grad+adj)",
        "05:host_6 (host1)",
        "06:s7 (Stage3a hull shade)",
        "07:host_8 (host1)",
        "08:ifcond_9 (host1)",
        "09:host_10 (host1)",
        "10:s11 (Stage3b cutaway/mode2)",
        "11:ifbmux_12 (mux mode2)",
        "12:host_13 (host1)",
        "13:ifcond_9b (host1)",
        "14:host_15 (host1)",
        "15:s16 (Stage4a DDA voxel mode1)",
        "16:s17 (Stage4b pass-through)",
        "17:ifbmux_18 (mux mode1)",
        "18:host_19 (host1)",
        "19:s20 (Stage5 water/floor/tonemap)",
    ]

    func populateHostBuf(
        _ hostBuf: MTLBuffer, _ faultBuf: MTLBuffer,
        brick: LoadedBrick, dimN: Int32, rcfg: SdfRenderCfg
    ) {
        memset(faultBuf.contents(), 0, 4)
        _lamStoreHost(hostBuf, offset: 0, value: Int32(brick.P))
        _lamStoreHost(hostBuf, offset: 4, value: Int32(brick.S))
        _lamStoreHost(hostBuf, offset: 8, value: Int32(brick.C))
        _lamStoreHost(hostBuf, offset: 12, value: Int32(1))
        _lamStoreHost(hostBuf, offset: 16, value: Int32(1))
        _lamStoreHost(hostBuf, offset: 20, value: Int32(1))
        _lamStoreHost(hostBuf, offset: 24, value: dimN)
        _lamStoreHost(hostBuf, offset: 2792, value: brick.dims)
        _lamStoreHost(hostBuf, offset: 2888, value: brick.geom)
        _lamStoreHost(hostBuf, offset: 3016, value: brick.pose)
        _lamStoreHost(hostBuf, offset: 3448, value: brick.wcfg)
        _lamStoreHost(hostBuf, offset: 3132, value: rcfg)
    }

    func encodeStage(_ idx: Int, into enc: MTLComputeCommandEncoder, pool: RaymarchScratchPool, brick: LoadedBrick, dimN: Int32, outBuf: MTLBuffer) {
        let hostBuf = pool.hostBuf
        let faultBuf = pool.faultBuf
        let s = pool.bufs
        var n = dimN
        let d1 = MTLSize(width: 1, height: 1, depth: 1)
        let dN = MTLSize(width: max(1, Int(dimN)), height: 1, depth: 1)
        func tg(_ psoIdx: Int) -> MTLSize {
            MTLSize(width: max(1, min(256, self.pipelines[psoIdx].maxTotalThreadsPerThreadgroup)), height: 1, depth: 1)
        }
        switch idx {
        case 0:
            enc.setComputePipelineState(pipelines[0]); enc.setBuffer(hostBuf, offset: 0, index: 0); enc.setBuffer(faultBuf, offset: 0, index: 1); enc.setBuffer(offTableBuf, offset: 0, index: 2); enc.dispatchThreads(d1, threadsPerThreadgroup: d1)
        case 1:
            enc.setComputePipelineState(pipelines[1]); enc.setBuffer(hostBuf, offset: 0, index: 0); enc.setBuffer(faultBuf, offset: 0, index: 1); enc.setBuffer(offTableBuf, offset: 84, index: 2); enc.dispatchThreads(d1, threadsPerThreadgroup: d1)
        case 2:
            enc.setComputePipelineState(pipelines[2]); enc.setBuffer(brick.slotsBuf, offset: 0, index: 0); enc.setBuffer(brick.poolBuf, offset: 0, index: 1); enc.setBuffer(brick.coarseBuf, offset: 0, index: 2); enc.setBuffer(s[0], offset: 0, index: 3); enc.setBuffer(hostBuf, offset: 0, index: 4); enc.setBytes(&n, length: 4, index: 5); enc.setBuffer(faultBuf, offset: 0, index: 6); enc.setBuffer(offTableBuf, offset: 656, index: 7); enc.dispatchThreads(dN, threadsPerThreadgroup: tg(2))
        case 3:
            enc.setComputePipelineState(pipelines[3]); enc.setBuffer(hostBuf, offset: 0, index: 0); enc.setBuffer(faultBuf, offset: 0, index: 1); enc.setBuffer(offTableBuf, offset: 876, index: 2); enc.dispatchThreads(d1, threadsPerThreadgroup: d1)
        case 4:
            enc.setComputePipelineState(pipelines[4]); enc.setBuffer(s[0], offset: 0, index: 0); enc.setBuffer(brick.slotsBuf, offset: 0, index: 1); enc.setBuffer(brick.poolBuf, offset: 0, index: 2); enc.setBuffer(brick.coarseBuf, offset: 0, index: 3); enc.setBuffer(brick.dPoolBuf, offset: 0, index: 4); enc.setBuffer(brick.dCoarseBuf, offset: 0, index: 5); enc.setBuffer(s[1], offset: 0, index: 6); enc.setBuffer(hostBuf, offset: 0, index: 7); enc.setBytes(&n, length: 4, index: 8); enc.setBuffer(faultBuf, offset: 0, index: 9); enc.setBuffer(offTableBuf, offset: 1128, index: 10); enc.dispatchThreads(dN, threadsPerThreadgroup: tg(4))
        case 5:
            enc.setComputePipelineState(pipelines[5]); enc.setBuffer(hostBuf, offset: 0, index: 0); enc.setBuffer(faultBuf, offset: 0, index: 1); enc.setBuffer(offTableBuf, offset: 1412, index: 2); enc.dispatchThreads(d1, threadsPerThreadgroup: d1)
        case 6:
            enc.setComputePipelineState(pipelines[6]); enc.setBuffer(s[0], offset: 0, index: 0); enc.setBuffer(s[1], offset: 0, index: 1); enc.setBuffer(brick.slotsBuf, offset: 0, index: 2); enc.setBuffer(brick.poolBuf, offset: 0, index: 3); enc.setBuffer(brick.coarseBuf, offset: 0, index: 4); enc.setBuffer(s[2], offset: 0, index: 5); enc.setBuffer(hostBuf, offset: 0, index: 6); enc.setBytes(&n, length: 4, index: 7); enc.setBuffer(faultBuf, offset: 0, index: 8); enc.setBuffer(offTableBuf, offset: 1496, index: 9); enc.dispatchThreads(dN, threadsPerThreadgroup: tg(6))
        case 7:
            enc.setComputePipelineState(pipelines[7]); enc.setBuffer(hostBuf, offset: 0, index: 0); enc.setBuffer(faultBuf, offset: 0, index: 1); enc.setBuffer(offTableBuf, offset: 1764, index: 2); enc.dispatchThreads(d1, threadsPerThreadgroup: d1)
        case 8:
            enc.setComputePipelineState(pipelines[8]); enc.setBuffer(hostBuf, offset: 0, index: 0); enc.setBuffer(faultBuf, offset: 0, index: 1); enc.setBuffer(offTableBuf, offset: 1780, index: 2); enc.dispatchThreads(d1, threadsPerThreadgroup: d1)
        case 9:
            enc.setComputePipelineState(pipelines[9]); enc.setBuffer(hostBuf, offset: 0, index: 0); enc.setBuffer(faultBuf, offset: 0, index: 1); enc.setBuffer(offTableBuf, offset: 1784, index: 2); enc.dispatchThreads(d1, threadsPerThreadgroup: d1)
        case 10:
            enc.setComputePipelineState(pipelines[10]); enc.setBuffer(s[0], offset: 0, index: 0); enc.setBuffer(s[1], offset: 0, index: 1); enc.setBuffer(s[2], offset: 0, index: 2); enc.setBuffer(brick.slotsBuf, offset: 0, index: 3); enc.setBuffer(brick.poolBuf, offset: 0, index: 4); enc.setBuffer(brick.coarseBuf, offset: 0, index: 5); enc.setBuffer(s[3], offset: 0, index: 6); enc.setBuffer(hostBuf, offset: 0, index: 7); enc.setBytes(&n, length: 4, index: 8); enc.setBuffer(faultBuf, offset: 0, index: 9); enc.setBuffer(offTableBuf, offset: 1888, index: 10); enc.dispatchThreads(dN, threadsPerThreadgroup: tg(10))
        case 11:
            enc.setComputePipelineState(pipelines[11]); enc.setBuffer(s[3], offset: 0, index: 0); enc.setBuffer(s[2], offset: 0, index: 1); enc.setBuffer(s[4], offset: 0, index: 2); enc.setBuffer(hostBuf, offset: 0, index: 3); enc.setBytes(&n, length: 4, index: 4); enc.setBuffer(faultBuf, offset: 0, index: 5); enc.setBuffer(offTableBuf, offset: 2120, index: 6); enc.dispatchThreads(dN, threadsPerThreadgroup: tg(11))
        case 12:
            enc.setComputePipelineState(pipelines[12]); enc.setBuffer(hostBuf, offset: 0, index: 0); enc.setBuffer(faultBuf, offset: 0, index: 1); enc.setBuffer(offTableBuf, offset: 2124, index: 2); enc.dispatchThreads(d1, threadsPerThreadgroup: d1)
        case 13:
            enc.setComputePipelineState(pipelines[8]); enc.setBuffer(hostBuf, offset: 0, index: 0); enc.setBuffer(faultBuf, offset: 0, index: 1); enc.setBuffer(offTableBuf, offset: 2140, index: 2); enc.dispatchThreads(d1, threadsPerThreadgroup: d1)
        case 14:
            enc.setComputePipelineState(pipelines[13]); enc.setBuffer(hostBuf, offset: 0, index: 0); enc.setBuffer(faultBuf, offset: 0, index: 1); enc.setBuffer(offTableBuf, offset: 2144, index: 2); enc.dispatchThreads(d1, threadsPerThreadgroup: d1)
        case 15:
            enc.setComputePipelineState(pipelines[14]); enc.setBuffer(s[0], offset: 0, index: 0); enc.setBuffer(s[1], offset: 0, index: 1); enc.setBuffer(s[4], offset: 0, index: 2); enc.setBuffer(brick.slotsBuf, offset: 0, index: 3); enc.setBuffer(brick.poolBuf, offset: 0, index: 4); enc.setBuffer(brick.coarseBuf, offset: 0, index: 5); enc.setBuffer(s[5], offset: 0, index: 6); enc.setBuffer(hostBuf, offset: 0, index: 7); enc.setBytes(&n, length: 4, index: 8); enc.setBuffer(faultBuf, offset: 0, index: 9); enc.setBuffer(offTableBuf, offset: 2248, index: 10); enc.dispatchThreads(dN, threadsPerThreadgroup: tg(14))
        case 16:
            enc.setComputePipelineState(pipelines[15]); enc.setBuffer(s[0], offset: 0, index: 0); enc.setBuffer(s[1], offset: 0, index: 1); enc.setBuffer(s[4], offset: 0, index: 2); enc.setBuffer(s[6], offset: 0, index: 3); enc.setBuffer(hostBuf, offset: 0, index: 4); enc.setBytes(&n, length: 4, index: 5); enc.setBuffer(faultBuf, offset: 0, index: 6); enc.setBuffer(offTableBuf, offset: 2472, index: 7); enc.dispatchThreads(dN, threadsPerThreadgroup: tg(15))
        case 17:
            enc.setComputePipelineState(pipelines[16]); enc.setBuffer(s[5], offset: 0, index: 0); enc.setBuffer(s[6], offset: 0, index: 1); enc.setBuffer(s[7], offset: 0, index: 2); enc.setBuffer(hostBuf, offset: 0, index: 3); enc.setBytes(&n, length: 4, index: 4); enc.setBuffer(faultBuf, offset: 0, index: 5); enc.setBuffer(offTableBuf, offset: 2472, index: 6); enc.dispatchThreads(dN, threadsPerThreadgroup: tg(16))
        case 18:
            enc.setComputePipelineState(pipelines[17]); enc.setBuffer(hostBuf, offset: 0, index: 0); enc.setBuffer(faultBuf, offset: 0, index: 1); enc.setBuffer(offTableBuf, offset: 2476, index: 2); enc.dispatchThreads(d1, threadsPerThreadgroup: d1)
        case 19:
            enc.setComputePipelineState(pipelines[18]); enc.setBuffer(s[7], offset: 0, index: 0); enc.setBuffer(brick.waveBuf, offset: 0, index: 1); enc.setBuffer(brick.coarseBuf, offset: 0, index: 2); enc.setBuffer(outBuf, offset: 0, index: 3); enc.setBuffer(hostBuf, offset: 0, index: 4); enc.setBytes(&n, length: 4, index: 5); enc.setBuffer(faultBuf, offset: 0, index: 6); enc.setBuffer(offTableBuf, offset: 2628, index: 7); enc.dispatchThreads(dN, threadsPerThreadgroup: tg(18))
        default:
            break
        }
    }

    func encodePooled(into cb: MTLCommandBuffer, pool: RaymarchScratchPool, brick: LoadedBrick, dimN: Int32, rcfg: SdfRenderCfg, outBuf: MTLBuffer) throws {
        try pool.ensureCapacity(pixels: Int(dimN))
        populateHostBuf(pool.hostBuf, pool.faultBuf, brick: brick, dimN: dimN, rcfg: rcfg)
        guard let enc = cb.makeComputeCommandEncoder() else {
            throw LaminateRuntimeError.metalAllocationFailed("makeComputeCommandEncoder")
        }
        for i in 0..<20 {
            encodeStage(i, into: enc, pool: pool, brick: brick, dimN: dimN, outBuf: outBuf)
        }
        enc.endEncoding()
    }
}

// MARK: - LamPresent.metal (Progressive SSAA + ACES Narkowicz 1.12 + sRGB)

let presentMSL = """
#include <metal_stdlib>
using namespace metal;

struct PresentCfg {
    uint width;
    uint height;
    uint sampleIndex; // 0 = reset accum, >0 = running mean
    float exposure;
};

static inline float aces_narkowicz(float v, float exposure) {
    float x = max(v, 0.0f) * exposure;
    return clamp((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f), 0.0f, 1.0f);
}

static inline float lin_to_srgb(float x) {
    float c = clamp(x, 0.0f, 1.0f);
    return (c <= 0.0031308f) ? (12.92f * c) : clamp(1.055f * pow(c, 1.0f / 2.4f) - 0.055f, 0.0f, 1.0f);
}

kernel void lam_present_accum_rgb32f(
    device const float* rawRGB [[buffer(0)]],
    texture2d<float, access::read_write> accumTex [[texture(0)]],
    texture2d<float, access::write> displayTex [[texture(1)]],
    constant PresentCfg& cfg [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= cfg.width || gid.y >= cfg.height) return;
    uint idx = (gid.y * cfg.width + gid.x) * 3u;
    float3 sampleCol = float3(rawRGB[idx], rawRGB[idx + 1u], rawRGB[idx + 2u]);
    float3 accum;
    if (cfg.sampleIndex == 0u) {
        accum = sampleCol;
    } else {
        float3 prev = accumTex.read(gid).rgb;
        float w = 1.0f / float(cfg.sampleIndex + 1u);
        accum = mix(prev, sampleCol, w);
    }
    accumTex.write(float4(accum, 1.0f), gid);
    float3 outRGB = float3(
        lin_to_srgb(aces_narkowicz(accum.r, cfg.exposure)),
        lin_to_srgb(aces_narkowicz(accum.g, cfg.exposure)),
        lin_to_srgb(aces_narkowicz(accum.b, cfg.exposure))
    );
    displayTex.write(float4(outRGB, 1.0f), gid);
}
"""

// MARK: - Main Benchmark

func median(_ xs: [Double]) -> Double {
    guard !xs.isEmpty else { return 0 }
    let s = xs.sorted()
    return s[s.count / 2]
}

@inline(never)
func runBench() throws {
    let args = CommandLine.arguments
    let brickPrefix = args.count > 1 ? args[1] : "../laminate-physics/validation/bricks/athena_5365"

    guard let dev = MTLCreateSystemDefaultDevice(),
          let queue = dev.makeCommandQueue() else {
        fatalError("No Metal device")
    }
    print("GPU: \(dev.name)")
    print("Unified memory: \(dev.hasUnifiedMemory), Max buffer: \(dev.maxBufferLength / (1024 * 1024)) MB")

    // 1. Measure cold Metal library + PSO compile time (split makeLibrary vs makeComputePipelineState)
    let tLib0 = CACurrentMediaTime()
    let opts = MTLCompileOptions()
    opts.mathMode = .safe
    opts.mathFloatingPointFunctions = .precise
    let lib = try dev.makeLibrary(source: SdfRaymarchKernels.metalShaderSource, options: opts)
    let tLib1 = CACurrentMediaTime()
    let kernels = try SdfRaymarchKernels(device: dev, commandQueue: queue, library: lib)
    let tLib2 = CACurrentMediaTime()
    print(String(format: "Cold MSL->MTLLibrary (164k lines, 3 kernels): %.2f s", tLib1 - tLib0))
    print(String(format: "Cold 40 PSOs from MTLLibrary: %.2f s (total %.2f s)", tLib2 - tLib1, tLib2 - tLib0))
    fflush(stdout)

    // Measure single-kernel (render_two_level_sdf = 19 PSOs) archive save + warm reload
    try autoreleasepool {
        let archURL = URL(fileURLWithPath: "/tmp/m0_raymarch_archive.metallib")
        try? FileManager.default.removeItem(at: archURL)
        let archDesc = MTLBinaryArchiveDescriptor()
        let arch = try dev.makeBinaryArchive(descriptor: archDesc)
        let stageNames = [
            "lam_geom__sdf_raymarch__render_two_level_sdf_dinit_1",
            "lam_geom__sdf_raymarch__render_two_level_sdf_host_2",
            "lam_geom__sdf_raymarch__render_two_level_sdf_s3",
            "lam_geom__sdf_raymarch__render_two_level_sdf_host_4",
            "lam_geom__sdf_raymarch__render_two_level_sdf_s5",
            "lam_geom__sdf_raymarch__render_two_level_sdf_host_6",
            "lam_geom__sdf_raymarch__render_two_level_sdf_s7",
            "lam_geom__sdf_raymarch__render_two_level_sdf_host_8",
            "lam_geom__sdf_raymarch__render_two_level_sdf_ifcond_9",
            "lam_geom__sdf_raymarch__render_two_level_sdf_host_10",
            "lam_geom__sdf_raymarch__render_two_level_sdf_s11",
            "lam_geom__sdf_raymarch__render_two_level_sdf_ifbmux_12",
            "lam_geom__sdf_raymarch__render_two_level_sdf_host_13",
            "lam_geom__sdf_raymarch__render_two_level_sdf_host_15",
            "lam_geom__sdf_raymarch__render_two_level_sdf_s16",
            "lam_geom__sdf_raymarch__render_two_level_sdf_s17",
            "lam_geom__sdf_raymarch__render_two_level_sdf_ifbmux_18",
            "lam_geom__sdf_raymarch__render_two_level_sdf_host_19",
            "lam_geom__sdf_raymarch__render_two_level_sdf_s20",
        ]
        for nm in stageNames {
            let desc = MTLComputePipelineDescriptor()
            desc.computeFunction = lib.makeFunction(name: nm)
            try arch.addComputePipelineFunctions(descriptor: desc)
        }
        try arch.serialize(to: archURL)

        let tWarm0 = CACurrentMediaTime()
        let loadDesc = MTLBinaryArchiveDescriptor()
        loadDesc.url = archURL
        let loadedArch = try dev.makeBinaryArchive(descriptor: loadDesc)
        var warmPSOs: [MTLComputePipelineState] = []
        for nm in stageNames {
            let desc = MTLComputePipelineDescriptor()
            desc.computeFunction = lib.makeFunction(name: nm)
            desc.binaryArchives = [loadedArch]
            let (pso, _) = try dev.makeComputePipelineState(descriptor: desc, options: [])
            warmPSOs.append(pso)
        }
        let tWarm1 = CACurrentMediaTime()
        let archBytes = (try? FileManager.default.attributesOfItem(atPath: archURL.path)[.size] as? Int) ?? 0
        print(String(format: "Warm %d-PSO load from MTLBinaryArchive (%.1f KB): %.2f ms", warmPSOs.count, Double(archBytes) / 1024.0, (tWarm1 - tWarm0) * 1000.0))
        fflush(stdout)
    }

    let presOpts = MTLCompileOptions()
    presOpts.languageVersion = .version3_0
    let presLib = try dev.makeLibrary(source: presentMSL, options: presOpts)
    guard let presFn = presLib.makeFunction(name: "lam_present_accum_rgb32f") else {
        throw LaminateRuntimeError.metalAllocationFailed("lam_present_accum_rgb32f not found")
    }
    let presPSO = try dev.makeComputePipelineState(function: presFn)
    print("Present PSO ready")
    fflush(stdout)

    // 2. Load brick
    let tLoad0 = CACurrentMediaTime()
    let brick = try loadBrick(device: dev, prefix: brickPrefix)
    let tLoad1 = CACurrentMediaTime()
    print("Brick load (\(brickPrefix)): \(String(format: "%.2f", (tLoad1 - tLoad0) * 1000)) ms (P=\(brick.P), S=\(brick.S), C=\(brick.C))")
    fflush(stdout)

    let sharedPool = RaymarchScratchPool(device: dev, storageOptions: .storageModeShared)
    let privatePool = RaymarchScratchPool(device: dev, storageOptions: .storageModePrivate)

    // Pre-allocate max output buffer (1920x1200 * 12B)
    let maxPix = 1920 * 1200
    let outBuf = dev.makeBuffer(length: maxPix * 12, options: .storageModeShared)!

    // 3. Resolution sweep: Unpooled vs Pooled(Shared) vs Pooled(Private)
    let resolutions: [(Int32, Int32)] = [
        (480, 360),
        (640, 480),
        (832, 832),
        (1280, 720),
        (1280, 1280),
        (1920, 1200),
    ]

    print("\n=== Resolution Sweep (mode=0 studio+water, 1 spp, median of 6 runs after 2 warmup) ===")
    print("Res         | Pixels   | Scratch | Unpooled GPU / Wall | Pooled(Shared) GPU / Wall | Pooled(Private) GPU / Wall | Present GPU")
    print("------------|----------|---------|---------------------|---------------------------|----------------------------|------------")
    for (w, h) in resolutions {
        let N = Int(w * h)
        let rcfg = makeRenderCfg(brick: brick, width: w, height: h, mode: 0, showWater: true, outputLinear: true)

        // Textures for LamPresent benchmark
        let accDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Float, width: Int(w), height: Int(h), mipmapped: false)
        accDesc.usage = [.shaderRead, .shaderWrite]
        accDesc.storageMode = .private
        let accumTex = dev.makeTexture(descriptor: accDesc)!

        let dispDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: Int(w), height: Int(h), mipmapped: false)
        dispDesc.usage = [.shaderWrite]
        dispDesc.storageMode = .private
        let dispTex = dev.makeTexture(descriptor: dispDesc)!

        func bench(_ body: (MTLCommandBuffer) throws -> Void) throws -> (Double, Double) {
            var gpus: [Double] = []
            var walls: [Double] = []
            for iter in 0..<8 {
                let tw0 = CACurrentMediaTime()
                let cb = queue.makeCommandBuffer()!
                try body(cb)
                cb.commit()
                cb.waitUntilCompleted()
                let tw1 = CACurrentMediaTime()
                if iter >= 2 {
                    gpus.append((cb.gpuEndTime - cb.gpuStartTime) * 1000.0)
                    walls.append((tw1 - tw0) * 1000.0)
                }
            }
            return (median(gpus), median(walls))
        }

        let (uGpu, uWall) = try bench { cb in
            _ = try kernels.render_two_level_sdf.encodeBuffers(
                into: cb, dimP: brick.P, dimS: brick.S, dimC: brick.C, dimDP: 1, dimDC: 1, dimW: 1, dimN: N,
                pool: brick.poolBuf, slots: brick.slotsBuf, coarse: brick.coarseBuf,
                dPool: brick.dPoolBuf, dCoarse: brick.dCoarseBuf, waveEta: brick.waveBuf,
                dims: brick.dims, geom: brick.geom, pose: brick.pose, wcfg: brick.wcfg, rcfg: rcfg, out_0: outBuf
            )
        }
        let (psGpu, psWall) = try bench { cb in
            try kernels.render_two_level_sdf.encodePooled(into: cb, pool: sharedPool, brick: brick, dimN: Int32(N), rcfg: rcfg, outBuf: outBuf)
        }
        let (ppGpu, ppWall) = try bench { cb in
            try kernels.render_two_level_sdf.encodePooled(into: cb, pool: privatePool, brick: brick, dimN: Int32(N), rcfg: rcfg, outBuf: outBuf)
        }
        struct PresentCfg { var width: UInt32; var height: UInt32; var sampleIndex: UInt32; var exposure: Float }
        let (prGpu, _) = try bench { cb in
            let enc = cb.makeComputeCommandEncoder()!
            var pcfg = PresentCfg(width: UInt32(w), height: UInt32(h), sampleIndex: 1, exposure: 1.12)
            enc.setComputePipelineState(presPSO)
            enc.setBuffer(outBuf, offset: 0, index: 0)
            enc.setBytes(&pcfg, length: MemoryLayout<PresentCfg>.size, index: 1)
            enc.setTexture(accumTex, index: 0)
            enc.setTexture(dispTex, index: 1)
            let tg = MTLSize(width: 16, height: 16, depth: 1)
            enc.dispatchThreads(MTLSize(width: Int(w), height: Int(h), depth: 1), threadsPerThreadgroup: tg)
            enc.endEncoding()
        }

        // Quick sanity check on output pixels and fault bits
        let flt = privatePool.faultBuf.contents().load(as: UInt32.self)
        if flt != 0 { print("WARNING: faultBits=0x\(String(flt, radix: 16)) at \(w)x\(h)") }
        let scratchMB = Double(N * 144) / (1024.0 * 1024.0)
        print(String(
            format: "%4dx%-4d   | %8d | %5.1fMB | %6.2f / %6.2f ms  | %6.2f / %6.2f ms        | %6.2f / %6.2f ms         | %5.3f ms",
            w, h, N, scratchMB, uGpu, uWall, psGpu, psWall, ppGpu, ppWall, prGpu
        ))
        fflush(stdout)
    }

    // Sanity check output pixel mean at 640x480
    do {
        let N = 640 * 480
        let rcfg = makeRenderCfg(brick: brick, width: 640, height: 480, mode: 0, showWater: true, outputLinear: false)
        let cb = queue.makeCommandBuffer()!
        try kernels.render_two_level_sdf.encodePooled(into: cb, pool: privatePool, brick: brick, dimN: Int32(N), rcfg: rcfg, outBuf: outBuf)
        cb.commit(); cb.waitUntilCompleted()
        let ptr = outBuf.contents().bindMemory(to: Float.self, capacity: N * 3)
        var sum: Double = 0; var nonFinite = 0
        for i in 0..<(N * 3) {
            let v = ptr[i]
            if !v.isFinite { nonFinite += 1 } else { sum += Double(v) }
        }
        print(String(format: "\nRender sanity (640x480): meanRGB=%.4f, nonFinite=%d, fault=0x%x", sum / Double(N * 3), nonFinite, privatePool.faultBuf.contents().load(as: UInt32.self)))
    }

    // 4. Mode sweep at 832x832 (Pooled Private)
    print("\n=== Mode Sweep at 832x832 (Pooled Private, median of 6 runs) ===")
    let modes: [(String, Int32, Bool)] = [
        ("mode=0 studio+water", 0, true),
        ("mode=0 studio+floor", 0, false),
        ("mode=1 cut-cell DDA", 1, false),
        ("mode=2 cutaway slice", 2, false),
        ("mode=3 zebra fairness", 3, false),
        ("mode=4 brick diag", 4, false),
    ]
    for (label, mode, water) in modes {
        let N = 832 * 832
        let rcfg = makeRenderCfg(brick: brick, width: 832, height: 832, mode: mode, showWater: water, outputLinear: true)
        var gpus: [Double] = []; var walls: [Double] = []
        for iter in 0..<8 {
            let tw0 = CACurrentMediaTime()
            let cb = queue.makeCommandBuffer()!
            try kernels.render_two_level_sdf.encodePooled(into: cb, pool: privatePool, brick: brick, dimN: Int32(N), rcfg: rcfg, outBuf: outBuf)
            cb.commit(); cb.waitUntilCompleted()
            let tw1 = CACurrentMediaTime()
            if iter >= 2 { gpus.append((cb.gpuEndTime - cb.gpuStartTime) * 1000.0); walls.append((tw1 - tw0) * 1000.0) }
        }
        print("  \(label.padding(toLength: 22, withPad: " ", startingAt: 0)) | GPU: \(String(format: "%6.2f", median(gpus))) ms | Wall: \(String(format: "%6.2f", median(walls))) ms")
        fflush(stdout)
    }

    // 5. Per-stage GPU profile at 832x832 (mode=0 studio+water and mode=2 cutaway)
    for (label, mode, water) in [("mode=0 studio+water", Int32(0), true), ("mode=2 cutaway", Int32(2), false)] {
        let N = Int32(832 * 832)
        let rcfg = makeRenderCfg(brick: brick, width: 832, height: 832, mode: mode, showWater: water, outputLinear: true)
        try privatePool.ensureCapacity(pixels: Int(N))
        kernels.render_two_level_sdf.populateHostBuf(privatePool.hostBuf, privatePool.faultBuf, brick: brick, dimN: N, rcfg: rcfg)

        var stageMs = [Double](repeating: 0, count: 20)
        let trials = 5
        for t in 0..<(trials + 1) {
            kernels.render_two_level_sdf.populateHostBuf(privatePool.hostBuf, privatePool.faultBuf, brick: brick, dimN: N, rcfg: rcfg)
            for s in 0..<20 {
                let cb = queue.makeCommandBuffer()!
                let enc = cb.makeComputeCommandEncoder()!
                kernels.render_two_level_sdf.encodeStage(s, into: enc, pool: privatePool, brick: brick, dimN: N, outBuf: outBuf)
                enc.endEncoding()
                cb.commit(); cb.waitUntilCompleted()
                if t >= 1 {
                    stageMs[s] += (cb.gpuEndTime - cb.gpuStartTime) * 1000.0 / Double(trials)
                }
            }
        }
        let total = stageMs.reduce(0, +)
        print("\n=== Per-Stage GPU Profile at 832x832 (\(label), sum=\(String(format: "%.2f", total)) ms) ===")
        fflush(stdout)
        for s in 0..<20 {
            if stageMs[s] >= 0.05 {
                let pct = 100.0 * stageMs[s] / max(total, 1e-6)
                let lbl = SdfRaymarchKernels.RenderTwoLevelSdfKernel.stageLabels[s].padding(toLength: 36, withPad: " ", startingAt: 0)
                print("  \(lbl) : \(String(format: "%6.3f", stageMs[s])) ms (\(String(format: "%5.1f", pct))%)")
            }
        }
        fflush(stdout)
    }

    // 6. 1-pixel dispatch proxy for pick_two_level_sdf latency
    do {
        let rcfg = makeRenderCfg(brick: brick, width: 832, height: 832, mode: 0, showWater: false, outputLinear: true)
        var gpus: [Double] = []; var walls: [Double] = []
        for iter in 0..<30 {
            let tw0 = CACurrentMediaTime()
            let cb = queue.makeCommandBuffer()!
            try kernels.render_two_level_sdf.encodePooled(into: cb, pool: privatePool, brick: brick, dimN: 1, rcfg: rcfg, outBuf: outBuf)
            cb.commit(); cb.waitUntilCompleted()
            let tw1 = CACurrentMediaTime()
            if iter >= 5 { gpus.append((cb.gpuEndTime - cb.gpuStartTime) * 1000.0); walls.append((tw1 - tw0) * 1000.0) }
        }
        print(String(format: "\n=== 1-Pixel Pick Proxy (N=1, pooled) ===\n  GPU: %.3f ms | Wall: %.3f ms", median(gpus), median(walls)))
        fflush(stdout)
    }

    // 7. Dual simultaneous docked viewports (Studio+Water + Cutaway) sharing ONE scratch pool in ONE command buffer
    print("\n=== Dual Simultaneous Docked Viewports (Studio+Water + Cutaway, 1 shared scratch pool, 1 CB) ===")
    let outBuf2 = dev.makeBuffer(length: maxPix * 12, options: .storageModeShared)!
    for (w, h) in [(Int32(640), Int32(480)), (Int32(832), Int32(832)), (Int32(1280), Int32(720))] {
        let N = Int32(w * h)
        let rcfgA = makeRenderCfg(brick: brick, width: w, height: h, mode: 0, showWater: true, outputLinear: true)
        let rcfgB = makeRenderCfg(brick: brick, width: w, height: h, mode: 2, showWater: false, outputLinear: true)
        // Note: need distinct hostBufs per viewport when encoding both into 1 command buffer!
        let hostBufB = dev.makeBuffer(length: 3532, options: .storageModeShared)!
        let faultBufB = dev.makeBuffer(length: 4, options: .storageModeShared)!
        try privatePool.ensureCapacity(pixels: Int(N))
        var gpus: [Double] = []; var walls: [Double] = []
        for iter in 0..<8 {
            let tw0 = CACurrentMediaTime()
            let cb = queue.makeCommandBuffer()!
            // Viewport A
            try kernels.render_two_level_sdf.encodePooled(into: cb, pool: privatePool, brick: brick, dimN: N, rcfg: rcfgA, outBuf: outBuf)
            // Viewport B reusing the exact same 8 GPU scratch buffers sequentially inside the same CB
            kernels.render_two_level_sdf.populateHostBuf(hostBufB, faultBufB, brick: brick, dimN: N, rcfg: rcfgB)
            let poolB = RaymarchScratchPool(device: dev, storageOptions: .storageModePrivate)
            poolB.bufs = privatePool.bufs
            poolB.capacityPixels = privatePool.capacityPixels
            // Overwrite poolB.hostBuf/faultBuf? Just copy rcfgB into poolB.hostBuf via populateHostBuf:
            kernels.render_two_level_sdf.populateHostBuf(poolB.hostBuf, poolB.faultBuf, brick: brick, dimN: N, rcfg: rcfgB)
            if let enc = cb.makeComputeCommandEncoder() {
                for i in 0..<20 {
                    kernels.render_two_level_sdf.encodeStage(i, into: enc, pool: poolB, brick: brick, dimN: N, outBuf: outBuf2)
                }
                enc.endEncoding()
            }
            cb.commit(); cb.waitUntilCompleted()
            let tw1 = CACurrentMediaTime()
            if iter >= 2 { gpus.append((cb.gpuEndTime - cb.gpuStartTime) * 1000.0); walls.append((tw1 - tw0) * 1000.0) }
        }
        let fps = 1000.0 / max(median(walls), 0.001)
        print("  2x \(w)x\(h) | GPU: \(String(format: "%6.2f", median(gpus))) ms | Wall: \(String(format: "%6.2f", median(walls))) ms (\(String(format: "%.0f", fps)) fps)")
        fflush(stdout)
    }
}

do {
    try runBench()
} catch {
    fputs("ERROR: \(String(describing: error))\n", stderr)
    exit(1)
}
