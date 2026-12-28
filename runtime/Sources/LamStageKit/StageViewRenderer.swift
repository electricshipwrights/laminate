import AppKit
import CLamABI
import CoreGraphics
import Foundation
import LamCore
import Metal
import QuartzCore
import simd

public struct LamViewportQuality: Sendable {
    public var interactiveScale: Double
    public var minInteractiveScale: Double
    public var maxInteractiveScale: Double
    public var idleSamples: Int
    public var budgetMs: Double
    public var adaptiveScale: Bool
    public var jitterTable: [(Float, Float)]?

    public init(
        interactiveScale: Double = 0.75,
        minInteractiveScale: Double = 0.35,
        maxInteractiveScale: Double = 1.0,
        idleSamples: Int = 8,
        budgetMs: Double = 12.0,
        adaptiveScale: Bool = true,
        jitterTable: [(Float, Float)]? = nil
    ) {
        self.interactiveScale = min(max(interactiveScale, minInteractiveScale), maxInteractiveScale)
        self.minInteractiveScale = minInteractiveScale
        self.maxInteractiveScale = maxInteractiveScale
        self.idleSamples = max(1, idleSamples)
        self.budgetMs = max(2.0, budgetMs)
        self.adaptiveScale = adaptiveScale
        self.jitterTable = jitterTable
    }
}

public struct LamViewportRenderConfig: Sendable {
    public var format: String // "rgb32f" | "rgba32f"
    public var widthPath: String
    public var heightPath: String
    public var pixelDim: String
    public var jitterXPath: String?
    public var jitterYPath: String?
    public var outputLinearPath: String?
    public var fovPath: String?
    public var toneMapCurve: String // "none" | "aces-narkowicz"
    public var toneMapExposure: Float

    public init(from manifestRender: LamManifestRender, fovPath: String? = nil) {
        self.format = manifestRender.format
        self.widthPath = manifestRender.widthPath
        self.heightPath = manifestRender.heightPath
        self.pixelDim = manifestRender.pixelDim
        self.jitterXPath = manifestRender.jitterXPath
        self.jitterYPath = manifestRender.jitterYPath
        self.outputLinearPath = manifestRender.outputLinearPath
        self.fovPath = fovPath
        self.toneMapCurve = manifestRender.toneMap?.curve ?? "none"
        self.toneMapExposure = Float(manifestRender.toneMap?.exposure ?? 1.0)
    }

    public init(
        format: String = "rgb32f",
        widthPath: String,
        heightPath: String,
        pixelDim: String,
        jitterXPath: String? = nil,
        jitterYPath: String? = nil,
        outputLinearPath: String? = nil,
        fovPath: String? = nil,
        toneMapCurve: String = "aces-narkowicz",
        toneMapExposure: Float = 1.12
    ) {
        self.format = format
        self.widthPath = widthPath
        self.heightPath = heightPath
        self.pixelDim = pixelDim
        self.jitterXPath = jitterXPath
        self.jitterYPath = jitterYPath
        self.outputLinearPath = outputLinearPath
        self.fovPath = fovPath
        self.toneMapCurve = toneMapCurve
        self.toneMapExposure = toneMapExposure
    }
}

public struct LamViewportBinding: @unchecked Sendable {
    public var bundle: String
    public var kernel: String
    public var buffers: [String: String]
    public var params: [String: Any]
    public var dims: [String: Int32]
    public var renderOverride: LamViewportRenderConfig?
    public var quality: LamViewportQuality

    public init(
        bundle: String,
        kernel: String,
        buffers: [String: String] = [:],
        params: [String: Any] = [:],
        dims: [String: Int32] = [:],
        renderOverride: LamViewportRenderConfig? = nil,
        quality: LamViewportQuality = LamViewportQuality()
    ) {
        self.bundle = bundle
        self.kernel = kernel
        self.buffers = buffers
        self.params = params
        self.dims = dims
        self.renderOverride = renderOverride
        self.quality = quality
    }
}

public enum StageDiffMode: String, Codable, Sendable {
    case wipe = "wipe"
    case absDiff = "abs_diff"
    case signedDiff = "signed_diff"

    public var shaderCode: UInt32 {
        switch self {
        case .wipe: return 0
        case .absDiff: return 1
        case .signedDiff: return 2
        }
    }
}

public struct StageDiffConfig: Codable, Sendable, Equatable {
    public var viewA: String?
    public var viewB: String?
    public var bufferA: String?
    public var bufferB: String?
    public var bufWidth: Int
    public var bufHeight: Int
    public var mode: StageDiffMode
    public var splitX: Double // [0, 1] for wipe mode
    public var gain: Float

    public init(
        viewA: String? = nil,
        viewB: String? = nil,
        bufferA: String? = nil,
        bufferB: String? = nil,
        bufWidth: Int = 0,
        bufHeight: Int = 0,
        mode: StageDiffMode = .wipe,
        splitX: Double = 0.5,
        gain: Float = 4.0
    ) {
        self.viewA = viewA
        self.viewB = viewB
        self.bufferA = bufferA
        self.bufferB = bufferB
        self.bufWidth = bufWidth
        self.bufHeight = bufHeight
        self.mode = mode
        self.splitX = min(1.0, max(0.0, splitX))
        self.gain = max(0.01, gain)
    }
}

public enum StageViewContent: @unchecked Sendable {
    case empty
    case kernel(binding: LamViewportBinding, cameraPaths: StageCameraParamPaths?)
    case shader(CompiledStageShader)
    case mesh(StageMeshAsset)
    case plot(StagePlotSpec)
    case diff(StageDiffConfig)
}

/// What a view shows, when that is a row of the Hub's file list: the row, and the viewer that drew it.
public struct StageViewSource: Sendable, Equatable {
    /// `id` of the row in `stage_info.openedFiles`.
    public let rowId: String
    /// `id` of the `StageDataViewer` that drew the view, or `provider:<bundle>/<id>` for a provider's own view.
    public let viewer: String

    public init(rowId: String, viewer: String) {
        self.rowId = rowId
        self.viewer = viewer
    }
}

public struct StageViewSummary: Sendable {
    public let id: String
    public let mode: String
    public let detail: String
    public let title: String
    public let subtitle: String
    public let width: Int
    public let height: Int
    public let sampleCount: Int
    public let lastGpuMs: Double
    public let isRecording: Bool
    public let camera: StageOrbitCamera
    /// The row of the Hub's file list that the view shows, for a view opened on one.
    public var source: StageViewSource?

    public func toDictionary() -> [String: Any] {
        var d = baseDictionary()
        if let source {
            d["source"] = source.rowId
            d["viewer"] = source.viewer
        }
        return d
    }

    private func baseDictionary() -> [String: Any] {
        [
            "id": id,
            "mode": mode,
            "detail": detail,
            "title": title,
            "subtitle": subtitle,
            "width": width,
            "height": height,
            "sampleCount": sampleCount,
            "lastGpuMs": lastGpuMs,
            "isRecording": isRecording,
            "camera": camera.toDictionary(),
        ]
    }
}

// MARK: - Shared Presentation & Compositing Pipelines

private let stageViewPresentMSL = """
#include <metal_stdlib>
using namespace metal;

struct StageAccumCfg {
    uint  width;
    uint  height;
    uint  sampleIndex; // 0 = reset, >0 = running mean
    uint  toneMapMode; // 0 = none (clamp), 1 = ACES Narkowicz + sRGB
    float exposure;
    uint  pad0;
    uint  pad1;
    uint  pad2;
};

static inline float3 stage_aces(float3 c, float exposure) {
    float3 x = max(c, float3(0.0f)) * exposure;
    return clamp((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f), 0.0f, 1.0f);
}

static inline float stage_srgb1(float x) {
    x = clamp(x, 0.0f, 1.0f);
    return x <= 0.0031308f ? 12.92f * x : clamp(1.055f * pow(max(x, 0.0031308f), 1.0f / 2.4f) - 0.055f, 0.0f, 1.0f);
}

static inline float3 stage_tonemap(float3 lin, uint mode, float exposure) {
    if (mode == 1u) {
        float3 tm = stage_aces(lin, exposure);
        return float3(stage_srgb1(tm.x), stage_srgb1(tm.y), stage_srgb1(tm.z));
    }
    return clamp(lin, 0.0f, 1.0f);
}

kernel void stage_accum_rgb32f(
    device const float* rawRGB [[buffer(0)]],
    constant StageAccumCfg& cfg [[buffer(1)]],
    texture2d<float, access::read_write> accumTex [[texture(0)]],
    texture2d<float, access::write> displayTex [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= cfg.width || gid.y >= cfg.height) return;
    uint idx = (gid.y * cfg.width + gid.x) * 3u;
    float4 sampleCol = float4(rawRGB[idx], rawRGB[idx + 1u], rawRGB[idx + 2u], 1.0f);
    float4 accum = cfg.sampleIndex == 0u
        ? sampleCol
        : mix(accumTex.read(gid), sampleCol, 1.0f / float(cfg.sampleIndex + 1u));
    accumTex.write(accum, gid);
    displayTex.write(float4(stage_tonemap(accum.rgb, cfg.toneMapMode, cfg.exposure), 1.0f), gid);
}

kernel void stage_accum_rgba32f(
    device const float4* rawRGBA [[buffer(0)]],
    constant StageAccumCfg& cfg [[buffer(1)]],
    texture2d<float, access::read_write> accumTex [[texture(0)]],
    texture2d<float, access::write> displayTex [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= cfg.width || gid.y >= cfg.height) return;
    float4 sampleCol = rawRGBA[gid.y * cfg.width + gid.x];
    float4 accum = cfg.sampleIndex == 0u
        ? sampleCol
        : mix(accumTex.read(gid), sampleCol, 1.0f / float(cfg.sampleIndex + 1u));
    accumTex.write(accum, gid);
    displayTex.write(float4(stage_tonemap(accum.rgb, cfg.toneMapMode, cfg.exposure), clamp(accum.a, 0.0f, 1.0f)), gid);
}

kernel void stage_accum_tex(
    constant StageAccumCfg& cfg [[buffer(0)]],
    texture2d<float, access::read> shaderOut [[texture(0)]],
    texture2d<float, access::read_write> accumTex [[texture(1)]],
    texture2d<float, access::write> displayTex [[texture(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= cfg.width || gid.y >= cfg.height) return;
    float4 sampleCol = shaderOut.read(gid);
    float4 accum = cfg.sampleIndex == 0u
        ? sampleCol
        : mix(accumTex.read(gid), sampleCol, 1.0f / float(cfg.sampleIndex + 1u));
    accumTex.write(accum, gid);
    displayTex.write(float4(stage_tonemap(accum.rgb, cfg.toneMapMode, cfg.exposure), clamp(accum.a, 0.0f, 1.0f)), gid);
}

struct StageDiffCfg {
    uint  width;
    uint  height;
    uint  mode;   // 0 = wipe, 1 = abs_diff (turbo), 2 = signed_diff (coolwarm)
    float splitX; // [0, 1]
    float gain;
    uint  pad0;
    uint  pad1;
    uint  pad2;
};

static inline float3 diff_turbo(float t) {
    t = clamp(t, 0.0f, 1.0f);
    float4 v4 = float4(1.0f, t, t * t, t * t * t);
    float2 v2 = v4.zw * v4.z;
    float r = dot(v4, float4(0.13572138f, 4.61539260f, -42.66032258f, 132.13108234f)) + dot(v2, float2(-152.94239396f, 59.28637943f));
    float g = dot(v4, float4(0.09140261f, 2.19418839f, 4.84296658f, -14.18503333f)) + dot(v2, float2(4.27729857f, 2.82956604f));
    float b = dot(v4, float4(0.10667330f, 12.64194608f, -60.58204836f, 110.36276771f)) + dot(v2, float2(-89.90310912f, 27.34824973f));
    return clamp(float3(r, g, b), 0.0f, 1.0f);
}

static inline float3 diff_coolwarm(float t) {
    t = clamp(t, 0.0f, 1.0f);
    const float3 lo = float3(0.10f, 0.28f, 0.76f);
    const float3 mid = float3(0.88f, 0.89f, 0.91f);
    const float3 hi = float3(0.82f, 0.14f, 0.14f);
    return t < 0.5f ? mix(lo, mid, t * 2.0f) : mix(mid, hi, (t - 0.5f) * 2.0f);
}

kernel void stage_diff_tex(
    constant StageDiffCfg& cfg [[buffer(0)]],
    texture2d<float, access::sample> texA [[texture(0)]],
    texture2d<float, access::sample> texB [[texture(1)]],
    texture2d<float, access::write> outTex [[texture(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= cfg.width || gid.y >= cfg.height) return;
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv = (float2(gid) + 0.5f) / float2(max(1u, cfg.width), max(1u, cfg.height));
    float4 a = texA.sample(s, uv);
    float4 b = texB.sample(s, uv);
    float3 rgb;
    if (cfg.mode == 0u) {
        rgb = (uv.x < cfg.splitX) ? a.rgb : b.rgb;
    } else if (cfg.mode == 1u) {
        float d = length(b.rgb - a.rgb) * cfg.gain;
        rgb = diff_turbo(d);
    } else {
        float lumA = dot(a.rgb, float3(0.299f, 0.587f, 0.114f));
        float lumB = dot(b.rgb, float3(0.299f, 0.587f, 0.114f));
        rgb = diff_coolwarm(0.5f + 0.5f * (lumB - lumA) * cfg.gain);
    }
    outTex.write(float4(rgb, 1.0f), gid);
}

struct StageViewCompositeU {
    uint hasContent;
    uint hasOverlay;
    uint pad0;
    uint pad1;
};

struct StageQuadOut {
    float4 pos [[position]];
    float2 uv;
};

vertex StageQuadOut stage_view_vs(uint vid [[vertex_id]]) {
    float2 p[3] = { float2(-1.0f, -1.0f), float2(3.0f, -1.0f), float2(-1.0f, 3.0f) };
    float2 u[3] = { float2(0.0f, 1.0f), float2(2.0f, 1.0f), float2(0.0f, -1.0f) };
    StageQuadOut o;
    o.pos = float4(p[vid], 0.0f, 1.0f);
    o.uv = u[vid];
    return o;
}

fragment float4 stage_view_fs(
    StageQuadOut in [[stage_in]],
    constant StageViewCompositeU& u [[buffer(0)]],
    texture2d<float, access::sample> contentTex [[texture(0)]],
    texture2d<float, access::sample> overlayTex [[texture(1)]]
) {
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    float4 base;
    if (u.hasContent != 0u) {
        base = contentTex.sample(s, in.uv);
    } else {
        float2 px = in.pos.xy;
        float grid = (abs(fmod(px.x, 48.0f)) < 1.0f || abs(fmod(px.y, 48.0f)) < 1.0f) ? 0.03f : 0.0f;
        base = float4(float3(0.065f, 0.075f, 0.092f) + grid, 1.0f);
    }
    if (u.hasOverlay != 0u) {
        float4 ov = overlayTex.sample(s, in.uv);
        base.rgb = ov.rgb + base.rgb * (1.0f - ov.a);
    }
    return float4(base.rgb, 1.0f);
}

struct StageMeshUniforms {
    float4 eye;       // xyz = eye, w = tanHalfFov
    float4 fwd;       // xyz = fwd, w = aspect
    float4 right;     // xyz = right, w = nearZ
    float4 up;        // xyz = up, w = farZ
};

struct StageMeshOut {
    float4 pos [[position]];
    float3 worldPos;
    float3 normal;
};

vertex StageMeshOut stage_mesh_vs(
    uint vid [[vertex_id]],
    device const packed_float3* positions [[buffer(0)]],
    device const packed_float3* normals   [[buffer(1)]],
    constant StageMeshUniforms& u         [[buffer(2)]]
) {
    float3 wp = float3(positions[vid]);
    float3 wn = float3(normals[vid]);
    float3 d = wp - u.eye.xyz;
    float x = dot(d, u.right.xyz);
    float y = dot(d, u.up.xyz);
    float z = dot(d, u.fwd.xyz);
    float tanH = u.eye.w;
    float aspect = u.fwd.w;
    float nearZ = u.right.w;
    float farZ = u.up.w;
    StageMeshOut o;
    o.pos = float4(
        x / (tanH * aspect),
        y / tanH,
        (z * farZ - nearZ * farZ) / max(1e-5f, farZ - nearZ),
        z
    );
    o.worldPos = wp;
    o.normal = wn;
    return o;
}

fragment float4 stage_mesh_fs(
    StageMeshOut in [[stage_in]],
    constant StageMeshUniforms& u [[buffer(2)]]
) {
    float3 N = normalize(in.normal);
    float3 V = normalize(u.eye.xyz - in.worldPos);
    if (dot(N, V) < 0.0f) N = -N;
    float3 L1 = normalize(u.right.xyz * 0.45f + u.up.xyz * 0.72f - u.fwd.xyz * 0.52f);
    float3 L2 = normalize(-u.right.xyz * 0.75f + u.up.xyz * 0.25f - u.fwd.xyz * 0.20f);
    float diff1 = max(dot(N, L1), 0.0f);
    float diff2 = max(dot(N, L2), 0.0f);
    float3 H = normalize(L1 + V);
    float spec = pow(max(dot(N, H), 0.0f), 42.0f) * 0.35f;
    float hemi = 0.5f + 0.5f * N.z;
    float3 baseCol = float3(0.58f, 0.70f, 0.84f);
    float3 amb = mix(float3(0.08f, 0.10f, 0.14f), float3(0.22f, 0.28f, 0.36f), hemi);
    float3 lin = amb * baseCol + baseCol * (diff1 * 0.92f + diff2 * 0.28f) + float3(spec);
    float3 tm = stage_aces(lin, 1.15f);
    return float4(stage_srgb1(tm.x), stage_srgb1(tm.y), stage_srgb1(tm.z), 1.0f);
}
"""

public final class StageSharedPipelines: @unchecked Sendable {
    public let device: MTLDevice
    public let accumRGBPSO: MTLComputePipelineState
    public let accumRGBAPSO: MTLComputePipelineState
    public let accumTexPSO: MTLComputePipelineState
    public let diffTexPSO: MTLComputePipelineState
    public let compositePSO: MTLRenderPipelineState
    public let meshPSO: MTLRenderPipelineState
    public let meshDepthState: MTLDepthStencilState
    public let fallbackDummyTex: MTLTexture

    public init(device: MTLDevice) throws {
        self.device = device
        let lib = try device.makeLibrary(source: stageViewPresentMSL, options: nil)
        guard let fnRGB = lib.makeFunction(name: "stage_accum_rgb32f"),
              let fnRGBA = lib.makeFunction(name: "stage_accum_rgba32f"),
              let fnTex = lib.makeFunction(name: "stage_accum_tex"),
              let fnDiff = lib.makeFunction(name: "stage_diff_tex"),
              let fnVS = lib.makeFunction(name: "stage_view_vs"),
              let fnFS = lib.makeFunction(name: "stage_view_fs"),
              let fnMeshVS = lib.makeFunction(name: "stage_mesh_vs"),
              let fnMeshFS = lib.makeFunction(name: "stage_mesh_fs") else {
            throw LamHostError.metalFailure("Failed to locate stage view presentation shaders")
        }
        self.accumRGBPSO = try device.makeComputePipelineState(function: fnRGB)
        self.accumRGBAPSO = try device.makeComputePipelineState(function: fnRGBA)
        self.accumTexPSO = try device.makeComputePipelineState(function: fnTex)
        self.diffTexPSO = try device.makeComputePipelineState(function: fnDiff)

        let rpd = MTLRenderPipelineDescriptor()
        rpd.vertexFunction = fnVS
        rpd.fragmentFunction = fnFS
        rpd.colorAttachments[0].pixelFormat = .bgra8Unorm
        self.compositePSO = try device.makeRenderPipelineState(descriptor: rpd)

        let meshDesc = MTLRenderPipelineDescriptor()
        meshDesc.vertexFunction = fnMeshVS
        meshDesc.fragmentFunction = fnMeshFS
        meshDesc.colorAttachments[0].pixelFormat = .bgra8Unorm
        meshDesc.depthAttachmentPixelFormat = .depth32Float
        self.meshPSO = try device.makeRenderPipelineState(descriptor: meshDesc)

        let dsd = MTLDepthStencilDescriptor()
        dsd.depthCompareFunction = .lessEqual
        dsd.isDepthWriteEnabled = true
        guard let depthState = device.makeDepthStencilState(descriptor: dsd) else {
            throw LamHostError.metalFailure("Failed to create mesh depth stencil state")
        }
        self.meshDepthState = depthState

        let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: 1, height: 1, mipmapped: false)
        td.usage = [.shaderRead]
        td.storageMode = .shared
        guard let dummy = device.makeTexture(descriptor: td) else {
            throw LamHostError.metalFailure("Failed to allocate fallback dummy texture")
        }
        var zeroPx: UInt32 = 0
        dummy.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: &zeroPx, bytesPerRow: 4)
        self.fallbackDummyTex = dummy
    }
}

// MARK: - Single-Window Metal View Renderer

/// Owns all GPU resources, progressive R2 SSAA accumulation, camera state, and CoreText HUD
/// for one independent `lam-stage` output window.
public final class StageViewRenderer: @unchecked Sendable {
    private static let maxInFlightFrames = 2
    private static let r2A1 = 0.7548776662466927
    private static let r2A2 = 0.5698402909980532

    private struct SendableLayerBox: @unchecked Sendable {
        let layer: CAMetalLayer
    }

    private struct SendableTextureBox: @unchecked Sendable {
        let texture: MTLTexture
    }

    private final class FrameSlot: @unchecked Sendable {
        var hostSlab: MTLBuffer
        let faultBuf: MTLBuffer
        var scratchByBundle: [String: LamScratchContext] = [:]
        var captureTex: MTLTexture?

        init(device: MTLDevice) throws {
            guard let hs = device.makeBuffer(length: 256 * 1024, options: .storageModeShared),
                  let fb = device.makeBuffer(length: 4, options: .storageModeShared) else {
                throw LamHostError.metalFailure("Failed to allocate view frame slot buffers")
            }
            self.hostSlab = hs
            self.faultBuf = fb
        }

        func hostSlab(minBytes: Int, device: MTLDevice) -> MTLBuffer {
            if minBytes > hostSlab.length,
               let grown = device.makeBuffer(length: minBytes, options: .storageModeShared) {
                hostSlab = grown
            }
            return hostSlab
        }

        func scratch(for bundle: LamLoadedBundle) throws -> UnsafeMutableRawPointer {
            if let ctx = scratchByBundle[bundle.name], ctx.bundle === bundle {
                return ctx.ptr
            }
            let ctx = try bundle.makeScratchContext()
            scratchByBundle[bundle.name] = ctx
            return ctx.ptr
        }
    }

    private final class GPUTargets {
        var rawOutBuf: MTLBuffer?
        var shaderOutTex: MTLTexture?
        var accumTex: MTLTexture?
        var displayTex: MTLTexture?
        var depthTex: MTLTexture?
    }

    public let id: String
    public let device: MTLDevice
    public let commandQueue: MTLCommandQueue
    public let loader: LamPluginLoader
    public let buffers: LamBufferTable
    public let pipelines: StageSharedPipelines

    private let renderQueue: DispatchQueue
    private let snapshotQueue: DispatchQueue
    private let inFlightSemaphore = DispatchSemaphore(value: StageViewRenderer.maxInFlightFrames)
    private let frameSlots: [FrameSlot]
    private var nextSlotIndex = 0
    private let liveTargets = GPUTargets()

    private let lock = NSLock()
    private var content: StageViewContent = .empty
    private var camera: StageOrbitCamera = StageOrbitCamera()
    private var defaultCamera: StageOrbitCamera = StageOrbitCamera()
    private var hud: StageHudSpec = StageHudSpec()
    private var interactive: Bool = false
    private var sampleCount: Int = 0
    private var frameCounter: UInt32 = 0
    private var lastRenderW: Int = 0
    private var lastRenderH: Int = 0
    private var lastDisplayW: Int = 800
    private var lastDisplayH: Int = 600
    private var lastDrawableW: Int = 800
    private var lastDrawableH: Int = 600
    private var lastBackingScale: Double = 1.0
    private var lastGpuMs: Double = 0
    private var lastBufferVersions: [String: UInt64] = [:]
    private var needsRender: Bool = true
    private var needsComposite: Bool = true
    private var hovered: Bool = false
    private var activeRecorder: StageVideoRecorder?
    private var recordingStartedAt: Double = 0
    private var lastRecordedAt: Double = 0
    private let recordingGroup = DispatchGroup()
    private var publishedDisplayTex: MTLTexture?

    // Playback timeline state (for animated shaders & step-by-step inspection)
    private var playbackPaused: Bool = false
    private var playbackSpeed: Double = 1.0
    private var playbackTime: Double = 0.0
    private var playbackStepSec: Double = 1.0 / 60.0
    private var lastClockTick: Double = CFAbsoluteTimeGetCurrent()
    private var timelineExplicit: Bool = false

    // Declarative interactive controls, probes, plot bounds, diff resolver
    private var controls: [StageControlSpec] = []
    private var probes: [StageProbe] = []
    private var nextProbeIndex: Int = 1
    private var lastPlotBounds: StagePlotBounds?
    public var resolveViewTexture: (@Sendable (String) -> MTLTexture?)?
    public var onControlsOrTimelineChanged: (@MainActor @Sendable () -> Void)?
    private var mouseNdc: SIMD2<Float> = .zero
    private var overlayTex: MTLTexture?
    private var overlayKey: String = ""
    private let startTime: CFAbsoluteTime = CFAbsoluteTimeGetCurrent()

    public init(
        id: String,
        device: MTLDevice,
        commandQueue: MTLCommandQueue,
        loader: LamPluginLoader,
        buffers: LamBufferTable,
        pipelines: StageSharedPipelines,
        initialWidth: Int = 800,
        initialHeight: Int = 600
    ) throws {
        self.id = id
        self.device = device
        self.commandQueue = commandQueue
        self.loader = loader
        self.buffers = buffers
        self.pipelines = pipelines
        self.lastDisplayW = initialWidth
        self.lastDisplayH = initialHeight
        self.lastDrawableW = initialWidth
        self.lastDrawableH = initialHeight
        self.renderQueue = DispatchQueue(label: "lam.stage.view.\(id)", qos: .userInteractive)
        self.snapshotQueue = DispatchQueue(label: "lam.stage.snap.\(id)", qos: .userInitiated)
        self.frameSlots = try (0..<Self.maxInFlightFrames).map { _ in try FrameSlot(device: device) }
    }

    deinit {
        if case .mesh(let old) = content, old.ownsNormalsBuffer {
            _ = buffers.dispose(id: old.normalsBufferID)
        }
    }

    private func ownedNormalsToDisposeLocked(old: StageViewContent, replacingWith newMesh: StageMeshAsset? = nil) -> String? {
        if case .mesh(let oldMesh) = old,
           oldMesh.ownsNormalsBuffer,
           oldMesh.normalsBufferID != newMesh?.normalsBufferID {
            return oldMesh.normalsBufferID
        }
        return nil
    }

    // MARK: - State Updates

    public func setKernel(
        binding: LamViewportBinding,
        camera: StageOrbitCamera? = nil,
        cameraPaths: StageCameraParamPaths? = nil,
        hud: StageHudSpec? = nil
    ) throws {
        guard let b = loader.bundle(named: binding.bundle) else {
            throw LamHostError.notFound("Bundle '\(binding.bundle)' not loaded")
        }
        guard let kMeta = Self.lookupKernel(in: b.manifest, named: binding.kernel) else {
            throw LamHostError.notFound("Kernel '\(binding.kernel)' not found in bundle '\(binding.bundle)'")
        }
        guard binding.renderOverride != nil || kMeta.render != nil else {
            throw LamHostError.invalidRequest("Kernel '\(binding.kernel)' has no @render metadata; pass 'render' override")
        }
        lock.lock()
        let disposeNrm = ownedNormalsToDisposeLocked(old: self.content)
        self.content = .kernel(binding: binding, cameraPaths: cameraPaths)
        if let cam = camera {
            self.camera = cam
            self.defaultCamera = cam
        }
        if let h = hud {
            self.hud = h
        } else if self.hud.title.isEmpty {
            self.hud.title = binding.kernel
        }
        self.lastBufferVersions = [:]
        self.lastPlotBounds = nil
        self.sampleCount = 0
        self.needsRender = true
        self.needsComposite = true
        lock.unlock()
        if let disposeNrm { _ = buffers.dispose(id: disposeNrm) }
        notifyUIStateChanged()
    }


    public func setShader(
        _ shader: CompiledStageShader,
        camera: StageOrbitCamera? = nil,
        hud: StageHudSpec? = nil
    ) {
        lock.lock()
        let disposeNrm = ownedNormalsToDisposeLocked(old: self.content)
        self.content = .shader(shader)
        if let cam = camera {
            self.camera = cam
            self.defaultCamera = cam
        }
        if let h = hud {
            self.hud = h
        } else if self.hud.title.isEmpty {
            self.hud.title = "MSL: \(shader.entry)"
        }
        self.lastBufferVersions = [:]
        self.lastPlotBounds = nil
        self.sampleCount = 0
        self.needsRender = true
        self.needsComposite = true
        lock.unlock()
        if let disposeNrm { _ = buffers.dispose(id: disposeNrm) }
        notifyUIStateChanged()
    }


    public func setMesh(
        _ mesh: StageMeshAsset,
        camera: StageOrbitCamera? = nil,
        hud: StageHudSpec? = nil
    ) {
        lock.lock()
        let disposeNrm = ownedNormalsToDisposeLocked(old: self.content, replacingWith: mesh)
        self.content = .mesh(mesh)
        let framedCam = camera ?? StageOrbitCamera(
            target: mesh.center,
            azimuth: -2.35,
            elevation: 0.35,
            distance: max(0.05, mesh.radius * 2.8),
            tanHalfFov: 0.40
        )
        self.camera = framedCam
        self.defaultCamera = framedCam
        if let h = hud {
            self.hud = h
        } else {
            let fname = URL(fileURLWithPath: mesh.sourcePath).lastPathComponent
            let ext = mesh.boundsMax - mesh.boundsMin
            self.hud = StageHudSpec(
                title: fname,
                subtitle: "\(mesh.triangleCount) triangles",
                metrics: [
                    String(format: "size: %.3g × %.3g × %.3g", ext.x, ext.y, ext.z),
                ]
            )
        }
        self.lastBufferVersions = [:]
        self.lastPlotBounds = nil
        self.sampleCount = 0
        self.needsRender = true
        self.needsComposite = true
        lock.unlock()
        if let disposeNrm { _ = buffers.dispose(id: disposeNrm) }
        notifyUIStateChanged()
    }

    public func setPlot(_ spec: StagePlotSpec, hud: StageHudSpec? = nil) {
        lock.lock()
        let disposeNrm = ownedNormalsToDisposeLocked(old: self.content)
        self.content = .plot(spec)
        if let h = hud {
            self.hud = h
        } else {
            self.hud = StageHudSpec(title: spec.title.isEmpty ? id : spec.title, subtitle: "\(spec.series.count) series", showStats: false)
        }
        self.lastBufferVersions = [:]
        self.sampleCount = 0
        self.needsRender = true
        self.needsComposite = true
        lock.unlock()
        if let disposeNrm { _ = buffers.dispose(id: disposeNrm) }
        notifyUIStateChanged()
    }

    public func appendPlotPoints(seriesName: String, x: [Double], y: [Double], kind: String = "line", colorHex: String? = nil) throws -> Int {
        lock.lock()
        defer { lock.unlock() }
        guard case .plot(var spec) = content else {
            throw LamHostError.invalidRequest("View '\(id)' is not a 2D plot view")
        }
        let n = min(x.count, y.count)
        if let idx = spec.series.firstIndex(where: { $0.name == seriesName }) {
            spec.series[idx].x.append(contentsOf: x.prefix(n))
            spec.series[idx].y.append(contentsOf: y.prefix(n))
            if let c = colorHex { spec.series[idx].colorHex = c }
        } else {
            spec.series.append(StagePlotSeries(name: seriesName, kind: kind, x: Array(x.prefix(n)), y: Array(y.prefix(n)), colorHex: colorHex))
        }
        content = .plot(spec)
        needsRender = true
        needsComposite = true
        return spec.series.first(where: { $0.name == seriesName })?.x.count ?? n
    }

    public func setDiff(_ cfg: StageDiffConfig, hud: StageHudSpec? = nil) {
        lock.lock()
        let disposeNrm = ownedNormalsToDisposeLocked(old: self.content)
        self.content = .diff(cfg)
        if let h = hud {
            self.hud = h
        } else {
            let pair = (cfg.viewA != nil && cfg.viewB != nil) ? "\(cfg.viewA!) vs \(cfg.viewB!)" : "A vs B"
            self.hud = StageHudSpec(title: "Diff: \(pair)", subtitle: cfg.mode.rawValue)
        }
        self.lastBufferVersions = [:]
        self.lastPlotBounds = nil
        self.sampleCount = 0
        self.needsRender = true
        self.needsComposite = true
        lock.unlock()
        if let disposeNrm { _ = buffers.dispose(id: disposeNrm) }
        notifyUIStateChanged()
    }

    public var isWipeDiff: Bool {
        lock.lock()
        defer { lock.unlock() }
        if case .diff(let cfg) = content { return cfg.mode == .wipe }
        return false
    }

    public func setWipeSplit(_ splitX: Double) {
        lock.lock()
        if case .diff(var cfg) = content {
            cfg.splitX = min(1.0, max(0.0, splitX))
            content = .diff(cfg)
            needsRender = true
            needsComposite = true
        }
        lock.unlock()
    }

    public func liveDisplayTexture() -> MTLTexture? {
        lock.lock()
        defer { lock.unlock() }
        return publishedDisplayTex
    }

    // MARK: - Controls, Playback & Probes

    private func notifyUIStateChanged() {
        lock.lock()
        let cb = onControlsOrTimelineChanged
        lock.unlock()
        if let cb {
            Task { @MainActor in cb() }
        }
    }

    public func setControls(_ specs: [StageControlSpec]) {
        lock.lock()
        self.controls = specs
        for c in specs {
            applyControlLocked(c)
        }
        self.sampleCount = 0
        self.needsRender = true
        self.needsComposite = true
        lock.unlock()
        notifyUIStateChanged()
    }

    public func getControls() -> [StageControlSpec] {
        lock.lock()
        defer { lock.unlock() }
        return controls
    }

    public func updateControlValue(controlId: String, value: Double) {
        lock.lock()
        if let idx = controls.firstIndex(where: { $0.id == controlId }) {
            var c = controls[idx]
            if c.kind == "slider" {
                var v = min(c.maxValue, max(c.minValue, value))
                if c.step > 0 {
                    v = (v / c.step).rounded() * c.step
                }
                c.value = v
            } else {
                c.value = value
            }
            controls[idx] = c
            applyControlLocked(c)
            sampleCount = 0
            needsRender = true
            needsComposite = true
        }
        lock.unlock()
    }

    private func applyControlLocked(_ c: StageControlSpec) {
        switch content {
        case .shader(var sh):
            if let uIdx = c.uniformIndex, uIdx >= 0 && uIdx < 1024 {
                if sh.uniforms.count <= uIdx {
                    sh.uniforms.append(contentsOf: repeatElement(Float(0), count: uIdx + 1 - sh.uniforms.count))
                }
                sh.uniforms[uIdx] = Float(c.value)
                content = .shader(sh)
            }
        case .kernel(var binding, let camPaths):
            if let path = c.paramPath, !path.isEmpty {
                var params = binding.params
                let val: Any = (c.kind == "toggle") ? (c.value >= 0.5) : c.value
                Self.setParam(&params, path: path, value: val, flatKeys: [])
                binding.params = params
                content = .kernel(binding: binding, cameraPaths: camPaths)
            }
        default:
            break
        }
    }

    public func playbackState() -> (playing: Bool, time: Double, speed: Double, stepSec: Double, showBar: Bool) {
        lock.lock()
        defer { lock.unlock() }
        let isAnim: Bool
        if case .shader(let sh) = content { isAnim = sh.animate } else { isAnim = false }
        return (!playbackPaused, playbackTime, playbackSpeed, playbackStepSec, timelineExplicit || isAnim)
    }

    public func setPlayback(playing: Bool? = nil, time: Double? = nil, speed: Double? = nil, stepSec: Double? = nil, showTimeline: Bool? = nil) {
        lock.lock()
        if let playing { playbackPaused = !playing }
        if let time { playbackTime = max(0, time) }
        if let speed { playbackSpeed = max(0.01, min(16.0, speed)) }
        if let stepSec { playbackStepSec = max(1e-4, min(10.0, stepSec)) }
        if let showTimeline { timelineExplicit = showTimeline }
        lastClockTick = CFAbsoluteTimeGetCurrent()
        sampleCount = 0
        needsRender = true
        needsComposite = true
        lock.unlock()
        notifyUIStateChanged()
    }

    public func togglePlayPause() {
        lock.lock()
        playbackPaused.toggle()
        lastClockTick = CFAbsoluteTimeGetCurrent()
        needsRender = true
        needsComposite = true
        lock.unlock()
        notifyUIStateChanged()
    }

    public func stepPlayback(steps: Int = 1) {
        lock.lock()
        playbackPaused = true
        playbackTime = max(0, playbackTime + Double(steps) * playbackStepSec)
        lastClockTick = CFAbsoluteTimeGetCurrent()
        sampleCount = 0
        needsRender = true
        needsComposite = true
        lock.unlock()
        notifyUIStateChanged()
    }

    public func resetPlayback() {
        lock.lock()
        playbackTime = 0
        lastClockTick = CFAbsoluteTimeGetCurrent()
        sampleCount = 0
        needsRender = true
        needsComposite = true
        lock.unlock()
        notifyUIStateChanged()
    }

    @discardableResult
    public func dropProbe(normX: Double, normY: Double, label: String? = nil) -> StageProbe {
        let nx = min(1.0, max(0.0, normX))
        let ny = min(1.0, max(0.0, normY))

        lock.lock()
        let idx = nextProbeIndex
        nextProbeIndex += 1
        let dw = max(1, lastDisplayW)
        let dh = max(1, lastDisplayH)
        let cam = camera
        let pBounds = lastPlotBounds
        let curContent = content
        lock.unlock()

        let px = min(dw - 1, max(0, Int((nx * Double(dw)).rounded())))
        let py = min(dh - 1, max(0, Int((ny * Double(dh)).rounded())))

        var dataXY: [Double]? = nil
        if let pb = pBounds, let (dx, dy) = pb.dataCoords(normX: nx, normY: ny) {
            dataXY = [dx, dy]
        }

        var rayOrigin: [Double]? = nil
        var rayDir: [Double]? = nil
        switch curContent {
        case .shader, .kernel, .mesh:
            let (eye, fwd, right, up) = cam.basis()
            let aspect = Float(dw) / max(1.0, Float(dh))
            let ndcX = (2.0 * Float(nx) - 1.0) * aspect * cam.tanHalfFov
            let ndcY = (1.0 - 2.0 * Float(ny)) * cam.tanHalfFov
            let dir = simd_normalize(fwd + right * ndcX + up * ndcY)
            rayOrigin = [Double(eye.x), Double(eye.y), Double(eye.z)]
            rayDir = [Double(dir.x), Double(dir.y), Double(dir.z)]
        default:
            break
        }

        // Sample pixel color if publishedDisplayTex is available
        var rgba: [Double]? = nil
        if let disp = liveDisplayTexture(), disp.width > 0 && disp.height > 0 {
            let sx = min(disp.width - 1, max(0, Int(nx * Double(disp.width))))
            let sy = min(disp.height - 1, max(0, Int(ny * Double(disp.height))))
            if disp.storageMode == .shared {
                var px4 = [UInt8](repeating: 0, count: 4)
                disp.getBytes(&px4, bytesPerRow: 4, from: MTLRegionMake2D(sx, sy, 1, 1), mipmapLevel: 0)
                rgba = [Double(px4[2]) / 255.0, Double(px4[1]) / 255.0, Double(px4[0]) / 255.0, Double(px4[3]) / 255.0]
            } else if let tmpBuf = device.makeBuffer(length: 4, options: .storageModeShared),
                      let cb = commandQueue.makeCommandBuffer(),
                      let blit = cb.makeBlitCommandEncoder() {
                blit.copy(from: disp, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: sx, y: sy, z: 0), sourceSize: MTLSize(width: 1, height: 1, depth: 1), to: tmpBuf, destinationOffset: 0, destinationBytesPerRow: 4, destinationBytesPerImage: 4)
                blit.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
                if cb.status != .error {
                    let ptr = tmpBuf.contents().assumingMemoryBound(to: UInt8.self)
                    rgba = [Double(ptr[2]) / 255.0, Double(ptr[1]) / 255.0, Double(ptr[0]) / 255.0, Double(ptr[3]) / 255.0]
                }
            }
        }

        let probe = StageProbe(
            index: idx,
            id: "probe_\(idx)",
            normX: nx,
            normY: ny,
            pixelX: px,
            pixelY: py,
            label: label ?? "#\(idx)",
            rgba: rgba,
            dataXY: dataXY,
            rayOrigin: rayOrigin,
            rayDir: rayDir
        )
        lock.lock()
        probes.append(probe)
        overlayKey = ""
        needsComposite = true
        lock.unlock()
        return probe
    }

    public func getProbes() -> [StageProbe] {
        lock.lock()
        defer { lock.unlock() }
        return probes
    }

    public func clearProbes() {
        lock.lock()
        probes.removeAll()
        nextProbeIndex = 1
        overlayKey = ""
        needsComposite = true
        lock.unlock()
    }

    /// The buffers this view draws from. Releasing one of them would leave the view with nothing to show.
    public func boundBufferIDs() -> Set<String> {
        lock.lock()
        defer { lock.unlock() }
        switch content {
        case .kernel(let binding, _): return Set(binding.buffers.values)
        case .shader(let sh): return Set(sh.bufferIDs)
        case .mesh(let m): return [m.positionsBufferID, m.normalsBufferID]
        case .empty, .plot, .diff: return []
        }
    }

    public func getStateDictionary(linkedGroup: String? = nil) -> [String: Any] {
        lock.lock()
        let sum = summaryLocked()
        let ctrls = controls.map { $0.toDictionary() }
        let prbs = probes.map { $0.toDictionary() }
        let pb: [String: Any] = [
            "playing": !playbackPaused,
            "time": playbackTime,
            "speed": playbackSpeed,
            "stepSec": playbackStepSec,
        ]
        var extra: [String: Any] = [:]
        switch content {
        case .shader(let sh):
            extra["uniforms"] = sh.uniforms.map(Double.init)
            extra["buffers"] = sh.bufferIDs
            if let bn = sh.bundleName { extra["bundle"] = bn }
        case .plot(let sp):
            extra["plot"] = sp.toDictionary()
        case .diff(let cfg):
            extra["diff"] = ["mode": cfg.mode.rawValue, "split": cfg.splitX, "gain": Double(cfg.gain)]
        case .mesh(let m):
            extra["mesh"] = m.toDictionary()
        default:
            break
        }
        lock.unlock()

        var out = sum.toDictionary()
        out["controls"] = ctrls
        out["probes"] = prbs
        out["playback"] = pb
        if let linkedGroup { out["cameraGroup"] = linkedGroup }
        for (k, v) in extra { out[k] = v }
        return out
    }

    public func workspaceSnapshot() -> StageViewWorkspaceRecord {
        lock.lock()
        defer { lock.unlock() }
        var rec = StageViewWorkspaceRecord(
            id: id,
            title: hud.title,
            subtitle: hud.subtitle,
            width: lastDisplayW,
            height: lastDisplayH,
            mode: "empty",
            camera: camera,
            controls: controls,
            playbackTime: playbackTime,
            playbackPaused: playbackPaused,
            playbackSpeed: playbackSpeed
        )
        switch content {
        case .empty:
            rec.mode = "empty"
        case .shader(let sh):
            rec.mode = "shader"
            rec.bundle = sh.bundleName
            rec.shaderSource = sh.source
            rec.shaderEntry = sh.entry
            rec.uniforms = sh.uniforms.map(Double.init)
            rec.toneMap = sh.toneMap.rawValue
            rec.exposure = Double(sh.exposure)
            rec.animate = sh.animate
        case .mesh(let m):
            rec.mode = "mesh"
            rec.meshPath = m.sourcePath
        case .plot(let p):
            rec.mode = "plot"
            rec.plotSpec = p
        case .diff(let d):
            rec.mode = "diff"
            rec.diffConfig = d
        case .kernel(let b, _):
            rec.mode = "kernel"
            rec.bundle = b.bundle
            rec.kernel = b.kernel
        }
        return rec
    }

    public func updateShaderUniforms(uniforms: [Float]?, bufferIDs: [String]?) throws {
        lock.lock()
        defer { lock.unlock() }
        guard case .shader(var sh) = content else {
            throw LamHostError.invalidRequest("View '\(id)' is not running an MSL shader")
        }
        if let u = uniforms { sh.uniforms = u }
        if let b = bufferIDs { sh.bufferIDs = b }
        content = .shader(sh)
        sampleCount = 0
        needsRender = true
        needsComposite = true
    }

    public func reloadShaderLampIfMatching(_ lamp: StageLoadedShaderLamp) {
        lock.lock()
        defer { lock.unlock() }
        guard case .shader(let current) = content, current.bundleName == lamp.name else { return }
        var updated = lamp.compiled
        updated.bufferIDs = current.bufferIDs
        if !current.uniforms.isEmpty {
            updated.uniforms = current.uniforms
        }
        content = .shader(updated)
        sampleCount = 0
        needsRender = true
        needsComposite = true
    }

    public func setCamera(_ cam: StageOrbitCamera, setAsDefault: Bool = true) {
        lock.lock()
        self.camera = cam
        if setAsDefault { self.defaultCamera = cam }
        self.sampleCount = 0
        self.needsRender = true
        self.needsComposite = true
        lock.unlock()
    }

    public func setHud(_ hud: StageHudSpec) {
        lock.lock()
        self.hud = hud
        self.overlayKey = ""
        self.needsComposite = true
        lock.unlock()
    }

    public func invalidate() {
        lock.lock()
        self.sampleCount = 0
        self.needsRender = true
        self.needsComposite = true
        lock.unlock()
    }

    public func markNeedsComposite() {
        lock.lock()
        self.needsComposite = true
        lock.unlock()
    }

    public func interactCamera(interactive: Bool, mutate: (inout StageOrbitCamera) -> Void) {
        lock.lock()
        mutate(&camera)
        self.interactive = interactive
        self.sampleCount = 0
        self.needsRender = true
        self.needsComposite = true
        lock.unlock()
    }

    public func setInteractive(_ interactive: Bool) {
        lock.lock()
        if self.interactive != interactive {
            self.interactive = interactive
            if !interactive {
                self.sampleCount = 0
                self.needsRender = true
            }
            self.needsComposite = true
        }
        lock.unlock()
    }

    public func resetCamera() {
        lock.lock()
        self.camera = self.defaultCamera
        self.interactive = false
        self.sampleCount = 0
        self.needsRender = true
        self.needsComposite = true
        lock.unlock()
    }

    public func setHovered(_ hovered: Bool) {
        lock.lock()
        if self.hovered != hovered {
            self.hovered = hovered
            self.needsComposite = true
        }
        lock.unlock()
    }

    public func updateMouseNdc(_ ndc: SIMD2<Float>) {
        lock.lock()
        self.mouseNdc = ndc
        lock.unlock()
    }

    public func currentCamera() -> StageOrbitCamera {
        lock.lock()
        defer { lock.unlock() }
        return camera
    }

    public func currentTitle() -> String {
        lock.lock()
        defer { lock.unlock() }
        return hud.title.isEmpty ? id : hud.title
    }

    public var isRecording: Bool {
        lock.lock()
        defer { lock.unlock() }
        return activeRecorder != nil
    }

    public func startLiveRecording(outputURL: URL, fps: Int = 30, width: Int? = nil, height: Int? = nil) throws {
        lock.lock()
        if activeRecorder != nil {
            lock.unlock()
            throw LamHostError.invalidRequest("View '\(id)' is already recording")
        }
        let w = max(16, ((width ?? lastDisplayW) / 2) * 2)
        let h = max(16, ((height ?? lastDisplayH) / 2) * 2)
        lock.unlock()

        let rec = try StageVideoRecorder(outputURL: outputURL, width: w, height: h, fps: fps)
        try rec.start()

        lock.lock()
        self.activeRecorder = rec
        self.recordingStartedAt = CFAbsoluteTimeGetCurrent()
        self.lastRecordedAt = 0
        self.needsComposite = true
        lock.unlock()
    }

    private func detachActiveRecorder() throws -> StageVideoRecorder {
        lock.lock()
        defer { lock.unlock() }
        guard let rec = activeRecorder else {
            throw LamHostError.invalidRequest("View '\(id)' is not recording")
        }
        activeRecorder = nil
        needsComposite = true
        return rec
    }

    private func currentDisplayAndCamera() -> (w: Int, h: Int, cam: StageOrbitCamera) {
        lock.lock()
        defer { lock.unlock() }
        return (lastDisplayW, lastDisplayH, camera)
    }

    public func stopLiveRecording() async throws -> StageCaptureItem {
        let rec = try detachActiveRecorder()
        // Drain any in-flight live render pass and GPU completion handlers still writing to `rec`
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            renderQueue.async { [recordingGroup] in
                recordingGroup.notify(queue: DispatchQueue.global(qos: .userInitiated)) {
                    cont.resume()
                }
            }
        }
        let (dur, frames, bytes) = try await rec.finish()
        return StageCaptureItem(
            kind: "video",
            viewId: id,
            name: rec.outputURL.lastPathComponent,
            path: rec.outputURL.path,
            width: rec.width,
            height: rec.height,
            durationSec: dur,
            frameCount: frames,
            byteLength: bytes
        )
    }

    public func cancelLiveRecording() {
        lock.lock()
        let rec = activeRecorder
        activeRecorder = nil
        needsComposite = true
        lock.unlock()
        guard let rec else { return }
        renderQueue.sync {}
        recordingGroup.wait()
        rec.cancel()
    }

    public func summary() -> StageViewSummary {
        lock.lock()
        defer { lock.unlock() }
        return summaryLocked()
    }

    private func summaryLocked() -> StageViewSummary {
        let mode: String
        let detail: String
        switch content {
        case .empty:
            mode = "empty"; detail = ""
        case .kernel(let binding, _):
            mode = "kernel"; detail = "\(binding.bundle):\(binding.kernel)"
        case .shader(let sh):
            mode = "shader"; detail = sh.bundleName ?? sh.entry
        case .mesh(let m):
            mode = "mesh"; detail = "\(m.triangleCount) tris"
        case .plot(let p):
            mode = "plot"; detail = "\(p.series.count) series"
        case .diff(let d):
            mode = "diff"; detail = d.mode.rawValue
        }
        return StageViewSummary(
            id: id,
            mode: mode,
            detail: detail,
            title: hud.title,
            subtitle: hud.subtitle,
            width: lastDisplayW,
            height: lastDisplayH,
            sampleCount: sampleCount,
            lastGpuMs: lastGpuMs,
            isRecording: activeRecorder != nil,
            camera: camera
        )
    }

    // MARK: - Live DisplayLink Tick

    public func tick(layer: CAMetalLayer, scale: Double) {
        if inFlightSemaphore.wait(timeout: .now()) != .success {
            return
        }
        let drawW = Int(layer.drawableSize.width)
        let drawH = Int(layer.drawableSize.height)
        guard drawW > 0 && drawH > 0 else {
            inFlightSemaphore.signal()
            return
        }

        lock.lock()
        let effScale = max(1.0, scale)
        lastDrawableW = drawW
        lastDrawableH = drawH
        lastBackingScale = effScale
        lastDisplayW = max(1, Int(Double(drawW) / effScale))
        lastDisplayH = max(1, Int(Double(drawH) / effScale))
        let needR = needsRenderLocked(targetW: drawW, targetH: drawH)
        let nowTick = CFAbsoluteTimeGetCurrent()
        let needRecFrame: Bool
        if let rec = activeRecorder {
            needRecFrame = (lastRecordedAt == 0) || ((nowTick - lastRecordedAt) >= (1.0 / Double(rec.fps)))
        } else {
            needRecFrame = false
        }
        guard needR || needsComposite || needRecFrame else {
            lock.unlock()
            inFlightSemaphore.signal()
            return
        }
        needsComposite = false
        let slot = frameSlots[nextSlotIndex]
        nextSlotIndex = (nextSlotIndex + 1) % frameSlots.count
        lock.unlock()

        let box = SendableLayerBox(layer: layer)
        let sem = inFlightSemaphore
        renderQueue.async { [weak self] in
            guard let self else {
                sem.signal()
                return
            }
            self.renderFrame(layer: box.layer, drawW: drawW, drawH: drawH, scale: scale, slot: slot)
        }
    }

    private func needsRenderLocked(targetW: Int, targetH: Int) -> Bool {
        switch content {
        case .empty:
            return false
        case .kernel(let binding, _):
            let renderScale = interactive ? binding.quality.interactiveScale : 1.0
            let rw = max(4, Int((Double(targetW) * renderScale).rounded()))
            let rh = max(4, Int((Double(targetH) * renderScale).rounded()))
            if needsRender || lastRenderW != rw || lastRenderH != rh { return true }
            for (_, bufID) in binding.buffers {
                if let info = try? buffers.info(id: bufID), lastBufferVersions[bufID] != info.version {
                    sampleCount = 0
                    needsRender = true
                    return true
                }
            }
            return !interactive && sampleCount < binding.quality.idleSamples
        case .shader(let sh):
            if sh.animate && !playbackPaused { return true }
            let renderScale = interactive ? 0.75 : 1.0
            let rw = max(4, Int((Double(targetW) * renderScale).rounded()))
            let rh = max(4, Int((Double(targetH) * renderScale).rounded()))
            if needsRender || lastRenderW != rw || lastRenderH != rh { return true }
            for bufID in sh.bufferIDs {
                if let info = try? buffers.info(id: bufID), lastBufferVersions[bufID] != info.version {
                    sampleCount = 0
                    needsRender = true
                    return true
                }
            }
            return !interactive && sampleCount < sh.idleSamples
        case .mesh(let m):
            if needsRender || lastRenderW != targetW || lastRenderH != targetH { return true }
            if let pInfo = try? buffers.info(id: m.positionsBufferID), lastBufferVersions[m.positionsBufferID] != pInfo.version {
                needsRender = true
                return true
            }
            return false
        case .plot:
            return needsRender || lastRenderW != targetW || lastRenderH != targetH
        case .diff(let cfg):
            if cfg.viewA != nil || cfg.viewB != nil { return true }
            return needsRender || lastRenderW != targetW || lastRenderH != targetH
        }
    }

    private func renderFrame(layer: CAMetalLayer, drawW: Int, drawH: Int, scale: Double, slot: FrameSlot) {
        guard let drawable = layer.nextDrawable(),
              let cmdBuf = commandQueue.makeCommandBuffer() else {
            inFlightSemaphore.signal()
            return
        }

        let wallNow = CFAbsoluteTimeGetCurrent()
        lock.lock()
        let curContent = content
        let cam = camera
        let curHud = hud
        let isInter = interactive
        let mNdc = mouseNdc
        let isHov = hovered
        let shouldRender = needsRenderLocked(targetW: drawW, targetH: drawH)
        let prevSample = sampleCount
        let prevW = lastRenderW
        let prevH = lastRenderH
        let fNum = frameCounter
        if !playbackPaused {
            let dt = min(0.25, max(0.0, wallNow - lastClockTick))
            playbackTime += dt * playbackSpeed
        }
        lastClockTick = wallNow
        let nowT = Float(playbackTime)
        lock.unlock()

        var pinnedBufIDs: [String] = []
        let t0 = CFAbsoluteTimeGetCurrent()

        if shouldRender {
            switch curContent {
            case .empty:
                break
            case .kernel(let binding, let camPaths):
                let rs = isInter ? binding.quality.interactiveScale : 1.0
                let rw = max(4, Int((Double(drawW) * rs).rounded()))
                let rh = max(4, Int((Double(drawH) * rs).rounded()))
                let reset = isInter || prevSample == 0 || prevW != rw || prevH != rh
                let effSample = reset ? 0 : prevSample
                if let newVers = encodeKernel(
                    targets: liveTargets,
                    binding: binding,
                    camera: cam,
                    cameraPaths: camPaths,
                    w: rw,
                    h: rh,
                    sampleIndex: effSample,
                    interactive: isInter,
                    cmdBuf: cmdBuf,
                    slot: slot,
                    pinnedBufIDs: &pinnedBufIDs
                ) {
                    lock.lock()
                    lastRenderW = rw
                    lastRenderH = rh
                    sampleCount = effSample + 1
                    frameCounter &+= 1
                    needsRender = false
                    lastBufferVersions = newVers
                    lastGpuMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
                    lock.unlock()
                }
            case .shader(let sh):
                let rs = isInter ? 0.75 : 1.0
                let rw = max(4, Int((Double(drawW) * rs).rounded()))
                let rh = max(4, Int((Double(drawH) * rs).rounded()))
                let reset = sh.animate || isInter || prevSample == 0 || prevW != rw || prevH != rh
                let effSample = reset ? 0 : prevSample
                if let newVers = encodeShader(
                    targets: liveTargets,
                    shader: sh,
                    camera: cam,
                    w: rw,
                    h: rh,
                    sampleIndex: effSample,
                    frameCounter: fNum,
                    time: nowT,
                    mouseNdc: mNdc,
                    interactive: isInter,
                    cmdBuf: cmdBuf,
                    pinnedBufIDs: &pinnedBufIDs
                ) {
                    lock.lock()
                    lastRenderW = rw
                    lastRenderH = rh
                    sampleCount = sh.animate ? 1 : (effSample + 1)
                    frameCounter &+= 1
                    needsRender = false
                    lastBufferVersions = newVers
                    lastGpuMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
                    lock.unlock()
                }
            case .mesh(let m):
                if let newVers = encodeMesh(
                    targets: liveTargets,
                    mesh: m,
                    camera: cam,
                    w: drawW,
                    h: drawH,
                    cmdBuf: cmdBuf,
                    pinnedBufIDs: &pinnedBufIDs
                ) {
                    lock.lock()
                    lastRenderW = drawW
                    lastRenderH = drawH
                    sampleCount = 1
                    frameCounter &+= 1
                    needsRender = false
                    lastBufferVersions = newVers
                    lastGpuMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
                    lock.unlock()
                }
            case .plot(let spec):
                if let rendered = StagePlotRenderer.render(spec: spec, device: device, widthPx: drawW, heightPx: drawH, scale: scale) {
                    liveTargets.displayTex = rendered.texture
                    lock.lock()
                    lastPlotBounds = rendered.bounds
                    lastRenderW = drawW
                    lastRenderH = drawH
                    sampleCount = 1
                    frameCounter &+= 1
                    needsRender = false
                    lastGpuMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
                    lock.unlock()
                }
            case .diff(let cfg):
                if encodeDiff(targets: liveTargets, cfg: cfg, w: drawW, h: drawH, cmdBuf: cmdBuf) {
                    lock.lock()
                    lastRenderW = drawW
                    lastRenderH = drawH
                    sampleCount = 1
                    frameCounter &+= 1
                    needsRender = false
                    lastGpuMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
                    lock.unlock()
                }
            }
        }

        lock.lock()
        let isEmpty: Bool
        var statusLine: String
        var wipeX: Double? = nil
        switch content {
        case .empty:
            isEmpty = true; statusLine = ""
        case .kernel(let binding, _):
            isEmpty = false
            statusLine = "\(sampleCount)/\(binding.quality.idleSamples) spp · \(String(format: "%.1f", lastGpuMs)) ms"
        case .shader(let sh):
            isEmpty = false
            if sh.animate {
                let pTag = playbackPaused ? "paused" : "live"
                statusLine = "\(pTag) t=\(String(format: "%.2f", playbackTime))s · \(String(format: "%.1f", lastGpuMs)) ms"
            } else {
                statusLine = "\(sampleCount)/\(sh.idleSamples) spp · \(String(format: "%.1f", lastGpuMs)) ms"
            }
        case .mesh(let m):
            isEmpty = false
            statusLine = "\(m.triangleCount) tris · \(String(format: "%.1f", lastGpuMs)) ms"
        case .plot(let p):
            isEmpty = false
            statusLine = "\(p.series.count) series"
        case .diff(let d):
            isEmpty = false
            if d.mode == .wipe { wipeX = d.splitX }
            statusLine = d.mode == .wipe ? "wipe \(Int((d.splitX * 100).rounded()))%" : "\(d.mode.rawValue) ×\(String(format: "%.1f", d.gain))"
        }
        let curProbes = probes
        let probeKey = curProbes.map { "\($0.index):\($0.normX),\($0.normY):\($0.label)" }.joined(separator: ";")
        let wipeKey = wipeX.map { String(format: "%.3f", $0) } ?? ""
        let recNow = CFAbsoluteTimeGetCurrent()
        var recForFrame: StageVideoRecorder? = nil
        var recPts: Double = 0
        if let rec = activeRecorder {
            let elapsed = max(0, recNow - recordingStartedAt)
            let secs = Int(elapsed)
            let recTag = String(format: "● REC %02d:%02d", secs / 60, secs % 60)
            statusLine = statusLine.isEmpty ? recTag : "\(statusLine)  ·  \(recTag)"
            if lastRecordedAt == 0 || (recNow - lastRecordedAt) >= (1.0 / Double(rec.fps)) {
                lastRecordedAt = recNow
                recForFrame = rec
                recPts = recNow
            }
        }
        let ovKey = "\(drawW)x\(drawH)@\(Int(scale * 10)):\(isEmpty):\(isHov):\(curHud.title):\(curHud.subtitle):\(curHud.metrics.joined(separator: "|")):\(curHud.colorbar?.label ?? ""):\(curHud.colorbar?.minVal ?? 0):\(curHud.colorbar?.maxVal ?? 0):\(curHud.colorbar?.colormap ?? ""):\(statusLine):\(probeKey):\(wipeKey)"
        if overlayKey != ovKey || overlayTex == nil {
            overlayTex = StageOverlayRenderer.renderTexture(
                device: device,
                badge: id,
                widthPx: drawW,
                heightPx: drawH,
                scale: scale,
                hud: curHud,
                statusLine: statusLine,
                isEmpty: isEmpty,
                isHovered: isHov,
                probes: curProbes,
                wipeSplitX: wipeX
            )
            overlayKey = ovKey
        }
        let ovTex = overlayTex
        var capTexToEncode: MTLTexture? = nil
        if let rec = recForFrame {
            if slot.captureTex == nil || slot.captureTex?.width != rec.width || slot.captureTex?.height != rec.height {
                let cd = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: rec.width, height: rec.height, mipmapped: false)
                cd.usage = [.renderTarget, .shaderRead]
                cd.storageMode = .shared
                slot.captureTex = device.makeTexture(descriptor: cd)
            }
            capTexToEncode = slot.captureTex
        }
        publishedDisplayTex = isEmpty ? nil : liveTargets.displayTex
        lock.unlock()

        let dispTex = isEmpty ? nil : liveTargets.displayTex
        let rpd = MTLRenderPassDescriptor()
        rpd.colorAttachments[0].texture = drawable.texture
        rpd.colorAttachments[0].loadAction = .clear
        rpd.colorAttachments[0].storeAction = .store
        rpd.colorAttachments[0].clearColor = MTLClearColor(red: 0.05, green: 0.06, blue: 0.08, alpha: 1.0)
        if let enc = cmdBuf.makeRenderCommandEncoder(descriptor: rpd) {
            var u = (UInt32(dispTex != nil ? 1 : 0), UInt32(ovTex != nil ? 1 : 0), UInt32(0), UInt32(0))
            enc.setRenderPipelineState(pipelines.compositePSO)
            enc.setFragmentBytes(&u, length: MemoryLayout.size(ofValue: u), index: 0)
            enc.setFragmentTexture(dispTex ?? pipelines.fallbackDummyTex, index: 0)
            enc.setFragmentTexture(ovTex ?? pipelines.fallbackDummyTex, index: 1)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            enc.endEncoding()
        }

        if let capTex = capTexToEncode {
            let capRpd = MTLRenderPassDescriptor()
            capRpd.colorAttachments[0].texture = capTex
            capRpd.colorAttachments[0].loadAction = .clear
            capRpd.colorAttachments[0].storeAction = .store
            capRpd.colorAttachments[0].clearColor = MTLClearColor(red: 0.05, green: 0.06, blue: 0.08, alpha: 1.0)
            if let enc = cmdBuf.makeRenderCommandEncoder(descriptor: capRpd) {
                var u = (UInt32(dispTex != nil ? 1 : 0), UInt32(ovTex != nil ? 1 : 0), UInt32(0), UInt32(0))
                enc.setRenderPipelineState(pipelines.compositePSO)
                enc.setFragmentBytes(&u, length: MemoryLayout.size(ofValue: u), index: 0)
                enc.setFragmentTexture(dispTex ?? pipelines.fallbackDummyTex, index: 0)
                enc.setFragmentTexture(ovTex ?? pipelines.fallbackDummyTex, index: 1)
                enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
                enc.endEncoding()
            }
        }

        let pinned = pinnedBufIDs
        let capturedRec = recForFrame
        let capturedTexBox = capTexToEncode.map { SendableTextureBox(texture: $0) }
        let capturedPts = recPts
        let sem = inFlightSemaphore
        let bufs = buffers
        let recGrp = recordingGroup
        let hasRecWork = (capturedRec != nil && capturedTexBox != nil)
        if hasRecWork { recGrp.enter() }
        cmdBuf.addCompletedHandler { cb in
            if hasRecWork, cb.status != .error, let rec = capturedRec, let tex = capturedTexBox?.texture {
                let w = tex.width
                let h = tex.height
                var bgra = [UInt8](repeating: 0, count: w * h * 4)
                tex.getBytes(&bgra, bytesPerRow: w * 4, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
                rec.appendBGRA(bytes: bgra, srcWidth: w, srcHeight: h, ptsSeconds: capturedPts, waitUntilReady: false)
            }
            if hasRecWork { recGrp.leave() }
            for id in pinned { bufs.releaseReader(id: id) }
            sem.signal()
        }
        cmdBuf.present(drawable)
        cmdBuf.commit()
    }

    // MARK: - Offscreen PNG Snapshot & Deterministic MP4 Video Capture

    public func snapshotPNG(width: Int? = nil, height: Int? = nil, ssaa: Int = 4) async throws -> (data: Data, width: Int, height: Int) {
        try await withCheckedThrowingContinuation { cont in
            snapshotQueue.async { [weak self] in
                guard let self else {
                    cont.resume(throwing: LamHostError.metalFailure("View renderer deallocated"))
                    return
                }
                do {
                    cont.resume(returning: try self.renderSnapshotSync(width: width, height: height, ssaa: ssaa))
                } catch {
                    cont.resume(throwing: error)
                }
            }
        }
    }

    /// Deterministically renders `durationSec * fps` frames offscreen (optionally orbiting the camera
    /// by `orbitTurns` full revolutions and advancing shader `time`) and encodes an H.264 `.mp4`.
    public func recordVideoMP4(
        outputURL: URL,
        durationSec: Double = 4.0,
        fps: Int = 30,
        width: Int? = nil,
        height: Int? = nil,
        ssaa: Int = 1,
        orbitTurns: Double = 0.0,
        onProgress: (@Sendable (Int, Int) -> Void)? = nil
    ) async throws -> StageCaptureItem {
        let (defW, defH, baseCam) = currentDisplayAndCamera()

        let clampedFps = max(1, min(60, fps))
        let clampedDur = max(0.1, min(60.0, durationSec))
        let totalFrames = max(2, Int((clampedDur * Double(clampedFps)).rounded()))
        let outW = max(16, (min(3840, width ?? defW) / 2) * 2)
        let outH = max(16, (min(2160, height ?? defH) / 2) * 2)
        let samples = max(1, min(8, ssaa))

        let recorder = try StageVideoRecorder(outputURL: outputURL, width: outW, height: outH, fps: clampedFps)
        try recorder.start()

        do {
            try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
                snapshotQueue.async { [weak self] in
                    guard let self else {
                        cont.resume(throwing: LamHostError.metalFailure("View renderer deallocated"))
                        return
                    }
                    do {
                        let slot = try FrameSlot(device: self.device)
                        let targets = GPUTargets()
                        let outDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: outW, height: outH, mipmapped: false)
                        outDesc.usage = [.renderTarget, .shaderRead]
                        outDesc.storageMode = .shared
                        guard let outTex = self.device.makeTexture(descriptor: outDesc) else {
                            throw LamHostError.metalFailure("Failed to allocate video capture texture")
                        }
                        for idx in 0..<totalFrames {
                            let pts = Double(idx) / Double(clampedFps)
                            let frac = Double(idx) / Double(max(1, totalFrames))
                            var cam = baseCam
                            if abs(orbitTurns) > 1e-6 {
                                cam.azimuth += Float(2.0 * Double.pi * orbitTurns * frac)
                            }
                            let bgra = try self.renderFrameBGRASync(
                                outW: outW,
                                outH: outH,
                                samples: samples,
                                timeOverride: Float(pts),
                                cameraOverride: cam,
                                frameIndexOverride: UInt32(idx),
                                statusSuffix: String(format: "video %.1fs", pts),
                                slot: slot,
                                targets: targets,
                                outTex: outTex
                            )
                            recorder.appendBGRA(bytes: bgra, srcWidth: outW, srcHeight: outH, ptsSeconds: pts, waitUntilReady: true)
                            onProgress?(idx + 1, totalFrames)
                        }
                        cont.resume()
                    } catch {
                        cont.resume(throwing: error)
                    }
                }
            }
        } catch {
            recorder.cancel()
            throw error
        }

        let (dur, frames, bytes) = try await recorder.finish()
        return StageCaptureItem(
            kind: "video",
            viewId: id,
            name: outputURL.lastPathComponent,
            path: outputURL.path,
            width: outW,
            height: outH,
            durationSec: dur,
            frameCount: frames,
            byteLength: bytes
        )
    }

    public static func resolveSnapshotDimensions(
        requestedWidth: Int?,
        requestedHeight: Int?,
        drawableWidth: Int,
        drawableHeight: Int,
        backingScale: Double,
        maxDim: Int = 4096
    ) -> (width: Int, height: Int, overlayScale: Double) {
        let defW = max(16, drawableWidth)
        let defH = max(16, drawableHeight)
        let defScale = max(1.0, backingScale)

        if let rw = requestedWidth, let rh = requestedHeight {
            return (max(16, min(maxDim, rw)), max(16, min(maxDim, rh)), 1.0)
        }
        if let rw = requestedWidth {
            let outW = max(16, min(maxDim, rw))
            let scaledH = Int((Double(outW) * Double(defH) / Double(defW)).rounded())
            return (outW, max(16, min(maxDim, scaledH)), 1.0)
        }
        if let rh = requestedHeight {
            let outH = max(16, min(maxDim, rh))
            let scaledW = Int((Double(outH) * Double(defW) / Double(defH)).rounded())
            return (max(16, min(maxDim, scaledW)), outH, 1.0)
        }

        // Neither width nor height specified: use native Retina pixels, scaling proportionally if > maxDim (e.g. 5K/6K).
        let largest = max(defW, defH)
        if largest > maxDim {
            let factor = Double(maxDim) / Double(largest)
            let outW = max(16, min(maxDim, Int((Double(defW) * factor).rounded())))
            let outH = max(16, min(maxDim, Int((Double(defH) * factor).rounded())))
            let scaledOverlay = max(1.0, defScale * factor)
            return (outW, outH, scaledOverlay)
        }
        return (defW, defH, defScale)
    }

    private func renderSnapshotSync(width: Int?, height: Int?, ssaa: Int) throws -> (data: Data, width: Int, height: Int) {
        lock.lock()
        let defW = lastDrawableW
        let defH = lastDrawableH
        let defScale = lastBackingScale
        let cam = camera
        let fNum = frameCounter
        let nowT = Float(playbackTime)
        lock.unlock()

        let (outW, outH, overlayScale) = Self.resolveSnapshotDimensions(
            requestedWidth: width,
            requestedHeight: height,
            drawableWidth: defW,
            drawableHeight: defH,
            backingScale: defScale
        )
        let samples = max(1, min(32, ssaa))
        let snapSlot = try FrameSlot(device: device)
        let snapTargets = GPUTargets()
        let outDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: outW, height: outH, mipmapped: false)
        outDesc.usage = [.renderTarget, .shaderRead]
        outDesc.storageMode = .shared
        guard let outTex = device.makeTexture(descriptor: outDesc) else {
            throw LamHostError.metalFailure("Failed to allocate snapshot output texture")
        }

        let bgra = try renderFrameBGRASync(
            outW: outW,
            outH: outH,
            overlayScale: overlayScale,
            samples: samples,
            timeOverride: nowT,
            cameraOverride: cam,
            frameIndexOverride: fNum,
            statusSuffix: "snapshot",
            slot: snapSlot,
            targets: snapTargets,
            outTex: outTex
        )

        let rowBytes = outW * 4
        var rgba = [UInt8](repeating: 0, count: bgra.count)
        for i in stride(from: 0, to: bgra.count, by: 4) {
            rgba[i] = bgra[i + 2]
            rgba[i + 1] = bgra[i + 1]
            rgba[i + 2] = bgra[i]
            rgba[i + 3] = 255
        }
        guard let rep = NSBitmapImageRep(
            bitmapDataPlanes: nil,
            pixelsWide: outW,
            pixelsHigh: outH,
            bitsPerSample: 8,
            samplesPerPixel: 4,
            hasAlpha: true,
            isPlanar: false,
            colorSpaceName: .deviceRGB,
            bytesPerRow: rowBytes,
            bitsPerPixel: 32
        ) else {
            throw LamHostError.metalFailure("Failed to allocate NSBitmapImageRep")
        }
        if let dst = rep.bitmapData {
            _ = rgba.withUnsafeBytes { src in memcpy(dst, src.baseAddress!, rgba.count) }
        }
        guard let png = rep.representation(using: .png, properties: [:]) else {
            throw LamHostError.metalFailure("PNG encoding failed")
        }
        return (png, outW, outH)
    }

    private func renderFrameBGRASync(
        outW: Int,
        outH: Int,
        overlayScale: Double = 1.0,
        samples: Int,
        timeOverride: Float,
        cameraOverride: StageOrbitCamera,
        frameIndexOverride: UInt32,
        statusSuffix: String,
        slot: FrameSlot,
        targets: GPUTargets,
        outTex: MTLTexture
    ) throws -> [UInt8] {
        lock.lock()
        let curContent = content
        let curHud = hud
        let curProbes = probes
        lock.unlock()

        let isEmpty: Bool
        var statusLine = ""
        var wipeX: Double? = nil
        switch curContent {
        case .empty:
            isEmpty = true
        case .kernel(let binding, let camPaths):
            isEmpty = false
            for sIdx in 0..<samples {
                guard let cmdBuf = commandQueue.makeCommandBuffer() else {
                    throw LamHostError.metalFailure("Failed to create offscreen command buffer")
                }
                var pinned: [String] = []
                _ = encodeKernel(
                    targets: targets,
                    binding: binding,
                    camera: cameraOverride,
                    cameraPaths: camPaths,
                    w: outW,
                    h: outH,
                    sampleIndex: sIdx,
                    interactive: false,
                    cmdBuf: cmdBuf,
                    slot: slot,
                    pinnedBufIDs: &pinned
                )
                cmdBuf.commit()
                cmdBuf.waitUntilCompleted()
                for id in pinned { buffers.releaseReader(id: id) }
                if cmdBuf.status == .error {
                    throw cmdBuf.error ?? LamHostError.metalFailure("Kernel snapshot command buffer failed")
                }
            }
            statusLine = "\(samples) spp (\(statusSuffix))"
        case .shader(let sh):
            isEmpty = false
            let nSamp = sh.animate ? 1 : samples
            for sIdx in 0..<nSamp {
                guard let cmdBuf = commandQueue.makeCommandBuffer() else {
                    throw LamHostError.metalFailure("Failed to create offscreen command buffer")
                }
                var pinned: [String] = []
                _ = encodeShader(
                    targets: targets,
                    shader: sh,
                    camera: cameraOverride,
                    w: outW,
                    h: outH,
                    sampleIndex: sIdx,
                    frameCounter: frameIndexOverride,
                    time: timeOverride,
                    mouseNdc: .zero,
                    interactive: false,
                    cmdBuf: cmdBuf,
                    pinnedBufIDs: &pinned
                )
                cmdBuf.commit()
                cmdBuf.waitUntilCompleted()
                for id in pinned { buffers.releaseReader(id: id) }
                if cmdBuf.status == .error {
                    throw cmdBuf.error ?? LamHostError.metalFailure("Shader snapshot command buffer failed")
                }
            }
            statusLine = sh.animate ? "live (\(statusSuffix))" : "\(nSamp) spp (\(statusSuffix))"
        case .mesh(let m):
            isEmpty = false
            guard let cmdBuf = commandQueue.makeCommandBuffer() else {
                throw LamHostError.metalFailure("Failed to create mesh offscreen command buffer")
            }
            var pinned: [String] = []
            _ = encodeMesh(
                targets: targets,
                mesh: m,
                camera: cameraOverride,
                w: outW,
                h: outH,
                cmdBuf: cmdBuf,
                pinnedBufIDs: &pinned
            )
            cmdBuf.commit()
            cmdBuf.waitUntilCompleted()
            for id in pinned { buffers.releaseReader(id: id) }
            if cmdBuf.status == .error {
                throw cmdBuf.error ?? LamHostError.metalFailure("Mesh snapshot command buffer failed")
            }
            statusLine = "\(m.triangleCount) tris (\(statusSuffix))"
        case .plot(let spec):
            isEmpty = false
            if let rendered = StagePlotRenderer.render(spec: spec, device: device, widthPx: outW, heightPx: outH, scale: overlayScale) {
                targets.displayTex = rendered.texture
                lock.lock()
                lastPlotBounds = rendered.bounds
                lock.unlock()
            }
            statusLine = "\(spec.series.count) series"
        case .diff(let cfg):
            isEmpty = false
            if cfg.mode == .wipe { wipeX = cfg.splitX }
            guard let cmdBuf = commandQueue.makeCommandBuffer() else {
                throw LamHostError.metalFailure("Failed to create diff offscreen command buffer")
            }
            _ = encodeDiff(targets: targets, cfg: cfg, w: outW, h: outH, cmdBuf: cmdBuf)
            cmdBuf.commit()
            cmdBuf.waitUntilCompleted()
            if cmdBuf.status == .error {
                throw cmdBuf.error ?? LamHostError.metalFailure("Diff snapshot command buffer failed")
            }
            statusLine = cfg.mode.rawValue
        }

        let ovTex = StageOverlayRenderer.renderTexture(
            device: device,
            badge: id,
            widthPx: outW,
            heightPx: outH,
            scale: overlayScale,
            hud: curHud,
            statusLine: statusLine,
            isEmpty: isEmpty,
            isHovered: false,
            probes: curProbes,
            wipeSplitX: wipeX
        )

        guard let cmdBuf = commandQueue.makeCommandBuffer() else {
            throw LamHostError.metalFailure("Failed to create composite command buffer")
        }
        let dispTex = isEmpty ? nil : targets.displayTex
        let rpd = MTLRenderPassDescriptor()
        rpd.colorAttachments[0].texture = outTex
        rpd.colorAttachments[0].loadAction = .clear
        rpd.colorAttachments[0].storeAction = .store
        rpd.colorAttachments[0].clearColor = MTLClearColor(red: 0.05, green: 0.06, blue: 0.08, alpha: 1.0)
        if let enc = cmdBuf.makeRenderCommandEncoder(descriptor: rpd) {
            var u = (UInt32(dispTex != nil ? 1 : 0), UInt32(ovTex != nil ? 1 : 0), UInt32(0), UInt32(0))
            enc.setRenderPipelineState(pipelines.compositePSO)
            enc.setFragmentBytes(&u, length: MemoryLayout.size(ofValue: u), index: 0)
            enc.setFragmentTexture(dispTex ?? pipelines.fallbackDummyTex, index: 0)
            enc.setFragmentTexture(ovTex ?? pipelines.fallbackDummyTex, index: 1)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            enc.endEncoding()
        }
        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()
        if cmdBuf.status == .error {
            throw cmdBuf.error ?? LamHostError.metalFailure("Composite snapshot command buffer failed")
        }

        let rowBytes = outW * 4
        var bgra = [UInt8](repeating: 0, count: rowBytes * outH)
        outTex.getBytes(&bgra, bytesPerRow: rowBytes, from: MTLRegionMake2D(0, 0, outW, outH), mipmapLevel: 0)
        return bgra
    }

    // MARK: - Compute Encoders

    private func encodeDiff(
        targets: GPUTargets,
        cfg: StageDiffConfig,
        w: Int,
        h: Int,
        cmdBuf: MTLCommandBuffer
    ) -> Bool {
        guard ensureTargets(targets, w: w, h: h, needShaderOut: false),
              let dispTex = targets.displayTex else {
            return false
        }
        let texA: MTLTexture?
        let texB: MTLTexture?
        if let va = cfg.viewA, let vb = cfg.viewB {
            texA = resolveViewTexture?(va)
            texB = resolveViewTexture?(vb)
        } else if let ba = cfg.bufferA, let bb = cfg.bufferB, cfg.bufWidth > 0 && cfg.bufHeight > 0 {
            let (texPair) = makeSharedNormalizedBufferTextures(bufferA: ba, bufferB: bb, width: cfg.bufWidth, height: cfg.bufHeight)
            texA = texPair?.0
            texB = texPair?.1
        } else {
            return false
        }
        guard let a = texA, let b = texB else { return false }

        if let enc = cmdBuf.makeComputeCommandEncoder() {
            var u = (UInt32(w), UInt32(h), cfg.mode.shaderCode, Float(cfg.splitX), cfg.gain, UInt32(0), UInt32(0), UInt32(0))
            enc.setComputePipelineState(pipelines.diffTexPSO)
            enc.setBytes(&u, length: MemoryLayout.size(ofValue: u), index: 0)
            enc.setTexture(a, index: 0)
            enc.setTexture(b, index: 1)
            enc.setTexture(dispTex, index: 2)
            enc.dispatchThreads(MTLSize(width: w, height: h, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
            enc.endEncoding()
        }
        return true
    }

    private func readScalarFloatGrid(bufferID: String, count: Int) -> [Float]? {
        guard let info = try? buffers.info(id: bufferID),
              let data = try? buffers.readBytes(id: bufferID, offset: 0, length: nil) else {
            return nil
        }
        var vals = [Float](repeating: 0, count: count)
        data.withUnsafeBytes { raw in
            switch info.dtype {
            case "f32":
                let n = min(count, raw.count / 4)
                for i in 0..<n { vals[i] = raw.loadUnaligned(fromByteOffset: i * 4, as: Float.self) }
            case "f64":
                let n = min(count, raw.count / 8)
                for i in 0..<n { vals[i] = Float(raw.loadUnaligned(fromByteOffset: i * 8, as: Double.self)) }
            case "i32":
                let n = min(count, raw.count / 4)
                for i in 0..<n { vals[i] = Float(raw.loadUnaligned(fromByteOffset: i * 4, as: Int32.self)) }
            case "u32":
                let n = min(count, raw.count / 4)
                for i in 0..<n { vals[i] = Float(raw.loadUnaligned(fromByteOffset: i * 4, as: UInt32.self)) }
            case "u8", "bool":
                let n = min(count, raw.count)
                for i in 0..<n { vals[i] = Float(raw[i]) }
            default:
                break
            }
        }
        return vals
    }

    /// Normalizes both buffers against their SHARED `[min(A,B), max(A,B)]` range so constant offsets
    /// (`B = A + c`) and positive scales produce accurate non-zero diffs.
    private func makeSharedNormalizedBufferTextures(
        bufferA: String,
        bufferB: String,
        width: Int,
        height: Int
    ) -> (MTLTexture, MTLTexture)? {
        guard width > 0 && height > 0 && width <= 4096 && height <= 4096 else { return nil }
        let (count, overflow) = width.multipliedReportingOverflow(by: height)
        guard !overflow, count > 0, count <= 4096 * 4096 else { return nil }
        guard let valsA = readScalarFloatGrid(bufferID: bufferA, count: count),
              let valsB = readScalarFloatGrid(bufferID: bufferB, count: count) else {
            return nil
        }
        var lo: Float = .greatestFiniteMagnitude
        var hi: Float = -.greatestFiniteMagnitude
        for v in valsA where v.isFinite {
            if v < lo { lo = v }
            if v > hi { hi = v }
        }
        for v in valsB where v.isFinite {
            if v < lo { lo = v }
            if v > hi { hi = v }
        }
        if !lo.isFinite || !hi.isFinite || lo > hi {
            lo = 0; hi = 1
        }
        let span = max(1e-6, hi - lo)
        func buildTex(_ vals: [Float]) -> MTLTexture? {
            var bgra = [UInt8](repeating: 255, count: count * 4)
            for i in 0..<count {
                let v = vals[i].isFinite ? vals[i] : lo
                let t = max(0, min(1, (v - lo) / span))
                let c = UInt8((t * 255.0).rounded())
                bgra[i * 4] = c
                bgra[i * 4 + 1] = c
                bgra[i * 4 + 2] = c
                bgra[i * 4 + 3] = 255
            }
            let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: width, height: height, mipmapped: false)
            td.usage = [.shaderRead]
            td.storageMode = .shared
            guard let tex = device.makeTexture(descriptor: td) else { return nil }
            bgra.withUnsafeBytes { raw in
                if let base = raw.baseAddress {
                    tex.replace(region: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0, withBytes: base, bytesPerRow: width * 4)
                }
            }
            return tex
        }
        guard let tA = buildTex(valsA), let tB = buildTex(valsB) else { return nil }
        return (tA, tB)
    }

    private func ensureTargets(_ t: GPUTargets, w: Int, h: Int, needShaderOut: Bool, needDepth: Bool = false) -> Bool {
        if t.accumTex == nil || t.accumTex?.width != w || t.accumTex?.height != h {
            let accDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Float, width: w, height: h, mipmapped: false)
            accDesc.usage = [.shaderRead, .shaderWrite]
            accDesc.storageMode = .private
            let dispDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: w, height: h, mipmapped: false)
            dispDesc.usage = [.shaderRead, .shaderWrite, .renderTarget]
            dispDesc.storageMode = .private
            guard let a = device.makeTexture(descriptor: accDesc),
                  let d = device.makeTexture(descriptor: dispDesc) else {
                return false
            }
            t.accumTex = a
            t.displayTex = d
            t.shaderOutTex = nil
            t.depthTex = nil
        }
        if needShaderOut && (t.shaderOutTex == nil || t.shaderOutTex?.width != w || t.shaderOutTex?.height != h) {
            let sDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Float, width: w, height: h, mipmapped: false)
            sDesc.usage = [.shaderRead, .shaderWrite]
            sDesc.storageMode = .private
            guard let s = device.makeTexture(descriptor: sDesc) else { return false }
            t.shaderOutTex = s
        }
        if needDepth && (t.depthTex == nil || t.depthTex?.width != w || t.depthTex?.height != h) {
            let dDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .depth32Float, width: w, height: h, mipmapped: false)
            dDesc.usage = [.renderTarget]
            dDesc.storageMode = .private
            guard let dt = device.makeTexture(descriptor: dDesc) else { return false }
            t.depthTex = dt
        }
        return true
    }

    private struct StageMeshUniformsSwift {
        var eye: SIMD4<Float>
        var fwd: SIMD4<Float>
        var right: SIMD4<Float>
        var up: SIMD4<Float>
    }

    private func encodeMesh(
        targets: GPUTargets,
        mesh: StageMeshAsset,
        camera: StageOrbitCamera,
        w: Int,
        h: Int,
        cmdBuf: MTLCommandBuffer,
        pinnedBufIDs: inout [String]
    ) -> [String: UInt64]? {
        guard mesh.vertexCount >= 3,
              ensureTargets(targets, w: w, h: h, needShaderOut: false, needDepth: true),
              let dispTex = targets.displayTex,
              let depthTex = targets.depthTex,
              let (posBuf, posByteLen, posVer) = try? buffers.acquireReader(id: mesh.positionsBufferID) else {
            return nil
        }
        guard let (nrmBuf, nrmByteLen, nrmVer) = try? buffers.acquireReader(id: mesh.normalsBufferID) else {
            buffers.releaseReader(id: mesh.positionsBufferID)
            return nil
        }
        let (reqBytes, ov) = mesh.vertexCount.multipliedReportingOverflow(by: 12)
        guard !ov, posByteLen >= reqBytes, nrmByteLen >= reqBytes else {
            buffers.releaseReader(id: mesh.positionsBufferID)
            buffers.releaseReader(id: mesh.normalsBufferID)
            return nil
        }
        pinnedBufIDs.append(mesh.positionsBufferID)
        pinnedBufIDs.append(mesh.normalsBufferID)

        let (eye, fwd, right, up) = camera.basis()
        let aspect = Float(w) / max(1.0, Float(h))
        let nearZ = max(1e-4, min(camera.distance * 0.01, mesh.radius * 0.02))
        let farZ = max(nearZ * 1000.0, camera.distance + mesh.radius * 10.0)
        var u = StageMeshUniformsSwift(
            eye: SIMD4<Float>(eye.x, eye.y, eye.z, camera.tanHalfFov),
            fwd: SIMD4<Float>(fwd.x, fwd.y, fwd.z, aspect),
            right: SIMD4<Float>(right.x, right.y, right.z, nearZ),
            up: SIMD4<Float>(up.x, up.y, up.z, farZ)
        )

        let rpd = MTLRenderPassDescriptor()
        rpd.colorAttachments[0].texture = dispTex
        rpd.colorAttachments[0].loadAction = .clear
        rpd.colorAttachments[0].storeAction = .store
        rpd.colorAttachments[0].clearColor = MTLClearColor(red: 0.075, green: 0.088, blue: 0.112, alpha: 1.0)
        rpd.depthAttachment.texture = depthTex
        rpd.depthAttachment.loadAction = .clear
        rpd.depthAttachment.storeAction = .dontCare
        rpd.depthAttachment.clearDepth = 1.0

        if let enc = cmdBuf.makeRenderCommandEncoder(descriptor: rpd) {
            enc.setRenderPipelineState(pipelines.meshPSO)
            enc.setDepthStencilState(pipelines.meshDepthState)
            enc.setCullMode(.none)
            enc.setVertexBuffer(posBuf, offset: 0, index: 0)
            enc.setVertexBuffer(nrmBuf, offset: 0, index: 1)
            enc.setVertexBytes(&u, length: MemoryLayout<StageMeshUniformsSwift>.stride, index: 2)
            enc.setFragmentBytes(&u, length: MemoryLayout<StageMeshUniformsSwift>.stride, index: 2)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: mesh.vertexCount)
            enc.endEncoding()
        }
        return [mesh.positionsBufferID: posVer, mesh.normalsBufferID: nrmVer]
    }

    private func encodeShader(
        targets: GPUTargets,
        shader: CompiledStageShader,
        camera: StageOrbitCamera,
        w: Int,
        h: Int,
        sampleIndex: Int,
        frameCounter: UInt32,
        time: Float,
        mouseNdc: SIMD2<Float>,
        interactive: Bool,
        cmdBuf: MTLCommandBuffer,
        pinnedBufIDs: inout [String]
    ) -> [String: UInt64]? {
        guard shader.bufferIDs.count <= 28,
              shader.uniforms.count <= 1024,
              ensureTargets(targets, w: w, h: h, needShaderOut: true),
              let shOut = targets.shaderOutTex,
              let accumTex = targets.accumTex,
              let dispTex = targets.displayTex else {
            return nil
        }
        let (jx, jy) = Self.jitterOffset(sampleIndex: sampleIndex, interactive: interactive || shader.animate)
        var frameU = LamPaneFrameUniforms(
            camera: camera,
            width: UInt32(w),
            height: UInt32(h),
            frame: frameCounter,
            sampleIndex: UInt32(sampleIndex),
            jitter: SIMD2<Float>(jx, jy),
            time: time,
            mouseNdc: mouseNdc
        )

        var acquired: [(id: String, buf: MTLBuffer)] = []
        var versions: [String: UInt64] = [:]
        for bid in shader.bufferIDs {
            guard let (buf, _, ver) = try? buffers.acquireReader(id: bid) else {
                for a in acquired { buffers.releaseReader(id: a.id) }
                return nil
            }
            acquired.append((bid, buf))
            versions[bid] = ver
        }
        for a in acquired { pinnedBufIDs.append(a.id) }

        if let enc = cmdBuf.makeComputeCommandEncoder() {
            enc.setComputePipelineState(shader.pipeline)
            enc.setBytes(&frameU, length: MemoryLayout<LamPaneFrameUniforms>.stride, index: 0)
            for (idx, a) in acquired.enumerated() {
                enc.setBuffer(a.buf, offset: 0, index: idx + 1)
            }
            if !shader.uniforms.isEmpty {
                var uCopy = shader.uniforms
                enc.setBytes(&uCopy, length: uCopy.count * MemoryLayout<Float>.stride, index: acquired.count + 1)
            }
            enc.setTexture(shOut, index: 0)
            let tgW = max(1, min(16, shader.pipeline.threadExecutionWidth))
            let tgH = max(1, min(16, shader.pipeline.maxTotalThreadsPerThreadgroup / tgW))
            enc.dispatchThreads(
                MTLSize(width: w, height: h, depth: 1),
                threadsPerThreadgroup: MTLSize(width: tgW, height: tgH, depth: 1)
            )
            enc.endEncoding()
        }

        if let enc = cmdBuf.makeComputeCommandEncoder() {
            var cfg = (UInt32(w), UInt32(h), UInt32(sampleIndex), shader.toneMap.shaderCode, shader.exposure, UInt32(0), UInt32(0), UInt32(0))
            enc.setComputePipelineState(pipelines.accumTexPSO)
            enc.setBytes(&cfg, length: MemoryLayout.size(ofValue: cfg), index: 0)
            enc.setTexture(shOut, index: 0)
            enc.setTexture(accumTex, index: 1)
            enc.setTexture(dispTex, index: 2)
            enc.dispatchThreads(MTLSize(width: w, height: h, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
            enc.endEncoding()
        }
        return versions
    }

    private func encodeKernel(
        targets: GPUTargets,
        binding: LamViewportBinding,
        camera: StageOrbitCamera,
        cameraPaths: StageCameraParamPaths?,
        w: Int,
        h: Int,
        sampleIndex: Int,
        interactive: Bool,
        cmdBuf: MTLCommandBuffer,
        slot: FrameSlot,
        pinnedBufIDs: inout [String]
    ) -> [String: UInt64]? {
        guard let bundle = loader.bundle(named: binding.bundle),
              let kMeta = Self.lookupKernel(in: bundle.manifest, named: binding.kernel),
              let renderCfg = binding.renderOverride ?? kMeta.render.map({ LamViewportRenderConfig(from: $0) }),
              let encodeMetal = bundle.descriptor.pointee.encode_metal,
              ensureTargets(targets, w: w, h: h, needShaderOut: false),
              let accumTex = targets.accumTex,
              let dispTex = targets.displayTex else {
            return nil
        }

        let elemBytes = renderCfg.format == "rgba32f" ? 16 : 12
        let outBytes = max(16, w * h * elemBytes)
        if targets.rawOutBuf == nil || (targets.rawOutBuf?.length ?? 0) < outBytes {
            guard let rb = device.makeBuffer(length: outBytes, options: .storageModePrivate) else { return nil }
            targets.rawOutBuf = rb
        }
        guard let rawOutBuf = targets.rawOutBuf else { return nil }

        var params = cameraPaths?.patch(into: binding.params, camera: camera) ?? binding.params
        let flatKeys = Set(kMeta.inputs.filter { $0.kind == "val" }.flatMap { [$0.jsKey, $0.label, $0.name] })
        let (jx, jy) = Self.jitterOffset(sampleIndex: sampleIndex, interactive: interactive)
        Self.setParam(&params, path: renderCfg.widthPath, value: w, flatKeys: flatKeys)
        Self.setParam(&params, path: renderCfg.heightPath, value: h, flatKeys: flatKeys)
        if let jp = renderCfg.jitterXPath { Self.setParam(&params, path: jp, value: Double(jx), flatKeys: flatKeys) }
        if let jp = renderCfg.jitterYPath { Self.setParam(&params, path: jp, value: Double(jy), flatKeys: flatKeys) }
        if let lp = renderCfg.outputLinearPath { Self.setParam(&params, path: lp, value: true, flatKeys: flatKeys) }

        var dims = binding.dims
        dims[renderCfg.pixelDim] = Int32(w * h)
        for p in kMeta.inputs where p.kind == "buf" {
            guard let expr = p.dimExpr?.trimmingCharacters(in: .whitespaces),
                  !expr.contains("*"), Int(expr) == nil, dims[expr] == nil,
                  let bid = Self.lookupString(binding.buffers, param: p),
                  let info = try? buffers.info(id: bid) else { continue }
            let count = p.metalSize > 0 ? info.byteLength / p.metalSize : info.length
            if count <= Int(Int32.max) { dims[expr] = Int32(count) }
        }

        var inBufPtrs: [UnsafeRawPointer?] = []
        var inValDatas: [Data] = []
        var acquired: [String] = []
        var versions: [String: UInt64] = [:]

        for p in kMeta.inputs {
            if p.kind == "buf" {
                guard let bufID = Self.lookupString(binding.buffers, param: p),
                      let (mtlBuf, byteLen, ver) = try? buffers.acquireReader(id: bufID) else {
                    for id in acquired { buffers.releaseReader(id: id) }
                    return nil
                }
                acquired.append(bufID)
                versions[bufID] = ver
                if let wantElems = try? LamValueCodec.evalDimExpr(p.dimExpr, dims: dims), wantElems >= 0 {
                    let (wantBytes, ov) = wantElems.multipliedReportingOverflow(by: p.metalSize)
                    if ov || byteLen < wantBytes {
                        for id in acquired { buffers.releaseReader(id: id) }
                        return nil
                    }
                }
                inBufPtrs.append(UnsafeRawPointer(Unmanaged.passUnretained(mtlBuf as AnyObject).toOpaque()))
            } else {
                let rawVal = Self.lookupAny(params, param: p)
                guard let packed = try? LamValueCodec.pack(rawVal, typeName: p.type, structs: bundle.manifest.structs, backend: .metal) else {
                    for id in acquired { buffers.releaseReader(id: id) }
                    return nil
                }
                inValDatas.append(packed)
            }
        }

        let dimVals: [Int32] = kMeta.dims.map { dims[$0] ?? 0 }
        guard let scratchPtr = try? slot.scratch(for: bundle),
              let psoPtrs = try? bundle.ensurePsoPointers() else {
            for id in acquired { buffers.releaseReader(id: id) }
            return nil
        }

        let hostSlab = slot.hostSlab(minBytes: max(256, kMeta.hostBytes), device: device)
        var outBufPtrs: [UnsafeMutableRawPointer?] = [
            Unmanaged.passUnretained(rawOutBuf as AnyObject).toOpaque(),
        ]
        var cbPtr: UnsafeMutableRawPointer? = nil
        var encPtr: UnsafeMutableRawPointer? = nil
        let devPtr = Unmanaged.passUnretained(device as AnyObject).toOpaque()
        let qPtr = Unmanaged.passUnretained(commandQueue as AnyObject).toOpaque()
        let slabPtr = Unmanaged.passUnretained(hostSlab as AnyObject).toOpaque()
        let faultPtr = Unmanaged.passUnretained(slot.faultBuf as AnyObject).toOpaque()
        let kIdx = UInt32(kMeta.index)

        let status: Int32 = Self.withPackedPointers(inValDatas) { valPtrs in
            dimVals.withUnsafeBufferPointer { dimBP in
                inBufPtrs.withUnsafeBufferPointer { inBP in
                    outBufPtrs.withUnsafeMutableBufferPointer { outBP in
                        psoPtrs.withUnsafeBufferPointer { psoBP in
                            encodeMetal(
                                kIdx, devPtr, qPtr, &cbPtr, &encPtr,
                                slabPtr, 0, faultPtr, scratchPtr,
                                psoBP.baseAddress, dimBP.baseAddress,
                                inBP.baseAddress, valPtrs, outBP.baseAddress, nil
                            )
                        }
                    }
                }
            }
        }
        if let ep = encPtr {
            let openEnc = Unmanaged<AnyObject>.fromOpaque(ep).takeRetainedValue() as! MTLComputeCommandEncoder
            openEnc.endEncoding()
            encPtr = nil
        }
        let kernelCB: MTLCommandBuffer? = cbPtr.map {
            Unmanaged<AnyObject>.fromOpaque($0).takeRetainedValue() as! MTLCommandBuffer
        }
        guard status == 0 else {
            // Do not commit a partially encoded/failed command buffer.
            for id in acquired { buffers.releaseReader(id: id) }
            return nil
        }
        kernelCB?.commit()
        for id in acquired { pinnedBufIDs.append(id) }

        if let enc = cmdBuf.makeComputeCommandEncoder() {
            let tmMode: UInt32 = renderCfg.toneMapCurve == "aces-narkowicz" ? 1 : 0
            var cfg = (UInt32(w), UInt32(h), UInt32(sampleIndex), tmMode, renderCfg.toneMapExposure, UInt32(0), UInt32(0), UInt32(0))
            enc.setComputePipelineState(renderCfg.format == "rgba32f" ? pipelines.accumRGBAPSO : pipelines.accumRGBPSO)
            enc.setBuffer(rawOutBuf, offset: 0, index: 0)
            enc.setBytes(&cfg, length: MemoryLayout.size(ofValue: cfg), index: 1)
            enc.setTexture(accumTex, index: 0)
            enc.setTexture(dispTex, index: 1)
            enc.dispatchThreads(MTLSize(width: w, height: h, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
            enc.endEncoding()
        }
        return versions
    }

    // MARK: - Helpers

    public static func lookupKernel(in manifest: LamManifest, named name: String) -> LamManifestKernel? {
        if let k = manifest.kernels[name] { return k }
        return manifest.kernels.values.first(where: { $0.selector == name })
    }

    private static func jitterOffset(sampleIndex: Int, interactive: Bool) -> (Float, Float) {
        if interactive || sampleIndex == 0 { return (0.5, 0.5) }
        let k = Double(sampleIndex)
        let jx = (0.5 + r2A1 * k).truncatingRemainder(dividingBy: 1.0)
        let jy = (0.5 + r2A2 * k).truncatingRemainder(dividingBy: 1.0)
        return (Float(jx), Float(jy))
    }

    private static func lookupString(_ map: [String: String], param: LamManifestParam) -> String? {
        if let v = map[param.jsKey] { return v }
        if let v = map[param.label] { return v }
        if let v = map[param.name] { return v }
        let clean = param.label.replacingOccurrences(of: ".", with: "_")
        if let v = map[clean] { return v }
        if param.name.hasPrefix("in_"), let v = map[String(param.name.dropFirst(3))] { return v }
        return nil
    }

    private static func lookupAny(_ map: [String: Any], param: LamManifestParam) -> Any? {
        if let v = map[param.jsKey] { return v }
        if let v = map[param.label] { return v }
        if let v = map[param.name] { return v }
        let clean = param.label.replacingOccurrences(of: ".", with: "_")
        if let v = map[clean] { return v }
        if param.name.hasPrefix("in_"), let v = map[String(param.name.dropFirst(3))] { return v }
        if param.label.contains(".") {
            let segs = param.label.split(separator: ".").map(String.init)
            var cur: Any? = map
            for k in segs {
                guard let d = cur as? [String: Any] else { return nil }
                cur = d[k]
            }
            return cur
        }
        return nil
    }

    private static func setParam(_ root: inout [String: Any], path: String, value: Any, flatKeys: Set<String>) {
        let underscored = path.replacingOccurrences(of: ".", with: "_")
        if flatKeys.contains(path) { root[path] = value }
        if flatKeys.contains(underscored) { root[underscored] = value }
        let segs = path.split(separator: ".").map(String.init)
        guard !segs.isEmpty else { return }
        func setRec(_ dict: inout [String: Any], _ idx: Int) {
            let key = segs[idx]
            if idx == segs.count - 1 {
                dict[key] = value
                return
            }
            var sub = dict[key] as? [String: Any] ?? [:]
            setRec(&sub, idx + 1)
            dict[key] = sub
        }
        setRec(&root, 0)
    }

    private static func withPackedPointers<R>(_ datas: [Data], _ body: (UnsafePointer<UnsafeRawPointer?>?) -> R) -> R {
        if datas.isEmpty { return body(nil) }
        var ptrs = [UnsafeRawPointer?](repeating: nil, count: datas.count)
        func rec(_ i: Int) -> R {
            if i == datas.count {
                return ptrs.withUnsafeBufferPointer { body($0.baseAddress) }
            }
            return datas[i].withUnsafeBytes { raw in
                ptrs[i] = raw.baseAddress
                return rec(i + 1)
            }
        }
        return rec(0)
    }
}
