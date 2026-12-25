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

public enum StageViewContent: @unchecked Sendable {
    case empty
    case kernel(binding: LamViewportBinding, cameraPaths: StageCameraParamPaths?)
    case shader(CompiledStageShader)
    case mesh(StageMeshAsset)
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

    public func toDictionary() -> [String: Any] {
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
              let fnVS = lib.makeFunction(name: "stage_view_vs"),
              let fnFS = lib.makeFunction(name: "stage_view_fs"),
              let fnMeshVS = lib.makeFunction(name: "stage_mesh_vs"),
              let fnMeshFS = lib.makeFunction(name: "stage_mesh_fs") else {
            throw LamHostError.metalFailure("Failed to locate stage view presentation shaders")
        }
        self.accumRGBPSO = try device.makeComputePipelineState(function: fnRGB)
        self.accumRGBAPSO = try device.makeComputePipelineState(function: fnRGBA)
        self.accumTexPSO = try device.makeComputePipelineState(function: fnTex)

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
    private var lastGpuMs: Double = 0
    private var lastBufferVersions: [String: UInt64] = [:]
    private var needsRender: Bool = true
    private var needsComposite: Bool = true
    private var hovered: Bool = false
    private var activeRecorder: StageVideoRecorder?
    private var recordingStartedAt: Double = 0
    private var lastRecordedAt: Double = 0
    private var captureTex: MTLTexture?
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
        self.renderQueue = DispatchQueue(label: "lam.stage.view.\(id)", qos: .userInteractive)
        self.snapshotQueue = DispatchQueue(label: "lam.stage.snap.\(id)", qos: .userInitiated)
        self.frameSlots = try (0..<Self.maxInFlightFrames).map { _ in try FrameSlot(device: device) }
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
        self.sampleCount = 0
        self.needsRender = true
        self.needsComposite = true
        lock.unlock()
    }

    public func setShader(
        _ shader: CompiledStageShader,
        camera: StageOrbitCamera? = nil,
        hud: StageHudSpec? = nil
    ) {
        lock.lock()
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
        self.sampleCount = 0
        self.needsRender = true
        self.needsComposite = true
        lock.unlock()
    }

    public func setMesh(
        _ mesh: StageMeshAsset,
        camera: StageOrbitCamera? = nil,
        hud: StageHudSpec? = nil
    ) {
        lock.lock()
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
        self.sampleCount = 0
        self.needsRender = true
        self.needsComposite = true
        lock.unlock()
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
        // Drain any in-flight live render pass that might still be writing to `rec`
        renderQueue.sync {}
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

    public func summary() -> StageViewSummary {
        lock.lock()
        defer { lock.unlock() }
        let mode: String
        let detail: String
        switch content {
        case .empty:
            mode = "empty"; detail = ""
        case .kernel(let binding, _):
            mode = "kernel"; detail = "\(binding.bundle):\(binding.kernel)"
        case .shader(let sh):
            mode = "shader"; detail = sh.entry
        case .mesh(let m):
            mode = "mesh"; detail = "\(m.triangleCount) tris"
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
        lastDisplayW = max(1, Int(Double(drawW) / max(1.0, scale)))
        lastDisplayH = max(1, Int(Double(drawH) / max(1.0, scale)))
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
        renderQueue.async { [weak self] in
            guard let self else { return }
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
            if sh.animate { return true }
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
        }
    }

    private func renderFrame(layer: CAMetalLayer, drawW: Int, drawH: Int, scale: Double, slot: FrameSlot) {
        guard let drawable = layer.nextDrawable(),
              let cmdBuf = commandQueue.makeCommandBuffer() else {
            inFlightSemaphore.signal()
            return
        }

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
        lock.unlock()

        let nowT = Float(CFAbsoluteTimeGetCurrent() - startTime)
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
            }
        }

        lock.lock()
        let isEmpty: Bool
        var statusLine: String
        switch content {
        case .empty:
            isEmpty = true; statusLine = ""
        case .kernel(let binding, _):
            isEmpty = false
            statusLine = "\(sampleCount)/\(binding.quality.idleSamples) spp · \(String(format: "%.1f", lastGpuMs)) ms"
        case .shader(let sh):
            isEmpty = false
            statusLine = sh.animate
                ? "live · \(String(format: "%.1f", lastGpuMs)) ms"
                : "\(sampleCount)/\(sh.idleSamples) spp · \(String(format: "%.1f", lastGpuMs)) ms"
        case .mesh(let m):
            isEmpty = false
            statusLine = "\(m.triangleCount) tris · \(String(format: "%.1f", lastGpuMs)) ms"
        }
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
        let ovKey = "\(drawW)x\(drawH)@\(Int(scale * 10)):\(isEmpty):\(isHov):\(curHud.title):\(curHud.subtitle):\(curHud.metrics.joined(separator: "|")):\(curHud.colorbar?.label ?? ""):\(curHud.colorbar?.minVal ?? 0):\(curHud.colorbar?.maxVal ?? 0):\(curHud.colorbar?.colormap ?? ""):\(statusLine)"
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
                isHovered: isHov
            )
            overlayKey = ovKey
        }
        let ovTex = overlayTex
        var capTexToEncode: MTLTexture? = nil
        if let rec = recForFrame {
            if captureTex == nil || captureTex?.width != rec.width || captureTex?.height != rec.height {
                let cd = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: rec.width, height: rec.height, mipmapped: false)
                cd.usage = [.renderTarget, .shaderRead]
                cd.storageMode = .shared
                captureTex = device.makeTexture(descriptor: cd)
            }
            capTexToEncode = captureTex
        }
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
        cmdBuf.addCompletedHandler { [weak self] _ in
            guard let self else { return }
            if let rec = capturedRec, let tex = capturedTexBox?.texture {
                let w = tex.width
                let h = tex.height
                var bgra = [UInt8](repeating: 0, count: w * h * 4)
                tex.getBytes(&bgra, bytesPerRow: w * 4, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
                rec.appendBGRA(bytes: bgra, srcWidth: w, srcHeight: h, ptsSeconds: capturedPts, waitUntilReady: false)
            }
            for id in pinned { self.buffers.releaseReader(id: id) }
            self.inFlightSemaphore.signal()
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
        orbitTurns: Double = 0.0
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
                    }
                    cont.resume()
                } catch {
                    cont.resume(throwing: error)
                }
            }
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

    private func renderSnapshotSync(width: Int?, height: Int?, ssaa: Int) throws -> (data: Data, width: Int, height: Int) {
        lock.lock()
        let defW = lastDisplayW
        let defH = lastDisplayH
        let cam = camera
        let fNum = frameCounter
        lock.unlock()

        let outW = max(16, min(4096, width ?? defW))
        let outH = max(16, min(4096, height ?? defH))
        let samples = max(1, min(32, ssaa))
        let snapSlot = try FrameSlot(device: device)
        let snapTargets = GPUTargets()
        let outDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: outW, height: outH, mipmapped: false)
        outDesc.usage = [.renderTarget, .shaderRead]
        outDesc.storageMode = .shared
        guard let outTex = device.makeTexture(descriptor: outDesc) else {
            throw LamHostError.metalFailure("Failed to allocate snapshot output texture")
        }

        let nowT = Float(CFAbsoluteTimeGetCurrent() - startTime)
        let bgra = try renderFrameBGRASync(
            outW: outW,
            outH: outH,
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
        lock.unlock()

        let isEmpty: Bool
        var statusLine = ""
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
            statusLine = "\(m.triangleCount) tris (\(statusSuffix))"
        }

        let ovTex = StageOverlayRenderer.renderTexture(
            device: device,
            badge: id,
            widthPx: outW,
            heightPx: outH,
            scale: 1.0,
            hud: curHud,
            statusLine: statusLine,
            isEmpty: isEmpty,
            isHovered: false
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

        let rowBytes = outW * 4
        var bgra = [UInt8](repeating: 0, count: rowBytes * outH)
        outTex.getBytes(&bgra, bytesPerRow: rowBytes, from: MTLRegionMake2D(0, 0, outW, outH), mipmapLevel: 0)
        return bgra
    }

    // MARK: - Compute Encoders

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
        guard ensureTargets(targets, w: w, h: h, needShaderOut: false, needDepth: true),
              let dispTex = targets.displayTex,
              let depthTex = targets.depthTex,
              let (posBuf, _, posVer) = try? buffers.acquireReader(id: mesh.positionsBufferID) else {
            return nil
        }
        guard let (nrmBuf, _, nrmVer) = try? buffers.acquireReader(id: mesh.normalsBufferID) else {
            buffers.releaseReader(id: mesh.positionsBufferID)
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
        guard ensureTargets(targets, w: w, h: h, needShaderOut: true),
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
        guard let scratchPtr = try? slot.scratch(for: bundle) else {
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
                        bundle.psoPointers.withUnsafeBufferPointer { psoBP in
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
        if let cp = cbPtr {
            let kernelCB = Unmanaged<AnyObject>.fromOpaque(cp).takeRetainedValue() as! MTLCommandBuffer
            kernelCB.commit()
        }
        guard status == 0 else {
            for id in acquired { buffers.releaseReader(id: id) }
            return nil
        }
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
