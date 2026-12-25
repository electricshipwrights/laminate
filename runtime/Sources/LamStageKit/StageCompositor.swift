import AppKit
import CLamABI
import CoreGraphics
import Foundation
import LamHostKit
import Metal
import QuartzCore
import simd

// MARK: - Layout Modes

public enum StageLayoutMode: String, Sendable, CaseIterable {
    case single = "1"
    case twoHorizontal = "2h"
    case twoVertical = "2v"
    case onePlusTwo = "1+2"
    case grid2x2 = "2x2"
}

public struct StagePaneRect: Sendable, Equatable {
    public let paneIndex: Int
    /// Normalized [0, 1] top-left origin rect inside the Metal view.
    public let x: Double
    public let y: Double
    public let w: Double
    public let h: Double
}

public enum StagePaneContent: @unchecked Sendable {
    case empty
    case kernel(binding: LamViewportBinding, cameraPaths: StageCameraParamPaths?)
    case shader(CompiledStageShader)
}

public struct StagePaneSummary: Sendable {
    public let pane: Int
    public let mode: String
    public let detail: String
    public let title: String
    public let subtitle: String
    public let sampleCount: Int
    public let lastGpuMs: Double
    public let camera: StageOrbitCamera
}

// MARK: - Built-in Presentation & Compositing Shaders

private let stagePresentMSL = """
#include <metal_stdlib>
using namespace metal;

struct StageAccumCfg {
    uint  width;
    uint  height;
    uint  sampleIndex; // 0 = reset, >0 = running mean
    uint  toneMapMode; // 0 = none (clamp/srgb), 1 = ACES Narkowicz + sRGB
    float exposure;
    uint  isShaderTex; // 0 = raw buffer, 1 = rgba16Float/rgba32Float input texture
    uint  pad0;
    uint  pad1;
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
    float4 accum;
    if (cfg.sampleIndex == 0u) {
        accum = sampleCol;
    } else {
        float4 prev = accumTex.read(gid);
        accum = mix(prev, sampleCol, 1.0f / float(cfg.sampleIndex + 1u));
    }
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
    uint idx = gid.y * cfg.width + gid.x;
    float4 sampleCol = rawRGBA[idx];
    float4 accum;
    if (cfg.sampleIndex == 0u) {
        accum = sampleCol;
    } else {
        float4 prev = accumTex.read(gid);
        accum = mix(prev, sampleCol, 1.0f / float(cfg.sampleIndex + 1u));
    }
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
    float4 accum;
    if (cfg.sampleIndex == 0u) {
        accum = sampleCol;
    } else {
        float4 prev = accumTex.read(gid);
        accum = mix(prev, sampleCol, 1.0f / float(cfg.sampleIndex + 1u));
    }
    accumTex.write(accum, gid);
    displayTex.write(float4(stage_tonemap(accum.rgb, cfg.toneMapMode, cfg.exposure), clamp(accum.a, 0.0f, 1.0f)), gid);
}

struct StageCompositeUniforms {
    float4 rectPx;   // x, y, w, h in physical pixels (top-left origin)
    uint   hasContent;
    uint   hasOverlay;
    uint   pad0;
    uint   pad1;
};

struct StageQuadOut {
    float4 pos [[position]];
};

vertex StageQuadOut stage_quad_vs(uint vid [[vertex_id]]) {
    float2 p[3] = { float2(-1.0f, -1.0f), float2(3.0f, -1.0f), float2(-1.0f, 3.0f) };
    StageQuadOut o;
    o.pos = float4(p[vid], 0.0f, 1.0f);
    return o;
}

fragment float4 stage_composite_fs(
    StageQuadOut in [[stage_in]],
    constant StageCompositeUniforms& u [[buffer(0)]],
    texture2d<float, access::sample> contentTex [[texture(0)]],
    texture2d<float, access::sample> overlayTex [[texture(1)]]
) {
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 px = in.pos.xy;
    float2 uv = (px - u.rectPx.xy) / max(u.rectPx.zw, float2(1.0f));
    if (uv.x < 0.0f || uv.y < 0.0f || uv.x > 1.0f || uv.y > 1.0f) {
        discard_fragment();
    }
    float4 base;
    if (u.hasContent != 0u) {
        base = contentTex.sample(s, uv);
    } else {
        // Subtle engineering grid on empty panes
        float2 localPx = px - u.rectPx.xy;
        float gx = abs(fmod(localPx.x, 48.0f));
        float gy = abs(fmod(localPx.y, 48.0f));
        float grid = (gx < 1.0f || gy < 1.0f) ? 0.03f : 0.0f;
        base = float4(float3(0.065f, 0.075f, 0.092f) + grid, 1.0f);
    }
    if (u.hasOverlay != 0u) {
        float4 ov = overlayTex.sample(s, uv);
        // overlayTex is premultiplied BGRA
        base.rgb = ov.rgb + base.rgb * (1.0f - ov.a);
    }
    return float4(base.rgb, 1.0f);
}
"""

// MARK: - 4-Pane Metal Stage Compositor

public final class StageCompositor: @unchecked Sendable {
    private static let paneCount = 4
    private static let maxInFlightFrames = 2
    private static let r2A1 = 0.7548776662466927
    private static let r2A2 = 0.5698402909980532

    private final class FrameSlot: @unchecked Sendable {
        var hostSlabs: [MTLBuffer] // one dedicated uniform slab per pane (0..3) so panes never overwrite each other
        let faultBuf: MTLBuffer
        var scratchByPaneAndBundle: [String: LamScratchContext] = [:]

        init(device: MTLDevice) throws {
            var slabs: [MTLBuffer] = []
            for _ in 0..<StageCompositor.paneCount {
                guard let hs = device.makeBuffer(length: 256 * 1024, options: .storageModeShared) else {
                    throw LamHostError.metalFailure("Failed to allocate stage pane host slab")
                }
                slabs.append(hs)
            }
            guard let fb = device.makeBuffer(length: 4, options: .storageModeShared) else {
                throw LamHostError.metalFailure("Failed to allocate stage fault buffer")
            }
            self.hostSlabs = slabs
            self.faultBuf = fb
        }

        func hostSlab(forPane paneIndex: Int, minBytes: Int, device: MTLDevice) -> MTLBuffer {
            let idx = max(0, min(hostSlabs.count - 1, paneIndex))
            if minBytes > hostSlabs[idx].length,
               let grown = device.makeBuffer(length: minBytes, options: .storageModeShared) {
                hostSlabs[idx] = grown
            }
            return hostSlabs[idx]
        }

        func scratch(forPane paneIndex: Int, bundle: LamLoadedBundle) throws -> UnsafeMutableRawPointer {
            let key = "\(paneIndex):\(bundle.name)"
            if let ctx = scratchByPaneAndBundle[key], ctx.bundle === bundle {
                return ctx.ptr
            }
            let ctx = try bundle.makeScratchContext()
            scratchByPaneAndBundle[key] = ctx
            return ctx.ptr
        }
    }

    private final class PaneState {
        let index: Int
        var content: StagePaneContent = .empty
        var camera: StageOrbitCamera = StageOrbitCamera()
        var defaultCamera: StageOrbitCamera = StageOrbitCamera()
        var hud: StageHudSpec = StageHudSpec()
        var interactive: Bool = false
        var sampleCount: Int = 0
        var frameCounter: UInt32 = 0
        var lastRenderW: Int = 0
        var lastRenderH: Int = 0
        var lastGpuMs: Double = 0
        var lastBufferVersions: [String: UInt64] = [:]
        var needsRender: Bool = true
        var mouseNdc: SIMD2<Float> = .zero

        // GPU render targets
        var rawOutBuf: MTLBuffer?
        var shaderOutTex: MTLTexture?
        var accumTex: MTLTexture?
        var displayTex: MTLTexture?

        // Cached CoreText overlay texture
        var overlayTex: MTLTexture?
        var overlayKey: String = ""

        init(index: Int) {
            self.index = index
        }

        func resetAccumulation() {
            sampleCount = 0
            needsRender = true
        }
    }

    public let device: MTLDevice
    public let commandQueue: MTLCommandQueue
    public let loader: LamPluginLoader
    public let buffers: LamBufferTable
    public let shaderEngine: StageShaderEngine

    private let accumRGBPSO: MTLComputePipelineState
    private let accumRGBAPSO: MTLComputePipelineState
    private let accumTexPSO: MTLComputePipelineState
    private let compositePSO: MTLRenderPipelineState
    private let fallbackDummyTex: MTLTexture

    private let renderQueue = DispatchQueue(label: "lam.stage.compositor", qos: .userInteractive)
    private let snapshotQueue = DispatchQueue(label: "lam.stage.snapshot", qos: .userInitiated)
    private let inFlightSemaphore = DispatchSemaphore(value: StageCompositor.maxInFlightFrames)

    private struct SendableLayerBox: @unchecked Sendable {
        let layer: CAMetalLayer
    }

    private static func lookupKernel(in manifest: LamManifest, named name: String) -> LamManifestKernel? {
        if let k = manifest.kernels[name] { return k }
        return manifest.kernels.values.first(where: { $0.selector == name })
    }

    private let lock = NSLock()
    private var panes: [PaneState]
    private var layoutMode: StageLayoutMode = .grid2x2
    private var focusedPane: Int = 0
    private var preSoloLayout: (mode: StageLayoutMode, splitX: Double, splitY: Double)? = nil
    private var splitX: Double = 0.5
    private var splitY: Double = 0.5
    private var hoveredPane: Int = -1
    private var needsComposite: Bool = true
    private let startTime: CFAbsoluteTime = CFAbsoluteTimeGetCurrent()
    private let frameSlots: [FrameSlot]
    private var nextSlotIndex: Int = 0

    public init(
        device: MTLDevice,
        commandQueue: MTLCommandQueue,
        loader: LamPluginLoader,
        buffers: LamBufferTable
    ) throws {
        self.device = device
        self.commandQueue = commandQueue
        self.loader = loader
        self.buffers = buffers
        self.shaderEngine = StageShaderEngine(device: device)
        self.panes = (0..<Self.paneCount).map { PaneState(index: $0) }
        self.frameSlots = try (0..<Self.maxInFlightFrames).map { _ in try FrameSlot(device: device) }

        let lib = try device.makeLibrary(source: stagePresentMSL, options: nil)
        guard let fnRGB = lib.makeFunction(name: "stage_accum_rgb32f"),
              let fnRGBA = lib.makeFunction(name: "stage_accum_rgba32f"),
              let fnTex = lib.makeFunction(name: "stage_accum_tex"),
              let fnVS = lib.makeFunction(name: "stage_quad_vs"),
              let fnFS = lib.makeFunction(name: "stage_composite_fs") else {
            throw LamHostError.metalFailure("Failed to locate built-in stage presentation shaders")
        }
        self.accumRGBPSO = try device.makeComputePipelineState(function: fnRGB)
        self.accumRGBAPSO = try device.makeComputePipelineState(function: fnRGBA)
        self.accumTexPSO = try device.makeComputePipelineState(function: fnTex)

        let rpd = MTLRenderPipelineDescriptor()
        rpd.vertexFunction = fnVS
        rpd.fragmentFunction = fnFS
        rpd.colorAttachments[0].pixelFormat = .bgra8Unorm
        self.compositePSO = try device.makeRenderPipelineState(descriptor: rpd)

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

    // MARK: - Layout & Pane API

    public func setLayout(mode: StageLayoutMode, splitX: Double? = nil, splitY: Double? = nil, focusedPane: Int? = nil) {
        lock.lock()
        if mode != .single {
            self.preSoloLayout = nil
        } else if self.layoutMode != .single {
            self.preSoloLayout = (self.layoutMode, self.splitX, self.splitY)
        }
        self.layoutMode = mode
        if let fp = focusedPane, fp >= 0 && fp < Self.paneCount {
            self.focusedPane = fp
        }
        if let sx = splitX { self.splitX = max(0.15, min(0.85, sx)) }
        if let sy = splitY { self.splitY = max(0.15, min(0.85, sy)) }
        for p in panes { p.resetAccumulation() }
        needsComposite = true
        lock.unlock()
    }

    /// Toggles showing `pane` (0..3) as the sole pane; calling again on the soloed pane restores the previous multi-pane layout.
    public func toggleSoloPane(_ pane: Int) {
        guard pane >= 0 && pane < Self.paneCount else { return }
        lock.lock()
        if layoutMode == .single && focusedPane == pane {
            if let prev = preSoloLayout {
                layoutMode = prev.mode
                splitX = prev.splitX
                splitY = prev.splitY
                preSoloLayout = nil
            } else {
                layoutMode = .grid2x2
            }
        } else {
            if layoutMode != .single {
                preSoloLayout = (layoutMode, splitX, splitY)
            }
            focusedPane = pane
            layoutMode = .single
        }
        for p in panes { p.resetAccumulation() }
        needsComposite = true
        lock.unlock()
    }

    public func currentLayout() -> (mode: StageLayoutMode, splitX: Double, splitY: Double, focusedPane: Int) {
        lock.lock()
        defer { lock.unlock() }
        return (layoutMode, splitX, splitY, focusedPane)
    }

    public func visiblePaneRects() -> [StagePaneRect] {
        lock.lock()
        let mode = layoutMode
        let sx = splitX
        let sy = splitY
        let fp = focusedPane
        lock.unlock()
        return Self.computePaneRects(mode: mode, splitX: sx, splitY: sy, focusedPane: fp)
    }

    public static func computePaneRects(
        mode: StageLayoutMode,
        splitX: Double,
        splitY: Double,
        focusedPane: Int = 0
    ) -> [StagePaneRect] {
        switch mode {
        case .single:
            let p = max(0, min(paneCount - 1, focusedPane))
            return [StagePaneRect(paneIndex: p, x: 0, y: 0, w: 1, h: 1)]
        case .twoHorizontal:
            return [
                StagePaneRect(paneIndex: 0, x: 0, y: 0, w: splitX, h: 1),
                StagePaneRect(paneIndex: 1, x: splitX, y: 0, w: 1 - splitX, h: 1),
            ]
        case .twoVertical:
            return [
                StagePaneRect(paneIndex: 0, x: 0, y: 0, w: 1, h: splitY),
                StagePaneRect(paneIndex: 1, x: 0, y: splitY, w: 1, h: 1 - splitY),
            ]
        case .onePlusTwo:
            return [
                StagePaneRect(paneIndex: 0, x: 0, y: 0, w: splitX, h: 1),
                StagePaneRect(paneIndex: 1, x: splitX, y: 0, w: 1 - splitX, h: splitY),
                StagePaneRect(paneIndex: 2, x: splitX, y: splitY, w: 1 - splitX, h: 1 - splitY),
            ]
        case .grid2x2:
            return [
                StagePaneRect(paneIndex: 0, x: 0, y: 0, w: splitX, h: splitY),
                StagePaneRect(paneIndex: 1, x: splitX, y: 0, w: 1 - splitX, h: splitY),
                StagePaneRect(paneIndex: 2, x: 0, y: splitY, w: splitX, h: 1 - splitY),
                StagePaneRect(paneIndex: 3, x: splitX, y: splitY, w: 1 - splitX, h: 1 - splitY),
            ]
        }
    }

    public func setPaneKernel(
        pane: Int,
        binding: LamViewportBinding,
        camera: StageOrbitCamera? = nil,
        cameraPaths: StageCameraParamPaths? = nil,
        hud: StageHudSpec? = nil
    ) throws {
        try validatePane(pane)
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
        let ps = panes[pane]
        ps.content = .kernel(binding: binding, cameraPaths: cameraPaths)
        if let cam = camera {
            ps.camera = cam
            ps.defaultCamera = cam
        }
        if let h = hud {
            ps.hud = h
        } else if ps.hud.title.isEmpty {
            ps.hud.title = binding.kernel
        }
        ps.lastBufferVersions = [:]
        ps.resetAccumulation()
        needsComposite = true
        lock.unlock()
    }

    public func setPaneShader(
        pane: Int,
        shader: CompiledStageShader,
        camera: StageOrbitCamera? = nil,
        hud: StageHudSpec? = nil
    ) throws {
        try validatePane(pane)
        lock.lock()
        let ps = panes[pane]
        ps.content = .shader(shader)
        if let cam = camera {
            ps.camera = cam
            ps.defaultCamera = cam
        }
        if let h = hud {
            ps.hud = h
        } else if ps.hud.title.isEmpty {
            ps.hud.title = "MSL: \(shader.entry)"
        }
        ps.lastBufferVersions = [:]
        ps.resetAccumulation()
        needsComposite = true
        lock.unlock()
    }

    public func updateShaderUniforms(pane: Int, uniforms: [Float]?, bufferIDs: [String]?) throws {
        try validatePane(pane)
        lock.lock()
        defer { lock.unlock() }
        let ps = panes[pane]
        guard case .shader(var sh) = ps.content else {
            throw LamHostError.invalidRequest("Pane \(pane) is not running an MSL shader")
        }
        if let u = uniforms { sh.uniforms = u }
        if let b = bufferIDs { sh.bufferIDs = b }
        ps.content = .shader(sh)
        ps.resetAccumulation()
        needsComposite = true
    }

    public func clearPane(_ pane: Int) throws {
        try validatePane(pane)
        lock.lock()
        let ps = panes[pane]
        ps.content = .empty
        ps.hud = StageHudSpec()
        ps.sampleCount = 0
        ps.lastGpuMs = 0
        ps.needsRender = false
        needsComposite = true
        lock.unlock()
    }

    public func setPaneCamera(pane: Int, camera: StageOrbitCamera, setAsDefault: Bool = true) throws {
        try validatePane(pane)
        lock.lock()
        let ps = panes[pane]
        ps.camera = camera
        if setAsDefault { ps.defaultCamera = camera }
        ps.resetAccumulation()
        needsComposite = true
        lock.unlock()
    }

    public func setPaneHud(pane: Int, hud: StageHudSpec) throws {
        try validatePane(pane)
        lock.lock()
        let ps = panes[pane]
        ps.hud = hud
        ps.overlayKey = ""
        needsComposite = true
        lock.unlock()
    }

    public func setHoveredPane(_ pane: Int) {
        lock.lock()
        if hoveredPane != pane {
            hoveredPane = pane
            needsComposite = true
        }
        lock.unlock()
    }

    public func markNeedsComposite() {
        lock.lock()
        needsComposite = true
        lock.unlock()
    }

    public func invalidateAll() {
        lock.lock()
        for p in panes { p.resetAccumulation() }
        needsComposite = true
        lock.unlock()
    }

    /// Interactive camera mutation from mouse/trackpad events.
    public func interactCamera(pane: Int, interactive: Bool, mutate: (inout StageOrbitCamera) -> Void) {
        guard pane >= 0 && pane < Self.paneCount else { return }
        lock.lock()
        let ps = panes[pane]
        mutate(&ps.camera)
        ps.interactive = interactive
        ps.resetAccumulation()
        needsComposite = true
        lock.unlock()
    }

    public func setInteractive(pane: Int, interactive: Bool) {
        guard pane >= 0 && pane < Self.paneCount else { return }
        lock.lock()
        let ps = panes[pane]
        if ps.interactive != interactive {
            ps.interactive = interactive
            if !interactive { ps.resetAccumulation() }
            needsComposite = true
        }
        lock.unlock()
    }

    public func resetCamera(pane: Int) {
        guard pane >= 0 && pane < Self.paneCount else { return }
        lock.lock()
        let ps = panes[pane]
        ps.camera = ps.defaultCamera
        ps.interactive = false
        ps.resetAccumulation()
        needsComposite = true
        lock.unlock()
    }

    public func updateMouseNdc(pane: Int, ndc: SIMD2<Float>) {
        guard pane >= 0 && pane < Self.paneCount else { return }
        lock.lock()
        panes[pane].mouseNdc = ndc
        lock.unlock()
    }

    public func summaries() -> [StagePaneSummary] {
        lock.lock()
        defer { lock.unlock() }
        return panes.map { ps in
            let mode: String
            let detail: String
            switch ps.content {
            case .empty:
                mode = "empty"; detail = ""
            case .kernel(let binding, _):
                mode = "kernel"; detail = "\(binding.bundle):\(binding.kernel)"
            case .shader(let sh):
                mode = "shader"; detail = sh.entry
            }
            return StagePaneSummary(
                pane: ps.index,
                mode: mode,
                detail: detail,
                title: ps.hud.title,
                subtitle: ps.hud.subtitle,
                sampleCount: ps.sampleCount,
                lastGpuMs: ps.lastGpuMs,
                camera: ps.camera
            )
        }
    }

    private func validatePane(_ pane: Int) throws {
        guard pane >= 0 && pane < Self.paneCount else {
            throw LamHostError.invalidRequest("Pane index must be 0..3 (got \(pane))")
        }
    }

    // MARK: - DisplayLink Tick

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
        let mode = layoutMode
        let sx = splitX
        let sy = splitY
        let fp = focusedPane
        let hovered = hoveredPane
        let rects = Self.computePaneRects(mode: mode, splitX: sx, splitY: sy, focusedPane: fp)
        var anyWork = needsComposite
        for r in rects {
            let ps = panes[r.paneIndex]
            let pw = max(2, Int((r.w * Double(drawW)).rounded()))
            let ph = max(2, Int((r.h * Double(drawH)).rounded()))
            if paneNeedsRenderLocked(ps, targetW: pw, targetH: ph) {
                anyWork = true
            }
        }
        guard anyWork else {
            lock.unlock()
            inFlightSemaphore.signal()
            return
        }
        needsComposite = false
        let slot = frameSlots[nextSlotIndex]
        nextSlotIndex = (nextSlotIndex + 1) % frameSlots.count
        lock.unlock()

        let layerBox = SendableLayerBox(layer: layer)
        renderQueue.async { [weak self] in
            guard let self else { return }
            self.renderFrame(layer: layerBox.layer, drawW: drawW, drawH: drawH, scale: scale, rects: rects, hovered: hovered, slot: slot)
        }
    }

    private func paneNeedsRenderLocked(_ ps: PaneState, targetW: Int, targetH: Int) -> Bool {
        switch ps.content {
        case .empty:
            return false
        case .kernel(let binding, _):
            if ps.needsRender || ps.lastRenderW != targetW || ps.lastRenderH != targetH {
                return true
            }
            for (_, bufID) in binding.buffers {
                if let info = try? buffers.info(id: bufID), ps.lastBufferVersions[bufID] != info.version {
                    ps.resetAccumulation()
                    return true
                }
            }
            return !ps.interactive && ps.sampleCount < binding.quality.idleSamples
        case .shader(let sh):
            if sh.animate { return true }
            if ps.needsRender || ps.lastRenderW != targetW || ps.lastRenderH != targetH {
                return true
            }
            for bufID in sh.bufferIDs {
                if let info = try? buffers.info(id: bufID), ps.lastBufferVersions[bufID] != info.version {
                    ps.resetAccumulation()
                    return true
                }
            }
            return !ps.interactive && ps.sampleCount < sh.idleSamples
        }
    }

    private func renderFrame(
        layer: CAMetalLayer,
        drawW: Int,
        drawH: Int,
        scale: Double,
        rects: [StagePaneRect],
        hovered: Int,
        slot: FrameSlot
    ) {
        guard let drawable = layer.nextDrawable(),
              let cmdBuf = commandQueue.makeCommandBuffer() else {
            inFlightSemaphore.signal()
            return
        }

        let nowT = Float(CFAbsoluteTimeGetCurrent() - startTime)
        var pinnedBufIDs: [String] = []
        var renderedPanes: [(rect: StagePaneRect, displayTex: MTLTexture?, overlayTex: MTLTexture?)] = []

        for r in rects {
            let paneW = max(2, Int((r.w * Double(drawW)).rounded()))
            let paneH = max(2, Int((r.h * Double(drawH)).rounded()))

            lock.lock()
            let ps = panes[r.paneIndex]
            let content = ps.content
            let cam = ps.camera
            let hud = ps.hud
            let interactive = ps.interactive
            let mouseNdc = ps.mouseNdc
            let shouldRender = paneNeedsRenderLocked(ps, targetW: paneW, targetH: paneH)
            var sampleIdx = ps.sampleCount
            if ps.lastRenderW != paneW || ps.lastRenderH != paneH || interactive {
                sampleIdx = 0
            }
            let frameNum = ps.frameCounter
            lock.unlock()

            var didRender = false
            let t0 = CFAbsoluteTimeGetCurrent()
            if shouldRender {
                switch content {
                case .empty:
                    break
                case .kernel(let binding, let cameraPaths):
                    let renderScale = interactive ? binding.quality.interactiveScale : 1.0
                    let rw = max(4, Int((Double(paneW) * renderScale).rounded()))
                    let rh = max(4, Int((Double(paneH) * renderScale).rounded()))
                    let reset = interactive || sampleIdx == 0 || ps.lastRenderW != rw || ps.lastRenderH != rh
                    let effSample = reset ? 0 : sampleIdx
                    if let newVers = encodeKernelPane(
                        ps: ps,
                        binding: binding,
                        camera: cam,
                        cameraPaths: cameraPaths,
                        w: rw,
                        h: rh,
                        sampleIndex: effSample,
                        interactive: interactive,
                        cmdBuf: cmdBuf,
                        slot: slot,
                        pinnedBufIDs: &pinnedBufIDs
                    ) {
                        didRender = true
                        lock.lock()
                        ps.lastRenderW = rw
                        ps.lastRenderH = rh
                        ps.sampleCount = effSample + 1
                        ps.frameCounter &+= 1
                        ps.needsRender = false
                        ps.lastBufferVersions = newVers
                        ps.lastGpuMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
                        lock.unlock()
                    }
                case .shader(let sh):
                    let renderScale = interactive ? 0.75 : 1.0
                    let rw = max(4, Int((Double(paneW) * renderScale).rounded()))
                    let rh = max(4, Int((Double(paneH) * renderScale).rounded()))
                    let reset = sh.animate || interactive || sampleIdx == 0 || ps.lastRenderW != rw || ps.lastRenderH != rh
                    let effSample = reset ? 0 : sampleIdx
                    if let newVers = encodeShaderPane(
                        ps: ps,
                        shader: sh,
                        camera: cam,
                        w: rw,
                        h: rh,
                        sampleIndex: effSample,
                        frameCounter: frameNum,
                        time: nowT,
                        mouseNdc: mouseNdc,
                        interactive: interactive,
                        cmdBuf: cmdBuf,
                        pinnedBufIDs: &pinnedBufIDs
                    ) {
                        didRender = true
                        lock.lock()
                        ps.lastRenderW = rw
                        ps.lastRenderH = rh
                        ps.sampleCount = sh.animate ? 1 : (effSample + 1)
                        ps.frameCounter &+= 1
                        ps.needsRender = false
                        ps.lastBufferVersions = newVers
                        ps.lastGpuMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
                        lock.unlock()
                    }
                }
            }

            // Refresh cached CoreText HUD texture only when content/size/stats/hover changed
            lock.lock()
            let dispTex = ps.displayTex
            let isEmpty: Bool
            let statusLine: String
            switch ps.content {
            case .empty:
                isEmpty = true
                statusLine = ""
            case .kernel(let binding, _):
                isEmpty = false
                statusLine = "\(ps.sampleCount)/\(binding.quality.idleSamples) spp · \(String(format: "%.1f", ps.lastGpuMs)) ms"
            case .shader(let sh):
                isEmpty = false
                statusLine = sh.animate
                    ? "live · \(String(format: "%.1f", ps.lastGpuMs)) ms"
                    : "\(ps.sampleCount)/\(sh.idleSamples) spp · \(String(format: "%.1f", ps.lastGpuMs)) ms"
            }
            let isHov = (hovered == r.paneIndex)
            let ovKey = "\(paneW)x\(paneH)@\(Int(scale * 10)):\(isEmpty):\(isHov):\(hud.title):\(hud.subtitle):\(hud.metrics.joined(separator: "|")):\(hud.colorbar?.label ?? ""):\(hud.colorbar?.minVal ?? 0):\(hud.colorbar?.maxVal ?? 0):\(hud.colorbar?.colormap ?? ""):\(statusLine)"
            if ps.overlayKey != ovKey || ps.overlayTex == nil {
                ps.overlayTex = StageOverlayRenderer.renderTexture(
                    device: device,
                    paneIndex: r.paneIndex,
                    widthPx: paneW,
                    heightPx: paneH,
                    scale: scale,
                    hud: hud,
                    statusLine: statusLine,
                    isEmpty: isEmpty,
                    isHovered: isHov
                )
                ps.overlayKey = ovKey
            }
            let ovTex = ps.overlayTex
            lock.unlock()

            _ = didRender
            renderedPanes.append((r, isEmpty ? nil : dispTex, ovTex))
        }

        // Composite all panes onto drawable
        let rpd = MTLRenderPassDescriptor()
        rpd.colorAttachments[0].texture = drawable.texture
        rpd.colorAttachments[0].loadAction = .clear
        rpd.colorAttachments[0].storeAction = .store
        rpd.colorAttachments[0].clearColor = MTLClearColor(red: 0.05, green: 0.06, blue: 0.08, alpha: 1.0)

        if let enc = cmdBuf.makeRenderCommandEncoder(descriptor: rpd) {
            enc.setRenderPipelineState(compositePSO)
            for item in renderedPanes {
                let xPx = Float(item.rect.x * Double(drawW))
                let yPx = Float(item.rect.y * Double(drawH))
                let wPx = Float(item.rect.w * Double(drawW))
                let hPx = Float(item.rect.h * Double(drawH))
                var u = (
                    SIMD4<Float>(xPx, yPx, wPx, hPx),
                    UInt32(item.displayTex != nil ? 1 : 0),
                    UInt32(item.overlayTex != nil ? 1 : 0),
                    UInt32(0),
                    UInt32(0)
                )
                enc.setFragmentBytes(&u, length: MemoryLayout.size(ofValue: u), index: 0)
                enc.setFragmentTexture(item.displayTex ?? fallbackDummyTex, index: 0)
                enc.setFragmentTexture(item.overlayTex ?? fallbackDummyTex, index: 1)
                enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            }
            enc.endEncoding()
        }

        let pinned = pinnedBufIDs
        cmdBuf.addCompletedHandler { [weak self] _ in
            guard let self else { return }
            for id in pinned { self.buffers.releaseReader(id: id) }
            self.inFlightSemaphore.signal()
        }
        cmdBuf.present(drawable)
        cmdBuf.commit()
    }

    // MARK: - Offscreen Snapshot (Single Pane or Full Multi-Pane Composite -> PNG)

    public func snapshotPNG(pane: Int?, width: Int? = nil, height: Int? = nil, ssaa: Int = 4) async throws -> (data: Data, width: Int, height: Int) {
        try await withCheckedThrowingContinuation { cont in
            snapshotQueue.async { [weak self] in
                guard let self else {
                    cont.resume(throwing: LamHostError.metalFailure("Compositor deallocated"))
                    return
                }
                do {
                    let res = try self.renderSnapshotSync(pane: pane, width: width, height: height, ssaa: ssaa)
                    cont.resume(returning: res)
                } catch {
                    cont.resume(throwing: error)
                }
            }
        }
    }

    private func renderSnapshotSync(pane: Int?, width: Int?, height: Int?, ssaa: Int) throws -> (data: Data, width: Int, height: Int) {
        let outW = max(16, min(4096, width ?? (pane == nil ? 1280 : 800)))
        let outH = max(16, min(4096, height ?? (pane == nil ? 800 : 600)))
        let samples = max(1, min(32, ssaa))
        let snapSlot = try FrameSlot(device: device)

        let rects: [StagePaneRect]
        if let p = pane {
            try validatePane(p)
            rects = [StagePaneRect(paneIndex: p, x: 0, y: 0, w: 1, h: 1)]
        } else {
            rects = visiblePaneRects()
        }

        let targetDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm,
            width: outW,
            height: outH,
            mipmapped: false
        )
        targetDesc.usage = [.renderTarget, .shaderRead]
        targetDesc.storageMode = .shared
        guard let outTex = device.makeTexture(descriptor: targetDesc) else {
            throw LamHostError.metalFailure("Failed to allocate snapshot output texture")
        }

        let nowT = Float(CFAbsoluteTimeGetCurrent() - startTime)
        var paneTextures: [(rect: StagePaneRect, displayTex: MTLTexture?, overlayTex: MTLTexture?)] = []

        for r in rects {
            let pw = max(4, Int((r.w * Double(outW)).rounded()))
            let ph = max(4, Int((r.h * Double(outH)).rounded()))

            lock.lock()
            let ps = panes[r.paneIndex]
            let content = ps.content
            let cam = ps.camera
            let hud = ps.hud
            let frameNum = ps.frameCounter
            lock.unlock()

            let tempPane = PaneState(index: r.paneIndex)
            let isEmpty: Bool
            var statusLine = ""

            switch content {
            case .empty:
                isEmpty = true
            case .kernel(let binding, let cameraPaths):
                isEmpty = false
                for sIdx in 0..<samples {
                    guard let cmdBuf = commandQueue.makeCommandBuffer() else {
                        throw LamHostError.metalFailure("Failed to create snapshot command buffer")
                    }
                    var pinned: [String] = []
                    _ = encodeKernelPane(
                        ps: tempPane,
                        binding: binding,
                        camera: cam,
                        cameraPaths: cameraPaths,
                        w: pw,
                        h: ph,
                        sampleIndex: sIdx,
                        interactive: false,
                        cmdBuf: cmdBuf,
                        slot: snapSlot,
                        pinnedBufIDs: &pinned
                    )
                    cmdBuf.commit()
                    cmdBuf.waitUntilCompleted()
                    for id in pinned { buffers.releaseReader(id: id) }
                }
                statusLine = "\(samples) spp (snapshot)"
            case .shader(let sh):
                isEmpty = false
                let nSamp = sh.animate ? 1 : samples
                for sIdx in 0..<nSamp {
                    guard let cmdBuf = commandQueue.makeCommandBuffer() else {
                        throw LamHostError.metalFailure("Failed to create snapshot command buffer")
                    }
                    var pinned: [String] = []
                    _ = encodeShaderPane(
                        ps: tempPane,
                        shader: sh,
                        camera: cam,
                        w: pw,
                        h: ph,
                        sampleIndex: sIdx,
                        frameCounter: frameNum,
                        time: nowT,
                        mouseNdc: .zero,
                        interactive: false,
                        cmdBuf: cmdBuf,
                        pinnedBufIDs: &pinned
                    )
                    cmdBuf.commit()
                    cmdBuf.waitUntilCompleted()
                    for id in pinned { buffers.releaseReader(id: id) }
                }
                statusLine = sh.animate ? "live (snapshot)" : "\(nSamp) spp (snapshot)"
            }

            let ovTex = StageOverlayRenderer.renderTexture(
                device: device,
                paneIndex: r.paneIndex,
                widthPx: pw,
                heightPx: ph,
                scale: 1.0,
                hud: hud,
                statusLine: statusLine,
                isEmpty: isEmpty,
                isHovered: false
            )
            paneTextures.append((r, isEmpty ? nil : tempPane.displayTex, ovTex))
        }

        guard let cmdBuf = commandQueue.makeCommandBuffer() else {
            throw LamHostError.metalFailure("Failed to create snapshot composite command buffer")
        }
        let rpd = MTLRenderPassDescriptor()
        rpd.colorAttachments[0].texture = outTex
        rpd.colorAttachments[0].loadAction = .clear
        rpd.colorAttachments[0].storeAction = .store
        rpd.colorAttachments[0].clearColor = MTLClearColor(red: 0.05, green: 0.06, blue: 0.08, alpha: 1.0)
        if let enc = cmdBuf.makeRenderCommandEncoder(descriptor: rpd) {
            enc.setRenderPipelineState(compositePSO)
            for item in paneTextures {
                let xPx = Float(item.rect.x * Double(outW))
                let yPx = Float(item.rect.y * Double(outH))
                let wPx = Float(item.rect.w * Double(outW))
                let hPx = Float(item.rect.h * Double(outH))
                var u = (
                    SIMD4<Float>(xPx, yPx, wPx, hPx),
                    UInt32(item.displayTex != nil ? 1 : 0),
                    UInt32(item.overlayTex != nil ? 1 : 0),
                    UInt32(0),
                    UInt32(0)
                )
                enc.setFragmentBytes(&u, length: MemoryLayout.size(ofValue: u), index: 0)
                enc.setFragmentTexture(item.displayTex ?? fallbackDummyTex, index: 0)
                enc.setFragmentTexture(item.overlayTex ?? fallbackDummyTex, index: 1)
                enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            }
            enc.endEncoding()
        }
        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()

        // Read BGRA8 back and convert to RGBA8 -> PNG
        let rowBytes = outW * 4
        var bgra = [UInt8](repeating: 0, count: rowBytes * outH)
        outTex.getBytes(&bgra, bytesPerRow: rowBytes, from: MTLRegionMake2D(0, 0, outW, outH), mipmapLevel: 0)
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

    // MARK: - Pane Encoders

    private func ensurePaneTextures(ps: PaneState, w: Int, h: Int, needShaderOut: Bool) -> Bool {
        if ps.accumTex == nil || ps.accumTex?.width != w || ps.accumTex?.height != h {
            let accDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Float, width: w, height: h, mipmapped: false)
            accDesc.usage = [.shaderRead, .shaderWrite]
            accDesc.storageMode = .private
            let dispDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: w, height: h, mipmapped: false)
            dispDesc.usage = [.shaderRead, .shaderWrite]
            dispDesc.storageMode = .private
            guard let a = device.makeTexture(descriptor: accDesc),
                  let d = device.makeTexture(descriptor: dispDesc) else {
                return false
            }
            ps.accumTex = a
            ps.displayTex = d
            ps.shaderOutTex = nil
        }
        if needShaderOut && (ps.shaderOutTex == nil || ps.shaderOutTex?.width != w || ps.shaderOutTex?.height != h) {
            let sDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Float, width: w, height: h, mipmapped: false)
            sDesc.usage = [.shaderRead, .shaderWrite]
            sDesc.storageMode = .private
            guard let s = device.makeTexture(descriptor: sDesc) else { return false }
            ps.shaderOutTex = s
        }
        return true
    }

    private func encodeShaderPane(
        ps: PaneState,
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
        guard ensurePaneTextures(ps: ps, w: w, h: h, needShaderOut: true),
              let shOut = ps.shaderOutTex,
              let accumTex = ps.accumTex,
              let dispTex = ps.displayTex else {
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
        for id in shader.bufferIDs {
            guard let (buf, _, ver) = try? buffers.acquireReader(id: id) else {
                for a in acquired { buffers.releaseReader(id: a.id) }
                return nil
            }
            acquired.append((id, buf))
            versions[id] = ver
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

        // Accumulate + tone-map into displayTex
        if let enc = cmdBuf.makeComputeCommandEncoder() {
            var cfg = (
                UInt32(w),
                UInt32(h),
                UInt32(sampleIndex),
                shader.toneMap.shaderCode,
                shader.exposure,
                UInt32(1),
                UInt32(0),
                UInt32(0)
            )
            enc.setComputePipelineState(accumTexPSO)
            enc.setBytes(&cfg, length: MemoryLayout.size(ofValue: cfg), index: 0)
            enc.setTexture(shOut, index: 0)
            enc.setTexture(accumTex, index: 1)
            enc.setTexture(dispTex, index: 2)
            enc.dispatchThreads(
                MTLSize(width: w, height: h, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1)
            )
            enc.endEncoding()
        }
        return versions
    }

    private func encodeKernelPane(
        ps: PaneState,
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
              ensurePaneTextures(ps: ps, w: w, h: h, needShaderOut: false),
              let accumTex = ps.accumTex,
              let dispTex = ps.displayTex else {
            return nil
        }

        let elemBytes = renderCfg.format == "rgba32f" ? 16 : 12
        let outBytes = max(16, w * h * elemBytes)
        if ps.rawOutBuf == nil || (ps.rawOutBuf?.length ?? 0) < outBytes {
            guard let rb = device.makeBuffer(length: outBytes, options: .storageModePrivate) else { return nil }
            ps.rawOutBuf = rb
        }
        guard let rawOutBuf = ps.rawOutBuf else { return nil }

        // Patch camera + width/height/jitter/outputLinear into params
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
                if let wantElems = try? LamValueCodec.evalDimExpr(p.dimExpr, dims: dims),
                   wantElems >= 0 {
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
        guard let scratchPtr = try? slot.scratch(forPane: ps.index, bundle: bundle) else {
            for id in acquired { buffers.releaseReader(id: id) }
            return nil
        }

        let slabSize = max(256, kMeta.hostBytes)
        let paneHostSlab = slot.hostSlab(forPane: ps.index, minBytes: slabSize, device: device)
        var outBufPtrs: [UnsafeMutableRawPointer?] = [
            Unmanaged.passUnretained(rawOutBuf as AnyObject).toOpaque(),
        ]
        var cbPtr: UnsafeMutableRawPointer? = nil
        var encPtr: UnsafeMutableRawPointer? = nil
        let devPtr = Unmanaged.passUnretained(device as AnyObject).toOpaque()
        let qPtr = Unmanaged.passUnretained(commandQueue as AnyObject).toOpaque()
        let slabPtr = Unmanaged.passUnretained(paneHostSlab as AnyObject).toOpaque()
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

        // Accumulate + tone-map rawOutBuf -> displayTex
        if let enc = cmdBuf.makeComputeCommandEncoder() {
            let tmMode: UInt32 = renderCfg.toneMapCurve == "aces-narkowicz" ? 1 : 0
            var cfg = (
                UInt32(w),
                UInt32(h),
                UInt32(sampleIndex),
                tmMode,
                renderCfg.toneMapExposure,
                UInt32(0),
                UInt32(0),
                UInt32(0)
            )
            enc.setComputePipelineState(renderCfg.format == "rgba32f" ? accumRGBAPSO : accumRGBPSO)
            enc.setBuffer(rawOutBuf, offset: 0, index: 0)
            enc.setBytes(&cfg, length: MemoryLayout.size(ofValue: cfg), index: 1)
            enc.setTexture(accumTex, index: 0)
            enc.setTexture(dispTex, index: 1)
            enc.dispatchThreads(
                MTLSize(width: w, height: h, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1)
            )
            enc.endEncoding()
        }
        return versions
    }

    // MARK: - Helpers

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
