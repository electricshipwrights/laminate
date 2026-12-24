import AppKit
import CLamABI
import CoreGraphics
import Foundation
import Metal
import QuartzCore

// MARK: - Viewport Layout, Quality & Stats Models

public struct LamViewportClip: Sendable, Equatable {
    public var x: Double
    public var y: Double
    public var w: Double
    public var h: Double
    public init(x: Double, y: Double, w: Double, h: Double) {
        self.x = x; self.y = y; self.w = w; self.h = h
    }
}

public struct LamViewportLayout: Sendable, Equatable {
    public var id: String
    public var x: Double
    public var y: Double
    public var w: Double
    public var h: Double
    public var dpr: Double
    public var clip: LamViewportClip?
    public var cornerRadius: Double
    public var overscanCssPx: Double // > 0 during active splitter drags (default 64 CSS px); 0 when idle
    public var visible: Bool
    public var zIndex: Int

    public init(
        id: String,
        x: Double = 0,
        y: Double = 0,
        w: Double = 0,
        h: Double = 0,
        dpr: Double = 2.0,
        clip: LamViewportClip? = nil,
        cornerRadius: Double = 0,
        overscanCssPx: Double = 0,
        visible: Bool = false,
        zIndex: Int = 0
    ) {
        self.id = id
        self.x = x; self.y = y; self.w = w; self.h = h
        self.dpr = max(1.0, dpr)
        self.clip = clip
        self.cornerRadius = max(0, cornerRadius)
        self.overscanCssPx = max(0, overscanCssPx)
        self.visible = visible
        self.zIndex = zIndex
    }
}

public struct LamViewportQuality: Sendable {
    public var interactiveScale: Double // initial scale while interactive (default 0.75)
    public var minInteractiveScale: Double
    public var maxInteractiveScale: Double
    public var idleSamples: Int // total progressive R2 samples when idle (default 8)
    public var budgetMs: Double // GPU frame budget for adaptive scaling (default 12ms @ 60Hz, 7ms @ 120Hz)
    public var adaptiveScale: Bool
    public var jitterTable: [(Float, Float)]? // optional custom jitter sequence (e.g. for exact parity testing)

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
    public var fovPath: String? // optional path to tanHalfFov scaled during symmetric overscan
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
    public var buffers: [String: String] // input param name -> LamBuffer ID
    public var params: [String: Any]     // input value params (structs/scalars)
    public var dims: [String: Int32]     // optional explicit non-pixel dims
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

public struct LamFrameStats: Sendable {
    public let didDispatchAny: Bool
    public let viewportsRendered: Int
    public let viewportsComposited: Int
    public let gpuMs: Double
    public let faultBits: UInt32
}

// MARK: - LamPresent.metal (Progressive R2 SSAA + ACES Narkowicz + sRGB + Rounded-Rect Composite)

private let lamPresentMSLSource = """
#include <metal_stdlib>
using namespace metal;

struct PresentAccumCfg {
    uint  width;
    uint  height;
    uint  sampleIndex; // 0 = reset accum, >0 = running mean
    uint  toneMapMode; // 0 = none (clamp display), 1 = aces-narkowicz + sRGB, 2 = linear -> sRGB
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

static inline float3 tonemap_display(float3 lin, uint mode, float exposure) {
    if (mode == 1u) {
        return float3(
            lin_to_srgb(aces_narkowicz(lin.r, exposure)),
            lin_to_srgb(aces_narkowicz(lin.g, exposure)),
            lin_to_srgb(aces_narkowicz(lin.b, exposure))
        );
    }
    if (mode == 2u) {
        return float3(
            lin_to_srgb(lin.r),
            lin_to_srgb(lin.g),
            lin_to_srgb(lin.b)
        );
    }
    return clamp(lin, 0.0f, 1.0f);
}

kernel void lam_present_accum_rgb32f(
    device const float* rawRGB [[buffer(0)]],
    constant PresentAccumCfg& cfg [[buffer(1)]],
    texture2d<float, access::read_write> accumTex [[texture(0)]],
    texture2d<float, access::write> displayTex [[texture(1)]],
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
    float3 outRGB = tonemap_display(accum, cfg.toneMapMode, cfg.exposure);
    displayTex.write(float4(outRGB, 1.0f), gid);
}

kernel void lam_present_accum_rgba32f(
    device const float* rawRGBA [[buffer(0)]],
    constant PresentAccumCfg& cfg [[buffer(1)]],
    texture2d<float, access::read_write> accumTex [[texture(0)]],
    texture2d<float, access::write> displayTex [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= cfg.width || gid.y >= cfg.height) return;
    uint idx = (gid.y * cfg.width + gid.x) * 4u;
    float4 sampleCol = float4(rawRGBA[idx], rawRGBA[idx + 1u], rawRGBA[idx + 2u], rawRGBA[idx + 3u]);
    float4 accum;
    if (cfg.sampleIndex == 0u) {
        accum = sampleCol;
    } else {
        float4 prev = accumTex.read(gid);
        float w = 1.0f / float(cfg.sampleIndex + 1u);
        accum = mix(prev, sampleCol, w);
    }
    accumTex.write(accum, gid);
    float3 outRGB = tonemap_display(accum.rgb, cfg.toneMapMode, cfg.exposure);
    displayTex.write(float4(outRGB, clamp(accum.a, 0.0f, 1.0f)), gid);
}

struct CompositeUniforms {
    float4 innerRectPx;   // x, y, w, h of CSS panel in drawable physical pixels (top-left origin)
    float4 renderRectPx;  // x - pad, y - pad, w + 2*pad, h + 2*pad in drawable physical pixels
    float  cornerRadiusPx;
    float  pad0;
    float  pad1;
    float  pad2;
};

struct QuadOut {
    float4 pos [[position]];
};

vertex QuadOut lam_composite_vs(uint vid [[vertex_id]]) {
    float2 p[3] = { float2(-1.0f, -1.0f), float2(3.0f, -1.0f), float2(-1.0f, 3.0f) };
    QuadOut o;
    o.pos = float4(p[vid], 0.0f, 1.0f);
    return o;
}

static inline float sd_rounded_box(float2 p, float2 halfExt, float r) {
    float2 q = abs(p) - halfExt + r;
    return min(max(q.x, q.y), 0.0f) + length(max(q, 0.0f)) - r;
}

fragment float4 lam_composite_fs(
    QuadOut in [[stage_in]],
    constant CompositeUniforms& u [[buffer(0)]],
    texture2d<float, access::sample> displayTex [[texture(0)]]
) {
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 px = in.pos.xy; // top-left physical pixels
    float2 uv = (px - u.renderRectPx.xy) / max(u.renderRectPx.zw, float2(1.0f));
    if (uv.x < 0.0f || uv.y < 0.0f || uv.x > 1.0f || uv.y > 1.0f) {
        discard_fragment();
    }
    float4 col = displayTex.sample(s, uv);
    if (u.cornerRadiusPx > 0.5f) {
        float2 center = u.innerRectPx.xy + 0.5f * u.innerRectPx.zw;
        float2 halfExt = 0.5f * u.innerRectPx.zw;
        float r = min(u.cornerRadiusPx, min(halfExt.x, halfExt.y));
        float d = sd_rounded_box(px - center, halfExt, r);
        float mask = clamp(0.5f - d, 0.0f, 1.0f);
        if (mask <= 0.001f) discard_fragment();
        col.a *= mask;
    }
    return col;
}
"""

// MARK: - Snapshot Store

public final class LamSnapshotStore: @unchecked Sendable {
    private let lock = NSLock()
    private var items: [String: (mime: String, data: Data)] = [:]
    private var order: [String] = [] // FIFO insertion order for deterministic oldest-first eviction

    public init() {}

    public func put(mime: String, data: Data) -> String {
        let token = "snap_" + UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased()
        lock.lock()
        items[token] = (mime, data)
        order.append(token)
        // Bound memory by keeping at most 16 recent snapshots (FIFO eviction)
        while order.count > 16 {
            let oldest = order.removeFirst()
            items.removeValue(forKey: oldest)
        }
        lock.unlock()
        return token
    }

    public func get(token: String) -> (mime: String, data: Data)? {
        lock.lock()
        defer { lock.unlock() }
        return items[token]
    }
}

// MARK: - Single-Layer Metal Underlay Compositor

public final class LamCompositor: @unchecked Sendable {
    private static let maxInFlightFrames = 2
    private static let maxSnapshotDim = 8192

    private final class FrameSlot {
        var hostSlab: MTLBuffer
        let faultBuf: MTLBuffer
        // Keyed by bundle name so `--watch` reloads evict stale bundles & GPU scratch pools cleanly
        var scratchByBundle: [String: LamScratchContext] = [:]

        init(device: MTLDevice) throws {
            guard let hs = device.makeBuffer(length: 256 * 1024, options: .storageModeShared),
                  let fb = device.makeBuffer(length: 4, options: .storageModeShared) else {
                throw LamHostError.metalFailure("Failed to allocate compositor slot slab/fault buffers")
            }
            self.hostSlab = hs
            self.faultBuf = fb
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

    private final class ViewportState {
        let id: String
        var layout: LamViewportLayout
        var binding: LamViewportBinding?
        var interactive: Bool = false
        var currentScale: Double = 0.75
        var sampleCount: Int = 0
        var lastRenderW: Int = 0
        var lastRenderH: Int = 0
        var lastOverscanPadPx: Int = 0
        var lastBufferVersions: [String: UInt64] = [:]
        var needsRender: Bool = false

        // Per-viewport GPU resources
        var rawOutBuf: MTLBuffer?
        var accumTex: MTLTexture?
        var displayTex: MTLTexture?

        init(id: String) {
            self.id = id
            self.layout = LamViewportLayout(id: id)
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
    public let snapshots: LamSnapshotStore

    private let accumRGBPSO: MTLComputePipelineState
    private let accumRGBAPSO: MTLComputePipelineState
    private let compositePSO: MTLRenderPipelineState

    // Dedicated off-main-thread Metal compositor & snapshot queues (never stall @MainActor RPCs!)
    private let compositorQueue = DispatchQueue(label: "lam.compositor", qos: .userInteractive)
    private let snapshotQueue = DispatchQueue(label: "lam.compositor.snapshot", qos: .userInitiated)
    private let inFlightSemaphore = DispatchSemaphore(value: LamCompositor.maxInFlightFrames)

    private let lock = NSLock()
    private var viewports: [String: ViewportState] = [:]
    private var clearColor = MTLClearColor(red: 0.08, green: 0.09, blue: 0.11, alpha: 1.0)
    private var needsComposite: Bool = true
    private var emaGpuMs: Double = 0
    private let frameSlots: [FrameSlot]
    private var nextSlotIndex: Int = 0
    public private(set) var totalViewportDispatches: Int = 0

    // R2 quasi-random subpixel jitter constants (Roberts 2018, plastic constant g = 1.324717957244746)
    private static let r2A1: Double = 0.7548776662466927
    private static let r2A2: Double = 0.5698402909980532

    public init(
        device: MTLDevice,
        commandQueue: MTLCommandQueue,
        loader: LamPluginLoader,
        buffers: LamBufferTable,
        snapshots: LamSnapshotStore = LamSnapshotStore()
    ) throws {
        self.device = device
        self.commandQueue = commandQueue
        self.loader = loader
        self.buffers = buffers
        self.snapshots = snapshots

        let opts = MTLCompileOptions()
        opts.languageVersion = .version3_0
        let lib = try device.makeLibrary(source: lamPresentMSLSource, options: opts)
        guard let fnRGB = lib.makeFunction(name: "lam_present_accum_rgb32f"),
              let fnRGBA = lib.makeFunction(name: "lam_present_accum_rgba32f"),
              let fnVS = lib.makeFunction(name: "lam_composite_vs"),
              let fnFS = lib.makeFunction(name: "lam_composite_fs") else {
            throw LamHostError.metalFailure("Failed to load LamPresent.metal functions")
        }
        self.accumRGBPSO = try device.makeComputePipelineState(function: fnRGB)
        self.accumRGBAPSO = try device.makeComputePipelineState(function: fnRGBA)

        let rpd = MTLRenderPipelineDescriptor()
        rpd.vertexFunction = fnVS
        rpd.fragmentFunction = fnFS
        rpd.colorAttachments[0].pixelFormat = .bgra8Unorm
        rpd.colorAttachments[0].isBlendingEnabled = true
        rpd.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
        rpd.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
        rpd.colorAttachments[0].sourceAlphaBlendFactor = .one
        rpd.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
        self.compositePSO = try device.makeRenderPipelineState(descriptor: rpd)

        var slots: [FrameSlot] = []
        slots.reserveCapacity(Self.maxInFlightFrames)
        for _ in 0..<Self.maxInFlightFrames {
            slots.append(try FrameSlot(device: device))
        }
        self.frameSlots = slots
    }

    /// Lightweight offscreen compositor initializer for `snapshot()` that reuses already-compiled
    /// `LamPresent.metal` PSOs and inherits `clearColor`, with its own isolated `FrameSlot` / scratch.
    private init(sharingPipelinesFrom parent: LamCompositor, clearColor: MTLClearColor) throws {
        self.device = parent.device
        self.commandQueue = parent.commandQueue
        self.loader = parent.loader
        self.buffers = parent.buffers
        self.snapshots = parent.snapshots
        self.accumRGBPSO = parent.accumRGBPSO
        self.accumRGBAPSO = parent.accumRGBAPSO
        self.compositePSO = parent.compositePSO
        self.clearColor = clearColor
        self.frameSlots = [try FrameSlot(device: parent.device)]
    }

    // MARK: - Viewport Management API

    public func setClearColor(r: Double, g: Double, b: Double, a: Double = 1.0) {
        lock.lock()
        clearColor = MTLClearColor(red: r, green: g, blue: b, alpha: a)
        needsComposite = true
        lock.unlock()
    }

    public func markNeedsComposite() {
        lock.lock()
        needsComposite = true
        lock.unlock()
    }

    public func createViewport(id: String) {
        lock.lock()
        if viewports[id] == nil {
            viewports[id] = ViewportState(id: id)
        }
        needsComposite = true
        lock.unlock()
    }

    public func disposeViewport(id: String) {
        lock.lock()
        viewports.removeValue(forKey: id)
        needsComposite = true
        lock.unlock()
    }

    public func setLayouts(_ layouts: [LamViewportLayout]) {
        lock.lock()
        for l in layouts {
            let vp = viewports[l.id] ?? {
                let v = ViewportState(id: l.id)
                viewports[l.id] = v
                return v
            }()
            if vp.layout != l {
                let sizeChanged = abs(vp.layout.w - l.w) > 0.25 || abs(vp.layout.h - l.h) > 0.25 || abs(vp.layout.dpr - l.dpr) > 0.01
                let overscanChanged = abs(vp.layout.overscanCssPx - l.overscanCssPx) > 0.5
                vp.layout = l
                if sizeChanged || overscanChanged {
                    vp.resetAccumulation()
                }
                needsComposite = true
            }
        }
        lock.unlock()
    }

    public func bind(id: String, binding: LamViewportBinding) throws {
        // Validate bundle & kernel exist immediately
        guard let b = loader.bundle(named: binding.bundle) else {
            throw LamHostError.notFound("Bundle '\(binding.bundle)' not loaded")
        }
        let km = b.manifest.kernels[binding.kernel] ?? b.manifest.kernels.values.first(where: { $0.selector == binding.kernel })
        guard let km = km else {
            throw LamHostError.notFound("Kernel '\(binding.kernel)' not found in bundle '\(binding.bundle)'")
        }
        if binding.renderOverride == nil && km.render == nil {
            throw LamHostError.invalidRequest("Kernel '\(km.selector)' has no @render metadata and no renderOverride was provided")
        }

        lock.lock()
        let vp = viewports[id] ?? {
            let v = ViewportState(id: id)
            viewports[id] = v
            return v
        }()
        vp.binding = binding
        vp.currentScale = binding.quality.interactiveScale
        vp.resetAccumulation()
        needsComposite = true
        lock.unlock()
    }

    public func update(id: String, params: [String: Any]? = nil, buffers: [String: String]? = nil, interactive: Bool? = nil) throws {
        lock.lock()
        defer { lock.unlock() }
        guard let vp = viewports[id] else {
            throw LamHostError.notFound("Viewport '\(id)' not found")
        }
        var changed = false
        if let p = params, var b = vp.binding {
            for (k, v) in p { b.params[k] = v }
            vp.binding = b
            changed = true
        }
        if let bufs = buffers, var b = vp.binding {
            for (k, v) in bufs { b.buffers[k] = v }
            vp.binding = b
            changed = true
        }
        if let inter = interactive, inter != vp.interactive {
            vp.interactive = inter
            // Transitioning interactive -> idle switches resolution to 1.0x and resets accumulation
            changed = true
        }
        if changed {
            vp.resetAccumulation()
            needsComposite = true
        }
    }

    public func invalidate(id: String) {
        lock.lock()
        if let vp = viewports[id] {
            vp.resetAccumulation()
            needsComposite = true
        }
        lock.unlock()
    }

    public func viewportStateSummary(id: String) -> (sampleCount: Int, renderW: Int, renderH: Int, scale: Double)? {
        lock.lock()
        defer { lock.unlock() }
        guard let vp = viewports[id] else { return nil }
        return (vp.sampleCount, vp.lastRenderW, vp.lastRenderH, vp.currentScale)
    }

    // MARK: - Demand-Driven Tick (runs on compositorQueue off @MainActor!)

    public func hasPendingWork() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        if needsComposite { return true }
        for vp in viewports.values {
            guard vp.layout.visible, vp.layout.w >= 1, vp.layout.h >= 1, let b = vp.binding else { continue }
            if vp.needsRender { return true }
            if !vp.interactive && vp.sampleCount < b.quality.idleSamples { return true }
            // Check if any bound buffer version changed (e.g. mutated by a solver)
            for (_, bid) in b.buffers {
                if let info = try? buffers.info(id: bid), vp.lastBufferVersions[bid] != info.version {
                    return true
                }
            }
        }
        return false
    }

    private struct UncheckedLayerBox: @unchecked Sendable {
        let layer: CAMetalLayer
    }

    /// Called by `CADisplayLink` on `@MainActor`. Immediately returns if idle (0% GPU) or if 2 frames are already in flight;
    /// otherwise encodes and presents on the dedicated off-main-thread `compositorQueue`.
    public func tick(layer: CAMetalLayer) {
        guard hasPendingWork() else { return }
        guard inFlightSemaphore.wait(timeout: .now()) == .success else { return }
        let drawableScale = Double(layer.contentsScale)
        let layerBox = UncheckedLayerBox(layer: layer)
        let sem = inFlightSemaphore
        compositorQueue.async { [weak self] in
            guard let self = self else {
                sem.signal()
                return
            }
            guard let drawable = layerBox.layer.nextDrawable() else {
                sem.signal()
                return
            }
            do {
                _ = try self.renderFrameInternal(into: drawable.texture, drawableScale: drawableScale, presentDrawable: drawable) {
                    sem.signal()
                }
            } catch {
                sem.signal()
            }
        }
    }

    /// Synchronous offscreen render frame (used by unit tests and verification harnesses without WindowServer).
    @discardableResult
    public func renderFrame(into targetTexture: MTLTexture, drawableScale: Double = 2.0) throws -> LamFrameStats {
        try renderFrameInternal(into: targetTexture, drawableScale: drawableScale, presentDrawable: nil, onComplete: nil)
    }

    // MARK: - Core Frame Renderer

    private func renderFrameInternal(
        into targetTex: MTLTexture,
        drawableScale: Double,
        presentDrawable: CAMetalDrawable?,
        onComplete: (@Sendable () -> Void)?
    ) throws -> LamFrameStats {
        lock.lock()
        let clear = clearColor
        let sortedVPs = viewports.values.sorted {
            if $0.layout.zIndex != $1.layout.zIndex { return $0.layout.zIndex < $1.layout.zIndex }
            return $0.id < $1.id
        }
        let forceComposite = needsComposite
        needsComposite = false
        lock.unlock()

        // Identify which viewports need a kernel render pass on this tick
        struct RenderJob {
            let vp: ViewportState
            let binding: LamViewportBinding
            let bundle: LamLoadedBundle
            let meta: LamManifestKernel
            let rcfg: LamViewportRenderConfig
            let renderW: Int
            let renderH: Int
            let innerW: Int
            let innerH: Int
            let padPx: Int
            let sampleIdx: Int
            let jx: Float
            let jy: Float
        }

        var jobs: [RenderJob] = []
        for vp in sortedVPs {
            lock.lock()
            let layout = vp.layout
            let binding = vp.binding
            let interactive = vp.interactive
            let scale = interactive ? vp.currentScale : 1.0
            lock.unlock()

            guard layout.visible, layout.w >= 1, layout.h >= 1, let b = binding else { continue }
            guard let bundle = loader.bundle(named: b.bundle) else { continue }
            guard let meta = bundle.manifest.kernels[b.kernel] ?? bundle.manifest.kernels.values.first(where: { $0.selector == b.kernel }) else { continue }
            guard let rcfg = b.renderOverride ?? meta.render.map({ LamViewportRenderConfig(from: $0, fovPath: Self.inferFovPath(meta: meta, structs: bundle.manifest.structs)) }) else { continue }

            // Check if any bound buffer mutated since last frame
            var bufVersionChanged = false
            var currentVersions: [String: UInt64] = [:]
            for (_, bid) in b.buffers {
                if let info = try? buffers.info(id: bid) {
                    currentVersions[bid] = info.version
                    if vp.lastBufferVersions[bid] != info.version {
                        bufVersionChanged = true
                    }
                }
            }

            let innerW = max(1, Int(round(layout.w * layout.dpr * scale)))
            let innerH = max(1, Int(round(layout.h * layout.dpr * scale)))
            let padPx = interactive || layout.overscanCssPx > 0 ? Int(round(layout.overscanCssPx * layout.dpr * scale)) : 0
            let renderW = innerW + 2 * padPx
            let renderH = innerH + 2 * padPx

            lock.lock()
            // Scale or dimension change resets accumTex (never mix low-res samples into full-res mean!)
            if bufVersionChanged || renderW != vp.lastRenderW || renderH != vp.lastRenderH || padPx != vp.lastOverscanPadPx {
                vp.sampleCount = 0
                vp.needsRender = true
                vp.lastBufferVersions = currentVersions
            }
            let shouldRender = vp.needsRender || (!interactive && vp.sampleCount < b.quality.idleSamples)
            let sampleIdx = interactive ? 0 : vp.sampleCount
            lock.unlock()

            if shouldRender {
                let (jx, jy) = Self.jitterOffset(sampleIndex: sampleIdx, interactive: interactive, customTable: b.quality.jitterTable)
                jobs.append(RenderJob(
                    vp: vp, binding: b, bundle: bundle, meta: meta, rcfg: rcfg,
                    renderW: renderW, renderH: renderH, innerW: innerW, innerH: innerH,
                    padPx: padPx, sampleIdx: sampleIdx, jx: jx, jy: jy
                ))
            }
        }

        if jobs.isEmpty && !forceComposite {
            onComplete?()
            return LamFrameStats(didDispatchAny: false, viewportsRendered: 0, viewportsComposited: 0, gpuMs: 0, faultBits: 0)
        }

        // Rotate across the ring of in-flight frame slots so Frame N+1 never overwrites Frame N's hostSlab/faultBuf/scratch
        let slot = frameSlots[nextSlotIndex % frameSlots.count]
        nextSlotIndex &+= 1

        guard let cb = commandQueue.makeCommandBuffer() else {
            throw LamHostError.metalFailure("makeCommandBuffer failed in compositor")
        }
        memset(slot.faultBuf.contents(), 0, 4)

        var cbPtr: UnsafeMutableRawPointer? = Unmanaged.passRetained(cb as AnyObject).toOpaque()
        var encPtr: UnsafeMutableRawPointer? = nil
        var slabOff = 0
        var pinnedReaders: [String] = []
        var retainedBundles: [LamLoadedBundle] = []
        var renderedCount = 0

        defer {
            // If an error throws before commit, clean up any remaining encoder/CB and release pinned readers.
            if let ep = encPtr {
                (Unmanaged<AnyObject>.fromOpaque(ep).takeRetainedValue() as! MTLComputeCommandEncoder).endEncoding()
                encPtr = nil
            }
            if let cp = cbPtr {
                _ = Unmanaged<AnyObject>.fromOpaque(cp).takeRetainedValue()
                cbPtr = nil
            }
            if !pinnedReaders.isEmpty {
                for rid in pinnedReaders { buffers.releaseReader(id: rid) }
                pinnedReaders.removeAll()
            }
        }

        for job in jobs {
            let needHost = max(16, job.meta.hostBytes)
            if slabOff + needHost > slot.hostSlab.length {
                guard let fresh = device.makeBuffer(length: max(slabOff + needHost, slot.hostSlab.length * 2), options: .storageModeShared) else {
                    continue
                }
                slot.hostSlab = fresh
            }
            let myOff = slabOff
            slabOff += (needHost + 15) & ~15

            // Validate pixel count & raw output buffer size without integer overflow
            let isRGBA = job.rcfg.format == "rgba32f"
            let pixStride = isRGBA ? 16 : 12
            let (pixCount, pixOv) = job.renderW.multipliedReportingOverflow(by: job.renderH)
            guard !pixOv, pixCount > 0, pixCount <= Int(Int32.max) else { continue }
            let (rawCalc, rawOv) = pixCount.multipliedReportingOverflow(by: pixStride)
            guard !rawOv else { continue }
            let rawBytes = max(16, rawCalc)

            if job.vp.rawOutBuf == nil || job.vp.rawOutBuf!.length < rawBytes {
                job.vp.rawOutBuf = device.makeBuffer(length: rawBytes, options: .storageModePrivate)
            }
            if job.vp.accumTex == nil || job.vp.accumTex!.width != job.renderW || job.vp.accumTex!.height != job.renderH {
                let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Float, width: job.renderW, height: job.renderH, mipmapped: false)
                td.usage = [.shaderRead, .shaderWrite]
                td.storageMode = .private
                job.vp.accumTex = device.makeTexture(descriptor: td)
            }
            if job.vp.displayTex == nil || job.vp.displayTex!.width != job.renderW || job.vp.displayTex!.height != job.renderH {
                let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: job.renderW, height: job.renderH, mipmapped: false)
                td.usage = [.shaderWrite, .shaderRead]
                td.storageMode = .private
                job.vp.displayTex = device.makeTexture(descriptor: td)
            }
            guard let rawOutBuf = job.vp.rawOutBuf,
                  let accumTex = job.vp.accumTex,
                  let displayTex = job.vp.displayTex else {
                continue
            }

            // Patch width, height, jitterX, jitterY, outputLinear, and symmetric-overscan tanHalfFov into params copy
            // (supporting both struct-nested params like `cfg.width` and flattened LayContainer leaf params).
            var flatParamKeys = Set<String>()
            for p in job.meta.inputs where p.kind == "val" {
                flatParamKeys.insert(p.label)
                flatParamKeys.insert(p.jsKey)
                flatParamKeys.insert(p.name)
            }
            var patchedParams = job.binding.params
            Self.setParamValue(&patchedParams, path: job.rcfg.widthPath, value: job.renderW, flatKeys: flatParamKeys)
            Self.setParamValue(&patchedParams, path: job.rcfg.heightPath, value: job.renderH, flatKeys: flatParamKeys)
            if let jxp = job.rcfg.jitterXPath, let jyp = job.rcfg.jitterYPath {
                Self.setParamValue(&patchedParams, path: jxp, value: Double(job.jx), flatKeys: flatParamKeys)
                Self.setParamValue(&patchedParams, path: jyp, value: Double(job.jy), flatKeys: flatParamKeys)
            }
            if let olp = job.rcfg.outputLinearPath {
                Self.setParamValue(&patchedParams, path: olp, value: true, flatKeys: flatParamKeys)
            }
            if job.padPx > 0, let fovPath = job.rcfg.fovPath,
               let baseFov = Self.getParamDouble(patchedParams, path: fovPath, flatKeys: flatParamKeys) {
                let scaledFov = baseFov * (Double(job.renderH) / Double(max(1, job.innerH)))
                Self.setParamValue(&patchedParams, path: fovPath, value: scaledFov, flatKeys: flatParamKeys)
            }

            // Build dims array
            var dimMap = job.binding.dims
            dimMap[job.rcfg.pixelDim] = Int32(pixCount)
            for p in job.meta.inputs where p.kind == "buf" {
                guard let expr = p.dimExpr?.trimmingCharacters(in: .whitespaces),
                      !expr.contains("*"), Int(expr) == nil, dimMap[expr] == nil,
                      let bid = Self.lookupInput(job.binding.buffers, param: p),
                      let info = try? buffers.info(id: bid) else { continue }
                let count = p.metalSize > 0 ? info.byteLength / p.metalSize : info.length
                guard count <= Int(Int32.max) else { continue }
                dimMap[expr] = Int32(count)
            }
            let dimArr = job.meta.dims.map { dimMap[$0] ?? 0 }

            // Pin input buffers (validating byte sizes) & pack value params
            var jobReaders: [String] = []
            var inBufPtrs: [UnsafeRawPointer?] = []
            var inValDatas: [Data] = []
            var ok = true
            for p in job.meta.inputs {
                if p.kind == "buf" {
                    guard let bid = Self.lookupInput(job.binding.buffers, param: p),
                          let (mtlBuf, byteLen, _) = try? buffers.acquireReader(id: bid) else {
                        ok = false; break
                    }
                    jobReaders.append(bid)
                    guard let wantElems = try? LamValueCodec.evalDimExpr(p.dimExpr, dims: dimMap),
                          wantElems >= 0 else {
                        ok = false; break
                    }
                    let (wantBytes, bOv) = wantElems.multipliedReportingOverflow(by: p.metalSize)
                    if bOv || byteLen < wantBytes {
                        ok = false; break
                    }
                    inBufPtrs.append(Unmanaged.passUnretained(mtlBuf as AnyObject).toOpaque())
                } else {
                    let rawVal = Self.lookupInputAny(patchedParams, param: p)
                    guard let packed = try? LamValueCodec.pack(rawVal, typeName: p.type, structs: job.bundle.manifest.structs, backend: .metal) else {
                        ok = false; break
                    }
                    inValDatas.append(packed)
                }
            }
            guard ok,
                  let encodeMetal = job.bundle.descriptor.pointee.encode_metal,
                  let scratchPtr = try? slot.scratch(for: job.bundle) else {
                for rid in jobReaders { buffers.releaseReader(id: rid) }
                continue
            }
            pinnedReaders.append(contentsOf: jobReaders)
            retainedBundles.append(job.bundle)

            var outBufPtrs: [UnsafeMutableRawPointer?] = [Unmanaged.passUnretained(rawOutBuf as AnyObject).toOpaque()]
            let status: Int32 = Self.withPackedValPointers(inValDatas) { inValPtrs in
                dimArr.withUnsafeBufferPointer { dimBP in
                    inBufPtrs.withUnsafeBufferPointer { inBBP in
                        outBufPtrs.withUnsafeMutableBufferPointer { outBBP in
                            job.bundle.psoPointers.withUnsafeBufferPointer { psoBP in
                                encodeMetal(
                                    UInt32(job.meta.index),
                                    Unmanaged.passUnretained(device as AnyObject).toOpaque(),
                                    Unmanaged.passUnretained(commandQueue as AnyObject).toOpaque(),
                                    &cbPtr,
                                    &encPtr,
                                    Unmanaged.passUnretained(slot.hostSlab as AnyObject).toOpaque(),
                                    myOff,
                                    Unmanaged.passUnretained(slot.faultBuf as AnyObject).toOpaque(),
                                    scratchPtr,
                                    psoBP.baseAddress,
                                    dimBP.baseAddress,
                                    inBBP.baseAddress,
                                    inValPtrs,
                                    outBBP.baseAddress,
                                    nil
                                )
                            }
                        }
                    }
                }
            }
            guard status == 0 else { continue }

            // Ensure cbPtr exists (e.g. if a hostSync render kernel committed & cleared _cb) before encoding LamPresent.metal
            if cbPtr == nil {
                guard let nextCB = commandQueue.makeCommandBuffer() else { continue }
                cbPtr = Unmanaged.passRetained(nextCB as AnyObject).toOpaque()
            }
            // Encode LamPresent.metal accumulation + tonemap into displayTex right on the SAME compute encoder!
            let enc: MTLComputeCommandEncoder
            if let ep = encPtr {
                enc = Unmanaged<AnyObject>.fromOpaque(ep).takeUnretainedValue() as! MTLComputeCommandEncoder
            } else {
                guard let cp = cbPtr,
                      let newEnc = (Unmanaged<AnyObject>.fromOpaque(cp).takeUnretainedValue() as! MTLCommandBuffer).makeComputeCommandEncoder() else {
                    continue
                }
                encPtr = Unmanaged.passRetained(newEnc as AnyObject).toOpaque()
                enc = newEnc
            }
            struct PresentAccumCfg {
                var width: UInt32
                var height: UInt32
                var sampleIndex: UInt32
                var toneMapMode: UInt32
                var exposure: Float
            }
            let tmMode: UInt32
            if job.rcfg.toneMapCurve == "aces-narkowicz" {
                tmMode = 1
            } else if job.rcfg.outputLinearPath != nil {
                tmMode = 2 // linear output accumulated in accumTex -> apply sRGB transfer for bgra8Unorm swapchain
            } else {
                tmMode = 0
            }
            var pcfg = PresentAccumCfg(
                width: UInt32(job.renderW),
                height: UInt32(job.renderH),
                sampleIndex: UInt32(job.sampleIdx),
                toneMapMode: tmMode,
                exposure: job.rcfg.toneMapExposure
            )
            enc.setComputePipelineState(isRGBA ? accumRGBAPSO : accumRGBPSO)
            enc.setBuffer(rawOutBuf, offset: 0, index: 0)
            enc.setBytes(&pcfg, length: MemoryLayout<PresentAccumCfg>.size, index: 1)
            enc.setTexture(accumTex, index: 0)
            enc.setTexture(displayTex, index: 1)
            enc.dispatchThreads(MTLSize(width: job.renderW, height: job.renderH, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))

            lock.lock()
            job.vp.lastRenderW = job.renderW
            job.vp.lastRenderH = job.renderH
            job.vp.lastOverscanPadPx = job.padPx
            job.vp.sampleCount = job.vp.interactive ? 1 : (job.sampleIdx + 1)
            job.vp.needsRender = false
            totalViewportDispatches += 1
            lock.unlock()
            renderedCount += 1
        }

        // End compute encoding before starting the single composite render pass
        if let ep = encPtr {
            let enc = Unmanaged<AnyObject>.fromOpaque(ep).takeRetainedValue() as! MTLComputeCommandEncoder
            enc.endEncoding()
            encPtr = nil
        }
        let finalCB: MTLCommandBuffer
        if let cp = cbPtr {
            finalCB = Unmanaged<AnyObject>.fromOpaque(cp).takeRetainedValue() as! MTLCommandBuffer
            cbPtr = nil
        } else {
            guard let freshCB = commandQueue.makeCommandBuffer() else {
                throw LamHostError.metalFailure("makeCommandBuffer failed before composite pass")
            }
            finalCB = freshCB
        }

        // Pass B: Single render pass compositing all visible viewports into targetTex
        let rpd = MTLRenderPassDescriptor()
        rpd.colorAttachments[0].texture = targetTex
        rpd.colorAttachments[0].loadAction = .clear
        rpd.colorAttachments[0].clearColor = clear
        rpd.colorAttachments[0].storeAction = .store

        var compositedCount = 0
        if let renc = finalCB.makeRenderCommandEncoder(descriptor: rpd) {
            renc.setRenderPipelineState(compositePSO)
            let texW = targetTex.width
            let texH = targetTex.height

            struct CompositeUniforms {
                var innerRectPx: SIMD4<Float>
                var renderRectPx: SIMD4<Float>
                var cornerRadiusPx: Float
                var pad0: Float = 0
                var pad1: Float = 0
                var pad2: Float = 0
            }

            for vp in sortedVPs {
                lock.lock()
                let l = vp.layout
                let dispTex = vp.displayTex
                let padCss = l.overscanCssPx
                lock.unlock()

                guard l.visible, l.w >= 1, l.h >= 1, let dispTex = dispTex else { continue }
                let scale = drawableScale
                let ix = l.x * scale
                let iy = l.y * scale
                let iw = l.w * scale
                let ih = l.h * scale
                let padDrawPx = padCss * scale

                // Compute asymmetric scissor from layout.clip (if provided) or panel rect expanded by overscan
                let clipX = (l.clip?.x ?? (l.x - padCss)) * scale
                let clipY = (l.clip?.y ?? (l.y - padCss)) * scale
                let clipW = (l.clip?.w ?? (l.w + 2 * padCss)) * scale
                let clipH = (l.clip?.h ?? (l.h + 2 * padCss)) * scale

                let sx0 = max(0, min(texW, Int(floor(clipX))))
                let sy0 = max(0, min(texH, Int(floor(clipY))))
                let sx1 = max(sx0, min(texW, Int(ceil(clipX + clipW))))
                let sy1 = max(sy0, min(texH, Int(ceil(clipY + clipH))))
                if sx1 <= sx0 || sy1 <= sy0 { continue }

                renc.setScissorRect(MTLScissorRect(x: sx0, y: sy0, width: sx1 - sx0, height: sy1 - sy0))
                // Skip rounded-rect SDF clipping while overscan is active so splitter-drag overscan pixels are preserved
                let effectiveCornerRadiusPx: Float = (padCss > 0) ? 0.0 : Float(l.cornerRadius * scale)
                var u = CompositeUniforms(
                    innerRectPx: SIMD4<Float>(Float(ix), Float(iy), Float(iw), Float(ih)),
                    renderRectPx: SIMD4<Float>(Float(ix - padDrawPx), Float(iy - padDrawPx), Float(iw + 2 * padDrawPx), Float(ih + 2 * padDrawPx)),
                    cornerRadiusPx: effectiveCornerRadiusPx
                )
                renc.setFragmentBytes(&u, length: MemoryLayout<CompositeUniforms>.size, index: 0)
                renc.setFragmentTexture(dispTex, index: 0)
                renc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
                compositedCount += 1
            }
            renc.endEncoding()
        }

        let readersToRelease = pinnedReaders
        pinnedReaders.removeAll()
        let bundlesToRetain = retainedBundles

        if let drawable = presentDrawable {
            let anyInteractive = jobs.contains { $0.vp.interactive }
            finalCB.addCompletedHandler { [weak self] completedCB in
                _ = bundlesToRetain // keep hot-reloaded bundles alive until GPU finishes
                for rid in readersToRelease { self?.buffers.releaseReader(id: rid) }
                if let self = self, anyInteractive, completedCB.gpuEndTime > completedCB.gpuStartTime {
                    let ms = (completedCB.gpuEndTime - completedCB.gpuStartTime) * 1000.0
                    self.adaptInteractiveScale(measuredGpuMs: ms)
                }
                onComplete?()
            }
            finalCB.present(drawable)
            finalCB.commit()
            return LamFrameStats(didDispatchAny: true, viewportsRendered: renderedCount, viewportsComposited: compositedCount, gpuMs: 0, faultBits: 0)
        } else {
            finalCB.commit()
            finalCB.waitUntilCompleted()
            _ = bundlesToRetain
            for rid in readersToRelease { buffers.releaseReader(id: rid) }
            let gpuMs = (finalCB.gpuEndTime > finalCB.gpuStartTime) ? (finalCB.gpuEndTime - finalCB.gpuStartTime) * 1000.0 : 0
            let flt = slot.faultBuf.contents().load(as: UInt32.self)
            if jobs.contains(where: { $0.vp.interactive }) {
                adaptInteractiveScale(measuredGpuMs: gpuMs)
            }
            onComplete?()
            return LamFrameStats(didDispatchAny: true, viewportsRendered: renderedCount, viewportsComposited: compositedCount, gpuMs: gpuMs, faultBits: flt)
        }
    }

    private func adaptInteractiveScale(measuredGpuMs: Double) {
        lock.lock()
        defer { lock.unlock() }
        emaGpuMs = (emaGpuMs <= 0) ? measuredGpuMs : (0.7 * emaGpuMs + 0.3 * measuredGpuMs)
        for vp in viewports.values where vp.interactive {
            guard let q = vp.binding?.quality, q.adaptiveScale else { continue }
            if emaGpuMs > q.budgetMs * 1.10 {
                let ratio = sqrt(q.budgetMs / max(emaGpuMs, 0.1))
                vp.currentScale = max(q.minInteractiveScale, vp.currentScale * max(0.85, ratio))
            } else if emaGpuMs < q.budgetMs * 0.70 {
                vp.currentScale = min(q.maxInteractiveScale, vp.currentScale * 1.05)
            }
        }
    }

    // MARK: - Offscreen Snapshot (PNG / RGBA8)

    /// Asynchronous off-main-thread snapshot (used by `LamRPCBridge` so GPU rendering + PNG encoding never block `@MainActor`).
    public func snapshotAsync(id: String, width: Int? = nil, height: Int? = nil, ssaa: Int = 4, format: String = "png") async throws -> (token: String, width: Int, height: Int, byteLength: Int) {
        try await withCheckedThrowingContinuation { cont in
            snapshotQueue.async {
                do {
                    let res = try self.snapshot(id: id, width: width, height: height, ssaa: ssaa, format: format)
                    cont.resume(returning: res)
                } catch {
                    cont.resume(throwing: error)
                }
            }
        }
    }

    public func snapshot(id: String, width: Int? = nil, height: Int? = nil, ssaa: Int = 4, format: String = "png") throws -> (token: String, width: Int, height: Int, byteLength: Int) {
        lock.lock()
        guard let vp = viewports[id], let binding = vp.binding else {
            lock.unlock()
            throw LamHostError.notFound("Viewport '\(id)' not found or unbound")
        }
        let w = width ?? Int(round(vp.layout.w * vp.layout.dpr))
        let h = height ?? Int(round(vp.layout.h * vp.layout.dpr))
        let currentClear = clearColor
        lock.unlock()

        guard w >= 1 && w <= Self.maxSnapshotDim && h >= 1 && h <= Self.maxSnapshotDim else {
            throw LamHostError.invalidRequest("Snapshot dimensions \(w)x\(h) out of allowed range [1..\(Self.maxSnapshotDim)]")
        }
        guard ssaa >= 1 && ssaa <= 64 else {
            throw LamHostError.invalidRequest("Snapshot ssaa \(ssaa) out of allowed range [1..64]")
        }

        // Create temporary offscreen compositor target reusing compiled PSOs + clearColor with isolated scratch
        let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: w, height: h, mipmapped: false)
        td.usage = [.renderTarget, .shaderRead]
        td.storageMode = .shared
        guard let targetTex = device.makeTexture(descriptor: td) else {
            throw LamHostError.metalFailure("Failed to allocate snapshot texture")
        }

        let snapComp = try LamCompositor(sharingPipelinesFrom: self, clearColor: currentClear)
        var snapBinding = binding
        snapBinding.quality.idleSamples = ssaa
        snapBinding.quality.adaptiveScale = false
        snapComp.createViewport(id: "snap")
        snapComp.setLayouts([LamViewportLayout(id: "snap", x: 0, y: 0, w: Double(w), h: Double(h), dpr: 1.0, visible: true)])
        try snapComp.bind(id: "snap", binding: snapBinding)
        for _ in 0..<ssaa {
            _ = try snapComp.renderFrame(into: targetTex, drawableScale: 1.0)
        }

        // Read BGRA8 pixels -> RGBA8
        let rowBytes = w * 4
        var bgra = [UInt8](repeating: 0, count: h * rowBytes)
        targetTex.getBytes(&bgra, bytesPerRow: rowBytes, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
        var rgba = [UInt8](repeating: 0, count: h * rowBytes)
        for i in stride(from: 0, to: bgra.count, by: 4) {
            rgba[i + 0] = bgra[i + 2]
            rgba[i + 1] = bgra[i + 1]
            rgba[i + 2] = bgra[i + 0]
            rgba[i + 3] = bgra[i + 3]
        }

        if format.lowercased() == "rgba8" {
            let data = Data(rgba)
            let tok = snapshots.put(mime: "application/octet-stream", data: data)
            return (tok, w, h, data.count)
        }

        // Encode PNG via NSBitmapImageRep (zero external deps)
        guard let rep = NSBitmapImageRep(
            bitmapDataPlanes: nil,
            pixelsWide: w,
            pixelsHigh: h,
            bitsPerSample: 8,
            samplesPerPixel: 4,
            hasAlpha: true,
            isPlanar: false,
            colorSpaceName: .deviceRGB,
            bytesPerRow: rowBytes,
            bitsPerPixel: 32
        ) else {
            throw LamHostError.metalFailure("Failed to allocate NSBitmapImageRep for \(w)x\(h) PNG")
        }
        if let dst = rep.bitmapData {
            _ = rgba.withUnsafeBytes { src in memcpy(dst, src.baseAddress!, rgba.count) }
        }
        guard let pngData = rep.representation(using: .png, properties: [:]) else {
            throw LamHostError.metalFailure("PNG encoding failed")
        }
        let tok = snapshots.put(mime: "image/png", data: pngData)
        return (tok, w, h, pngData.count)
    }

    // MARK: - Helpers

    private static func jitterOffset(sampleIndex: Int, interactive: Bool, customTable: [(Float, Float)]?) -> (Float, Float) {
        if let tbl = customTable, !tbl.isEmpty {
            return tbl[sampleIndex % tbl.count]
        }
        if interactive || sampleIndex == 0 {
            return (0.5, 0.5)
        }
        let k = Double(sampleIndex)
        let jx = (0.5 + r2A1 * k).truncatingRemainder(dividingBy: 1.0)
        let jy = (0.5 + r2A2 * k).truncatingRemainder(dividingBy: 1.0)
        return (Float(jx), Float(jy))
    }

    private static func inferFovPath(meta: LamManifestKernel, structs: [String: LamManifestStruct]) -> String? {
        // 1. Check any flattened LayContainer leaf param ending in `.tanHalfFov`
        for p in meta.inputs where p.kind == "val" {
            if p.label.hasSuffix(".tanHalfFov") {
                return p.label
            }
        }
        // 2. Check struct input params whose manifest struct declares a `tanHalfFov` field (preferring the @render widthPath root)
        let preferredRoot = meta.render?.widthPath.split(separator: ".").first.map(String.init)
        var fallback: String? = nil
        for p in meta.inputs where p.kind == "val" {
            if let st = structs[p.type], let fields = st.fields, fields.contains(where: { $0.name == "tanHalfFov" }) {
                let candidate = "\(p.label).tanHalfFov"
                if p.label == preferredRoot { return candidate }
                if fallback == nil { fallback = candidate }
            }
        }
        return fallback
    }

    private static func lookupInput(_ map: [String: String], param: LamManifestParam) -> String? {
        if let v = map[param.jsKey] { return v }
        if let v = map[param.label] { return v }
        if let v = map[param.name] { return v }
        let cleanLabel = param.label.replacingOccurrences(of: ".", with: "_")
        if let v = map[cleanLabel] { return v }
        if param.name.hasPrefix("in_"), let v = map[String(param.name.dropFirst(3))] { return v }
        return nil
    }

    private static func lookupInputAny(_ map: [String: Any], param: LamManifestParam) -> Any? {
        if let v = map[param.jsKey] { return v }
        if let v = map[param.label] { return v }
        if let v = map[param.name] { return v }
        let cleanLabel = param.label.replacingOccurrences(of: ".", with: "_")
        if let v = map[cleanLabel] { return v }
        if param.name.hasPrefix("in_"), let v = map[String(param.name.dropFirst(3))] { return v }
        // Support nested dictionary lookup for flattened LayContainer leaf params (e.g. `cfg.width` -> map["cfg"]["width"])
        if param.label.contains(".") {
            if let nested = getNestedAny(map, path: param.label) { return nested }
        }
        return nil
    }

    private static func setParamValue(_ root: inout [String: Any], path: String, value: Any, flatKeys: Set<String>) {
        let underscored = path.replacingOccurrences(of: ".", with: "_")
        if flatKeys.contains(path) {
            root[path] = value
        }
        if flatKeys.contains(underscored) {
            root[underscored] = value
        }
        setNestedValue(&root, path: path, value: value)
    }

    private static func getParamDouble(_ root: [String: Any], path: String, flatKeys: Set<String>) -> Double? {
        let underscored = path.replacingOccurrences(of: ".", with: "_")
        if let v = root[path] { return toDouble(v) }
        if let v = root[underscored] { return toDouble(v) }
        return getNestedDouble(root, path: path)
    }

    private static func toDouble(_ v: Any) -> Double? {
        if let n = v as? NSNumber { return n.doubleValue }
        if let d = v as? Double { return d }
        if let f = v as? Float { return Double(f) }
        return nil
    }

    private static func getNestedAny(_ root: [String: Any], path: String) -> Any? {
        let segs = path.split(separator: ".").map(String.init)
        var cur: Any? = root
        for k in segs {
            guard let d = cur as? [String: Any] else { return nil }
            cur = d[k]
        }
        return cur
    }

    private static func setNestedValue(_ root: inout [String: Any], path: String, value: Any) {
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

    private static func getNestedDouble(_ root: [String: Any], path: String) -> Double? {
        guard let v = getNestedAny(root, path: path) else { return nil }
        return toDouble(v)
    }

    private static func withPackedValPointers<R>(_ datas: [Data], _ body: (UnsafePointer<UnsafeRawPointer?>?) -> R) -> R {
        if datas.isEmpty { return body(nil) }
        var ptrs = [UnsafeRawPointer?](repeating: nil, count: datas.count)
        func recurse(_ i: Int) -> R {
            if i == datas.count {
                return ptrs.withUnsafeBufferPointer { body($0.baseAddress) }
            }
            return datas[i].withUnsafeBytes { raw in
                ptrs[i] = raw.baseAddress
                return recurse(i + 1)
            }
        }
        return recurse(0)
    }
}

// MARK: - Single Full-Window CAMetalLayer Underlay NSView

@MainActor
public final class LamMetalHostView: NSView {
    public let metalLayer: CAMetalLayer
    public let compositor: LamCompositor
    private var displayLink: CADisplayLink?

    public init(frame: NSRect, compositor: LamCompositor) {
        self.compositor = compositor
        self.metalLayer = CAMetalLayer()
        super.init(frame: frame)
        wantsLayer = true
        metalLayer.device = compositor.device
        metalLayer.pixelFormat = .bgra8Unorm
        metalLayer.framebufferOnly = true
        metalLayer.displaySyncEnabled = true
        metalLayer.isOpaque = true
        layer = metalLayer
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) not supported") }

    public override func layout() {
        super.layout()
        let scale = window?.backingScaleFactor ?? 2.0
        metalLayer.frame = bounds
        metalLayer.contentsScale = scale
        let newSize = CGSize(
            width: max(1, bounds.width * scale),
            height: max(1, bounds.height * scale)
        )
        if metalLayer.drawableSize != newSize {
            metalLayer.drawableSize = newSize
            compositor.markNeedsComposite()
        }
    }

    public func startDisplayLink() {
        guard displayLink == nil else { return }
        let dl = self.displayLink(target: self, selector: #selector(onTick(_:)))
        dl.add(to: .main, forMode: .common)
        self.displayLink = dl
    }

    public func stopDisplayLink() {
        displayLink?.invalidate()
        displayLink = nil
    }

    @objc private func onTick(_ sender: CADisplayLink) {
        compositor.tick(layer: metalLayer)
    }
}
