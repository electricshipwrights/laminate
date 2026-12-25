import Foundation
import LamHostKit
import Metal

/// Standard MSL prelude auto-prepended to agent-injected shaders unless `raw == true`
/// or the source already declares `struct LamPaneFrame`.
public let lamStageShaderPrelude = """
#include <metal_stdlib>
using namespace metal;

struct LamPaneFrame {
    float4 eye;         // xyz = eye, w = distance
    float4 lookAt;      // xyz = target, w = tanHalfFov
    float4 fwd;         // xyz = forward unit vec, w = aspect (width/height)
    float4 right;       // xyz = right unit vec, w = time (seconds)
    float4 up;          // xyz = camUp unit vec, w = 0
    uint4  dims;        // x = width, y = height, z = frame, w = sampleIndex
    float4 jitterMouse; // xy = subpixel jitter [0,1], zw = mouseNdc [-1,1]
};

static inline float3 lam_ray_dir(constant LamPaneFrame& f, uint2 gid) {
    float w = max(1.0f, float(f.dims.x));
    float h = max(1.0f, float(f.dims.y));
    float ndcX = (2.0f * ((float(gid.x) + f.jitterMouse.x) / w) - 1.0f) * f.fwd.w * f.lookAt.w;
    float ndcY = (1.0f - 2.0f * ((float(gid.y) + f.jitterMouse.y) / h)) * f.lookAt.w;
    return normalize(f.fwd.xyz + f.right.xyz * ndcX + f.up.xyz * ndcY);
}

static inline float3 lam_viridis(float t) {
    t = clamp(t, 0.0f, 1.0f);
    const float3 c0 = float3(0.267f, 0.004f, 0.329f);
    const float3 c1 = float3(0.229f, 0.322f, 0.545f);
    const float3 c2 = float3(0.127f, 0.566f, 0.550f);
    const float3 c3 = float3(0.369f, 0.789f, 0.383f);
    const float3 c4 = float3(0.993f, 0.906f, 0.144f);
    float x = t * 4.0f;
    if (x < 1.0f) return mix(c0, c1, x);
    if (x < 2.0f) return mix(c1, c2, x - 1.0f);
    if (x < 3.0f) return mix(c2, c3, x - 2.0f);
    return mix(c3, c4, x - 3.0f);
}

static inline float3 lam_coolwarm(float t) {
    t = clamp(t, 0.0f, 1.0f);
    const float3 lo = float3(0.10f, 0.28f, 0.76f);
    const float3 mid = float3(0.88f, 0.89f, 0.91f);
    const float3 hi = float3(0.82f, 0.14f, 0.14f);
    return t < 0.5f ? mix(lo, mid, t * 2.0f) : mix(mid, hi, (t - 0.5f) * 2.0f);
}

static inline float3 lam_turbo(float t) {
    t = clamp(t, 0.0f, 1.0f);
    float4 v4 = float4(1.0f, t, t * t, t * t * t);
    float2 v2 = v4.zw * v4.z;
    float r = dot(v4, float4(0.13572138f, 4.61539260f, -42.66032258f, 132.13108234f)) + dot(v2, float2(-152.94239396f, 59.28637943f));
    float g = dot(v4, float4(0.09140261f, 2.19418839f, 4.84296658f, -14.18503333f)) + dot(v2, float2(4.27729857f, 2.82956604f));
    float b = dot(v4, float4(0.10667330f, 12.64194608f, -60.58204836f, 110.36276771f)) + dot(v2, float2(-89.90310912f, 27.34824973f));
    return clamp(float3(r, g, b), 0.0f, 1.0f);
}
#line 1 "agent_shader.metal"

"""

public enum StageToneMapMode: String, Sendable {
    case aces = "aces-narkowicz"
    case none = "none"

    public var shaderCode: UInt32 {
        switch self {
        case .aces: return 1
        case .none: return 0
        }
    }
}

public struct CompiledStageShader: @unchecked Sendable {
    public let entry: String
    public let source: String
    public let pipeline: MTLComputePipelineState
    public let compileMs: Double
    /// Ordered list of LamBuffer IDs bound to `[[buffer(1)]]`, `[[buffer(2)]]`, ...
    public var bufferIDs: [String]
    /// Flat float uniform array bound at `[[buffer(bufferIDs.count + 1)]]` when non-empty.
    public var uniforms: [Float]
    public var toneMap: StageToneMapMode
    public var exposure: Float
    public var animate: Bool
    public var idleSamples: Int
}

public final class StageShaderEngine: @unchecked Sendable {
    public let device: MTLDevice

    public init(device: MTLDevice) {
        self.device = device
    }

    /// Compiles an agent-authored MSL compute shader in-process via `MTLDevice.makeLibrary(source:)`.
    /// On failure, throws `LamHostError.metalFailure` containing Metal's exact compiler diagnostics.
    public func compile(
        source: String,
        entry: String = "shade",
        raw: Bool = false,
        bufferIDs: [String] = [],
        uniforms: [Float] = [],
        toneMap: StageToneMapMode = .aces,
        exposure: Float = 1.0,
        animate: Bool = false,
        idleSamples: Int = 8
    ) throws -> CompiledStageShader {
        let t0 = CFAbsoluteTimeGetCurrent()
        let needsPrelude = !raw && !source.contains("struct LamPaneFrame")
        let fullSource = needsPrelude ? (lamStageShaderPrelude + source) : source

        let opts = MTLCompileOptions()
        opts.mathMode = .fast
        let lib: MTLLibrary
        do {
            lib = try device.makeLibrary(source: fullSource, options: opts)
        } catch {
            throw LamHostError.metalFailure("Metal shader compile failed:\n\(error.localizedDescription)")
        }

        guard let fn = lib.makeFunction(name: entry) else {
            let names = lib.functionNames.sorted().joined(separator: ", ")
            throw LamHostError.invalidRequest(
                "Compute kernel function '\(entry)' not found in shader (available: [\(names)])"
            )
        }
        guard fn.functionType == .kernel else {
            throw LamHostError.invalidRequest("Shader function '\(entry)' must be a `kernel` compute function")
        }

        let pso: MTLComputePipelineState
        do {
            pso = try device.makeComputePipelineState(function: fn)
        } catch {
            throw LamHostError.metalFailure("Failed to create compute pipeline for '\(entry)': \(error.localizedDescription)")
        }

        let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        return CompiledStageShader(
            entry: entry,
            source: source,
            pipeline: pso,
            compileMs: ms,
            bufferIDs: bufferIDs,
            uniforms: uniforms,
            toneMap: toneMap,
            exposure: exposure,
            animate: animate,
            idleSamples: max(1, min(64, idleSamples))
        )
    }
}
