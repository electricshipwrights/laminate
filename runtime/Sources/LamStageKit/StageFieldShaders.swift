import Foundation
import LamCore
import Metal

/// Built-in zero-copy GPU field, slice, and heightfield visualizer (`open_view_field`).
/// Supports both `f32` and `f64` (`uint2` IEEE-754 bit decode in MSL) scalar & 3-component vector buffers,
/// with automatic PSO caching across grid sizes, axes, and value ranges.
public final class StageFieldShaderLibrary: @unchecked Sendable {
    public enum Mode: String, Sendable {
        case slice2d = "slice2d"
        case orthoslice3d = "orthoslice3d"
        case heightfield3d = "heightfield3d"
    }

    public enum Layout: String, Sendable {
        case zyx = "zyx" // C-order: ((iz * ny + iy) * nx + ix)
        case xyz = "xyz" // Fortran-order: ((ix * ny + iy) * nz + iz)
    }

    public enum Colormap: String, Sendable {
        case viridis = "viridis"
        case turbo = "turbo"
        case coolwarm = "coolwarm"
        case gray = "gray"
        case ocean = "ocean"
    }

    private struct CacheKey: Hashable {
        let mode: Mode
        let isF64: Bool
        let components: Int       // 1 or 3
        let componentSelect: Int  // -1 = magnitude (when components==3), else 0/1/2
        let layout: Layout
        let colormap: Colormap
    }

    private let engine: StageShaderEngine
    private let lock = NSLock()
    private var cache: [CacheKey: CompiledStageShader] = [:]

    public init(device: MTLDevice) {
        self.engine = StageShaderEngine(device: device)
    }

    public func compiledShader(
        mode: Mode,
        isF64: Bool,
        components: Int,
        componentSelect: Int,
        layout: Layout,
        colormap: Colormap,
        bufferID: String,
        uniforms: [Float]
    ) throws -> CompiledStageShader {
        let normComponentSelect = (components == 3) ? componentSelect : -1
        let key = CacheKey(
            mode: mode,
            isF64: isF64,
            components: components,
            componentSelect: normComponentSelect,
            layout: layout,
            colormap: colormap
        )
        lock.lock()
        let existing = cache[key]
        lock.unlock()

        var compiled: CompiledStageShader
        if let hit = existing {
            compiled = CompiledStageShader(
                bundleName: hit.bundleName,
                sourceDirectory: hit.sourceDirectory,
                entry: hit.entry,
                source: hit.source,
                pipeline: hit.pipeline,
                compileMs: 0.0,
                bufferIDs: [bufferID],
                uniforms: uniforms,
                toneMap: (mode == .heightfield3d) ? .aces : .none,
                exposure: 1.0,
                animate: false,
                idleSamples: (mode == .slice2d) ? 1 : 4
            )
        } else {
            let src = Self.generateMSL(key: key)
            compiled = try engine.compile(
                source: src,
                entry: "shade",
                raw: false,
                fastMath: false,
                bufferIDs: [bufferID],
                uniforms: uniforms,
                toneMap: mode == .heightfield3d ? .aces : .none,
                exposure: 1.0,
                animate: false,
                idleSamples: mode == .slice2d ? 1 : 4
            )
            lock.lock()
            cache[key] = compiled
            lock.unlock()
        }
        return compiled
    }

    // MARK: - MSL Code Generation

    private static func generateMSL(key: CacheKey) -> String {
        let readScalarFn: String
        if key.isF64 {
            readScalarFn = """
            static inline float field_decode_f64(uint2 w) {
                uint sign = w.y & 0x80000000u;
                int exp64 = int((w.y >> 20u) & 0x7FFu);
                uint mantHi = w.y & 0x000FFFFFu;
                uint mantLo = w.x;
                if (exp64 == 0) return as_type<float>(sign);
                if (exp64 == 2047) return ((mantHi | mantLo) != 0u) ? NAN : as_type<float>(sign | 0x7F800000u);
                int exp32 = exp64 - 1023 + 127;
                if (exp32 <= 0) return as_type<float>(sign);
                if (exp32 >= 255) return as_type<float>(sign | 0x7F800000u);
                uint mant32 = (mantHi << 3u) | (mantLo >> 29u);
                return as_type<float>(sign | (uint(exp32) << 23u) | mant32);
            }
            static inline float field_load_elem(device const uint2* data, uint elemIdx) {
                return field_decode_f64(data[elemIdx]);
            }
            """
        } else {
            readScalarFn = """
            static inline float field_load_elem(device const float* data, uint elemIdx) {
                return data[elemIdx];
            }
            """
        }

        let bufType = key.isF64 ? "device const uint2*" : "device const float*"
        let indexExpr: String
        switch key.layout {
        case .zyx:
            indexExpr = "((uint(iz) * uint(ny) + uint(iy)) * uint(nx) + uint(ix))"
        case .xyz:
            indexExpr = "((uint(ix) * uint(ny) + uint(iy)) * uint(nz) + uint(iz))"
        }

        let sampleVoxelBody: String
        if key.components == 3 {
            if key.componentSelect >= 0 && key.componentSelect < 3 {
                sampleVoxelBody = "return field_load_elem(data, idx * 3u + \(key.componentSelect)u);"
            } else {
                sampleVoxelBody = """
                float vx = field_load_elem(data, idx * 3u + 0u);
                float vy = field_load_elem(data, idx * 3u + 1u);
                float vz = field_load_elem(data, idx * 3u + 2u);
                return sqrt(vx * vx + vy * vy + vz * vz);
                """
            }
        } else {
            sampleVoxelBody = "return field_load_elem(data, idx);"
        }

        let cmapBody: String
        switch key.colormap {
        case .viridis:
            cmapBody = "return lam_viridis(t);"
        case .turbo:
            cmapBody = "return lam_turbo(t);"
        case .coolwarm:
            cmapBody = "return lam_coolwarm(t);"
        case .gray:
            cmapBody = "float g = clamp(t, 0.0f, 1.0f); return float3(g, g, g);"
        case .ocean:
            cmapBody = """
            t = clamp(t, 0.0f, 1.0f);
            const float3 c0 = float3(0.02f, 0.08f, 0.20f);
            const float3 c1 = float3(0.04f, 0.28f, 0.52f);
            const float3 c2 = float3(0.11f, 0.58f, 0.72f);
            const float3 c3 = float3(0.62f, 0.87f, 0.92f);
            const float3 c4 = float3(0.96f, 0.98f, 1.00f);
            float x = t * 4.0f;
            if (x < 1.0f) return mix(c0, c1, x);
            if (x < 2.0f) return mix(c1, c2, x - 1.0f);
            if (x < 3.0f) return mix(c2, c3, x - 2.0f);
            return mix(c3, c4, x - 3.0f);
            """
        }

        let common = """
        \(readScalarFn)

        static inline float field_voxel(\(bufType) data, int ix, int iy, int iz, int nx, int ny, int nz) {
            ix = clamp(ix, 0, max(0, nx - 1));
            iy = clamp(iy, 0, max(0, ny - 1));
            iz = clamp(iz, 0, max(0, nz - 1));
            uint idx = \(indexExpr);
            \(sampleVoxelBody)
        }

        static inline float field_trilinear(\(bufType) data, float3 uvw, int nx, int ny, int nz) {
            float fx = clamp(uvw.x, 0.0f, 1.0f) * float(max(1, nx - 1));
            float fy = clamp(uvw.y, 0.0f, 1.0f) * float(max(1, ny - 1));
            float fz = clamp(uvw.z, 0.0f, 1.0f) * float(max(1, nz - 1));
            int x0 = int(floor(fx)), y0 = int(floor(fy)), z0 = int(floor(fz));
            int x1 = min(x0 + 1, max(0, nx - 1));
            int y1 = min(y0 + 1, max(0, ny - 1));
            int z1 = min(z0 + 1, max(0, nz - 1));
            float tx = fx - float(x0), ty = fy - float(y0), tz = fz - float(z0);
            float c000 = field_voxel(data, x0, y0, z0, nx, ny, nz);
            float c100 = field_voxel(data, x1, y0, z0, nx, ny, nz);
            float c010 = field_voxel(data, x0, y1, z0, nx, ny, nz);
            float c110 = field_voxel(data, x1, y1, z0, nx, ny, nz);
            float c001 = field_voxel(data, x0, y0, z1, nx, ny, nz);
            float c101 = field_voxel(data, x1, y0, z1, nx, ny, nz);
            float c011 = field_voxel(data, x0, y1, z1, nx, ny, nz);
            float c111 = field_voxel(data, x1, y1, z1, nx, ny, nz);
            float c00 = mix(c000, c100, tx);
            float c10 = mix(c010, c110, tx);
            float c01 = mix(c001, c101, tx);
            float c11 = mix(c011, c111, tx);
            float c0 = mix(c00, c10, ty);
            float c1 = mix(c01, c11, ty);
            return mix(c0, c1, tz);
        }

        static inline float3 field_cmap(float v, float vmin, float vmax) {
            if (!isfinite(v)) return float3(0.95f, 0.15f, 0.78f); // magenta highlights NaN/Inf
            float denom = max(1e-20f, abs(vmax - vmin));
            float t = (v - vmin) / denom;
            \(cmapBody)
        }
        """

        switch key.mode {
        case .slice2d:
            return common + """

            kernel void shade(
                constant LamPaneFrame& frame [[buffer(0)]],
                \(bufType) data [[buffer(1)]],
                constant float* u [[buffer(2)]],
                texture2d<float, access::write> outTex [[texture(0)]],
                uint2 gid [[thread_position_in_grid]]
            ) {
                if (gid.x >= frame.dims.x || gid.y >= frame.dims.y) return;
                float slicePos = clamp(u[0], 0.0f, 1.0f);
                float vmin = u[1];
                float vmax = u[2];
                int nx = max(1, int(u[3] + 0.5f));
                int ny = max(1, int(u[4] + 0.5f));
                int nz = max(1, int(u[5] + 0.5f));
                int axis = int(u[6] + 0.5f); // 0=X, 1=Y, 2=Z
                float sx = max(1e-6f, u[7]);
                float sy = max(1e-6f, u[8]);
                float sz = max(1e-6f, u[9]);

                float domW, domH;
                if (axis == 0) {
                    domW = float(ny) * sy;
                    domH = float(nz) * sz;
                } else if (axis == 1) {
                    domW = float(nx) * sx;
                    domH = float(nz) * sz;
                } else {
                    domW = float(nx) * sx;
                    domH = float(ny) * sy;
                }
                float domAspect = domW / max(1e-6f, domH);

                float w = max(1.0f, float(frame.dims.x));
                float h = max(1.0f, float(frame.dims.y));
                // Keep comfortable margin for HUD and preserve physical aspect ratio
                float pad = 0.07f;
                float availW = w * (1.0f - 2.0f * pad);
                float availH = h * (1.0f - 2.0f * pad);
                float boxW = min(availW, availH * domAspect);
                float boxH = boxW / max(1e-6f, domAspect);
                float2 boxMin = float2(0.5f * (w - boxW), 0.5f * (h - boxH));
                float2 rel = (float2(gid) + 0.5f - boxMin) / float2(max(1.0f, boxW), max(1.0f, boxH));

                float3 bg = float3(0.055f, 0.065f, 0.082f);
                if (rel.x < 0.0f || rel.x > 1.0f || rel.y < 0.0f || rel.y > 1.0f) {
                    // Subtle border glow just outside plot box
                    float2 d = max(max(-rel, rel - 1.0f), 0.0f) * float2(boxW, boxH);
                    float bd = length(d);
                    if (bd < 1.5f) bg = float3(0.32f, 0.38f, 0.48f);
                    outTex.write(float4(bg, 1.0f), gid);
                    return;
                }

                // Flip Y so vertical axis increases upward
                float uCoord = rel.x;
                float vCoord = 1.0f - rel.y;
                float3 uvw;
                if (axis == 0) {
                    uvw = float3(slicePos, uCoord, vCoord);
                } else if (axis == 1) {
                    uvw = float3(uCoord, slicePos, vCoord);
                } else {
                    uvw = float3(uCoord, vCoord, slicePos);
                }
                float val = field_trilinear(data, uvw, nx, ny, nz);
                float3 col = field_cmap(val, vmin, vmax);

                // Subtle 10% technical grid overlay
                float2 gDist = abs(fract(float2(uCoord, vCoord) * 10.0f + 0.5f) - 0.5f);
                float2 pxPerCell = float2(boxW, boxH) * 0.1f;
                if (gDist.x * pxPerCell.x < 0.6f || gDist.y * pxPerCell.y < 0.6f) {
                    col = mix(col, float3(1.0f), 0.08f);
                }
                outTex.write(float4(col, 1.0f), gid);
            }
            """

        case .orthoslice3d:
            return common + """

            static inline bool ray_box(float3 ro, float3 rd, float3 bmin, float3 bmax, thread float& t0, thread float& t1) {
                float3 invD = 1.0f / select(rd, copysign(float3(1e-8f), rd), abs(rd) < 1e-8f);
                float3 tA = (bmin - ro) * invD;
                float3 tB = (bmax - ro) * invD;
                float3 tlo = min(tA, tB);
                float3 thi = max(tA, tB);
                t0 = max(max(tlo.x, tlo.y), tlo.z);
                t1 = min(min(thi.x, thi.y), thi.z);
                return t1 >= max(t0, 0.0f);
            }

            kernel void shade(
                constant LamPaneFrame& frame [[buffer(0)]],
                \(bufType) data [[buffer(1)]],
                constant float* u [[buffer(2)]],
                texture2d<float, access::write> outTex [[texture(0)]],
                uint2 gid [[thread_position_in_grid]]
            ) {
                if (gid.x >= frame.dims.x || gid.y >= frame.dims.y) return;
                float3 sliceUVW = clamp(float3(u[0], u[1], u[2]), 0.0f, 1.0f);
                float vmin = u[3];
                float vmax = u[4];
                int nx = max(1, int(u[5] + 0.5f));
                int ny = max(1, int(u[6] + 0.5f));
                int nz = max(1, int(u[7] + 0.5f));
                float3 phys = float3(float(nx) * max(1e-6f, u[8]),
                                     float(ny) * max(1e-6f, u[9]),
                                     float(nz) * max(1e-6f, u[10]));
                float maxDim = max(1e-6f, max(phys.x, max(phys.y, phys.z)));
                float3 halfExt = (phys / maxDim) * 0.5f;
                float3 bmin = -halfExt;
                float3 bmax =  halfExt;

                float3 ro = frame.eye.xyz;
                float3 rd = lam_ray_dir(frame, gid);

                // Clean studio gradient background
                float bgT = clamp(0.5f + 0.5f * rd.z, 0.0f, 1.0f);
                float3 col = mix(float3(0.05f, 0.06f, 0.085f), float3(0.11f, 0.14f, 0.19f), bgT);

                float tEnter = 0.0f, tExit = 0.0f;
                if (!ray_box(ro, rd, bmin, bmax, tEnter, tExit)) {
                    outTex.write(float4(col, 1.0f), gid);
                    return;
                }

                float3 planePos = mix(bmin, bmax, sliceUVW);
                float bestT = 1e30f;
                int hitAxis = -1;
                float3 hitP = float3(0.0f);

                // Test intersection with each of the 3 orthogonal slice planes inside the bounding box
                for (int ax = 0; ax < 3; ++ax) {
                    float d = (ax == 0) ? rd.x : ((ax == 1) ? rd.y : rd.z);
                    if (abs(d) < 1e-6f) continue;
                    float o = (ax == 0) ? ro.x : ((ax == 1) ? ro.y : ro.z);
                    float p = (ax == 0) ? planePos.x : ((ax == 1) ? planePos.y : planePos.z);
                    float t = (p - o) / d;
                    if (t > 0.0f && t < bestT) {
                        float3 q = ro + rd * t;
                        float3 eps = float3(1e-4f);
                        if (all(q >= bmin - eps) && all(q <= bmax + eps)) {
                            bestT = t;
                            hitAxis = ax;
                            hitP = q;
                        }
                    }
                }

                // Wireframe bounding-box front/back edges
                float wireAlpha = 0.0f;
                float wireT = 1e30f;
                float3 pEnt = ro + rd * max(0.0f, tEnter);
                float3 pEx = ro + rd * tExit;
                float3 nEnt = abs((pEnt - bmin) / max(float3(1e-5f), bmax - bmin) - 0.5f);
                float3 nEx  = abs((pEx  - bmin) / max(float3(1e-5f), bmax - bmin) - 0.5f);
                float edgeTol = 0.491f;
                int cntEnt = int(nEnt.x > edgeTol) + int(nEnt.y > edgeTol) + int(nEnt.z > edgeTol);
                int cntEx  = int(nEx.x  > edgeTol) + int(nEx.y  > edgeTol) + int(nEx.z  > edgeTol);
                if (cntEx >= 2) {
                    col = mix(col, float3(0.32f, 0.38f, 0.48f), 0.35f);
                }
                if (cntEnt >= 2) {
                    wireAlpha = 0.55f;
                    wireT = max(0.0f, tEnter);
                }

                if (hitAxis >= 0) {
                    float3 uvw = clamp((hitP - bmin) / max(float3(1e-5f), bmax - bmin), 0.0f, 1.0f);
                    float val = field_trilinear(data, uvw, nx, ny, nz);
                    float3 surf = field_cmap(val, vmin, vmax);

                    // Crisp subtle lighting cue per slice plane orientation
                    float3 nrm = (hitAxis == 0) ? float3(1, 0, 0) : ((hitAxis == 1) ? float3(0, 1, 0) : float3(0, 0, 1));
                    if (dot(nrm, rd) > 0.0f) nrm = -nrm;
                    float3 lightDir = normalize(float3(0.55f, -0.45f, 0.70f));
                    float ndl = abs(dot(nrm, lightDir));
                    surf *= (0.82f + 0.18f * ndl);

                    // Draw subtle slice-intersection hairlines & outer frame border
                    float dEdge = 1.0f;
                    float dCross = 1.0f;
                    if (hitAxis == 0) {
                        dEdge = min(min(uvw.y, 1.0f - uvw.y), min(uvw.z, 1.0f - uvw.z));
                        dCross = min(abs(uvw.y - sliceUVW.y), abs(uvw.z - sliceUVW.z));
                    } else if (hitAxis == 1) {
                        dEdge = min(min(uvw.x, 1.0f - uvw.x), min(uvw.z, 1.0f - uvw.z));
                        dCross = min(abs(uvw.x - sliceUVW.x), abs(uvw.z - sliceUVW.z));
                    } else {
                        dEdge = min(min(uvw.x, 1.0f - uvw.x), min(uvw.y, 1.0f - uvw.y));
                        dCross = min(abs(uvw.x - sliceUVW.x), abs(uvw.y - sliceUVW.y));
                    }
                    if (dCross < 0.004f) surf = mix(surf, float3(1.0f, 1.0f, 1.0f), 0.45f);
                    if (dEdge < 0.006f) surf = mix(surf, float3(0.85f, 0.90f, 0.98f), 0.35f);
                    col = surf;
                }

                if (wireAlpha > 0.0f && wireT < bestT) {
                    col = mix(col, float3(0.58f, 0.68f, 0.82f), wireAlpha);
                }

                outTex.write(float4(col, 1.0f), gid);
            }
            """

        case .heightfield3d:
            return common + """

            static inline bool hf_ray_box(float3 ro, float3 rd, float3 bmin, float3 bmax, thread float& t0, thread float& t1) {
                float3 invD = 1.0f / select(rd, copysign(float3(1e-8f), rd), abs(rd) < 1e-8f);
                float3 tA = (bmin - ro) * invD;
                float3 tB = (bmax - ro) * invD;
                float3 tlo = min(tA, tB);
                float3 thi = max(tA, tB);
                t0 = max(max(tlo.x, tlo.y), tlo.z);
                t1 = min(min(thi.x, thi.y), thi.z);
                return t1 >= max(t0, 0.0f);
            }

            static inline float hf_eval(\(bufType) data, float2 uv, float sliceZ, float vmin, float vmax, float hScale, int nx, int ny, int nz) {
                float raw = field_trilinear(data, float3(uv.x, uv.y, sliceZ), nx, ny, nz);
                if (!isfinite(raw)) return 0.0f;
                float denom = max(1e-20f, abs(vmax - vmin));
                float t = clamp((raw - vmin) / denom, -0.25f, 1.25f);
                return (t - 0.5f) * hScale;
            }

            kernel void shade(
                constant LamPaneFrame& frame [[buffer(0)]],
                \(bufType) data [[buffer(1)]],
                constant float* u [[buffer(2)]],
                texture2d<float, access::write> outTex [[texture(0)]],
                uint2 gid [[thread_position_in_grid]]
            ) {
                if (gid.x >= frame.dims.x || gid.y >= frame.dims.y) return;
                float hScale = max(0.005f, u[0]);
                float vmin = u[1];
                float vmax = u[2];
                float sliceZ = clamp(u[3], 0.0f, 1.0f);
                int nx = max(1, int(u[4] + 0.5f));
                int ny = max(1, int(u[5] + 0.5f));
                int nz = max(1, int(u[6] + 0.5f));
                float physX = float(nx) * max(1e-6f, u[7]);
                float physY = float(ny) * max(1e-6f, u[8]);
                float maxXY = max(1e-6f, max(physX, physY));
                float2 halfXY = float2(physX, physY) / maxXY * 0.5f;
                float zBound = max(0.08f, hScale * 0.75f);
                float3 bmin = float3(-halfXY.x, -halfXY.y, -zBound);
                float3 bmax = float3( halfXY.x,  halfXY.y,  zBound);

                float3 ro = frame.eye.xyz;
                float3 rd = lam_ray_dir(frame, gid);

                float skyT = clamp(0.5f + 0.5f * rd.z, 0.0f, 1.0f);
                float3 col = mix(float3(0.045f, 0.055f, 0.078f), float3(0.14f, 0.19f, 0.27f), skyT);

                // Reference base plane at z = -zBound
                if (abs(rd.z) > 1e-5f) {
                    float tBase = (-zBound - ro.z) / rd.z;
                    if (tBase > 0.0f) {
                        float3 bp = ro + rd * tBase;
                        if (abs(bp.x) <= halfXY.x * 1.15f && abs(bp.y) <= halfXY.y * 1.15f) {
                            float2 g = abs(fract((bp.xy + halfXY) * 10.0f + 0.5f) - 0.5f);
                            float line = (min(g.x, g.y) < 0.03f) ? 1.0f : 0.0f;
                            col = mix(col, float3(0.16f, 0.21f, 0.28f), 0.35f * line);
                        }
                    }
                }

                float t0 = 0.0f, t1 = 0.0f;
                if (!hf_ray_box(ro, rd, bmin, bmax, t0, t1)) {
                    outTex.write(float4(col, 1.0f), gid);
                    return;
                }

                t0 = max(t0, 0.001f);
                const int STEPS = 128;
                float dt = (t1 - t0) / float(STEPS);
                float prevT = t0;
                float3 prevP = ro + rd * prevT;
                float2 prevUV = clamp((prevP.xy + halfXY) / (2.0f * halfXY), 0.0f, 1.0f);
                float prevDiff = prevP.z - hf_eval(data, prevUV, sliceZ, vmin, vmax, hScale, nx, ny, nz);

                bool hit = false;
                float hitT = t0;
                for (int i = 1; i <= STEPS; ++i) {
                    float t = t0 + dt * float(i);
                    float3 p = ro + rd * t;
                    float2 uv = clamp((p.xy + halfXY) / (2.0f * halfXY), 0.0f, 1.0f);
                    float diff = p.z - hf_eval(data, uv, sliceZ, vmin, vmax, hScale, nx, ny, nz);
                    if ((diff <= 0.0f && prevDiff >= 0.0f) || (diff >= 0.0f && prevDiff <= 0.0f)) {
                        // Binary search refinement (6 iterations), works from both above and below surface
                        float a = prevT, b = t;
                        float aSign = prevDiff;
                        for (int k = 0; k < 6; ++k) {
                            float mid = 0.5f * (a + b);
                            float3 mp = ro + rd * mid;
                            float2 muv = clamp((mp.xy + halfXY) / (2.0f * halfXY), 0.0f, 1.0f);
                            float md = mp.z - hf_eval(data, muv, sliceZ, vmin, vmax, hScale, nx, ny, nz);
                            if ((aSign >= 0.0f && md > 0.0f) || (aSign < 0.0f && md < 0.0f)) a = mid; else b = mid;
                        }
                        hitT = 0.5f * (a + b);
                        hit = true;
                        break;
                    }
                    prevT = t;
                    prevDiff = diff;
                }

                if (hit) {
                    float3 hp = ro + rd * hitT;
                    float2 uv = clamp((hp.xy + halfXY) / (2.0f * halfXY), 0.0f, 1.0f);
                    float du = 1.0f / float(max(2, nx - 1));
                    float dv = 1.0f / float(max(2, ny - 1));
                    float hx0 = hf_eval(data, float2(max(0.0f, uv.x - du), uv.y), sliceZ, vmin, vmax, hScale, nx, ny, nz);
                    float hx1 = hf_eval(data, float2(min(1.0f, uv.x + du), uv.y), sliceZ, vmin, vmax, hScale, nx, ny, nz);
                    float hy0 = hf_eval(data, float2(uv.x, max(0.0f, uv.y - dv)), sliceZ, vmin, vmax, hScale, nx, ny, nz);
                    float hy1 = hf_eval(data, float2(uv.x, min(1.0f, uv.y + dv)), sliceZ, vmin, vmax, hScale, nx, ny, nz);
                    float dxW = 2.0f * du * (2.0f * halfXY.x);
                    float dyW = 2.0f * dv * (2.0f * halfXY.y);
                    float3 nrm = normalize(float3(-(hx1 - hx0) / max(1e-5f, dxW),
                                                  -(hy1 - hy0) / max(1e-5f, dyW),
                                                  1.0f));
                    if (dot(nrm, rd) > 0.0f) nrm = -nrm;

                    float rawVal = field_trilinear(data, float3(uv.x, uv.y, sliceZ), nx, ny, nz);
                    float3 albedo = field_cmap(rawVal, vmin, vmax);

                    float3 keyDir = normalize(float3(0.55f, -0.45f, 0.72f));
                    float3 rimDir = normalize(float3(-0.65f, 0.55f, 0.45f));
                    float3 viewDir = -rd;
                    float3 halfVec = normalize(keyDir + viewDir);

                    float diffKey = max(0.0f, dot(nrm, keyDir));
                    float diffRim = max(0.0f, dot(nrm, rimDir));
                    float spec = pow(max(0.0f, dot(nrm, halfVec)), 48.0f);
                    float fresnel = pow(1.0f - max(0.0f, dot(nrm, viewDir)), 4.0f);

                    float3 lit = albedo * (0.28f + 0.72f * diffKey + 0.16f * diffRim)
                               + float3(0.85f, 0.92f, 1.0f) * (0.28f * spec + 0.14f * fresnel);

                    // Faint elevation contour lines
                    float tNorm = (rawVal - vmin) / max(1e-20f, abs(vmax - vmin));
                    float cLine = abs(fract(tNorm * 10.0f + 0.5f) - 0.5f);
                    if (cLine < 0.025f) lit = mix(lit, float3(1.0f), 0.12f);

                    col = lit;
                }

                outTex.write(float4(col, 1.0f), gid);
            }
            """
        }
    }
}
