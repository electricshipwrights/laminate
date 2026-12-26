import Foundation
import LamCore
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
    public var bundleName: String?
    public var sourceDirectory: String?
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

public struct StageShaderLampManifest: Codable, Sendable {
    public let schemaVersion: Int
    public let kind: String // "msl_shader"
    public let bundleName: String
    public let entry: String
    public let raw: Bool
    public let toneMap: String
    public let exposure: Float
    public let animate: Bool
    public let idleSamples: Int
    public let defaultUniforms: [Float]
    public let fileAssociations: [LampFileAssociation]?

    public init(
        bundleName: String,
        entry: String = "shade",
        raw: Bool = false,
        toneMap: StageToneMapMode = .aces,
        exposure: Float = 1.0,
        animate: Bool = false,
        idleSamples: Int = 8,
        defaultUniforms: [Float] = [],
        fileAssociations: [LampFileAssociation]? = nil
    ) {
        self.schemaVersion = 1
        self.kind = "msl_shader"
        self.bundleName = bundleName
        self.entry = entry
        self.raw = raw
        self.toneMap = toneMap.rawValue
        self.exposure = exposure
        self.animate = animate
        self.idleSamples = max(1, min(64, idleSamples))
        self.defaultUniforms = defaultUniforms
        self.fileAssociations = fileAssociations
    }
}

public struct StageLoadedShaderLamp: Sendable {
    public let name: String
    public let manifest: StageShaderLampManifest
    public let sourceDirectory: String
    public let compiled: CompiledStageShader
    public let isPrecompiled: Bool

    public func toDictionary() -> [String: Any] {
        [
            "bundle": name,
            "kind": manifest.kind,
            "entry": manifest.entry,
            "pluginDir": sourceDirectory,
            "precompiled": isPrecompiled,
            "toneMap": manifest.toneMap,
            "exposure": Double(manifest.exposure),
            "animate": manifest.animate,
            "idleSamples": manifest.idleSamples,
            "compileMs": compiled.compileMs,
        ]
    }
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
        fastMath: Bool = true,
        bufferIDs: [String] = [],
        uniforms: [Float] = [],
        toneMap: StageToneMapMode = .aces,
        exposure: Float = 1.0,
        animate: Bool = false,
        idleSamples: Int = 8,
        bundleName: String? = nil,
        sourceDirectory: String? = nil
    ) throws -> CompiledStageShader {
        let t0 = CFAbsoluteTimeGetCurrent()
        let needsPrelude = !raw && !source.contains("struct LamPaneFrame")
        let fullSource = needsPrelude ? (lamStageShaderPrelude + source) : source

        let opts = MTLCompileOptions()
        opts.mathMode = fastMath ? .fast : .safe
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
            bundleName: bundleName,
            sourceDirectory: sourceDirectory,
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

    /// Loads a precompiled `.metallib` compute kernel directly via `MTLDevice.makeLibrary(URL:)`
    /// (with optional `MTLBinaryArchive` for instant PSO creation).
    public func loadPrecompiled(
        metallibURL: URL,
        binaryArchiveURL: URL? = nil,
        entry: String = "shade",
        bufferIDs: [String] = [],
        uniforms: [Float] = [],
        toneMap: StageToneMapMode = .aces,
        exposure: Float = 1.0,
        animate: Bool = false,
        idleSamples: Int = 8,
        bundleName: String? = nil,
        sourceDirectory: String? = nil
    ) throws -> CompiledStageShader {
        let t0 = CFAbsoluteTimeGetCurrent()
        let lib: MTLLibrary
        do {
            lib = try device.makeLibrary(URL: metallibURL)
        } catch {
            throw LamHostError.metalFailure("Failed to load precompiled metallib '\(metallibURL.path)': \(error.localizedDescription)")
        }
        guard let fn = lib.makeFunction(name: entry) else {
            let names = lib.functionNames.sorted().joined(separator: ", ")
            throw LamHostError.invalidRequest(
                "Compute kernel function '\(entry)' not found in metallib (available: [\(names)])"
            )
        }
        guard fn.functionType == .kernel else {
            throw LamHostError.invalidRequest("Shader function '\(entry)' must be a `kernel` compute function")
        }
        let desc = MTLComputePipelineDescriptor()
        desc.computeFunction = fn
        if let archURL = binaryArchiveURL {
            let ad = MTLBinaryArchiveDescriptor()
            ad.url = archURL
            if let arch = try? device.makeBinaryArchive(descriptor: ad) {
                desc.binaryArchives = [arch]
            }
        }
        let (pso, _) = try device.makeComputePipelineState(descriptor: desc, options: [])
        let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        return CompiledStageShader(
            bundleName: bundleName,
            sourceDirectory: sourceDirectory,
            entry: entry,
            source: "",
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

    /// Serializes a GPU-compiled `MTLBinaryArchive` (`pso.metallib`) for `source` + `entry`.
    public func writeBinaryArchive(source: String, entry: String, raw: Bool, to archiveURL: URL) throws {
        let needsPrelude = !raw && !source.contains("struct LamPaneFrame")
        let fullSource = needsPrelude ? (lamStageShaderPrelude + source) : source
        let opts = MTLCompileOptions()
        opts.mathMode = .fast
        let lib = try device.makeLibrary(source: fullSource, options: opts)
        guard let fn = lib.makeFunction(name: entry) else {
            throw LamHostError.invalidRequest("Compute kernel function '\(entry)' not found")
        }
        let arch = try device.makeBinaryArchive(descriptor: MTLBinaryArchiveDescriptor())
        let desc = MTLComputePipelineDescriptor()
        desc.computeFunction = fn
        try arch.addComputePipelineFunctions(descriptor: desc)
        try arch.serialize(to: archiveURL)
    }
}

/// Manages MSL shader `.lamp` bundles (`manifest.json` with `"kind": "msl_shader"` + `kernels.metal`),
/// so every on-the-fly shader compiles into a real, reloadable `.lamp` plugin on disk.
public final class StageShaderLampRegistry: @unchecked Sendable {
    public let engine: StageShaderEngine
    private let lock = NSLock()
    private var lamps: [String: StageLoadedShaderLamp] = [:]

    public init(engine: StageShaderEngine) {
        self.engine = engine
    }

    public static func isShaderLamp(directory: String) -> Bool {
        let mfURL = URL(fileURLWithPath: directory).appendingPathComponent("manifest.json")
        guard let data = try? Data(contentsOf: mfURL),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              (obj["kind"] as? String) == "msl_shader" else {
            return false
        }
        return true
    }

    public func allShaderLamps() -> [StageLoadedShaderLamp] {
        lock.lock()
        defer { lock.unlock() }
        return lamps.values.sorted { $0.name < $1.name }
    }

    public func shaderLamp(named name: String) -> StageLoadedShaderLamp? {
        lock.lock()
        defer { lock.unlock() }
        return lamps[name]
    }

    /// Compiles an MSL shader first (validating via Metal before touching disk), writes a `.lamp`
    /// bundle (`manifest.json` + `kernels.metal`, plus optional precompiled `pso.metallib` binary archive)
    /// to `outDir`, and loads it into the registry.
    @discardableResult
    public func compileAndLoadLamp(
        bundleName: String,
        source: String,
        entry: String = "shade",
        raw: Bool = false,
        toneMap: StageToneMapMode = .aces,
        exposure: Float = 1.0,
        animate: Bool = false,
        idleSamples: Int = 8,
        defaultUniforms: [Float] = [],
        fileAssociations: [LampFileAssociation]? = nil,
        precompileArchive: Bool = true,
        outDir: URL
    ) throws -> StageLoadedShaderLamp {
        // Validate & compile first so errors never write a broken .lamp or clobber a working bundle.
        _ = try engine.compile(
            source: source,
            entry: entry,
            raw: raw,
            toneMap: toneMap,
            exposure: exposure,
            animate: animate,
            idleSamples: idleSamples
        )

        let fm = FileManager.default
        try fm.createDirectory(at: outDir, withIntermediateDirectories: true)
        // Clear any stale precompiled artifacts before writing fresh source + archive
        let metallibURL = outDir.appendingPathComponent("kernels.metallib")
        let archiveURL = outDir.appendingPathComponent("pso.metallib")
        let hashURL = outDir.appendingPathComponent("pso.sha256")
        try? fm.removeItem(at: metallibURL)
        try? fm.removeItem(at: archiveURL)
        try? fm.removeItem(at: hashURL)

        let manifest = StageShaderLampManifest(
            bundleName: bundleName,
            entry: entry,
            raw: raw,
            toneMap: toneMap,
            exposure: exposure,
            animate: animate,
            idleSamples: idleSamples,
            defaultUniforms: defaultUniforms,
            fileAssociations: fileAssociations
        )
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        let mfData = try enc.encode(manifest)
        try mfData.write(to: outDir.appendingPathComponent("manifest.json"), options: .atomic)
        try source.write(to: outDir.appendingPathComponent("kernels.metal"), atomically: true, encoding: .utf8)
        if precompileArchive {
            do {
                try engine.writeBinaryArchive(
                    source: source,
                    entry: entry,
                    raw: raw,
                    to: archiveURL
                )
                let digest = Self.archiveDigest(deviceName: engine.device.name, entry: entry, raw: raw, payload: Data(source.utf8))
                try digest.write(to: hashURL, atomically: true, encoding: .utf8)
            } catch {
                try? fm.removeItem(at: archiveURL)
                try? fm.removeItem(at: hashURL)
            }
        }

        return try loadShaderLamp(directory: outDir.path)
    }

    /// Packages an existing precompiled `.metallib` file into a `.lamp` bundle (`manifest.json` + `kernels.metallib`)
    /// and loads it into the registry without needing MSL source.
    @discardableResult
    public func packagePrecompiledMetallibLamp(
        bundleName: String,
        metallibPath: String,
        entry: String = "shade",
        toneMap: StageToneMapMode = .aces,
        exposure: Float = 1.0,
        animate: Bool = false,
        idleSamples: Int = 8,
        defaultUniforms: [Float] = [],
        fileAssociations: [LampFileAssociation]? = nil,
        outDir: URL
    ) throws -> StageLoadedShaderLamp {
        let srcURL = URL(fileURLWithPath: metallibPath)
        // Validate entry point before writing .lamp
        _ = try engine.loadPrecompiled(metallibURL: srcURL, entry: entry)

        let fm = FileManager.default
        try fm.createDirectory(at: outDir, withIntermediateDirectories: true)
        let dstMetallib = outDir.appendingPathComponent("kernels.metallib")
        // Remove stale source/archive so precompiled metallib is unambiguous
        try? fm.removeItem(at: outDir.appendingPathComponent("kernels.metal"))
        try? fm.removeItem(at: outDir.appendingPathComponent("pso.metallib"))
        try? fm.removeItem(at: outDir.appendingPathComponent("pso.sha256"))
        if fm.fileExists(atPath: dstMetallib.path) {
            try fm.removeItem(at: dstMetallib)
        }
        try fm.copyItem(at: srcURL, to: dstMetallib)

        let manifest = StageShaderLampManifest(
            bundleName: bundleName,
            entry: entry,
            raw: true,
            toneMap: toneMap,
            exposure: exposure,
            animate: animate,
            idleSamples: idleSamples,
            defaultUniforms: defaultUniforms,
            fileAssociations: fileAssociations
        )
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try enc.encode(manifest).write(to: outDir.appendingPathComponent("manifest.json"), options: .atomic)
        return try loadShaderLamp(directory: outDir.path)
    }

    private static func archiveDigest(deviceName: String, entry: String, raw: Bool, payload: Data) -> String {
        var h = Data("\(deviceName)\n\(entry)\n\(raw)\n".utf8)
        h.append(payload)
        var acc: UInt64 = 14695981039346656037
        for b in h {
            acc ^= UInt64(b)
            acc &*= 1099511628211
        }
        return String(format: "%016llx_%d", acc, h.count)
    }

    /// Loads (or hot-reloads) an MSL shader `.lamp` bundle from disk — preferring precompiled
    /// `kernels.metallib` (plus hash-verified `pso.metallib` binary archive) when present, falling back to `kernels.metal`.
    @discardableResult
    public func loadShaderLamp(directory: String) throws -> StageLoadedShaderLamp {
        let fm = FileManager.default
        let canonDir = LamBufferTable.canonicalPath(directory)
        let dirURL = URL(fileURLWithPath: canonDir)
        let mfURL = dirURL.appendingPathComponent("manifest.json")
        let metallibURL = dirURL.appendingPathComponent("kernels.metallib")
        let mslURL = dirURL.appendingPathComponent("kernels.metal")
        let archiveURL = dirURL.appendingPathComponent("pso.metallib")
        let hashURL = dirURL.appendingPathComponent("pso.sha256")

        guard let mfData = try? Data(contentsOf: mfURL) else {
            throw LamHostError.notFound("Missing manifest.json in shader .lamp '\(canonDir)'")
        }
        let manifest = try JSONDecoder().decode(StageShaderLampManifest.self, from: mfData)
        guard manifest.kind == "msl_shader" else {
            throw LamHostError.invalidRequest("'\(canonDir)' is not an msl_shader .lamp bundle")
        }
        if let assocs = manifest.fileAssociations, !assocs.isEmpty {
            try StageFileProviderRegistry.validateAssociationsStatic(assocs, bundleDir: canonDir)
        }

        let toneMap = StageToneMapMode(rawValue: manifest.toneMap) ?? .aces
        let recordedHash = (try? String(contentsOf: hashURL, encoding: .utf8))?.trimmingCharacters(in: .whitespacesAndNewlines)
        let compiled: CompiledStageShader
        let isPrecompiled: Bool

        if fm.fileExists(atPath: metallibURL.path) {
            let libData = (try? Data(contentsOf: metallibURL)) ?? Data()
            let wantHash = Self.archiveDigest(deviceName: engine.device.name, entry: manifest.entry, raw: manifest.raw, payload: libData)
            let validArchive = fm.fileExists(atPath: archiveURL.path) && recordedHash == wantHash
            compiled = try engine.loadPrecompiled(
                metallibURL: metallibURL,
                binaryArchiveURL: validArchive ? archiveURL : nil,
                entry: manifest.entry,
                uniforms: manifest.defaultUniforms,
                toneMap: toneMap,
                exposure: manifest.exposure,
                animate: manifest.animate,
                idleSamples: manifest.idleSamples,
                bundleName: manifest.bundleName,
                sourceDirectory: canonDir
            )
            isPrecompiled = true
        } else if let source = try? String(contentsOf: mslURL, encoding: .utf8) {
            let wantHash = Self.archiveDigest(deviceName: engine.device.name, entry: manifest.entry, raw: manifest.raw, payload: Data(source.utf8))
            let validArchive = fm.fileExists(atPath: archiveURL.path) && recordedHash == wantHash
            if validArchive {
                let t0 = CFAbsoluteTimeGetCurrent()
                let needsPrelude = !manifest.raw && !source.contains("struct LamPaneFrame")
                let fullSource = needsPrelude ? (lamStageShaderPrelude + source) : source
                let opts = MTLCompileOptions()
                opts.mathMode = .fast
                let lib = try engine.device.makeLibrary(source: fullSource, options: opts)
                if let fn = lib.makeFunction(name: manifest.entry), fn.functionType == .kernel {
                    let desc = MTLComputePipelineDescriptor()
                    desc.computeFunction = fn
                    let ad = MTLBinaryArchiveDescriptor()
                    ad.url = archiveURL
                    if let arch = try? engine.device.makeBinaryArchive(descriptor: ad) {
                        desc.binaryArchives = [arch]
                    }
                    let (pso, _) = try engine.device.makeComputePipelineState(descriptor: desc, options: [])
                    compiled = CompiledStageShader(
                        bundleName: manifest.bundleName,
                        sourceDirectory: canonDir,
                        entry: manifest.entry,
                        source: source,
                        pipeline: pso,
                        compileMs: (CFAbsoluteTimeGetCurrent() - t0) * 1000.0,
                        bufferIDs: [],
                        uniforms: manifest.defaultUniforms,
                        toneMap: toneMap,
                        exposure: manifest.exposure,
                        animate: manifest.animate,
                        idleSamples: manifest.idleSamples
                    )
                    isPrecompiled = true
                } else {
                    compiled = try engine.compile(
                        source: source,
                        entry: manifest.entry,
                        raw: manifest.raw,
                        uniforms: manifest.defaultUniforms,
                        toneMap: toneMap,
                        exposure: manifest.exposure,
                        animate: manifest.animate,
                        idleSamples: manifest.idleSamples,
                        bundleName: manifest.bundleName,
                        sourceDirectory: canonDir
                    )
                    isPrecompiled = false
                }
            } else {
                compiled = try engine.compile(
                    source: source,
                    entry: manifest.entry,
                    raw: manifest.raw,
                    uniforms: manifest.defaultUniforms,
                    toneMap: toneMap,
                    exposure: manifest.exposure,
                    animate: manifest.animate,
                    idleSamples: manifest.idleSamples,
                    bundleName: manifest.bundleName,
                    sourceDirectory: canonDir
                )
                isPrecompiled = false
            }
        } else {
            throw LamHostError.notFound("Missing kernels.metallib or kernels.metal in shader .lamp '\(canonDir)'")
        }

        let loaded = StageLoadedShaderLamp(
            name: manifest.bundleName,
            manifest: manifest,
            sourceDirectory: canonDir,
            compiled: compiled,
            isPrecompiled: isPrecompiled
        )
        lock.lock()
        lamps[manifest.bundleName] = loaded
        lock.unlock()
        return loaded
    }
}
