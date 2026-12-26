import Foundation
import LamCore
import Metal

// MARK: - .lamp File Associations & Typed Artifact Providers

/// Typed artifact kinds a `.lamp` file provider can produce from a file on disk.
public enum LampArtifactKind: String, Codable, Sendable, CaseIterable {
    case view3D = "view_3d"
    case view2D = "view_2d"
    case mesh = "mesh"
    case sdfBrick = "sdf_brick"
    case field = "field"
    case buffers = "buffers"
}

/// Declarative file-type association inside a `.lamp` bundle (`manifest.json` or sidecar `providers.json`).
public struct LampFileAssociation: Codable, Sendable, Equatable {
    public let id: String
    public let label: String
    public let description: String?
    /// File extensions matched case-insensitively (supports compound extensions like `"hull.json"` or `"sdf.json"`).
    public let extensions: [String]
    /// Typed artifact kinds this provider can produce (`view_3d`, `view_2d`, `mesh`, `sdf_brick`, `field`, `buffers`).
    public let provides: [String]
    /// Execution strategy: `"adapter"`, `"shader"`, or `"builtin"`.
    public let strategy: String
    /// Relative executable path inside the `.lamp` bundle (required when `strategy == "adapter"`).
    public let adapter: String?
    /// Built-in pipeline identifier (`"sdf_mesh_bake"`, `"sdf_raymarch"`, `"field_preview"`).
    public let builtin: String?
    /// Optional sibling file suffixes required alongside the matched file stem (e.g. `[".pool.bin", ".blocks.bin", ".coarse.bin"]`).
    public let requiresSiblings: [String]?
    /// When true, this provider is eligible to run automatically when a user opens/drops a matching file.
    public let defaultForOpen: Bool?
    /// Higher priority wins when multiple providers match the same extension and artifact kind (default 0).
    public let priority: Int?
    /// Timeout in seconds for adapter execution (default 60, clamped to 1...600).
    public let timeoutSec: Double?

    public init(
        id: String,
        label: String,
        description: String? = nil,
        extensions: [String],
        provides: [String],
        strategy: String,
        adapter: String? = nil,
        builtin: String? = nil,
        requiresSiblings: [String]? = nil,
        defaultForOpen: Bool? = nil,
        priority: Int? = nil,
        timeoutSec: Double? = nil
    ) {
        self.id = id
        self.label = label
        self.description = description
        self.extensions = extensions.map { Self.normalizeExtension($0) }.filter { !$0.isEmpty }
        self.provides = provides.map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() }.filter { !$0.isEmpty }
        self.strategy = strategy.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        self.adapter = adapter
        self.builtin = builtin
        self.requiresSiblings = requiresSiblings
        self.defaultForOpen = defaultForOpen
        self.priority = priority
        self.timeoutSec = timeoutSec
    }

    public static func normalizeExtension(_ raw: String) -> String {
        var s = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        while s.hasPrefix(".") { s.removeFirst() }
        return s
    }

    /// Returns the matched normalized extension if `path` matches `extensions`, or `nil` otherwise.
    public func matchedExtension(for path: String) -> String? {
        let url = URL(fileURLWithPath: path)
        let lowerName = url.lastPathComponent.lowercased()
        var bestExt: String?
        for rawExt in extensions {
            let ext = Self.normalizeExtension(rawExt)
            guard !ext.isEmpty else { continue }
            let suffix = "." + ext
            if lowerName.hasSuffix(suffix), lowerName.count > suffix.count {
                if bestExt == nil || ext.count > bestExt!.count {
                    bestExt = ext
                }
            }
        }
        return bestExt
    }

    /// Resolves the sibling base path for `requiresSiblings` (checking both stripping just the last extension
    /// e.g. `foo.sdf.json` -> `foo.sdf` and stripping the full matched compound extension `foo.sdf.json` -> `foo`).
    /// Returns `nil` if `requiresSiblings` is non-empty and not all sibling files exist for either base.
    public func resolvedSiblingBase(for path: String) -> String? {
        guard let ext = matchedExtension(for: path) else { return nil }
        let url = URL(fileURLWithPath: path)
        let altBase = url.deletingPathExtension().path
        let dropLen = ext.count + 1
        let base = path.count > dropLen ? String(path.dropLast(dropLen)) : altBase

        guard let siblings = requiresSiblings, !siblings.isEmpty else {
            return altBase
        }
        let fm = FileManager.default
        if siblings.allSatisfy({ fm.fileExists(atPath: altBase + $0) }) {
            return altBase
        }
        if base != altBase, siblings.allSatisfy({ fm.fileExists(atPath: base + $0) }) {
            return base
        }
        return nil
    }

    /// Returns the matched normalized extension length (> 0) if `path` matches this association (including `requiresSiblings`), or `nil` otherwise.
    public func matchedExtensionLength(for path: String) -> Int? {
        guard let ext = matchedExtension(for: path) else { return nil }
        if let siblings = requiresSiblings, !siblings.isEmpty {
            guard resolvedSiblingBase(for: path) != nil else { return nil }
        }
        return ext.count
    }

    public func toDictionary() -> [String: Any] {
        var d: [String: Any] = [
            "id": id,
            "label": label,
            "extensions": extensions.map { Self.normalizeExtension($0) },
            "provides": provides,
            "strategy": strategy,
            "defaultForOpen": defaultForOpen ?? false,
            "priority": priority ?? 0,
        ]
        if let description, !description.isEmpty { d["description"] = description }
        if let adapter, !adapter.isEmpty { d["adapter"] = adapter }
        if let builtin, !builtin.isEmpty { d["builtin"] = builtin }
        if let requiresSiblings, !requiresSiblings.isEmpty { d["requiresSiblings"] = requiresSiblings }
        if let timeoutSec { d["timeoutSec"] = timeoutSec }
        return d
    }

    public static func decodeFromDictionary(_ dict: [String: Any]) throws -> LampFileAssociation {
        guard let id = dict["id"] as? String, !id.isEmpty,
              let label = dict["label"] as? String, !label.isEmpty,
              let exts = dict["extensions"] as? [String], !exts.isEmpty,
              let provides = dict["provides"] as? [String], !provides.isEmpty else {
            throw LamHostError.invalidRequest("fileAssociation requires non-empty 'id', 'label', 'extensions', and 'provides'")
        }
        let strategy = (dict["strategy"] as? String) ?? "shader"
        return LampFileAssociation(
            id: id,
            label: label,
            description: dict["description"] as? String,
            extensions: exts,
            provides: provides,
            strategy: strategy,
            adapter: dict["adapter"] as? String,
            builtin: dict["builtin"] as? String,
            requiresSiblings: dict["requiresSiblings"] as? [String] ?? dict["requires_siblings"] as? [String],
            defaultForOpen: dict["defaultForOpen"] as? Bool ?? dict["default_for_open"] as? Bool,
            priority: (dict["priority"] as? NSNumber)?.intValue,
            timeoutSec: (dict["timeoutSec"] as? NSNumber)?.doubleValue ?? (dict["timeout_sec"] as? NSNumber)?.doubleValue
        )
    }
}

/// Optional sidecar `providers.json` inside any `.lamp` directory (e.g. alongside a `lam compile -target lamp` bundle).
public struct LampSidecarProvidersFile: Codable, Sendable {
    public let schemaVersion: Int?
    public let fileAssociations: [LampFileAssociation]
}

/// Manifest for a standalone file-provider `.lamp` bundle (`"kind": "file_provider"`).
public struct StageFileProviderLampManifest: Codable, Sendable {
    public let schemaVersion: Int
    public let kind: String // "file_provider"
    public let bundleName: String
    public let description: String?
    public let fileAssociations: [LampFileAssociation]
}

/// Loaded standalone `file_provider` `.lamp` bundle.
public struct StageLoadedFileProviderLamp: Sendable {
    public let name: String
    public let manifest: StageFileProviderLampManifest
    public let sourceDirectory: String

    public var summaryDetail: String {
        let exts = Set(manifest.fileAssociations.flatMap { $0.extensions.map { ".\(LampFileAssociation.normalizeExtension($0))" } }).sorted()
        let extPreview = exts.prefix(4).joined(separator: " ") + (exts.count > 4 ? " …" : "")
        let count = manifest.fileAssociations.count
        return "\(count) provider\(count == 1 ? "" : "s")\(extPreview.isEmpty ? "" : " · \(extPreview)")"
    }
}

/// Concrete provider registration resolved from a loaded `.lamp` or built-in runtime handler.
public struct StageResolvedFileProvider: Sendable {
    public let bundleName: String
    public let bundleKind: String // "laminate" | "msl_shader" | "file_provider" | "builtin"
    public let sourceDirectory: String?
    public let association: LampFileAssociation
    public let isImplicitBuiltin: Bool

    public func toDictionary() -> [String: Any] {
        var d = association.toDictionary()
        d["bundle"] = bundleName
        d["bundleKind"] = bundleKind
        d["isImplicitBuiltin"] = isImplicitBuiltin
        if let sourceDirectory { d["pluginDir"] = sourceDirectory }
        return d
    }
}

// MARK: - Provider Registry

public final class StageFileProviderRegistry: @unchecked Sendable {
    private let lock = NSLock()
    private var fileProviderLamps: [String: StageLoadedFileProviderLamp] = [:]
    private var sidecarAssociations: [String: (bundleKind: String, sourceDir: String?, associations: [LampFileAssociation])] = [:]

    public init() {}

    public static func isFileProviderLamp(directory: String) -> Bool {
        let mfURL = URL(fileURLWithPath: directory).appendingPathComponent("manifest.json")
        guard let data = try? Data(contentsOf: mfURL),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              (obj["kind"] as? String) == "file_provider" else {
            return false
        }
        return true
    }

    @discardableResult
    public func loadFileProviderLamp(directory: String) throws -> StageLoadedFileProviderLamp {
        let canonDir = LamBufferTable.canonicalPath(directory)
        let mfURL = URL(fileURLWithPath: canonDir).appendingPathComponent("manifest.json")
        guard let data = try? Data(contentsOf: mfURL) else {
            throw LamHostError.notFound("Missing manifest.json in file_provider .lamp '\(canonDir)'")
        }
        let manifest = try JSONDecoder().decode(StageFileProviderLampManifest.self, from: data)
        guard manifest.kind == "file_provider" else {
            throw LamHostError.invalidRequest("'\(canonDir)' is not a file_provider .lamp bundle")
        }
        try Self.validateBundleName(manifest.bundleName)
        try validateAssociations(manifest.fileAssociations, bundleDir: canonDir)
        let loaded = StageLoadedFileProviderLamp(name: manifest.bundleName, manifest: manifest, sourceDirectory: canonDir)
        lock.lock()
        fileProviderLamps[manifest.bundleName] = loaded
        lock.unlock()
        return loaded
    }

    public static func validateBundleName(_ name: String) throws {
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty,
              trimmed != ".",
              trimmed != "..",
              trimmed.lowercased() != "builtin",
              trimmed.count <= 128 else {
            throw LamHostError.invalidRequest("Invalid file_provider .lamp bundleName '\(name)'")
        }
        let ok = trimmed.unicodeScalars.allSatisfy { s in
            (s.value >= 0x61 && s.value <= 0x7A)
                || (s.value >= 0x41 && s.value <= 0x5A)
                || (s.value >= 0x30 && s.value <= 0x39)
                || s == "_" || s == "-" || s == "."
        }
        guard ok else {
            throw LamHostError.invalidRequest("Invalid file_provider .lamp bundleName '\(name)' (allowed: A-Z, a-z, 0-9, _, -, .)")
        }
    }

    public func allFileProviderLamps() -> [StageLoadedFileProviderLamp] {
        lock.lock()
        defer { lock.unlock() }
        return fileProviderLamps.values.sorted { $0.name < $1.name }
    }

    /// Reads optional `providers.json` (or `fileAssociations` in `manifest.json`) for a compute or shader `.lamp`.
    public func registerFromBundleDirectory(
        bundleName: String,
        bundleKind: String,
        directory: String?,
        explicitAssociations: [LampFileAssociation]? = nil
    ) throws {
        var collected: [LampFileAssociation] = explicitAssociations ?? []
        if let dir = directory {
            let dirURL = URL(fileURLWithPath: dir)
            let sidecarURL = dirURL.appendingPathComponent("providers.json")
            if let data = try? Data(contentsOf: sidecarURL) {
                let parsed = try JSONDecoder().decode(LampSidecarProvidersFile.self, from: data)
                collected.append(contentsOf: parsed.fileAssociations)
            } else if bundleKind == "laminate" {
                // Also support inline `"fileAssociations"` inside a compute bundle's manifest.json.
                let mfURL = dirURL.appendingPathComponent("manifest.json")
                if let data = try? Data(contentsOf: mfURL),
                   let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                   let rawArr = obj["fileAssociations"] as? [[String: Any]], !rawArr.isEmpty {
                    let parsed = try rawArr.map { try LampFileAssociation.decodeFromDictionary($0) }
                    collected.append(contentsOf: parsed)
                }
            }
            if !collected.isEmpty {
                try validateAssociations(collected, bundleDir: dir)
            }
        }
        lock.lock()
        if collected.isEmpty {
            sidecarAssociations.removeValue(forKey: bundleName)
        } else {
            sidecarAssociations[bundleName] = (bundleKind: bundleKind, sourceDir: directory, associations: collected)
        }
        lock.unlock()
    }

    public func validateAssociations(_ associations: [LampFileAssociation], bundleDir: String) throws {
        try Self.validateAssociationsStatic(associations, bundleDir: bundleDir)
    }

    public static func validateAssociationsStatic(_ associations: [LampFileAssociation], bundleDir: String) throws {
        var seenIDs: Set<String> = []
        for a in associations {
            guard !a.id.isEmpty, !a.extensions.isEmpty, !a.provides.isEmpty else {
                throw LamHostError.invalidRequest("File association '\(a.id)' must specify non-empty id, extensions, and provides")
            }
            if !seenIDs.insert(a.id).inserted {
                throw LamHostError.invalidRequest("Duplicate file association id '\(a.id)' in '\(bundleDir)'")
            }
            switch a.strategy {
            case "adapter":
                guard let rel = a.adapter, !rel.isEmpty else {
                    throw LamHostError.invalidRequest("Adapter association '\(a.id)' requires 'adapter' relative path")
                }
                _ = try Self.resolveAdapterExecutable(relativePath: rel, insideBundleDir: bundleDir)
            case "shader", "builtin":
                break
            default:
                throw LamHostError.invalidRequest("Unsupported file provider strategy '\(a.strategy)' in '\(a.id)'")
            }
        }
    }

    /// Strict containment check: adapter executable must stay strictly inside the `.lamp` directory after symlink resolution.
    public static func resolveAdapterExecutable(relativePath: String, insideBundleDir bundleDir: String) throws -> String {
        let trimmed = relativePath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !trimmed.hasPrefix("/") else {
            throw LamHostError.unauthorized("Adapter path '\(relativePath)' must be a relative path inside the .lamp bundle")
        }
        let parts = trimmed.split(separator: "/")
        guard !parts.contains("..") else {
            throw LamHostError.unauthorized("Adapter path '\(relativePath)' must not contain '..'")
        }
        let canonBundle = URL(fileURLWithPath: bundleDir).standardizedFileURL.resolvingSymlinksInPath().path
        let candidate = URL(fileURLWithPath: canonBundle).appendingPathComponent(trimmed).standardizedFileURL.resolvingSymlinksInPath().path
        guard candidate.hasPrefix(canonBundle + "/") else {
            throw LamHostError.unauthorized("Adapter path '\(relativePath)' escapes bundle directory '\(canonBundle)'")
        }
        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: candidate, isDirectory: &isDir), !isDir.boolValue else {
            throw LamHostError.notFound("Adapter executable not found at '\(relativePath)' in '\(canonBundle)'")
        }
        guard fm.isExecutableFile(atPath: candidate) else {
            throw LamHostError.unauthorized("Adapter '\(relativePath)' is not executable (run chmod +x)")
        }
        return candidate
    }

    /// Returns all registered providers, including implicit built-in bindings for loaded `sdf_mesh_bake` / `sdf_raymarch`
    /// and always-available `.npy` field inspection.
    public func allProviders(
        loadedComputeBundles: [LamLoadedBundle],
        loadedShaderLamps: [StageLoadedShaderLamp]
    ) -> [StageResolvedFileProvider] {
        lock.lock()
        let fpLamps = Array(fileProviderLamps.values)
        let sidecars = sidecarAssociations
        lock.unlock()

        var out: [StageResolvedFileProvider] = []
        var bundlesWithExplicit: Set<String> = []

        // 1. Standalone file_provider .lamp bundles
        for fp in fpLamps {
            bundlesWithExplicit.insert(fp.name)
            for a in fp.manifest.fileAssociations {
                out.append(StageResolvedFileProvider(
                    bundleName: fp.name,
                    bundleKind: "file_provider",
                    sourceDirectory: fp.sourceDirectory,
                    association: a,
                    isImplicitBuiltin: false
                ))
            }
        }

        // 2. Shader .lamp manifests (and any sidecar providers.json)
        for s in loadedShaderLamps {
            var seen: Set<String> = []
            for a in (s.manifest.fileAssociations ?? []) {
                seen.insert(a.id)
                bundlesWithExplicit.insert(s.name)
                out.append(StageResolvedFileProvider(
                    bundleName: s.name,
                    bundleKind: "msl_shader",
                    sourceDirectory: s.sourceDirectory,
                    association: a,
                    isImplicitBuiltin: false
                ))
            }
            if let sc = sidecars[s.name] {
                for a in sc.associations where !seen.contains(a.id) {
                    bundlesWithExplicit.insert(s.name)
                    out.append(StageResolvedFileProvider(
                        bundleName: s.name,
                        bundleKind: sc.bundleKind,
                        sourceDirectory: sc.sourceDir ?? s.sourceDirectory,
                        association: a,
                        isImplicitBuiltin: false
                    ))
                }
            }
        }

        // 3. Compute .lamp sidecars + implicit built-in associations for bundled physics plugins
        let computeByName = Dictionary(uniqueKeysWithValues: loadedComputeBundles.map { ($0.name, $0) })
        for (name, sc) in sidecars where sc.bundleKind == "laminate" {
            guard let b = computeByName[name] else { continue }
            bundlesWithExplicit.insert(name)
            for a in sc.associations {
                out.append(StageResolvedFileProvider(
                    bundleName: name,
                    bundleKind: "laminate",
                    sourceDirectory: sc.sourceDir ?? b.sourceDirectory,
                    association: a,
                    isImplicitBuiltin: false
                ))
            }
        }

        if let bakeBundle = computeByName["sdf_mesh_bake"], !bundlesWithExplicit.contains("sdf_mesh_bake") {
            let assoc = LampFileAssociation(
                id: "bake_sdf",
                label: "Bake SDF Brick (GPU)",
                description: "Evaluates exact GPU signed distance field & sparse format-v2 two-level SDF brick from a closed .stl or .obj triangle mesh.",
                extensions: ["stl", "obj"],
                provides: ["sdf_brick", "field", "view_3d"],
                strategy: "builtin",
                builtin: "sdf_mesh_bake",
                defaultForOpen: false,
                priority: 10
            )
            out.append(StageResolvedFileProvider(
                bundleName: "sdf_mesh_bake",
                bundleKind: "laminate",
                sourceDirectory: bakeBundle.sourceDirectory,
                association: assoc,
                isImplicitBuiltin: true
            ))
        }

        if let rayBundle = computeByName["sdf_raymarch"], !bundlesWithExplicit.contains("sdf_raymarch") {
            let assoc = LampFileAssociation(
                id: "raymarch_sdf",
                label: "Raymarch SDF (3D)",
                description: "Opens an interactive 3D GPU sphere-traced raymarch window for a format-v2 two-level SDF brick.",
                extensions: ["sdf.json", "json"],
                provides: ["view_3d", "sdf_brick"],
                strategy: "builtin",
                builtin: "sdf_raymarch",
                requiresSiblings: [".pool.bin", ".blocks.bin", ".coarse.bin"],
                defaultForOpen: true,
                priority: 20
            )
            out.append(StageResolvedFileProvider(
                bundleName: "sdf_raymarch",
                bundleKind: "laminate",
                sourceDirectory: rayBundle.sourceDirectory,
                association: assoc,
                isImplicitBuiltin: true
            ))
        }

        // 4. Built-in zero-copy field visualizer for .npy files
        let npyField = LampFileAssociation(
            id: "field_preview",
            label: "Inspect Field (2D/3D)",
            description: "Opens a 2D slice, 3D heightfield, or 3D orthoslice Metal view directly from a .npy numeric grid.",
            extensions: ["npy"],
            provides: ["view_2d", "view_3d", "field"],
            strategy: "builtin",
            builtin: "field_preview",
            defaultForOpen: false,
            priority: 0
        )
        out.append(StageResolvedFileProvider(
            bundleName: "builtin",
            bundleKind: "builtin",
            sourceDirectory: nil,
            association: npyField,
            isImplicitBuiltin: true
        ))

        return out
    }

    /// Returns all providers matching `path` (and optional `provides` / `bundle` / `providerId`), sorted best-first.
    public func matchingProviders(
        for path: String,
        provides: String? = nil,
        bundle: String? = nil,
        providerId: String? = nil,
        defaultOpenOnly: Bool = false,
        loadedComputeBundles: [LamLoadedBundle],
        loadedShaderLamps: [StageLoadedShaderLamp]
    ) -> [StageResolvedFileProvider] {
        let wantProvides = provides?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let all = allProviders(loadedComputeBundles: loadedComputeBundles, loadedShaderLamps: loadedShaderLamps)

        var scored: [(provider: StageResolvedFileProvider, extLen: Int)] = []
        for p in all {
            if let b = bundle, !b.isEmpty, p.bundleName != b { continue }
            if let pid = providerId, !pid.isEmpty, p.association.id != pid { continue }
            if defaultOpenOnly, !(p.association.defaultForOpen ?? false) { continue }
            if let wp = wantProvides, !wp.isEmpty, !p.association.provides.contains(wp) { continue }
            guard let extLen = p.association.matchedExtensionLength(for: path) else { continue }
            scored.append((p, extLen))
        }

        scored.sort { lhs, rhs in
            if lhs.extLen != rhs.extLen { return lhs.extLen > rhs.extLen }
            let lp = lhs.provider.association.priority ?? 0
            let rp = rhs.provider.association.priority ?? 0
            if lp != rp { return lp > rp }
            if lhs.provider.isImplicitBuiltin != rhs.provider.isImplicitBuiltin {
                return !lhs.provider.isImplicitBuiltin
            }
            if lhs.provider.bundleName != rhs.provider.bundleName {
                return lhs.provider.bundleName < rhs.provider.bundleName
            }
            return lhs.provider.association.id < rhs.provider.association.id
        }
        return scored.map { $0.provider }
    }

    public func extensionsSummary(forBundle bundleName: String, loadedComputeBundles: [LamLoadedBundle], loadedShaderLamps: [StageLoadedShaderLamp]) -> [String] {
        let all = allProviders(loadedComputeBundles: loadedComputeBundles, loadedShaderLamps: loadedShaderLamps)
        var exts: Set<String> = []
        for p in all where p.bundleName == bundleName {
            for e in p.association.extensions {
                exts.insert("." + LampFileAssociation.normalizeExtension(e))
            }
        }
        return exts.sorted()
    }
}

/// Sendable summary returned to `@MainActor` callers (e.g. Stage Hub UI) without crossing actor boundaries with `[String: Any]`.
public struct StageFileProvideSummary: Sendable {
    public let viewId: String?
    public let artifactKind: String
    public let provides: String
}

// MARK: - Provider Execution Engine on StageController

extension StageController {
    /// `@MainActor`-friendly Sendable wrapper around `provideFromFile` for Hub UI actions.
    public func provideFromFileSummary(
        path: String,
        provides requestedKind: String? = nil,
        bundle: String? = nil,
        providerId: String? = nil,
        openView: Bool? = nil,
        focus: Bool = false
    ) async throws -> StageFileProvideSummary {
        let out = try await provideFromFile(
            path: path,
            provides: requestedKind,
            bundle: bundle,
            providerId: providerId,
            options: [:],
            viewId: nil,
            openView: openView,
            focus: focus
        )
        return StageFileProvideSummary(
            viewId: out["viewId"] as? String,
            artifactKind: (out["artifactKind"] as? String) ?? "file",
            provides: (out["provides"] as? String) ?? (requestedKind ?? "view_3d")
        )
    }

    /// Lists all active file providers (optionally filtered to a specific file path, extension, or capability).
    public func listFileProviders(
        path: String? = nil,
        extension extFilter: String? = nil,
        provides: String? = nil,
        bundle: String? = nil
    ) -> [StageResolvedFileProvider] {
        let compute = loader.allBundles()
        let shaders = shaderLamps.allShaderLamps()
        if let path, !path.isEmpty {
            return fileProviders.matchingProviders(
                for: path,
                provides: provides,
                bundle: bundle,
                loadedComputeBundles: compute,
                loadedShaderLamps: shaders
            )
        }
        let normExt = extFilter.map { LampFileAssociation.normalizeExtension($0) }
        let wantProv = provides?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return fileProviders.allProviders(loadedComputeBundles: compute, loadedShaderLamps: shaders).filter { p in
            if let b = bundle, !b.isEmpty, p.bundleName != b { return false }
            if let wp = wantProv, !wp.isEmpty, !p.association.provides.contains(wp) { return false }
            if let ne = normExt, !ne.isEmpty {
                let hasExt = p.association.extensions.contains { LampFileAssociation.normalizeExtension($0) == ne }
                if !hasExt { return false }
            }
            return true
        }
    }

    /// Executes a matching `.lamp` file provider on `path` to produce the requested artifact (`view_3d`, `view_2d`, `mesh`, `sdf_brick`, `field`, `buffers`).
    public func provideFromFile(
        path: String,
        provides requestedKind: String? = nil,
        bundle: String? = nil,
        providerId: String? = nil,
        options: [String: Any] = [:],
        viewId: String? = nil,
        openView: Bool? = nil,
        focus: Bool = false
    ) async throws -> [String: Any] {
        let resolved = try buffers.resolveApprovedPath(path)
        let matches = fileProviders.matchingProviders(
            for: resolved,
            provides: requestedKind,
            bundle: bundle,
            providerId: providerId,
            loadedComputeBundles: loader.allBundles(),
            loadedShaderLamps: shaderLamps.allShaderLamps()
        )
        guard let chosen = matches.first else {
            let capDesc = requestedKind.map { " providing '\($0)'" } ?? ""
            let bundleDesc = bundle.map { " in bundle '\($0)'" } ?? ""
            throw LamHostError.notFound("No loaded .lamp file provider matches '\(URL(fileURLWithPath: resolved).lastPathComponent)'\(capDesc)\(bundleDesc)")
        }
        let targetKind = (requestedKind?.lowercased()).flatMap { $0.isEmpty ? nil : $0 }
            ?? chosen.association.provides.first
            ?? "view_3d"
        let shouldOpenView = openView ?? (targetKind == "view_3d" || targetKind == "view_2d")

        var result: [String: Any]
        switch chosen.association.strategy {
        case "adapter":
            result = try await runAdapterProvider(
                provider: chosen,
                inputPath: resolved,
                targetKind: targetKind,
                options: options,
                viewId: viewId,
                openView: shouldOpenView,
                focus: focus
            )
        case "shader":
            result = try runShaderProvider(
                provider: chosen,
                inputPath: resolved,
                targetKind: targetKind,
                options: options,
                viewId: viewId,
                openView: shouldOpenView,
                focus: focus
            )
        case "builtin":
            result = try await runBuiltinProvider(
                provider: chosen,
                inputPath: resolved,
                targetKind: targetKind,
                options: options,
                viewId: viewId,
                openView: shouldOpenView,
                focus: focus
            )
        default:
            throw LamHostError.invalidRequest("Unsupported provider strategy '\(chosen.association.strategy)'")
        }

        result["provider"] = [
            "bundle": chosen.bundleName,
            "id": chosen.association.id,
            "label": chosen.association.label,
            "strategy": chosen.association.strategy,
        ]
        result["provides"] = targetKind
        result["inputPath"] = resolved
        return result
    }

    // MARK: - Strategy 1: Adapter Executable inside .lamp

    private func runAdapterProvider(
        provider: StageResolvedFileProvider,
        inputPath: String,
        targetKind: String,
        options: [String: Any],
        viewId: String?,
        openView: Bool,
        focus: Bool
    ) async throws -> [String: Any] {
        guard let bundleDir = provider.sourceDirectory,
              let relAdapter = provider.association.adapter else {
            throw LamHostError.invalidRequest("Adapter provider '\(provider.association.id)' missing source directory or adapter path")
        }
        let execPath = try StageFileProviderRegistry.resolveAdapterExecutable(relativePath: relAdapter, insideBundleDir: bundleDir)

        let fm = FileManager.default
        let outDir = fm.temporaryDirectory.appendingPathComponent("lam_provider_\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: outDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: outDir) }

        let optsData = (try? JSONSerialization.data(withJSONObject: options, options: [.sortedKeys])) ?? Data("{}".utf8)
        let optsJSON = String(data: optsData, encoding: .utf8) ?? "{}"
        let timeoutSec = min(600.0, max(1.0, provider.association.timeoutSec ?? 60.0))

        let taskId = "provider_\(provider.bundleName)_\(provider.association.id)"
        let baseName = URL(fileURLWithPath: inputPath).lastPathComponent
        _ = progress.start(id: taskId, title: "\(provider.association.label): \(baseName)", detail: "running \(provider.bundleName).lamp…")

        do {
            let (exitCode, stdoutData, stderrText) = try await Self.runSubprocess(
                executablePath: execPath,
                arguments: [
                    "--input", inputPath,
                    "--provides", targetKind,
                    "--out-dir", outDir.path,
                    "--options", optsJSON,
                ],
                environment: [
                    "LAM_INPUT_PATH": inputPath,
                    "LAM_PROVIDES": targetKind,
                    "LAM_OUT_DIR": outDir.path,
                    "LAM_OPTIONS_JSON": optsJSON,
                    "LAM_BUNDLE_DIR": bundleDir,
                ],
                workingDirectory: bundleDir,
                timeoutSec: timeoutSec
            )

            guard exitCode == 0 else {
                let errMsg = stderrText.trimmingCharacters(in: .whitespacesAndNewlines)
                throw LamHostError.metalFailure("Adapter '\(provider.bundleName)/\(provider.association.id)' failed (exit \(exitCode))\(errMsg.isEmpty ? "" : ": \(errMsg)")")
            }

            guard let payload = try? JSONSerialization.jsonObject(with: stdoutData) as? [String: Any] else {
                let preview = String(data: stdoutData.prefix(300), encoding: .utf8) ?? ""
                throw LamHostError.invalidRequest("Adapter '\(provider.bundleName)/\(provider.association.id)' must print a JSON object to stdout (got: \(preview))")
            }

            let canonOutDir = outDir.standardizedFileURL.resolvingSymlinksInPath().path
            func resolveEmittedPath(_ raw: String) throws -> String {
                let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !trimmed.isEmpty else { throw LamHostError.invalidRequest("Adapter returned empty file path") }
                let url = trimmed.hasPrefix("/")
                    ? URL(fileURLWithPath: trimmed)
                    : outDir.appendingPathComponent(trimmed)
                let resolvedOut = url.standardizedFileURL.resolvingSymlinksInPath().path
                if resolvedOut.hasPrefix(canonOutDir + "/") {
                    guard fm.fileExists(atPath: resolvedOut) else {
                        throw LamHostError.notFound("Adapter output file not found: '\(raw)'")
                    }
                    buffers.approveFile(resolvedOut)
                    return resolvedOut
                }
                // Fallback: only allow pre-approved paths outside outDir
                return try buffers.resolveApprovedPath(resolvedOut)
            }

            // Revoke temporary outDir approvals on exit (GPU buffers already copied into Metal memory)
            var tempApprovedPaths: [String] = []
            defer {
                for p in tempApprovedPaths { buffers.removeApprovedFile(p) }
            }
            func resolveAndTrack(_ raw: String) throws -> String {
                let p = try resolveEmittedPath(raw)
                if p.hasPrefix(canonOutDir + "/") { tempApprovedPaths.append(p) }
                return p
            }

            let outKind = ((payload["kind"] as? String) ?? targetKind).lowercased()
            let title = (payload["title"] as? String) ?? "\(baseName) (\(provider.association.label))"
            let stem = URL(fileURLWithPath: inputPath).deletingPathExtension().lastPathComponent
            let cleanStem = String(stem.lowercased().map { ($0.isLetter || $0.isNumber) ? $0 : "_" }.prefix(24))
            var outDict: [String: Any] = ["artifactKind": outKind]
            if let meta = payload["meta"] { outDict["meta"] = meta }

            switch outKind {
            case "mesh":
                let mesh: StageMeshAsset
                if let meshPath = payload["path"] as? String, !meshPath.isEmpty {
                    let p = try resolveAndTrack(meshPath)
                    mesh = try StageMeshLoader.load(path: p, into: buffers)
                } else if let posNpy = (payload["positions_npy"] as? String) ?? (payload["triangles_npy"] as? String) {
                    let p = try resolveAndTrack(posNpy)
                    let loadedPos = try loadNpyIntoBuffer(path: p)
                    var nrmId: String?
                    if let nrmNpy = payload["normals_npy"] as? String, !nrmNpy.isEmpty {
                        let np = try resolveAndTrack(nrmNpy)
                        nrmId = try loadNpyIntoBuffer(path: np).info.id
                    }
                    mesh = try StageMeshLoader.fromTriangleBuffer(bufferID: loadedPos.info.id, normalsBufferID: nrmId, label: title, buffers: buffers)
                } else {
                    throw LamHostError.invalidRequest("Adapter mesh output requires 'path' (.stl/.obj) or 'positions_npy'")
                }
                outDict["buffers"] = ["positions": mesh.positionsBufferID, "normals": mesh.normalsBufferID]
                outDict["triangleCount"] = mesh.triangleCount
                outDict["boundsMin"] = [mesh.boundsMin.x, mesh.boundsMin.y, mesh.boundsMin.z]
                outDict["boundsMax"] = [mesh.boundsMax.x, mesh.boundsMax.y, mesh.boundsMax.z]
                if openView {
                    let vid = viewId ?? "mesh_\(cleanStem)"
                    let (renderer, _) = try views.openOrGetView(id: vid, title: title, width: 860, height: 640, stealFocus: focus)
                    renderer.setMesh(
                        mesh,
                        hud: StageHudSpec(
                            title: title,
                            subtitle: "\(mesh.triangleCount) triangles · \(provider.bundleName).lamp"
                        )
                    )
                    outDict["viewId"] = vid
                }

            case "sdf_brick":
                guard let rawBase = payload["base_path"] as? String, !rawBase.isEmpty else {
                    throw LamHostError.invalidRequest("Adapter sdf_brick output requires 'base_path' (format-v2 base path without .json)")
                }
                let jsonPath = try resolveAndTrack(rawBase.hasSuffix(".json") ? rawBase : (rawBase + ".json"))
                let base = String(jsonPath.dropLast(5))
                _ = try resolveAndTrack(base + ".pool.bin")
                _ = try resolveAndTrack(base + ".blocks.bin")
                _ = try resolveAndTrack(base + ".coarse.bin")
                let brick = try StageBrickLoader.loadTwoLevelBrick(basePath: base, buffers: buffers)
                for (k, v) in brick { outDict[k] = v }
                if openView {
                    if let vid = try openSdfBrickView(brick: brick, title: title, viewId: viewId ?? "sdf_\(cleanStem)", focus: focus) {
                        outDict["viewId"] = vid
                    }
                }

            case "field":
                guard let npyRel = (payload["npy"] as? String) ?? (payload["path"] as? String) else {
                    throw LamHostError.invalidRequest("Adapter field output requires 'npy' (or 'path')")
                }
                let npyPath = try resolveAndTrack(npyRel)
                let loaded = try loadNpyIntoBuffer(path: npyPath)
                let dims = (payload["dims"] as? [NSNumber])?.map { $0.intValue } ?? loaded.shape
                outDict["buffer"] = loaded.info.id
                outDict["buffers"] = ["field": loaded.info.id]
                outDict["dtype"] = loaded.info.dtype
                outDict["dims"] = dims
                if openView {
                    let mode = (payload["mode"] as? String)
                        ?? (dims.count >= 3 ? "orthoslice3d" : (targetKind == "view_3d" ? "heightfield3d" : "slice2d"))
                    let colormap = (payload["colormap"] as? String) ?? "viridis"
                    let vid = viewId ?? "field_\(cleanStem)"
                    let res = try handleOpenViewField([
                        "id": vid,
                        "buffer": loaded.info.id,
                        "dims": dims,
                        "mode": mode,
                        "colormap": colormap,
                        "title": title,
                        "focus": focus,
                    ])
                    if res.isError {
                        throw LamHostError.invalidRequest(res.content.first?.text ?? "Failed to open field view")
                    }
                    outDict["viewId"] = vid
                }

            case "buffers":
                guard let rawBufs = payload["buffers"] as? [String: Any] else {
                    throw LamHostError.invalidRequest("Adapter buffers output requires 'buffers' dictionary")
                }
                var loadedMap: [String: String] = [:]
                var details: [String: Any] = [:]
                for (name, specAny) in rawBufs {
                    if let npyRel = specAny as? String {
                        let p = try resolveAndTrack(npyRel)
                        let loaded = try loadNpyIntoBuffer(path: p)
                        loadedMap[name] = loaded.info.id
                        details[name] = ["id": loaded.info.id, "dtype": loaded.info.dtype, "shape": loaded.shape, "length": loaded.info.length]
                    } else if let spec = specAny as? [String: Any] {
                        if let npyRel = spec["npy"] as? String {
                            let p = try resolveAndTrack(npyRel)
                            let loaded = try loadNpyIntoBuffer(path: p)
                            loadedMap[name] = loaded.info.id
                            details[name] = ["id": loaded.info.id, "dtype": loaded.info.dtype, "shape": loaded.shape, "length": loaded.info.length]
                        } else if let binRel = spec["bin"] as? String, let dtype = spec["dtype"] as? String {
                            let p = try resolveAndTrack(binRel)
                            let info = try buffers.loadFile(pathOrToken: p, dtype: dtype)
                            loadedMap[name] = info.id
                            details[name] = ["id": info.id, "dtype": info.dtype, "length": info.length]
                        } else {
                            throw LamHostError.invalidRequest("Adapter buffer '\(name)' requires 'npy' or ('bin' + 'dtype')")
                        }
                    } else {
                        throw LamHostError.invalidRequest("Adapter buffer '\(name)' must be a .npy path string or { npy } / { bin, dtype } object")
                    }
                }
                outDict["buffers"] = loadedMap
                outDict["bufferDetails"] = details

            case "view_shader":
                let shaderBundle = (payload["bundle"] as? String) ?? provider.bundleName
                guard let loadedShader = shaderLamps.shaderLamp(named: shaderBundle) else {
                    throw LamHostError.notFound("Shader .lamp '\(shaderBundle)' is not loaded")
                }
                var orderedBufIDs: [String] = []
                if let rawBufs = payload["buffers"] as? [String] {
                    for rel in rawBufs {
                        let p = try resolveAndTrack(rel)
                        let loaded = try loadNpyIntoBuffer(path: p)
                        orderedBufIDs.append(loaded.info.id)
                    }
                }
                var uniforms = loadedShader.manifest.defaultUniforms
                if let uNums = payload["uniforms"] as? [NSNumber] {
                    uniforms = uNums.map { $0.floatValue }
                }
                var compiled = loadedShader.compiled
                compiled.bufferIDs = orderedBufIDs
                compiled.uniforms = uniforms
                let vid = viewId ?? "shader_\(cleanStem)"
                let (renderer, _) = try views.openOrGetView(id: vid, title: title, width: 860, height: 640, stealFocus: focus)
                renderer.setShader(compiled, hud: StageHudSpec(title: title, subtitle: "\(shaderBundle).lamp"))
                outDict["viewId"] = vid
                outDict["buffers"] = Dictionary(uniqueKeysWithValues: orderedBufIDs.enumerated().map { ("buffer\($0.offset + 1)", $0.element) })

            default:
                throw LamHostError.invalidRequest("Adapter returned unsupported artifact kind '\(outKind)'")
            }

            progress.finish(id: taskId, detail: outKind)
            return outDict
        } catch {
            progress.finish(id: taskId, detail: error.localizedDescription, isError: true)
            throw error
        }
    }

    // MARK: - Strategy 2: Shader .lamp Bound Directly to File Buffers

    private func runShaderProvider(
        provider: StageResolvedFileProvider,
        inputPath: String,
        targetKind: String,
        options: [String: Any],
        viewId: String?,
        openView: Bool,
        focus: Bool
    ) throws -> [String: Any] {
        guard let loadedShader = shaderLamps.shaderLamp(named: provider.bundleName) else {
            throw LamHostError.notFound("Shader .lamp '\(provider.bundleName)' is not loaded")
        }
        let url = URL(fileURLWithPath: inputPath)
        let ext = url.pathExtension.lowercased()
        let baseName = url.lastPathComponent
        let cleanStem = String(url.deletingPathExtension().lastPathComponent.lowercased().map { ($0.isLetter || $0.isNumber) ? $0 : "_" }.prefix(24))

        var boundIDs: [String] = []
        var bufMap: [String: String] = [:]
        var extraMeta: [String: Any] = [:]

        if ext == "npy" {
            let loaded = try loadNpyIntoBuffer(path: inputPath)
            boundIDs = [loaded.info.id]
            bufMap["data"] = loaded.info.id
            extraMeta["shape"] = loaded.shape
            extraMeta["dtype"] = loaded.info.dtype
        } else if StageMeshLoader.canPreviewNatively(path: inputPath) {
            let mesh = try StageMeshLoader.load(path: inputPath, into: buffers)
            boundIDs = [mesh.positionsBufferID, mesh.normalsBufferID]
            bufMap["positions"] = mesh.positionsBufferID
            bufMap["normals"] = mesh.normalsBufferID
            extraMeta["triangleCount"] = mesh.triangleCount
        } else if ext == "json",
                  FileManager.default.fileExists(atPath: String(inputPath.dropLast(5)) + ".pool.bin") {
            let base = String(inputPath.dropLast(5))
            let brick = try StageBrickLoader.loadTwoLevelBrick(basePath: base, buffers: buffers)
            if let bufs = brick["buffers"] as? [String: String],
               let pool = bufs["pool"], let slots = bufs["slots"], let coarse = bufs["coarse"] {
                boundIDs = [pool, slots, coarse]
                bufMap = bufs
            }
            extraMeta["sdfBrick"] = brick
        } else {
            let dtype = (options["dtype"] as? String) ?? "u8"
            let info = try buffers.loadFile(pathOrToken: inputPath, dtype: dtype)
            boundIDs = [info.id]
            bufMap["raw"] = info.id
            extraMeta["dtype"] = info.dtype
            extraMeta["length"] = info.length
        }

        var compiled = loadedShader.compiled
        compiled.bufferIDs = boundIDs
        if let uNums = options["uniforms"] as? [NSNumber] {
            compiled.uniforms = uNums.map { $0.floatValue }
        } else if let shape = extraMeta["shape"] as? [Int], compiled.uniforms.isEmpty {
            // Convenience: when shader declares no defaults and input is .npy, pass shape dims in uniforms[0..2]
            compiled.uniforms = shape.prefix(4).map { Float($0) }
        }

        var out: [String: Any] = [
            "artifactKind": targetKind,
            "buffers": bufMap,
            "boundBufferIDs": boundIDs,
            "meta": extraMeta,
        ]
        if openView {
            let vid = viewId ?? "\(provider.bundleName)_\(cleanStem)"
            let title = "\(baseName) · \(provider.association.label)"
            let (renderer, _) = try views.openOrGetView(id: vid, title: title, width: 860, height: 640, stealFocus: focus)
            renderer.setShader(compiled, hud: StageHudSpec(title: baseName, subtitle: "\(provider.bundleName).lamp"))
            out["viewId"] = vid
        }
        return out
    }

    // MARK: - Strategy 3: Built-in GPU Pipelines (`field_preview`, `sdf_raymarch`, `sdf_mesh_bake`)

    private func runBuiltinProvider(
        provider: StageResolvedFileProvider,
        inputPath: String,
        targetKind: String,
        options: [String: Any],
        viewId: String?,
        openView: Bool,
        focus: Bool
    ) async throws -> [String: Any] {
        let builtinName = provider.association.builtin ?? provider.association.id
        switch builtinName {
        case "field_preview":
            return try runBuiltinFieldPreview(inputPath: inputPath, targetKind: targetKind, options: options, viewId: viewId, openView: openView, focus: focus)
        case "sdf_raymarch":
            return try runBuiltinSdfRaymarch(provider: provider, inputPath: inputPath, viewId: viewId, openView: openView, focus: focus)
        case "sdf_mesh_bake":
            return try await runBuiltinSdfMeshBake(inputPath: inputPath, targetKind: targetKind, options: options, viewId: viewId, openView: openView, focus: focus)
        default:
            throw LamHostError.invalidRequest("Unknown built-in file provider '\(builtinName)'")
        }
    }

    private func runBuiltinFieldPreview(
        inputPath: String,
        targetKind: String,
        options: [String: Any],
        viewId: String?,
        openView: Bool,
        focus: Bool
    ) throws -> [String: Any] {
        let loaded = try loadNpyIntoBuffer(path: inputPath)
        let url = URL(fileURLWithPath: inputPath)
        let cleanStem = String(url.deletingPathExtension().lastPathComponent.lowercased().map { ($0.isLetter || $0.isNumber) ? $0 : "_" }.prefix(24))
        let dims = loaded.shape.isEmpty ? [loaded.info.length, 1] : (loaded.shape.count == 1 ? [loaded.shape[0], 1] : loaded.shape)
        var out: [String: Any] = [
            "artifactKind": "field",
            "buffer": loaded.info.id,
            "buffers": ["field": loaded.info.id],
            "dtype": loaded.info.dtype,
            "dims": dims,
        ]
        if openView {
            let mode = (options["mode"] as? String)
                ?? (dims.count >= 3 ? "orthoslice3d" : (targetKind == "view_3d" ? "heightfield3d" : "slice2d"))
            let colormap = (options["colormap"] as? String) ?? "viridis"
            let vid = viewId ?? "field_\(cleanStem)"
            let res = try handleOpenViewField([
                "id": vid,
                "buffer": loaded.info.id,
                "dims": dims,
                "mode": mode,
                "colormap": colormap,
                "title": url.lastPathComponent,
                "focus": focus,
            ])
            if res.isError {
                throw LamHostError.invalidRequest(res.content.first?.text ?? "Failed to open field view")
            }
            out["viewId"] = vid
            out["mode"] = mode
        }
        return out
    }

    private func runBuiltinSdfRaymarch(
        provider: StageResolvedFileProvider,
        inputPath: String,
        viewId: String?,
        openView: Bool,
        focus: Bool
    ) throws -> [String: Any] {
        let base = provider.association.resolvedSiblingBase(for: inputPath)
            ?? (inputPath.lowercased().hasSuffix(".json") ? String(inputPath.dropLast(5)) : inputPath)
        let jsonOverride = inputPath.lowercased().hasSuffix(".json") ? inputPath : nil
        let brick = try StageBrickLoader.loadTwoLevelBrick(basePath: base, jsonPathOverride: jsonOverride, buffers: buffers)
        var out = brick
        out["artifactKind"] = "sdf_brick"
        if openView {
            let name = (brick["name"] as? String) ?? URL(fileURLWithPath: base).lastPathComponent
            let cleanStem = String(name.lowercased().map { ($0.isLetter || $0.isNumber) ? $0 : "_" }.prefix(24))
            if let vid = try openSdfBrickView(brick: brick, title: "\(name) (SDF)", viewId: viewId ?? "sdf_\(cleanStem)", focus: focus) {
                out["viewId"] = vid
            }
        }
        return out
    }

    /// Opens an interactive 3D `sdf_raymarch` Metal view window from a loaded format-v2 SDF brick dictionary.
    @discardableResult
    private func openSdfBrickView(brick: [String: Any], title: String, viewId: String, focus: Bool) throws -> String? {
        guard let rayBundle = loader.bundle(named: "sdf_raymarch") else { return nil }
        guard let kernelName = rayBundle.manifest.kernelOrder.first(where: { $0.hasSuffix("render_two_level_sdf") }) else {
            return nil
        }
        guard let bufs = brick["buffers"] as? [String: String],
              let dims = brick["dims"] as? [String: Any],
              let geom = brick["geom"] as? [String: Any],
              let bmin = brick["bodyMin"] as? [Double], bmin.count == 3,
              let bmax = brick["bodyMax"] as? [Double], bmax.count == 3,
              let center = brick["center"] as? [Double], center.count == 3,
              let span = brick["span"] as? [Double], span.count == 3 else {
            return nil
        }
        let diag = sqrt(span[0] * span[0] + span[1] * span[1] + span[2] * span[2])
        let dist = max(diag * 1.45, 0.5)
        let fineSpacing = (geom["fineSpacing"] as? [String: Any]) ?? ["x": 0.05, "y": 0.05, "z": 0.05]
        let dx = max(
            (fineSpacing["x"] as? Double) ?? 0.05,
            max((fineSpacing["y"] as? Double) ?? 0.05, (fineSpacing["z"] as? Double) ?? 0.05)
        )
        let sceneScale = (brick["sceneScale"] as? Double) ?? max(diag, 0.25)
        let fineBand = (brick["fineBand"] as? Double) ?? (3.0 * dx)
        let epsSdf = (brick["epsSdf"] as? Double) ?? (1.7 * dx)
        let defaultDemi = (brick["defaultDemihullOffset"] as? Double) ?? 0.0

        let cam = StageOrbitCamera(
            target: SIMD3<Float>(Float(center[0]), Float(center[1]), Float(center[2])),
            azimuth: 2.35,
            elevation: 0.34,
            distance: Float(dist),
            tanHalfFov: 0.42
        )
        let eye = cam.eye

        let params: [String: Any] = [
            "dims": dims,
            "geom": geom,
            "pose": [
                "pos": ["x": 0.0, "y": 0.0, "z": 0.0],
                "quat": ["w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0],
                "demihullOffset": defaultDemi,
            ],
            "wcfg": [
                "nx": 1, "ny": 1, "originX": 0.0, "originY": 0.0, "dx": 1.0, "dy": 1.0,
                "maxAmp": 0.0, "ampScale": 1.0, "symY": false, "active": false,
            ],
            "rcfg": [
                "width": 860, "height": 640, "mode": 0,
                "eye": ["x": Double(eye.x), "y": Double(eye.y), "z": Double(eye.z)],
                "lookAt": ["x": center[0], "y": center[1], "z": center[2]],
                "upHint": ["x": 0.0, "y": 0.0, "z": 1.0],
                "tanHalfFov": 0.42,
                "boxMin": ["x": bmin[0], "y": bmin[1], "z": bmin[2]],
                "boxMax": ["x": bmax[0], "y": bmax[1], "z": bmax[2]],
                "dx": dx,
                "epsSdf": epsSdf,
                "sliceNormal": ["x": 0.0, "y": 1.0, "z": 0.0],
                "sliceOffset": center[1],
                "sceneScale": sceneScale,
                "fineBand": fineBand,
                "jitterX": 0.5, "jitterY": 0.5,
                "showWater": false, "showLines": true, "lineSpacing": max(sceneScale * 0.1, 0.05),
                "showFloor": false, "floorZ": bmin[2] - 0.1 * sceneScale,
                "adjScale": 1.0, "outputLinear": true,
            ],
        ]

        let openArgs: [String: Any] = [
            "id": viewId,
            "title": title,
            "width": 860,
            "height": 640,
            "focus": focus,
            "bundle": "sdf_raymarch",
            "kernel": kernelName,
            "buffers": bufs,
            "params": params,
            "camera": [
                "target": center,
                "azimuth": 2.35,
                "elevation": 0.34,
                "distance": dist,
                "tanHalfFov": 0.42,
            ],
            "camera_paths": ["prefix": "rcfg"],
            "hud": [
                "title": title,
                "subtitle": "Two-level SDF brick · sdf_raymarch.lamp",
            ],
        ]
        let res = try handleOpenViewKernel(openArgs)
        if res.isError {
            throw LamHostError.metalFailure(res.content.first?.text ?? "Failed to open sdf_raymarch view")
        }
        return viewId
    }

    /// GPU-accelerated `.stl` / `.obj` -> exact dense SDF & sparse format-v2 two-level SDF brick using `sdf_mesh_bake.lamp`.
    private func runBuiltinSdfMeshBake(
        inputPath: String,
        targetKind: String,
        options: [String: Any],
        viewId: String?,
        openView: Bool,
        focus: Bool
    ) async throws -> [String: Any] {
        guard let bakeBundle = loader.bundle(named: "sdf_mesh_bake") else {
            throw LamHostError.notFound("Plugin 'sdf_mesh_bake.lamp' must be loaded to bake an SDF brick from a mesh")
        }
        guard let evalKernel = bakeBundle.manifest.kernelOrder.first(where: { $0.hasSuffix("sdf_mesh_eval_f32") }),
              let padKernel = bakeBundle.manifest.kernelOrder.first(where: { $0.hasSuffix("sdf_brick_pad_linear_f32") }),
              let packKernel = bakeBundle.manifest.kernelOrder.first(where: { $0.hasSuffix("sdf_brick_pack_pool_f32") }) else {
            throw LamHostError.abiMismatch("Bundle 'sdf_mesh_bake' is missing expected kernels")
        }

        let url = URL(fileURLWithPath: inputPath)
        let baseName = url.lastPathComponent
        let stem = url.deletingPathExtension().lastPathComponent
        let cleanStem = String(stem.lowercased().map { ($0.isLetter || $0.isNumber) ? $0 : "_" }.prefix(24))

        let taskId = "bake_sdf_\(cleanStem)"
        _ = progress.start(id: taskId, title: "Baking SDF: \(baseName)", detail: "loading mesh…", progress: 0.05)

        // Track every GPU buffer created during baking; dispose anything not explicitly transferred to the caller.
        var ownedBuffers: [String] = []
        var keptBuffers: Set<String> = []
        defer {
            for bid in ownedBuffers where !keptBuffers.contains(bid) {
                _ = buffers.dispose(id: bid)
            }
        }

        do {
            let mesh = try StageMeshLoader.load(path: inputPath, into: buffers)
            ownedBuffers.append(mesh.positionsBufferID)
            ownedBuffers.append(mesh.normalsBufferID)
            let nT = mesh.triangleCount
            let maxRes = max(16, min(192, (options["resolution"] as? NSNumber)?.intValue ?? 48))
            let blockSize = max(4, min(16, (options["block_size"] as? NSNumber)?.intValue ?? 8))
            let padFrac = max(0.05, min(0.5, (options["pad_fraction"] as? NSNumber)?.doubleValue ?? 0.15))

            let rawSpan = mesh.boundsMax - mesh.boundsMin
            let maxSpan = max(Double(rawSpan.x), max(Double(rawSpan.y), Double(rawSpan.z)), 1e-4)
            let pad = maxSpan * padFrac
            let ox = Double(mesh.boundsMin.x) - pad
            let oy = Double(mesh.boundsMin.y) - pad
            let oz = Double(mesh.boundsMin.z) - pad
            let sx = Double(rawSpan.x) + 2.0 * pad
            let sy = Double(rawSpan.y) + 2.0 * pad
            let sz = Double(rawSpan.z) + 2.0 * pad

            let hFine = max(sx, max(sy, sz)) / Double(maxRes - 1)
            func alignToBlock(_ rawCount: Int) -> Int {
                let blocks = max(1, (rawCount + blockSize - 1) / blockSize)
                return blocks * blockSize
            }
            let nx = alignToBlock(max(blockSize, Int(ceil(sx / hFine)) + 1))
            let ny = alignToBlock(max(blockSize, Int(ceil(sy / hFine)) + 1))
            let nz = alignToBlock(max(blockSize, Int(ceil(sz / hFine)) + 1))
            let nFine = nx * ny * nz

            // Build query points buffer (Vec3[F32], row-major x, y, z) and chunkIdx buffer
            var finePts = [Float](repeating: 0, count: nFine * 3)
            var idx = 0
            for ix in 0..<nx {
                let x = Float(ox + Double(ix) * hFine)
                for iy in 0..<ny {
                    let y = Float(oy + Double(iy) * hFine)
                    for iz in 0..<nz {
                        let z = Float(oz + Double(iz) * hFine)
                        finePts[idx] = x
                        finePts[idx + 1] = y
                        finePts[idx + 2] = z
                        idx += 3
                    }
                }
            }
            let ptsInfo = try buffers.alloc(dtype: "vec3f32", length: nFine)
            defer { _ = buffers.dispose(id: ptsInfo.id) }
            _ = try buffers.writeBytes(id: ptsInfo.id, offset: 0, data: finePts.withUnsafeBytes { Data($0) })

            let nChunks = max(1, (nT + 31) / 32)
            let chunkIndices: [Int32] = (0..<nChunks).map { Int32($0) }
            let chunkInfo = try buffers.alloc(dtype: "i32", length: nChunks)
            defer { _ = buffers.dispose(id: chunkInfo.id) }
            _ = try buffers.writeBytes(id: chunkInfo.id, offset: 0, data: chunkIndices.withUnsafeBytes { Data($0) })

            _ = progress.upsert(id: taskId, detail: "GPU eval \(nx)×\(ny)×\(nz) (\(nT) tris)…", progress: 0.25)

            // Run GPU exact Ericson + Van Oosterom-Strackee winding evaluation on fine grid
            let finePhiOut = try await executor.call(LamCallRequest(
                bundle: "sdf_mesh_bake",
                kernel: evalKernel,
                backend: .metal,
                dims: ["NP": Int32(nFine), "NT": Int32(nT), "NC": Int32(nChunks)],
                inputs: [
                    "pts": ptsInfo.id,
                    "tris": mesh.positionsBufferID,
                    "chunkIdx": chunkInfo.id,
                ]
            ))
            guard let finePhiId = finePhiOut.outputBufs.values.first?.id ?? (finePhiOut.outputs.values.first as? String) else {
                throw LamHostError.metalFailure("sdf_mesh_eval_f32 did not return an output buffer ID")
            }
            ownedBuffers.append(finePhiId)

            // If caller specifically asked only for the dense 3D field, return it directly!
            if targetKind == "field" {
                var out: [String: Any] = [
                    "artifactKind": "field",
                    "buffer": finePhiId,
                    "buffers": ["field": finePhiId, "positions": mesh.positionsBufferID],
                    "dtype": "f32",
                    "dims": [nx, ny, nz],
                    "origin": [ox, oy, oz],
                    "spacing": [hFine, hFine, hFine],
                    "triangleCount": nT,
                ]
                if openView {
                    let vid = viewId ?? "sdf_field_\(cleanStem)"
                    let res = try handleOpenViewField([
                        "id": vid,
                        "buffer": finePhiId,
                        "dims": [nx, ny, nz],
                        "mode": "orthoslice3d",
                        "colormap": "coolwarm",
                        "title": "\(baseName) · SDF",
                        "focus": focus,
                    ])
                    if !res.isError { out["viewId"] = vid }
                }
                keptBuffers.insert(finePhiId)
                keptBuffers.insert(mesh.positionsBufferID)
                progress.finish(id: taskId, detail: "\(nx)×\(ny)×\(nz) SDF field")
                return out
            }

            _ = progress.upsert(id: taskId, detail: "packing two-level brick…", progress: 0.65)

            // Pad fine grid via GPU `sdf_brick_pad_linear_f32`
            let px = nx + 2, py = ny + 2, pz = nz + 2
            let nPad = px * py * pz
            let padIdxArr: [Int32] = (0..<nPad).map { Int32($0) }
            let padIdxInfo = try buffers.alloc(dtype: "i32", length: nPad)
            defer { _ = buffers.dispose(id: padIdxInfo.id) }
            _ = try buffers.writeBytes(id: padIdxInfo.id, offset: 0, data: padIdxArr.withUnsafeBytes { Data($0) })

            let padOut = try await executor.call(LamCallRequest(
                bundle: "sdf_mesh_bake",
                kernel: padKernel,
                backend: .metal,
                dims: ["NG": Int32(nFine), "NPAD": Int32(nPad)],
                inputs: [
                    "vals": finePhiId,
                    "padIdx": padIdxInfo.id,
                    "dims": ["x": nx, "y": ny, "z": nz],
                    "symAxis": -1,
                ]
            ))
            guard let fPaddedId = padOut.outputBufs.values.first?.id ?? (padOut.outputs.values.first as? String) else {
                throw LamHostError.metalFailure("sdf_brick_pad_linear_f32 did not return an output buffer ID")
            }
            defer { _ = buffers.dispose(id: fPaddedId) }

            // Identify active blocks within narrow band (`|phi| <= fineBand`) and build coarse grid (2x downsampled)
            let fineBand = max(3.5 * hFine, (options["fine_band"] as? NSNumber)?.doubleValue ?? (3.5 * hFine))
            let fineBytes = try buffers.readBytes(id: finePhiId, offset: 0, length: nFine * 4)
            let bdx = nx / blockSize, bdy = ny / blockSize, bdz = nz / blockSize
            var slots = [Int32](repeating: -1, count: bdx * bdy * bdz)
            var activeBlocks = [Int32]() // packed MeshI3 (x, y, z)
            var activeCount = 0

            fineBytes.withUnsafeBytes { raw in
                let phi = raw.bindMemory(to: Float.self)
                let bandF = Float(fineBand)
                for bx in 0..<bdx {
                    for by in 0..<bdy {
                        for bz in 0..<bdz {
                            var near = false
                            let x0 = bx * blockSize, y0 = by * blockSize, z0 = bz * blockSize
                            outer: for lx in 0..<blockSize {
                                let gx = x0 + lx
                                for ly in 0..<blockSize {
                                    let gy = y0 + ly
                                    let rowOff = (gx * ny + gy) * nz + z0
                                    for lz in 0..<blockSize {
                                        if abs(phi[rowOff + lz]) <= bandF {
                                            near = true
                                            break outer
                                        }
                                    }
                                }
                            }
                            if near {
                                slots[(bx * bdy + by) * bdz + bz] = Int32(activeCount)
                                activeBlocks.append(Int32(bx))
                                activeBlocks.append(Int32(by))
                                activeBlocks.append(Int32(bz))
                                activeCount += 1
                            }
                        }
                    }
                }
            }
            // Ensure at least 1 active block so pool buffer is always non-empty
            if activeCount == 0 {
                slots[0] = 0
                activeBlocks = [0, 0, 0]
                activeCount = 1
            }

            // Pack active blocks into sparse B+2 padded pool on GPU via `sdf_brick_pack_pool_f32`
            let edge = blockSize + 2
            let nPool = activeCount * edge * edge * edge
            let activeBlkInfo = try buffers.alloc(dtype: "i32", length: activeBlocks.count)
            defer { _ = buffers.dispose(id: activeBlkInfo.id) }
            _ = try buffers.writeBytes(id: activeBlkInfo.id, offset: 0, data: activeBlocks.withUnsafeBytes { Data($0) })

            let poolIdxArr: [Int32] = (0..<nPool).map { Int32($0) }
            let poolIdxInfo = try buffers.alloc(dtype: "i32", length: nPool)
            defer { _ = buffers.dispose(id: poolIdxInfo.id) }
            _ = try buffers.writeBytes(id: poolIdxInfo.id, offset: 0, data: poolIdxArr.withUnsafeBytes { Data($0) })

            let packOut = try await executor.call(LamCallRequest(
                bundle: "sdf_mesh_bake",
                kernel: packKernel,
                backend: .metal,
                dims: ["NPAD": Int32(nPad), "NA": Int32(activeCount), "NPOOL": Int32(nPool)],
                inputs: [
                    "fPadded": fPaddedId,
                    "activeBlocks": activeBlkInfo.id,
                    "poolIdx": poolIdxInfo.id,
                    "dims": ["x": nx, "y": ny, "z": nz],
                    "blockSize": blockSize,
                ]
            ))
            guard let poolId = packOut.outputBufs.values.first?.id ?? (packOut.outputs.values.first as? String) else {
                throw LamHostError.metalFailure("sdf_brick_pack_pool_f32 did not return an output buffer ID")
            }
            ownedBuffers.append(poolId)

            // Build 2x coarse padded grid (`(cnx+2) x (cny+2) x (cnz+2)`) directly from fine phi
            let cnx = max(4, (nx + 1) / 2), cny = max(4, (ny + 1) / 2), cnz = max(4, (nz + 1) / 2)
            let chx = Double(nx - 1) * hFine / Double(cnx - 1)
            let chy = Double(ny - 1) * hFine / Double(cny - 1)
            let chz = Double(nz - 1) * hFine / Double(cnz - 1)
            var coarseRaw = [Float](repeating: 0, count: cnx * cny * cnz)
            fineBytes.withUnsafeBytes { raw in
                let phi = raw.bindMemory(to: Float.self)
                for ix in 0..<cnx {
                    let fx = min(nx - 1, Int((Double(ix) * chx / hFine).rounded()))
                    for iy in 0..<cny {
                        let fy = min(ny - 1, Int((Double(iy) * chy / hFine).rounded()))
                        for iz in 0..<cnz {
                            let fz = min(nz - 1, Int((Double(iz) * chz / hFine).rounded()))
                            coarseRaw[(ix * cny + iy) * cnz + iz] = phi[(fx * ny + fy) * nz + fz]
                        }
                    }
                }
            }
            let coarseRawInfo = try buffers.alloc(dtype: "f32", length: coarseRaw.count)
            defer { _ = buffers.dispose(id: coarseRawInfo.id) }
            _ = try buffers.writeBytes(id: coarseRawInfo.id, offset: 0, data: coarseRaw.withUnsafeBytes { Data($0) })

            let cPadCount = (cnx + 2) * (cny + 2) * (cnz + 2)
            let cPadIdxArr: [Int32] = (0..<cPadCount).map { Int32($0) }
            let cPadIdxInfo = try buffers.alloc(dtype: "i32", length: cPadCount)
            defer { _ = buffers.dispose(id: cPadIdxInfo.id) }
            _ = try buffers.writeBytes(id: cPadIdxInfo.id, offset: 0, data: cPadIdxArr.withUnsafeBytes { Data($0) })

            let cPadOut = try await executor.call(LamCallRequest(
                bundle: "sdf_mesh_bake",
                kernel: padKernel,
                backend: .metal,
                dims: ["NG": Int32(coarseRaw.count), "NPAD": Int32(cPadCount)],
                inputs: [
                    "vals": coarseRawInfo.id,
                    "padIdx": cPadIdxInfo.id,
                    "dims": ["x": cnx, "y": cny, "z": cnz],
                    "symAxis": -1,
                ]
            ))
            guard let coarseId = cPadOut.outputBufs.values.first?.id ?? (cPadOut.outputs.values.first as? String) else {
                throw LamHostError.metalFailure("Failed to pad coarse SDF grid")
            }
            ownedBuffers.append(coarseId)

            let slotsInfo = try buffers.alloc(dtype: "i32", length: slots.count)
            ownedBuffers.append(slotsInfo.id)
            _ = try buffers.writeBytes(id: slotsInfo.id, offset: 0, data: slots.withUnsafeBytes { Data($0) })
            let dPoolInfo = try buffers.alloc(dtype: "f32", length: 1)
            ownedBuffers.append(dPoolInfo.id)
            let dCoarseInfo = try buffers.alloc(dtype: "f32", length: 1)
            ownedBuffers.append(dCoarseInfo.id)
            let waveEtaInfo = try buffers.alloc(dtype: "f32", length: 1)
            ownedBuffers.append(waveEtaInfo.id)

            let bmin = [ox, oy, oz]
            let bmax = [ox + Double(nx - 1) * hFine, oy + Double(ny - 1) * hFine, oz + Double(nz - 1) * hFine]
            let span = [bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]]
            let center = [0.5 * (bmin[0] + bmax[0]), 0.5 * (bmin[1] + bmax[1]), 0.5 * (bmin[2] + bmax[2])]

            let brick: [String: Any] = [
                "artifactKind": "sdf_brick",
                "name": stem,
                "buffers": [
                    "pool": poolId,
                    "slots": slotsInfo.id,
                    "coarse": coarseId,
                    "dPool": dPoolInfo.id,
                    "dCoarse": dCoarseInfo.id,
                    "waveEta": waveEtaInfo.id,
                    "densePhi": finePhiId,
                ],
                "bufferLengths": [
                    "pool": nPool,
                    "slots": slots.count,
                    "coarse": cPadCount,
                    "activeBlocks": activeCount,
                    "totalBlocks": bdx * bdy * bdz,
                ],
                "dims": [
                    "nx": nx, "ny": ny, "nz": nz,
                    "blockSize": blockSize,
                    "bdx": bdx, "bdy": bdy, "bdz": bdz,
                    "cnx": cnx, "cny": cny, "cnz": cnz,
                    "symAxis": -1,
                ],
                "geom": [
                    "fineOrigin": ["x": ox, "y": oy, "z": oz],
                    "fineSpacing": ["x": hFine, "y": hFine, "z": hFine],
                    "coarseOrigin": ["x": ox, "y": oy, "z": oz],
                    "coarseSpacing": ["x": chx, "y": chy, "z": chz],
                    "symValue": 0.0,
                ],
                "bodyMin": bmin,
                "bodyMax": bmax,
                "center": center,
                "span": span,
                "sceneScale": max(span[0], max(span[1], max(span[2], 0.25))),
                "fineBand": fineBand,
                "epsSdf": 1.7 * hFine,
                "defaultDemihullOffset": 0.0,
            ]

            var result = brick
            if openView {
                let vid = viewId ?? "sdf_\(cleanStem)"
                if let rayVid = try openSdfBrickView(brick: brick, title: "\(baseName) · SDF", viewId: vid, focus: focus) {
                    result["viewId"] = rayVid
                } else {
                    let res = try handleOpenViewField([
                        "id": vid,
                        "buffer": finePhiId,
                        "dims": [nx, ny, nz],
                        "mode": "orthoslice3d",
                        "colormap": "coolwarm",
                        "title": "\(baseName) · SDF",
                        "focus": focus,
                    ])
                    if !res.isError { result["viewId"] = vid }
                }
            }

            for id in [poolId, slotsInfo.id, coarseId, dPoolInfo.id, dCoarseInfo.id, waveEtaInfo.id, finePhiId] {
                keptBuffers.insert(id)
            }
            progress.finish(id: taskId, detail: "\(nx)×\(ny)×\(nz) · \(activeCount)/\(bdx * bdy * bdz) active blocks")
            return result
        } catch {
            progress.finish(id: taskId, detail: error.localizedDescription, isError: true)
            throw error
        }
    }

    // MARK: - Helpers

    private func loadNpyIntoBuffer(path: String) throws -> (info: LamBufferInfo, shape: [Int]) {
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        let hdr = try StageNpy.parseHeader(data)
        let payloadLen = data.count - hdr.dataOffset
        let info = try buffers.loadFile(pathOrToken: path, dtype: hdr.dtype, byteOffset: hdr.dataOffset, byteLength: payloadLen)
        return (info, hdr.shape)
    }

    private static func runSubprocess(
        executablePath: String,
        arguments: [String],
        environment: [String: String],
        workingDirectory: String,
        timeoutSec: Double
    ) async throws -> (exitCode: Int32, stdout: Data, stderr: String) {
        try await withCheckedThrowingContinuation { cont in
            DispatchQueue.global(qos: .userInitiated).async {
                let proc = Process()
                proc.executableURL = URL(fileURLWithPath: executablePath)
                proc.arguments = arguments
                proc.currentDirectoryURL = URL(fileURLWithPath: workingDirectory)
                var env = ProcessInfo.processInfo.environment
                for (k, v) in environment { env[k] = v }
                proc.environment = env

                let outPipe = Pipe()
                let errPipe = Pipe()
                proc.standardOutput = outPipe
                proc.standardError = errPipe

                do {
                    try proc.run()
                } catch {
                    try? outPipe.fileHandleForReading.close()
                    try? outPipe.fileHandleForWriting.close()
                    try? errPipe.fileHandleForReading.close()
                    try? errPipe.fileHandleForWriting.close()
                    cont.resume(throwing: LamHostError.metalFailure("Failed to launch adapter '\(executablePath)': \(error.localizedDescription)"))
                    return
                }
                // Close parent-side write ends so EOF arrives promptly when child exits.
                try? outPipe.fileHandleForWriting.close()
                try? errPipe.fileHandleForWriting.close()

                let capBytes = 4 * 1024 * 1024
                let outBox = LockedDataBox(maxBytes: capBytes)
                let errBox = LockedDataBox(maxBytes: capBytes)
                let readGroup = DispatchGroup()

                readGroup.enter()
                DispatchQueue.global(qos: .utility).async {
                    let fh = outPipe.fileHandleForReading
                    while let chunk = try? fh.read(upToCount: 65536), !chunk.isEmpty {
                        outBox.append(chunk)
                    }
                    try? fh.close()
                    readGroup.leave()
                }
                readGroup.enter()
                DispatchQueue.global(qos: .utility).async {
                    let fh = errPipe.fileHandleForReading
                    while let chunk = try? fh.read(upToCount: 65536), !chunk.isEmpty {
                        errBox.append(chunk)
                    }
                    try? fh.close()
                    readGroup.leave()
                }

                let deadline = Date().addingTimeInterval(timeoutSec)
                var timedOut = false
                while proc.isRunning {
                    if Date() >= deadline {
                        timedOut = true
                        proc.terminate()
                        usleep(100_000)
                        if proc.isRunning {
                            kill(proc.processIdentifier, SIGKILL)
                        }
                        break
                    }
                    usleep(10_000)
                }
                proc.waitUntilExit()

                if timedOut {
                    // Close read ends & wait briefly so a lingering grandchild holding pipe fds cannot deadlock us.
                    try? outPipe.fileHandleForReading.close()
                    try? errPipe.fileHandleForReading.close()
                    _ = readGroup.wait(timeout: .now() + 0.5)
                    cont.resume(throwing: LamHostError.cancelled("Adapter timed out after \(Int(timeoutSec))s"))
                    return
                }
                readGroup.wait()
                let outData = outBox.snapshot()
                let errStr = String(data: errBox.snapshot(), encoding: .utf8) ?? ""
                cont.resume(returning: (proc.terminationStatus, outData, errStr))
            }
        }
    }
}

private final class LockedDataBox: @unchecked Sendable {
    private let lock = NSLock()
    private var data = Data()
    private let maxBytes: Int

    init(maxBytes: Int) { self.maxBytes = maxBytes }

    func append(_ chunk: Data) {
        lock.lock()
        if data.count < maxBytes {
            let rem = maxBytes - data.count
            data.append(chunk.prefix(rem))
        }
        lock.unlock()
    }

    func snapshot() -> Data {
        lock.lock()
        defer { lock.unlock() }
        return data
    }
}
