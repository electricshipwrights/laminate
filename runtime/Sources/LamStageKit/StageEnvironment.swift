import Darwin
import Foundation

/// Auto-discovered local Laminate toolchain & workspace context shared via MCP `initialize` instructions
/// and `~/.cache/lam-stage/session-context.md`.
public struct StageEnvironmentInfo: Sendable {
    public let lamBinary: String?
    public let laminateRepo: String?
    public let laminatePhysicsRepo: String?
    public let availableBricks: [String]
    public let contextFilePath: String?

    public func toDictionary() -> [String: Any] {
        var d: [String: Any] = [
            "availableBricks": availableBricks,
        ]
        if let lamBinary { d["lamBinary"] = lamBinary }
        if let laminateRepo { d["laminateRepo"] = laminateRepo }
        if let laminatePhysicsRepo { d["laminatePhysicsRepo"] = laminatePhysicsRepo }
        if let contextFilePath { d["contextFilePath"] = contextFilePath }
        return d
    }
}

public enum StageEnvironment {
    /// Discovers (or builds once into `cacheDir/bin/lam` if `go` is installed) the `lam` compiler binary,
    /// locates sibling `laminate` / `laminate-physics` repos and baked SDF bricks, and writes a session context file.
    public static func discover(
        explicitLamBin: String?,
        cacheDir: URL,
        allowRoots: [String],
        allowAllFiles: Bool,
        socketPath: String,
        loadedBundles: [String]
    ) -> StageEnvironmentInfo {
        let exeDir = URL(fileURLWithPath: resolveCurrentExecutablePath()).deletingLastPathComponent()
        let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath).resolvingSymlinksInPath()

        let laminateRepo = findLaminateRepo(startingFrom: [exeDir, cwd] + allowRoots.map { URL(fileURLWithPath: $0) })
        let physicsRepo = findLaminatePhysicsRepo(startingFrom: [cwd, exeDir] + allowRoots.map { URL(fileURLWithPath: $0) }, laminateRepo: laminateRepo)

        let lamBin = findOrBuildLamBinary(
            explicit: explicitLamBin,
            exeDir: exeDir,
            laminateRepo: laminateRepo,
            cacheDir: cacheDir
        )

        let bricks = discoverBakedBricks(physicsRepo: physicsRepo)

        let ctxFile = writeContextFile(
            cacheDir: cacheDir,
            lamBinary: lamBin,
            laminateRepo: laminateRepo,
            physicsRepo: physicsRepo,
            bricks: bricks,
            allowRoots: allowRoots,
            allowAllFiles: allowAllFiles,
            socketPath: socketPath,
            loadedBundles: loadedBundles
        )

        return StageEnvironmentInfo(
            lamBinary: lamBin,
            laminateRepo: laminateRepo,
            laminatePhysicsRepo: physicsRepo,
            availableBricks: bricks,
            contextFilePath: ctxFile
        )
    }

    private static func findLaminateRepo(startingFrom roots: [URL]) -> String? {
        let fm = FileManager.default
        for start in roots {
            var cur = start.standardizedFileURL
            for _ in 0..<6 {
                if fm.fileExists(atPath: cur.appendingPathComponent("cmd/lam/main.go").path) {
                    return cur.path
                }
                let sib = cur.appendingPathComponent("laminate")
                if fm.fileExists(atPath: sib.appendingPathComponent("cmd/lam/main.go").path) {
                    return sib.path
                }
                let parent = cur.deletingLastPathComponent()
                if parent.path == cur.path { break }
                cur = parent
            }
        }
        return nil
    }

    private static func findLaminatePhysicsRepo(startingFrom roots: [URL], laminateRepo: String?) -> String? {
        let fm = FileManager.default
        if let env = ProcessInfo.processInfo.environment["LAMINATE_PHYSICS_DIR"],
           fm.fileExists(atPath: env + "/lam_sdf_brick/sdf_raymarch.lay") {
            return env
        }
        var search = roots
        if let lr = laminateRepo {
            search.insert(URL(fileURLWithPath: lr).deletingLastPathComponent(), at: 0)
        }
        for start in search {
            var cur = start.standardizedFileURL
            for _ in 0..<5 {
                if fm.fileExists(atPath: cur.appendingPathComponent("lam_sdf_brick/sdf_raymarch.lay").path) {
                    return cur.path
                }
                let sib = cur.appendingPathComponent("laminate-physics")
                if fm.fileExists(atPath: sib.appendingPathComponent("lam_sdf_brick/sdf_raymarch.lay").path) {
                    return sib.path
                }
                let parent = cur.deletingLastPathComponent()
                if parent.path == cur.path { break }
                cur = parent
            }
        }
        return nil
    }

    private static func findOrBuildLamBinary(
        explicit: String?,
        exeDir: URL,
        laminateRepo: String?,
        cacheDir: URL
    ) -> String? {
        let fm = FileManager.default
        var candidates: [String] = []
        if let explicit, !explicit.isEmpty { candidates.append(explicit) }
        if let env = ProcessInfo.processInfo.environment["LAM_BIN"], !env.isEmpty { candidates.append(env) }
        // Next to lam-stage binary
        candidates.append(exeDir.appendingPathComponent("lam").path)
        // Cached prebuilt binary
        let cachedBin = cacheDir.appendingPathComponent("bin/lam").path
        candidates.append(cachedBin)
        // Inside laminate repo
        if let lr = laminateRepo {
            candidates.append(lr + "/lam")
            candidates.append(lr + "/bin/lam")
        }
        // Standard Go bin & PATH (skip macOS BSD /usr/bin/lam & /bin/lam text utilities!)
        candidates.append(NSHomeDirectory() + "/go/bin/lam")
        if let pathEnv = ProcessInfo.processInfo.environment["PATH"] {
            for dir in pathEnv.split(separator: ":") {
                let d = String(dir)
                if d == "/usr/bin" || d == "/bin" { continue }
                candidates.append(d + "/lam")
            }
        }

        // Check whether cachedBin is stale compared to any Go source under cmd/lam or pkg/lam
        if let lr = laminateRepo, fm.isExecutableFile(atPath: cachedBin),
           let binMtime = (try? fm.attributesOfItem(atPath: cachedBin)[.modificationDate]) as? Date {
            let isStale = hasNewerGoSource(in: [lr + "/cmd/lam", lr + "/pkg/lam"], than: binMtime)
            if isStale, let goExe = findGoBinary() {
                _ = buildLamBinaryAtomically(goExe: goExe, repoPath: lr, destPath: cachedBin)
            }
        }

        for c in candidates where fm.isExecutableFile(atPath: c) {
            let resolved = URL(fileURLWithPath: c).resolvingSymlinksInPath().path
            if resolved == "/usr/bin/lam" || resolved == "/bin/lam" { continue }
            return resolved
        }

        // If `lam` wasn't found yet but we have the `laminate` repo and `go`, build it once into cacheDir/bin/lam!
        if let lr = laminateRepo, let goExe = findGoBinary() {
            let binDir = cacheDir.appendingPathComponent("bin", isDirectory: true)
            try? fm.createDirectory(at: binDir, withIntermediateDirectories: true)
            if buildLamBinaryAtomically(goExe: goExe, repoPath: lr, destPath: cachedBin) {
                fputs("[lam-stage] Built cached lam compiler at \(cachedBin)\n", stderr)
                return cachedBin
            }
        }
        return nil
    }

    private static func hasNewerGoSource(in dirs: [String], than binMtime: Date) -> Bool {
        let fm = FileManager.default
        for dir in dirs {
            guard let enumerator = fm.enumerator(
                at: URL(fileURLWithPath: dir),
                includingPropertiesForKeys: [.contentModificationDateKey],
                options: [.skipsHiddenFiles]
            ) else { continue }
            for case let url as URL in enumerator where url.pathExtension == "go" {
                if let vals = try? url.resourceValues(forKeys: [.contentModificationDateKey]),
                   let mtime = vals.contentModificationDate,
                   mtime > binMtime {
                    return true
                }
            }
        }
        return false
    }

    @discardableResult
    private static func buildLamBinaryAtomically(goExe: String, repoPath: String, destPath: String) -> Bool {
        let fm = FileManager.default
        let tmpPath = destPath + ".tmp.\(UUID().uuidString)"
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: goExe)
        proc.arguments = ["build", "-o", tmpPath, "./cmd/lam"]
        proc.currentDirectoryURL = URL(fileURLWithPath: repoPath)
        proc.standardOutput = FileHandle.nullDevice
        proc.standardError = FileHandle.nullDevice
        guard (try? proc.run()) != nil else {
            try? fm.removeItem(atPath: tmpPath)
            return false
        }
        proc.waitUntilExit()
        guard proc.terminationStatus == 0, fm.isExecutableFile(atPath: tmpPath) else {
            try? fm.removeItem(atPath: tmpPath)
            return false
        }
        if Darwin.rename(tmpPath, destPath) == 0 {
            return true
        }
        try? fm.removeItem(atPath: tmpPath)
        return false
    }

    private static func findGoBinary() -> String? {
        let fm = FileManager.default
        var candidates = ["/opt/homebrew/bin/go", "/usr/local/go/bin/go", "/usr/local/bin/go"]
        if let pathEnv = ProcessInfo.processInfo.environment["PATH"] {
            for dir in pathEnv.split(separator: ":") {
                candidates.insert(String(dir) + "/go", at: 0)
            }
        }
        return candidates.first { fm.isExecutableFile(atPath: $0) }
    }

    private static func discoverBakedBricks(physicsRepo: String?) -> [String] {
        guard let pr = physicsRepo else { return [] }
        let dir = pr + "/validation/bricks"
        guard let items = try? FileManager.default.contentsOfDirectory(atPath: dir) else { return [] }
        return items
            .filter { $0.hasSuffix(".json") }
            .map { String($0.dropLast(5)) }
            .filter { name in
                FileManager.default.fileExists(atPath: "\(dir)/\(name).pool.bin")
                    && FileManager.default.fileExists(atPath: "\(dir)/\(name).blocks.bin")
                    && FileManager.default.fileExists(atPath: "\(dir)/\(name).coarse.bin")
            }
            .sorted()
    }

    private static func writeContextFile(
        cacheDir: URL,
        lamBinary: String?,
        laminateRepo: String?,
        physicsRepo: String?,
        bricks: [String],
        allowRoots: [String],
        allowAllFiles: Bool,
        socketPath: String,
        loadedBundles: [String]
    ) -> String? {
        try? FileManager.default.createDirectory(at: cacheDir, withIntermediateDirectories: true)
        let url = cacheDir.appendingPathComponent("session-context.md")
        var lines: [String] = [
            "# Laminate Stage Session Context",
            "",
            "- MCP server: `lam-stage` (connected via `LAM_STAGE_SOCKET=\(socketPath)`)",
            "- File access: " + (allowAllFiles ? "unrestricted (--allow-all-files)" : allowRoots.joined(separator: ", ")),
        ]
        if let lamBinary {
            lines.append("- `lam` compiler: `\(lamBinary)` (already built — do NOT install Go or rebuild `lam`)")
        }
        if let laminateRepo {
            lines.append("- `laminate` repo: `\(laminateRepo)`")
        }
        if let physicsRepo {
            lines.append("- `laminate-physics` repo: `\(physicsRepo)` (raymarcher: `\(physicsRepo)/lam_sdf_brick/sdf_raymarch.lay`)")
        }
        if !bricks.isEmpty {
            lines.append("- Baked reference SDF bricks (`validation/bricks/`): " + bricks.joined(separator: ", "))
        }
        if !loadedBundles.isEmpty {
            lines.append("- Pre-loaded `.lamp` plugins: " + loadedBundles.joined(separator: ", "))
        }
        lines.append("")
        lines.append("Use the `lam-stage` MCP tools (`compile_lay`, `load_plugin`, `load_sdf_brick`, `run_kernel`, `open_view_kernel`, `open_view_shader`, `list_views`, `tile_views`, `close_view`, `snapshot`) to run physics and open native macOS Metal view windows.")
        let text = lines.joined(separator: "\n") + "\n"
        do {
            try text.write(to: url, atomically: true, encoding: .utf8)
            return url.path
        } catch {
            return nil
        }
    }
}
