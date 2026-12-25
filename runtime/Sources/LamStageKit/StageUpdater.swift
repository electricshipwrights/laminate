import AppKit
import CryptoKit
import Foundation
import LamCore

// MARK: - Update Manifest & State

public struct StageUpdateManifest: Codable, Sendable, Equatable {
    public let version: String
    public let build: Int
    public let url: String
    public let sha256: String
    public let signature: String?
    public let commit: String?
    public let notes: String?
    public let publishedAt: String?

    public init(
        version: String,
        build: Int,
        url: String,
        sha256: String,
        signature: String? = nil,
        commit: String? = nil,
        notes: String? = nil,
        publishedAt: String? = nil
    ) {
        self.version = version
        self.build = build
        self.url = url
        self.sha256 = sha256
        self.signature = signature
        self.commit = commit
        self.notes = notes
        self.publishedAt = publishedAt
    }
}

public enum StageUpdateState: Sendable, Equatable {
    case idle
    case checking
    case upToDate(currentVersion: String)
    case available(StageUpdateManifest)
    case downloading(progress: Double, manifest: StageUpdateManifest)
    case installing(StageUpdateManifest)
    case error(String)
}

// MARK: - Native Zero-Dependency macOS Auto-Updater (GitHub Releases + CryptoKit)

@MainActor
public final class StageAppUpdater {
    public static let defaultFeedURLString = "https://github.com/electricshipwrights/laminate/releases/download/stage-latest/update.json"
    public static let expectedBundleIdentifier = "com.electricshipwrights.laminate.stage"

    public let appBundleURL: URL?
    public let currentVersion: String
    public let currentBuild: Int
    public let feedURL: URL
    public let publicKeyBase64: String?

    public private(set) var state: StageUpdateState = .idle {
        didSet {
            if state != oldValue {
                onStateChanged?(state)
            }
        }
    }

    public var onStateChanged: (@MainActor (StageUpdateState) -> Void)?
    public var onProgressUpdate: (@Sendable (String, String, Double?) -> Void)?
    public var onProgressFinish: (@Sendable (String, String, Bool) -> Void)?
    public var onBeforeRelaunch: (@MainActor () -> Void)?

    private var backgroundTask: Task<Void, Never>?
    private var dismissedBuild: Int?

    public var isAppBundle: Bool { appBundleURL != nil }

    public init(
        bundle: Bundle = .main,
        feedURLOverride: URL? = nil,
        publicKeyOverride: String? = nil
    ) {
        let isApp = bundle.bundleURL.pathExtension.lowercased() == "app"
        self.appBundleURL = isApp ? bundle.bundleURL.standardizedFileURL : nil
        self.currentVersion = (bundle.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String) ?? "dev"
        let rawBuild = (bundle.object(forInfoDictionaryKey: "CFBundleVersion") as? String) ?? "0"
        self.currentBuild = Int(rawBuild) ?? 0

        let envFeed = ProcessInfo.processInfo.environment["LAM_STAGE_UPDATE_URL"]
        let plistFeed = bundle.object(forInfoDictionaryKey: "LamStageUpdateFeedURL") as? String
        let chosenFeed = feedURLOverride
            ?? envFeed.flatMap(URL.init(string:))
            ?? plistFeed.flatMap(URL.init(string:))
            ?? URL(string: Self.defaultFeedURLString)!
        self.feedURL = chosenFeed

        let plistKey = (bundle.object(forInfoDictionaryKey: "LamStageUpdatePublicKey") as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let chosenKey = publicKeyOverride ?? (plistKey?.isEmpty == false ? plistKey : nil)
        self.publicKeyBase64 = chosenKey
    }

    /// Starts periodic background update checks (only when running inside a `.app` bundle).
    public func startBackgroundChecks() {
        guard isAppBundle else { return }
        if ProcessInfo.processInfo.environment["LAM_STAGE_DISABLE_AUTOUPDATE"] == "1" { return }
        backgroundTask?.cancel()
        backgroundTask = Task { @MainActor [weak self] in
            // Wait a few seconds after launch so startup stays snappy
            try? await Task.sleep(for: .seconds(5))
            while !Task.isCancelled {
                guard let self else { return }
                await self.checkForUpdates(userInitiated: false)
                try? await Task.sleep(for: .seconds(4 * 3600))
            }
        }
    }

    public func stopBackgroundChecks() {
        backgroundTask?.cancel()
        backgroundTask = nil
    }

    public func dismissAvailableUpdate() {
        if case .available(let m) = state {
            dismissedBuild = m.build
            state = .idle
        }
    }

    public func checkForUpdates(userInitiated: Bool) async {
        if case .downloading = state { return }
        if case .installing = state { return }
        if userInitiated {
            dismissedBuild = nil
            state = .checking
        }
        do {
            var req = URLRequest(url: feedURL, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 20)
            req.setValue("lam-stage/\(currentVersion)", forHTTPHeaderField: "User-Agent")
            let (data, response) = try await URLSession.shared.data(for: req)
            if let http = response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
                throw LamHostError.metalFailure("Update feed returned HTTP \(http.statusCode)")
            }
            let manifest = try JSONDecoder().decode(StageUpdateManifest.self, from: data)
            if Self.isNewer(manifest: manifest, currentBuild: currentBuild) {
                if !userInitiated && dismissedBuild == manifest.build {
                    return
                }
                state = .available(manifest)
            } else if userInitiated {
                state = .upToDate(currentVersion: currentVersion)
            } else {
                state = .idle
            }
        } catch {
            if userInitiated {
                state = .error("Update check failed: \(error.localizedDescription)")
            }
        }
    }

    public func downloadAndInstall(_ manifest: StageUpdateManifest) async {
        guard let currentAppURL = appBundleURL else {
            state = .error("Self-update is only available when running from Laminate Stage.app")
            return
        }
        // Detect App Translocation or read-only volume (e.g. launched straight from a mounted DMG)
        if currentAppURL.path.contains("/AppTranslocation/") || !Self.isWritableInstallLocation(currentAppURL) {
            state = .error("Move Laminate Stage.app into /Applications before updating.")
            return
        }
        guard let downloadURL = URL(string: manifest.url),
              Self.isAllowedDownloadURL(downloadURL, feedURL: feedURL) else {
            state = .error("Refusing update download from untrusted URL: \(manifest.url)")
            return
        }

        let tid = "app_update"
        state = .downloading(progress: 0.0, manifest: manifest)
        onProgressUpdate?(tid, "Downloading v\(manifest.version)…", 0.0)

        do {
            var req = URLRequest(url: downloadURL, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 180)
            req.setValue("lam-stage/\(currentVersion)", forHTTPHeaderField: "User-Agent")
            let (bytesStream, response) = try await URLSession.shared.bytes(for: req)
            if let http = response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
                throw LamHostError.metalFailure("Download failed with HTTP \(http.statusCode)")
            }
            let expectedLen = response.expectedContentLength
            var archiveData = Data()
            if expectedLen > 0 && expectedLen < 512 * 1024 * 1024 {
                archiveData.reserveCapacity(Int(expectedLen))
            }

            var lastReportedPct = -1
            for try await chunk in bytesStream {
                archiveData.append(chunk)
                if expectedLen > 0 {
                    let frac = min(1.0, Double(archiveData.count) / Double(expectedLen))
                    let pct = Int(frac * 100.0)
                    if pct >= lastReportedPct + 4 {
                        lastReportedPct = pct
                        state = .downloading(progress: frac, manifest: manifest)
                        onProgressUpdate?(tid, "Downloading v\(manifest.version) (\(pct)%)", frac)
                    }
                }
            }

            state = .installing(manifest)
            onProgressUpdate?(tid, "Verifying & unpacking v\(manifest.version)…", nil)

            try Self.verifyDownload(
                data: archiveData,
                expectedSha256Hex: manifest.sha256,
                signatureBase64: manifest.signature,
                publicKeyBase64: publicKeyBase64
            )

            let stagingDir = FileManager.default.temporaryDirectory
                .appendingPathComponent("lam_stage_update_\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(at: stagingDir, withIntermediateDirectories: true)
            let zipURL = stagingDir.appendingPathComponent("update.zip")
            try archiveData.write(to: zipURL, options: .atomic)

            let extractedApp = try Self.extractAndValidateApp(
                zipURL: zipURL,
                stagingDir: stagingDir,
                expectedBundleID: Bundle.main.bundleIdentifier ?? Self.expectedBundleIdentifier,
                minBuild: manifest.build
            )

            onProgressFinish?(tid, "Relaunching v\(manifest.version)…", false)
            onBeforeRelaunch?()

            try Self.spawnSwapAndRelaunchHelper(
                currentPID: ProcessInfo.processInfo.processIdentifier,
                currentAppURL: currentAppURL,
                stagedAppURL: extractedApp,
                stagingDir: stagingDir
            )
            NSApplication.shared.terminate(nil)
        } catch {
            onProgressFinish?(tid, error.localizedDescription, true)
            state = .error("Update failed: \(error.localizedDescription)")
        }
    }

    // MARK: - Verification & Pure Helpers (Unit-Tested)

    public static func isNewer(manifest: StageUpdateManifest, currentBuild: Int) -> Bool {
        manifest.build > 0 && manifest.build > currentBuild
    }

    public static func verifyDownload(
        data: Data,
        expectedSha256Hex: String,
        signatureBase64: String?,
        publicKeyBase64: String?
    ) throws {
        let actualHex = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        let expected = expectedSha256Hex.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !expected.isEmpty, actualHex == expected else {
            throw LamHostError.invalidRequest("SHA-256 mismatch (expected \(expected), got \(actualHex))")
        }

        if let pubB64 = publicKeyBase64?.trimmingCharacters(in: .whitespacesAndNewlines), !pubB64.isEmpty {
            guard let pubRaw = Data(base64Encoded: pubB64) else {
                throw LamHostError.invalidRequest("Invalid embedded Ed25519 public key")
            }
            let pubKey = try Curve25519.Signing.PublicKey(rawRepresentation: pubRaw)
            guard let sigB64 = signatureBase64?.trimmingCharacters(in: .whitespacesAndNewlines),
                  !sigB64.isEmpty,
                  let sigData = Data(base64Encoded: sigB64) else {
                throw LamHostError.invalidRequest("Missing Ed25519 signature in update manifest")
            }
            guard pubKey.isValidSignature(sigData, for: data) else {
                throw LamHostError.invalidRequest("Invalid Ed25519 signature on downloaded update archive")
            }
        }
    }

    public static func isAllowedDownloadURL(_ url: URL, feedURL: URL) -> Bool {
        guard let scheme = url.scheme?.lowercased(), let host = url.host?.lowercased() else {
            return false
        }
        if scheme == "http" && (host == "127.0.0.1" || host == "localhost") {
            return true
        }
        guard scheme == "https" else { return false }
        let allowedHosts: Set<String> = [
            "github.com",
            "objects.githubusercontent.com",
            "release-assets.githubusercontent.com",
            "github-releases.githubusercontent.com",
        ]
        if allowedHosts.contains(host) { return true }
        if let feedHost = feedURL.host?.lowercased(), host == feedHost { return true }
        return false
    }

    private static func isWritableInstallLocation(_ appURL: URL) -> Bool {
        let parent = appURL.deletingLastPathComponent().path
        return FileManager.default.isWritableFile(atPath: parent)
    }

    public static func extractAndValidateApp(
        zipURL: URL,
        stagingDir: URL,
        expectedBundleID: String,
        minBuild: Int
    ) throws -> URL {
        let unpackDir = stagingDir.appendingPathComponent("unpacked", isDirectory: true)
        try FileManager.default.createDirectory(at: unpackDir, withIntermediateDirectories: true)

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
        proc.arguments = ["-xk", zipURL.path, unpackDir.path]
        proc.standardOutput = FileHandle.nullDevice
        proc.standardError = FileHandle.nullDevice
        try proc.run()
        proc.waitUntilExit()
        guard proc.terminationStatus == 0 else {
            throw LamHostError.metalFailure("ditto failed to extract update archive (exit \(proc.terminationStatus))")
        }

        let items = try FileManager.default.contentsOfDirectory(at: unpackDir, includingPropertiesForKeys: nil)
        guard let appURL = items.first(where: { $0.pathExtension.lowercased() == "app" }) else {
            throw LamHostError.invalidRequest("Update archive does not contain a .app bundle")
        }
        let plistURL = appURL.appendingPathComponent("Contents/Info.plist")
        guard let plistData = try? Data(contentsOf: plistURL),
              let plist = try? PropertyListSerialization.propertyList(from: plistData, format: nil) as? [String: Any] else {
            throw LamHostError.invalidRequest("Extracted .app is missing a readable Contents/Info.plist")
        }
        let bundleID = plist["CFBundleIdentifier"] as? String ?? ""
        guard bundleID == expectedBundleID else {
            throw LamHostError.invalidRequest("Bundle identifier mismatch: expected '\(expectedBundleID)', got '\(bundleID)'")
        }
        let buildNum = Int((plist["CFBundleVersion"] as? String) ?? "0") ?? 0
        guard buildNum >= minBuild else {
            throw LamHostError.invalidRequest("Extracted app build (\(buildNum)) is older than manifest build (\(minBuild))")
        }
        let execName = (plist["CFBundleExecutable"] as? String) ?? "lam-stage"
        let execPath = appURL.appendingPathComponent("Contents/MacOS/\(execName)").path
        guard FileManager.default.isExecutableFile(atPath: execPath) else {
            throw LamHostError.invalidRequest("Extracted app is missing executable '\(execName)'")
        }
        return appURL
    }

    private static func spawnSwapAndRelaunchHelper(
        currentPID: Int32,
        currentAppURL: URL,
        stagedAppURL: URL,
        stagingDir: URL
    ) throws {
        // Use positional arguments ($1..$4) so paths with spaces or special characters are never shell-interpolated.
        let script = """
        pid="$1"
        cur="$2"
        staged="$3"
        tmpdir="$4"
        i=0
        while kill -0 "$pid" 2>/dev/null && [ "$i" -lt 150 ]; do
            sleep 0.1
            i=$((i + 1))
        done
        backup="${cur}.old.$$"
        if mv "$cur" "$backup"; then
            if mv "$staged" "$cur"; then
                rm -rf "$backup"
            else
                mv "$backup" "$cur"
                rm -rf "$tmpdir"
                exit 1
            fi
        else
            rm -rf "$tmpdir"
            exit 1
        fi
        rm -rf "$tmpdir"
        open -n "$cur"
        """
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/bin/sh")
        proc.arguments = ["-c", script, "lam-stage-updater", String(currentPID), currentAppURL.path, stagedAppURL.path, stagingDir.path]
        proc.standardInput = FileHandle.nullDevice
        proc.standardOutput = FileHandle.nullDevice
        proc.standardError = FileHandle.nullDevice
        try proc.run()
    }
}
