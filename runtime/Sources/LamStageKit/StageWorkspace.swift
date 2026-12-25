import Foundation
import simd

public struct StageCameraSnapshot: Codable, Sendable, Equatable {
    public var target: [Float]
    public var azimuth: Float
    public var elevation: Float
    public var distance: Float
    public var tanHalfFov: Float

    public init(from cam: StageOrbitCamera) {
        self.target = [cam.target.x, cam.target.y, cam.target.z]
        self.azimuth = cam.azimuth
        self.elevation = cam.elevation
        self.distance = cam.distance
        self.tanHalfFov = cam.tanHalfFov
    }

    public func toCamera() -> StageOrbitCamera {
        let t = target.count == 3 ? SIMD3<Float>(target[0], target[1], target[2]) : SIMD3<Float>(0, 0, 0)
        return StageOrbitCamera(
            target: t,
            azimuth: azimuth,
            elevation: elevation,
            distance: distance,
            tanHalfFov: tanHalfFov
        )
    }
}

public struct StageViewWorkspaceRecord: Codable, Sendable {
    public var id: String
    public var title: String
    public var subtitle: String
    public var width: Int
    public var height: Int
    public var mode: String // "empty" | "shader" | "mesh" | "plot" | "diff" | "kernel"
    public var camera: StageCameraSnapshot
    public var controls: [StageControlSpec]
    public var playbackTime: Double
    public var playbackPaused: Bool
    public var playbackSpeed: Double

    // Mode-specific fields
    public var bundle: String?
    public var kernel: String?
    public var shaderSource: String?
    public var shaderEntry: String?
    public var uniforms: [Double]?
    public var toneMap: String?
    public var exposure: Double?
    public var animate: Bool?
    public var meshPath: String?
    public var plotSpec: StagePlotSpec?
    public var diffConfig: StageDiffConfig?

    public init(
        id: String,
        title: String,
        subtitle: String,
        width: Int,
        height: Int,
        mode: String,
        camera: StageOrbitCamera,
        controls: [StageControlSpec] = [],
        playbackTime: Double = 0,
        playbackPaused: Bool = false,
        playbackSpeed: Double = 1.0
    ) {
        self.id = id
        self.title = title
        self.subtitle = subtitle
        self.width = width
        self.height = height
        self.mode = mode
        self.camera = StageCameraSnapshot(from: camera)
        self.controls = controls
        self.playbackTime = playbackTime
        self.playbackPaused = playbackPaused
        self.playbackSpeed = playbackSpeed
    }
}

public struct StageWorkspaceSnapshot: Codable, Sendable {
    public var schemaVersion: Int
    public var savedAt: Double
    public var projectRoots: [String]
    public var pluginPaths: [String]
    public var openedFilePaths: [String]
    public var views: [StageViewWorkspaceRecord]
    public var cameraLinks: [String: [String]]
    public var watches: [StageWatchEntry]

    public init(
        projectRoots: [String],
        pluginPaths: [String],
        openedFilePaths: [String],
        views: [StageViewWorkspaceRecord],
        cameraLinks: [String: [String]],
        watches: [StageWatchEntry]
    ) {
        self.schemaVersion = 1
        self.savedAt = Date().timeIntervalSince1970
        self.projectRoots = projectRoots
        self.pluginPaths = pluginPaths
        self.openedFilePaths = openedFilePaths
        self.views = views
        self.cameraLinks = cameraLinks
        self.watches = watches
    }
}

public struct StageWorkspaceLoadSummary: Sendable {
    public let path: String
    public let projectRoots: Int
    public let pluginsRestored: Int
    public let viewsRestored: Int
    public let cameraGroups: Int
    public let watchesRestored: Int
    public let skippedUnapproved: Int

    public func toDictionary() -> [String: Any] {
        [
            "path": path,
            "projectRoots": projectRoots,
            "pluginsRestored": pluginsRestored,
            "viewsRestored": viewsRestored,
            "cameraGroups": cameraGroups,
            "watchesRestored": watchesRestored,
            "skippedUnapproved": skippedUnapproved,
        ]
    }
}
