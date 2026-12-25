import Foundation
import simd

/// Z-up right-handed spherical orbit camera matching Laminate SDF / hydrodynamics conventions.
public struct StageOrbitCamera: Sendable, Equatable {
    public var target: SIMD3<Float>
    /// Azimuth around +Z in radians (0 = +X, pi/2 = +Y).
    public var azimuth: Float
    /// Elevation above XY plane in radians, clamped to (-pi/2 + eps, pi/2 - eps).
    public var elevation: Float
    /// Distance from target to eye (> 0).
    public var distance: Float
    /// Vertical half-FOV tangent (`tan(fovY / 2)`).
    public var tanHalfFov: Float

    private static let maxElev: Float = .pi * 0.49

    public init(
        target: SIMD3<Float> = SIMD3<Float>(0, 0, 0),
        azimuth: Float = -2.35,
        elevation: Float = 0.30,
        distance: Float = 4.0,
        tanHalfFov: Float = 0.40
    ) {
        self.target = target
        self.azimuth = azimuth
        self.elevation = Self.clampElevation(elevation)
        self.distance = max(1e-3, distance)
        self.tanHalfFov = max(1e-3, tanHalfFov)
    }

    public static func clampElevation(_ el: Float) -> Float {
        max(-maxElev, min(maxElev, el))
    }

    public var eye: SIMD3<Float> {
        let ce = cos(elevation)
        return target + SIMD3<Float>(
            distance * ce * cos(azimuth),
            distance * ce * sin(azimuth),
            distance * sin(elevation)
        )
    }

    public func basis() -> (eye: SIMD3<Float>, fwd: SIMD3<Float>, right: SIMD3<Float>, up: SIMD3<Float>) {
        let e = eye
        let fwdRaw = target - e
        let fLen = simd_length(fwdRaw)
        let fwd = fLen > 1e-7 ? fwdRaw / fLen : SIMD3<Float>(1, 0, 0)
        let worldUp = SIMD3<Float>(0, 0, 1)
        var r = simd_cross(fwd, worldUp)
        if simd_length_squared(r) < 1e-8 {
            r = simd_cross(fwd, SIMD3<Float>(0, 1, 0))
        }
        let right = simd_normalize(r)
        let up = simd_normalize(simd_cross(right, fwd))
        return (e, fwd, right, up)
    }

    public mutating func orbit(dxPx: Float, dyPx: Float, sensitivity: Float = 0.008) {
        azimuth -= dxPx * sensitivity
        elevation = Self.clampElevation(elevation + dyPx * sensitivity)
    }

    public mutating func pan(dxPx: Float, dyPx: Float, viewportHeightPx: Float) {
        let (_, _, right, up) = basis()
        let worldPerPx = (2.0 * distance * tanHalfFov) / max(1.0, viewportHeightPx)
        target += right * (-dxPx * worldPerPx) + up * (dyPx * worldPerPx)
    }

    public mutating func dolly(deltaY: Float, speed: Float = 1.0) {
        let factor = exp(deltaY * 0.004 * speed)
        distance = max(1e-3, min(1e5, distance * factor))
    }

    public func toDictionary() -> [String: Any] {
        [
            "target": [Double(target.x), Double(target.y), Double(target.z)],
            "eye": [Double(eye.x), Double(eye.y), Double(eye.z)],
            "azimuth": Double(azimuth),
            "elevation": Double(elevation),
            "distance": Double(distance),
            "tanHalfFov": Double(tanHalfFov),
        ]
    }
}

/// Optional dot-path mapping for patching interactive orbit camera into a Laminate `@render` kernel's params.
public struct StageCameraParamPaths: Sendable, Equatable {
    public var eyeX: String
    public var eyeY: String
    public var eyeZ: String
    public var targetX: String
    public var targetY: String
    public var targetZ: String
    public var tanHalfFov: String

    public init(
        prefix: String? = nil,
        eyeX: String? = nil,
        eyeY: String? = nil,
        eyeZ: String? = nil,
        targetX: String? = nil,
        targetY: String? = nil,
        targetZ: String? = nil,
        tanHalfFov: String? = nil
    ) {
        let p = (prefix?.isEmpty == false) ? "\(prefix!)." : ""
        self.eyeX = eyeX ?? "\(p)camX"
        self.eyeY = eyeY ?? "\(p)camY"
        self.eyeZ = eyeZ ?? "\(p)camZ"
        self.targetX = targetX ?? "\(p)targetX"
        self.targetY = targetY ?? "\(p)targetY"
        self.targetZ = targetZ ?? "\(p)targetZ"
        self.tanHalfFov = tanHalfFov ?? "\(p)tanHalfFov"
    }

    public func patch(into baseParams: [String: Any], camera: StageOrbitCamera) -> [String: Any] {
        var out = baseParams
        let e = camera.eye
        Self.setNested(&out, path: eyeX, value: Double(e.x))
        Self.setNested(&out, path: eyeY, value: Double(e.y))
        Self.setNested(&out, path: eyeZ, value: Double(e.z))
        Self.setNested(&out, path: targetX, value: Double(camera.target.x))
        Self.setNested(&out, path: targetY, value: Double(camera.target.y))
        Self.setNested(&out, path: targetZ, value: Double(camera.target.z))
        Self.setNested(&out, path: tanHalfFov, value: Double(camera.tanHalfFov))
        return out
    }

    private static func setNested(_ root: inout [String: Any], path: String, value: Double) {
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
}

/// GPU uniform struct bound at `[[buffer(0)]]` for every live-injected MSL compute shader.
/// Exact layout matches the `LamPaneFrame` struct auto-prepended by `StageShaderEngine`.
public struct LamPaneFrameUniforms: Sendable {
    public var eye: SIMD4<Float>         // xyz = eye, w = distance
    public var lookAt: SIMD4<Float>      // xyz = target, w = tanHalfFov
    public var fwd: SIMD4<Float>         // xyz = forward unit vector, w = aspect (width/height)
    public var right: SIMD4<Float>       // xyz = right unit vector, w = time (seconds)
    public var up: SIMD4<Float>          // xyz = camUp unit vector, w = 0
    public var dims: SIMD4<UInt32>       // x = width, y = height, z = frame, w = sampleIndex
    public var jitterMouse: SIMD4<Float> // xy = subpixel jitter [0,1], zw = mouseNdc [-1,1]

    public init(
        camera: StageOrbitCamera,
        width: UInt32,
        height: UInt32,
        frame: UInt32,
        sampleIndex: UInt32,
        jitter: SIMD2<Float>,
        time: Float,
        mouseNdc: SIMD2<Float> = .zero
    ) {
        let (e, f, r, u) = camera.basis()
        let aspect = Float(max(1, width)) / Float(max(1, height))
        self.eye = SIMD4<Float>(e.x, e.y, e.z, camera.distance)
        self.lookAt = SIMD4<Float>(camera.target.x, camera.target.y, camera.target.z, camera.tanHalfFov)
        self.fwd = SIMD4<Float>(f.x, f.y, f.z, aspect)
        self.right = SIMD4<Float>(r.x, r.y, r.z, time)
        self.up = SIMD4<Float>(u.x, u.y, u.z, 0)
        self.dims = SIMD4<UInt32>(width, height, frame, sampleIndex)
        self.jitterMouse = SIMD4<Float>(jitter.x, jitter.y, mouseNdc.x, mouseNdc.y)
    }
}
