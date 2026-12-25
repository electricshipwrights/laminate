import Foundation

/// Declarative per-view interactive control (slider, toggle, or select) bound to either
/// a shader float uniform index or a Laminate kernel dot-path parameter.
public struct StageControlSpec: Codable, Sendable, Equatable {
    public let id: String
    public var label: String
    /// `"slider" | "toggle" | "select"`
    public var kind: String
    public var value: Double
    public var minValue: Double
    public var maxValue: Double
    public var step: Double
    public var options: [String]
    /// For MSL shader views: updates `shader.uniforms[uniformIndex]`.
    public var uniformIndex: Int?
    /// For Laminate kernel views: patches `binding.params` at this dot-path.
    public var paramPath: String?

    public init(
        id: String,
        label: String? = nil,
        kind: String = "slider",
        value: Double = 0,
        minValue: Double = 0,
        maxValue: Double = 1,
        step: Double = 0,
        options: [String] = [],
        uniformIndex: Int? = nil,
        paramPath: String? = nil
    ) {
        self.id = id
        self.label = (label?.isEmpty == false) ? label! : id
        self.kind = kind
        self.value = value
        self.minValue = minValue
        self.maxValue = maxValue
        self.step = max(0, step)
        self.options = options
        self.uniformIndex = uniformIndex
        self.paramPath = paramPath
    }

    public func toDictionary() -> [String: Any] {
        var d: [String: Any] = [
            "id": id,
            "label": label,
            "kind": kind,
            "value": value,
            "min": minValue,
            "max": maxValue,
            "step": step,
        ]
        if !options.isEmpty { d["options"] = options }
        if let uniformIndex { d["uniform_index"] = uniformIndex }
        if let paramPath { d["param_path"] = paramPath }
        return d
    }

    public static func parse(_ dict: [String: Any]) -> StageControlSpec? {
        guard let id = dict["id"] as? String ?? dict["name"] as? String, !id.isEmpty else { return nil }
        let label = (dict["label"] as? String) ?? (dict["name"] as? String) ?? id
        let kind = (dict["kind"] as? String) ?? (dict["type"] as? String) ?? "slider"
        let val: Double
        if let b = dict["value"] as? Bool {
            val = b ? 1.0 : 0.0
        } else if let n = dict["value"] as? NSNumber {
            val = n.doubleValue
        } else {
            val = 0.0
        }
        let minV = (dict["min"] as? NSNumber)?.doubleValue ?? 0.0
        let maxV = (dict["max"] as? NSNumber)?.doubleValue ?? 1.0
        let step = (dict["step"] as? NSNumber)?.doubleValue ?? 0.0
        let options = (dict["options"] as? [String]) ?? []
        let uIdx = (dict["uniform_index"] as? NSNumber)?.intValue ?? (dict["uniformIndex"] as? NSNumber)?.intValue
        let pPath = (dict["param_path"] as? String) ?? (dict["paramPath"] as? String)
        return StageControlSpec(
            id: id,
            label: label,
            kind: kind,
            value: val,
            minValue: minV,
            maxValue: maxV,
            step: step,
            options: options,
            uniformIndex: uIdx,
            paramPath: pPath
        )
    }
}

/// Numbered interactive probe marker dropped via Option-click or MCP `add_probe`.
public struct StageProbe: Codable, Sendable, Equatable {
    public let index: Int
    public let id: String
    /// Normalized viewport coordinates `[0, 1]` from top-left.
    public var normX: Double
    public var normY: Double
    public var pixelX: Int
    public var pixelY: Int
    public var label: String
    /// Sampled RGBA (0..1) at probe location if available.
    public var rgba: [Double]?
    /// Data coordinates `(x, y)` for 2D plot views, if applicable.
    public var dataXY: [Double]?
    /// World ray origin & direction for 3D views, if applicable.
    public var rayOrigin: [Double]?
    public var rayDir: [Double]?

    public func toDictionary() -> [String: Any] {
        var d: [String: Any] = [
            "index": index,
            "id": id,
            "x": normX,
            "y": normY,
            "pixelX": pixelX,
            "pixelY": pixelY,
            "label": label,
        ]
        if let rgba { d["rgba"] = rgba }
        if let dataXY { d["dataXY"] = dataXY }
        if let rayOrigin { d["rayOrigin"] = rayOrigin }
        if let rayDir { d["rayDir"] = rayDir }
        return d
    }
}
