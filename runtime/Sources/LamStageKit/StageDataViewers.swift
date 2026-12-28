import Foundation
import LamCore

// MARK: - Viewers: how the data in a row of the Hub's file list is shown

/// A way of looking at one kind of data.
///
/// The rows of the Hub's file list are data: a mesh, an SDF brick, a field. A viewer shows one kind of data
/// from a row's buffers and `details`, whatever made the row: a file that was opened, a provider, an agent.
/// Providers make data and leave showing it to the viewers, so every row of a kind can be looked at in the
/// same ways.
public struct StageDataViewer: Sendable, Equatable {
    public let id: String
    public let label: String
    /// The kind of data it shows: `mesh`, `sdf_brick` or `field`.
    public let dataKind: String

    public func toDictionary() -> [String: Any] {
        ["id": id, "label": label, "dataKind": dataKind]
    }

    /// Shaded triangles, from a row's `tris` or `positions` buffer.
    public static let mesh = StageDataViewer(id: "mesh", label: "Mesh (3D)", dataKind: "mesh")
    /// The `sdf_raymarch.lamp` renderer, from a two-level brick's buffers and grid.
    public static let sdfRaymarch = StageDataViewer(id: "sdf_raymarch", label: "Raymarch SDF (3D)", dataKind: "sdf_brick")
    /// Three cutting planes through the dense field a baked brick keeps beside its sparse one.
    public static let sdfSlices = StageDataViewer(id: "sdf_orthoslice3d", label: "SDF slices (3D)", dataKind: "sdf_brick")
    public static let fieldSlice = StageDataViewer(id: "field_slice2d", label: "Slice (2D)", dataKind: "field")
    public static let fieldSlices = StageDataViewer(id: "field_orthoslice3d", label: "Slices (3D)", dataKind: "field")
    public static let fieldSurface = StageDataViewer(id: "field_heightfield3d", label: "Surface (3D)", dataKind: "field")

    public static let all: [StageDataViewer] = [mesh, sdfRaymarch, sdfSlices, fieldSlice, fieldSlices, fieldSurface]
}

/// One way the Hub offers to look at a row: a viewer, or a provider that draws a view of its own.
public struct StageViewChoice: Sendable, Equatable {
    public let label: String
    /// The viewer's `id`, as a view opened this way records it.
    public let viewer: String
    /// Set for a provider's own view: the provider to run, and the view kind to ask it for.
    public let bundle: String?
    public let providerId: String?
    public let provides: String?

    public init(label: String, viewer: String, bundle: String? = nil, providerId: String? = nil, provides: String? = nil) {
        self.label = label
        self.viewer = viewer
        self.bundle = bundle
        self.providerId = providerId
        self.provides = provides
    }
}

/// One thing the Hub offers to make from a row: a provider, and a kind of data it makes.
public struct StageDataProduct: Sendable, Equatable {
    public let label: String
    public let bundle: String
    public let providerId: String
    /// `mesh`, `sdf_brick`, `field` or `buffers`.
    public let kind: String
}

/// A scalar or vector grid as the field view takes it.
private struct StageFieldData {
    let bufferID: String
    /// `[nx, ny]` or `[nx, ny, nz]`.
    let dims: [Int]

    var isVolume: Bool { dims.count == 3 && dims[2] > 1 }
}

extension StageController {
    // MARK: What a row holds, read the way each viewer needs it

    private static func wholeNumbers(_ raw: Any?) -> [Int]? {
        guard let numbers = raw as? [NSNumber], !numbers.isEmpty else { return nil }
        return numbers.map(\.intValue)
    }

    /// The field a `field` row holds: its `field` buffer (or `data`, for a `.npy` loaded as is) and `details.dims`.
    private func fieldData(of row: StageOpenedFile) -> StageFieldData? {
        guard let bufferID = row.bufferIDs["field"] ?? row.bufferIDs["data"],
              let dims = Self.wholeNumbers(row.details["dims"]),
              dims.count == 2 || dims.count == 3, dims.allSatisfy({ $0 >= 1 }),
              let dtype = (try? buffers.info(id: bufferID))?.dtype,
              ["f32", "f64", "vec3f32", "vec3f64"].contains(dtype) else {
            return nil
        }
        return StageFieldData(bufferID: bufferID, dims: dims)
    }

    /// The dense signed distance field that a baked brick keeps beside its sparse one.
    private func denseField(ofBrick row: StageOpenedFile) -> StageFieldData? {
        guard let bufferID = row.bufferIDs["densePhi"],
              let dims = row.details["dims"] as? [String: Any],
              let nx = (dims["nx"] as? NSNumber)?.intValue,
              let ny = (dims["ny"] as? NSNumber)?.intValue,
              let nz = (dims["nz"] as? NSNumber)?.intValue,
              nx >= 1, ny >= 1, nz >= 1,
              (try? buffers.info(id: bufferID)) != nil else {
            return nil
        }
        return StageFieldData(bufferID: bufferID, dims: [nx, ny, nz])
    }

    /// True when `brick` carries the grid and bounds that `openSdfBrickView` reads.
    static func describesBrickForRaymarch(_ brick: [String: Any]) -> Bool {
        func triple(_ key: String) -> Bool { (brick[key] as? [NSNumber])?.count == 3 }
        return brick["dims"] is [String: Any] && brick["geom"] is [String: Any]
            && triple("bodyMin") && triple("bodyMax") && triple("center") && triple("span")
    }

    /// The brick an `sdf_brick` row holds, as `openSdfBrickView` takes it: the row's `details` and its buffers.
    private func brickDescription(of row: StageOpenedFile) -> [String: Any]? {
        var description = row.details
        let held = row.bufferIDs
        let needed = ["pool", "slots", "coarse", "dPool", "dCoarse", "waveEta"]
        guard needed.allSatisfy({ held[$0] != nil }), Self.describesBrickForRaymarch(description) else { return nil }
        description["buffers"] = held
        return description
    }

    private func canRaymarch(_ row: StageOpenedFile) -> Bool {
        guard let bundle = loader.bundle(named: "sdf_raymarch"),
              bundle.manifest.kernelOrder.contains(where: { $0.hasSuffix("render_two_level_sdf") }) else {
            return false
        }
        return brickDescription(of: row) != nil
    }

    // MARK: Which viewers apply

    /// The viewers that can show what `row` holds, the one a `View` button uses first. Empty for a row that
    /// holds nothing to look at: a file that is listed but not loaded, a plugin, plain buffers.
    public func dataViewers(for row: StageOpenedFile) -> [StageDataViewer] {
        switch row.artifactKind {
        case "mesh":
            return row.triangleBufferID == nil ? [] : [.mesh]
        case "sdf_brick":
            var out: [StageDataViewer] = []
            if canRaymarch(row) { out.append(.sdfRaymarch) }
            if denseField(ofBrick: row) != nil { out.append(.sdfSlices) }
            return out
        case "field":
            guard let field = fieldData(of: row) else { return [] }
            var out: [StageDataViewer] = field.isVolume ? [.fieldSlices, .fieldSlice] : [.fieldSlice]
            if !field.isVolume, field.dims[0] >= 2, field.dims[1] >= 2 { out.append(.fieldSurface) }
            // Data may say how it is best looked at (`details.display.mode`): a wave elevation as a surface.
            if let mode = (row.details["display"] as? [String: Any])?["mode"] as? String,
               let preferred = out.firstIndex(where: { $0.id == "field_" + mode.lowercased() }) {
                out.insert(out.remove(at: preferred), at: 0)
            }
            return out
        default:
            return []
        }
    }

    /// A row as tools report it: what it holds, the views open on it, and the viewers that can show it.
    func describe(openedFile row: StageOpenedFile) -> [String: Any] {
        var described = row.toDictionary()
        let viewers = dataViewers(for: row).map(\.id)
        if !viewers.isEmpty { described["viewers"] = viewers }
        return described
    }

    /// Why a row has no view to open, in terms of what would give it one.
    static func nothingToShow(_ row: StageOpenedFile) -> LamHostError {
        let what = "`\(row.name)` (id \(row.id))"
        switch row.artifactKind {
        case nil:
            return .invalidRequest(
                "\(what) holds no data to show: it is listed, and nothing has loaded it. "
                    + "`list_file_providers(path)` lists what can; `provide_from_file` runs one."
            )
        case "sdf_brick":
            return .invalidRequest(
                "\(what) is an SDF brick, which `sdf_raymarch.lamp` shows, and that plugin is not loaded "
                    + "(or the brick came without the grid description the renderer needs). Load the plugin and open the view again."
            )
        case "field":
            return .invalidRequest(
                "\(what) is a field that the field view cannot show as it is: the view takes an f32, f64, vec3f32 or vec3f64 "
                    + "buffer with `dims` of [nx, ny] or [nx, ny, nz]. Use `open_view_field` with its buffer and the dims you mean."
            )
        case let kind?:
            return .invalidRequest("\(what) holds \(kind), which has no viewer. Use its buffers with `open_view_kernel` or `open_view_shader`.")
        }
    }

    // MARK: Showing a row

    /// Shows what `row` holds in `viewer` (the row's first viewer when `nil`) and binds the view to the row.
    ///
    /// The view is the one named by `viewId`, else the one this viewer already has open on the row, else a
    /// new one named after the row. Showing a row whose view is open redraws that view from the row's data.
    @discardableResult
    func openDataView(
        of row: StageOpenedFile,
        viewer viewerId: String? = nil,
        viewId requested: String? = nil,
        title: String? = nil,
        focus: Bool = false,
        colormap: String? = nil
    ) throws -> (viewId: String, viewer: StageDataViewer) {
        let available = dataViewers(for: row)
        guard let first = available.first else { throw Self.nothingToShow(row) }
        let viewer: StageDataViewer
        if let wanted = viewerId?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(), !wanted.isEmpty {
            guard let named = available.first(where: { $0.id == wanted }) else {
                throw LamHostError.invalidRequest(
                    "No viewer '\(wanted)' shows `\(row.name)` (id \(row.id), \(row.artifactKind ?? row.kind)). "
                        + "Its viewers: \(available.map(\.id).joined(separator: ", "))"
                )
            }
            viewer = named
        } else {
            viewer = first
        }

        let source = StageViewSource(rowId: row.id, viewer: viewer.id)
        let viewId = requested.flatMap { $0.isEmpty ? nil : $0 }
            ?? views.viewIds(showing: row.id).first { views.source(of: $0) == source }
            ?? defaultViewId(for: row, viewer: viewer)
        // Drawing takes the view over, which unbinds it; a view that is only being redrawn keeps its place.
        let prior = views.binding(of: viewId)
        let windowTitle = title.flatMap { $0.isEmpty ? nil : $0 } ?? (row.details["title"] as? String) ?? row.name
        try draw(row, with: viewer, viewId: viewId, title: windowTitle, focus: focus, colormap: colormap)
        views.bind(viewId: viewId, to: source, order: prior?.source == source ? prior?.order : nil)
        return (viewId, viewer)
    }

    /// The id of a new view of `row`. It is named after the row's file, and a view that already has that name
    /// shows something else, so then the id is made distinct by the row.
    private func defaultViewId(for row: StageOpenedFile, viewer: StageDataViewer) -> String {
        let name = row.derivation?.sourceName ?? row.name
        let stem = URL(fileURLWithPath: name).deletingPathExtension().lastPathComponent
        let clean = String(stem.lowercased().map { ($0.isLetter || $0.isNumber) ? $0 : "_" }.prefix(24))
        let prefix: String
        switch viewer {
        case .mesh: prefix = "mesh"
        case .sdfRaymarch: prefix = "sdf"
        case .sdfSlices: prefix = "sdf_slices"
        case .fieldSurface: prefix = "surface"
        default: prefix = "field"
        }
        let base = "\(prefix)_\(clean)"
        return views.isOpen(id: base) ? base + "_" + Self.shortTag(row.id + viewer.id) : base
    }

    private func draw(
        _ row: StageOpenedFile, with viewer: StageDataViewer, viewId: String, title: String, focus: Bool, colormap: String?
    ) throws {
        let display = (row.details["display"] as? [String: Any]) ?? [:]
        let plugin = row.pluginName.map { " · \($0).lamp" } ?? ""

        func drawField(_ field: StageFieldData, mode: String, defaultColormap: String) throws {
            var args: [String: Any] = [
                "id": viewId,
                "buffer": field.bufferID,
                "dims": field.dims,
                "mode": mode,
                "colormap": colormap ?? (display["colormap"] as? String) ?? defaultColormap,
                "title": title,
                "focus": focus,
            ]
            // A grid that says how far apart its samples are is drawn in proportion.
            if let spacing = (row.details["spacing"] as? [NSNumber])?.map(\.doubleValue),
               spacing.count == 2 || spacing.count == 3, spacing.allSatisfy({ $0.isFinite && $0 > 0 }) {
                args["spacing"] = spacing
            }
            let opened = try handleOpenViewField(args)
            if opened.isError {
                throw LamHostError.invalidRequest(opened.content.first?.text ?? "Failed to open the field view")
            }
        }

        switch viewer {
        case .mesh:
            guard let triangles = row.triangleBufferID else { throw Self.nothingToShow(row) }
            let mesh = try StageMeshLoader.fromTriangleBuffer(
                bufferID: triangles,
                normalsBufferID: row.bufferIDs["normals"],
                label: row.isDerived ? row.name : row.path,
                buffers: buffers
            )
            let renderer: StageViewRenderer
            let created: Bool
            do {
                (renderer, created) = try views.openOrGetView(id: viewId, title: title, width: 860, height: 640, stealFocus: focus)
            } catch {
                // The view never took the mesh, so the normals made for it are still this function's to release.
                if mesh.ownsNormalsBuffer { _ = buffers.dispose(id: mesh.normalsBufferID) }
                throw error
            }
            let extent = mesh.boundsMax - mesh.boundsMin
            renderer.setMesh(
                mesh,
                camera: created ? nil : renderer.currentCamera(),
                hud: StageHudSpec(
                    title: title,
                    subtitle: (row.summary.isEmpty ? "\(mesh.triangleCount) triangles" : row.summary) + plugin,
                    metrics: [String(format: "size: %.3g × %.3g × %.3g", extent.x, extent.y, extent.z)]
                )
            )

        case .sdfRaymarch:
            guard let description = brickDescription(of: row),
                  try openSdfBrickView(brick: description, title: title, viewId: viewId, focus: focus) != nil else {
                throw Self.nothingToShow(row)
            }

        case .sdfSlices:
            guard let dense = denseField(ofBrick: row) else { throw Self.nothingToShow(row) }
            try drawField(dense, mode: "orthoslice3d", defaultColormap: "coolwarm")

        default:
            guard viewer.dataKind == "field", let field = fieldData(of: row) else { throw Self.nothingToShow(row) }
            try drawField(field, mode: String(viewer.id.dropFirst("field_".count)), defaultColormap: "viridis")
        }
    }

    /// Redraws the open views of `row` from the data it holds now, apart from `skip`: a view follows its row.
    /// A view that cannot show what the row holds now closes.
    func refreshViews(of row: StageOpenedFile, except skip: String? = nil) {
        let available = Set(dataViewers(for: row).map(\.id))
        for viewId in views.viewIds(showing: row.id) where viewId != skip {
            guard let source = views.source(of: viewId) else { continue }
            // A provider's own view (a shader bound to the file's bytes) draws buffers of its own.
            if source.viewer.hasPrefix(Self.providerViewerPrefix) { continue }
            if available.contains(source.viewer),
               (try? openDataView(of: row, viewer: source.viewer, viewId: viewId)) != nil {
                continue
            }
            _ = views.closeView(id: viewId)
        }
    }

    /// The `viewer` recorded for a view that a provider drew itself, such as a shader `.lamp` bound to a file.
    static let providerViewerPrefix = "provider:"

    static func providerViewer(_ provider: StageResolvedFileProvider) -> String {
        providerViewerPrefix + provider.bundleName + "/" + provider.association.id
    }

    // MARK: What the Hub offers on a row

    /// The kinds of data a provider makes: what it `provides`, without the views.
    static func dataKinds(of provider: StageResolvedFileProvider) -> [String] {
        provider.association.provides.filter { dataArtifactKinds.contains($0) }
    }

    /// What can be made from a row: each provider that runs on it, with each kind of data it makes.
    public func dataProducts(forOpenedFile row: StageOpenedFile) -> [StageDataProduct] {
        listFileProviders(forOpenedFile: row).flatMap { provider in
            Self.dataKinds(of: provider).map {
                StageDataProduct(label: provider.association.label, bundle: provider.bundleName, providerId: provider.association.id, kind: $0)
            }
        }
    }

    /// The ways a row can be looked at: the viewers for the data it holds, then the providers that draw a
    /// view of their own without making data (a shader `.lamp` bound to the file's bytes).
    public func viewChoices(forOpenedFile row: StageOpenedFile) -> [StageViewChoice] {
        var out = dataViewers(for: row).map { StageViewChoice(label: $0.label, viewer: $0.id) }
        for provider in listFileProviders(forOpenedFile: row) where Self.dataKinds(of: provider).isEmpty {
            guard let kind = provider.association.provides.first else { continue }
            out.append(StageViewChoice(
                label: "\(provider.association.label)  [\(provider.bundleName)]",
                viewer: Self.providerViewer(provider),
                bundle: provider.bundleName, providerId: provider.association.id, provides: kind
            ))
        }
        return out
    }

    /// Shows a row the way `choice` says, for the Hub's `View` button, and returns the view's id. A view that
    /// is already open this way is brought forward as it is: the person looking at it keeps their camera.
    public func show(openedFile id: String, as choice: StageViewChoice) async throws -> String? {
        guard let row = openedFile(id: id) else {
            throw LamHostError.notFound("That row is no longer in the list")
        }
        if let open = row.viewIds.first(where: { views.source(of: $0)?.viewer == choice.viewer }) {
            views.focusView(id: open)
            return open
        }
        guard let bundle = choice.bundle else {
            return try openDataView(of: row, viewer: choice.viewer, focus: true).viewId
        }
        return try await provideFromFile(
            path: id, provides: choice.provides, bundle: bundle, providerId: choice.providerId, openView: true, focus: true
        )["viewId"] as? String
    }

    // MARK: MCP

    func handleOpenViewData(_ args: [String: Any]) throws -> StageToolResult {
        guard let ref = (args["path"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines), !ref.isEmpty else {
            throw LamHostError.invalidRequest("open_view_data requires 'path': the name or id of an entry of stage_info.openedFiles")
        }
        let row: StageOpenedFile
        if let named = try openedFile(referencedBy: ref) {
            row = named
        } else if let listed = (try? buffers.resolveApprovedPath(ref)).flatMap({ openedFileRow(forPath: $0) }) {
            row = listed
        } else {
            throw LamHostError.notFound(
                "open_view_data shows an entry of stage_info.openedFiles, and '\(ref)' is not one. \(openedFilesHint(for: ref)) "
                    + "`provide_from_file` loads a file and lists what it made."
            )
        }
        let shown = try openDataView(
            of: row,
            viewer: args["viewer"] as? String,
            viewId: args["id"] as? String,
            title: args["title"] as? String,
            focus: (args["focus"] as? Bool) ?? false,
            colormap: args["colormap"] as? String
        )
        var out: [String: Any] = ["id": shown.viewId, "viewer": shown.viewer.id, "source": row.id]
        if let now = openedFile(id: row.id) { out["openedFile"] = describe(openedFile: now) }
        return .json(out)
    }
}
