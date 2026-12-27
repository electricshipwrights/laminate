import Foundation
import LamCore

// MARK: - Opening STEP, IGES and Rhino 3DM files through `cad_import.lamp`

/// The `cad_import` plugin reads a CAD file from a byte buffer and returns triangles. This is the host side
/// of opening such a file from the Stage Hub or with `provide_from_file`: load the bytes, ask the plugin how
/// large the mesh is, fetch it, and show it. The plugin's kernels and conventions are described in its guide.
enum StageCadImport {
    static let bundleName = "cad_import"
    static let fileExtensions = ["step", "stp", "p21", "iges", "igs", "3dm"]

    /// The four inputs every `cad_import` kernel takes.
    struct Options: Equatable {
        /// Largest distance between mesh and surface, in output units. `0` leaves it to `relativeTolerance`.
        var tolerance = 0.0
        /// That tolerance as a fraction of the model's bounding-box diagonal. `0` is the plugin's default.
        var relativeTolerance = 0.0
        /// Longest triangle edge, in output units. `0` is no limit.
        var maxEdge = 0.0
        /// `1` metres, `2` mirror across `y = 0`, `4` reverse every triangle, `8` leave orientation as read.
        var flags: Int32 = 1

        var inMetres: Bool { flags & 1 != 0 }
    }

    /// Reads provider options. Lam Studio's solvers work in metres, so `metres` is on unless it is turned off;
    /// the plugin on its own returns the file's unit.
    static func parseOptions(_ options: [String: Any]) throws -> Options {
        // A JSON `true` reaches here as an `NSNumber` too, and would read as the number 1.
        func isBoolean(_ raw: Any) -> Bool {
            (raw as? NSNumber).map { CFGetTypeID($0) == CFBooleanGetTypeID() } ?? false
        }
        func number(_ keys: String...) throws -> Double? {
            for key in keys {
                guard let raw = options[key] else { continue }
                guard !isBoolean(raw), let value = (raw as? NSNumber)?.doubleValue, value.isFinite, value >= 0 else {
                    throw LamHostError.invalidRequest("cad_import option '\(key)' must be a number that is zero or more")
                }
                return value
            }
            return nil
        }
        func flag(_ keys: String...) throws -> Bool? {
            for key in keys {
                guard let raw = options[key] else { continue }
                guard isBoolean(raw), let value = raw as? Bool else {
                    throw LamHostError.invalidRequest("cad_import option '\(key)' must be true or false")
                }
                return value
            }
            return nil
        }
        var out = Options()
        out.tolerance = try number("tolerance", "tol") ?? 0
        out.relativeTolerance = try number("relative_tolerance", "rel_tol", "relTol") ?? 0
        out.maxEdge = try number("max_edge", "maxEdge") ?? 0
        if let raw = options["flags"] {
            guard !isBoolean(raw), let value = (raw as? NSNumber)?.doubleValue,
                  value.rounded() == value, (0...15).contains(value) else {
                throw LamHostError.invalidRequest("cad_import option 'flags' must be a whole number from 0 to 15")
            }
            out.flags = Int32(value)
        } else {
            var flags: Int32 = 0
            if try flag("metres", "meters") ?? true { flags |= 1 }
            if try flag("mirror_y", "mirrorY") ?? false { flags |= 2 }
            if try flag("flip") ?? false { flags |= 4 }
            if !(try flag("heal") ?? true) { flags |= 8 }
            out.flags = flags
        }
        return out
    }

    static func formatName(_ format: Int) -> String {
        switch format {
        case 1: return "STEP"
        case 2: return "IGES"
        case 3: return "3DM"
        default: return "CAD"
        }
    }

    /// What `info.status` means, in the user's terms. The plugin reports an unreadable file here, not as a kernel error.
    static func failure(status: Int, name: String) -> LamHostError {
        switch status {
        case 1: return .invalidRequest("`\(name)` is not a STEP, IGES or Rhino 3DM file that cad_import can read")
        case 2: return .invalidRequest("`\(name)` is damaged or cut short, and could not be read")
        case 3: return .invalidRequest("`\(name)` holds no surfaces or meshes to show")
        default: return .invalidRequest("cad_import could not read `\(name)` (status \(status))")
        }
    }

    static func describe(length: Double, inMetres: Bool) -> String {
        guard inMetres else { return String(format: "%.3g", length) }
        if length < 1e-3 { return String(format: "%.3g µm", length * 1e6) }
        if length < 1 { return String(format: "%.3g mm", length * 1e3) }
        return String(format: "%.3g m", length)
    }
}

extension StageController {
    /// Reads a CAD file with `cad_import.lamp` and returns its triangle mesh as GPU buffers.
    ///
    /// `tris` holds 9 `f32` per triangle, the layout `open_view_mesh`, `export_stl` and `sdf_mesh_bake` take.
    /// `face` gives the CAD face of each triangle, and `faces` 4 `i32` per face: layer, body, first triangle,
    /// triangle count.
    func runBuiltinCadImport(
        inputPath: String,
        options: [String: Any],
        viewId: String?,
        rowViewId: String? = nil,
        openView: Bool,
        focus: Bool
    ) async throws -> [String: Any] {
        let bundleName = StageCadImport.bundleName
        guard let bundle = loader.bundle(named: bundleName) else {
            throw LamHostError.notFound("Plugin 'cad_import.lamp' must be loaded to read STEP, IGES and Rhino 3DM files")
        }
        func kernel(_ suffix: String) throws -> (name: String, meta: LamManifestKernel) {
            guard let name = bundle.manifest.kernelOrder.first(where: { $0 == suffix || $0.hasSuffix("." + suffix) }),
                  let meta = bundle.manifest.kernels[name] else {
                throw LamHostError.abiMismatch("Bundle 'cad_import' is missing the kernel '\(suffix)'")
            }
            return (name, meta)
        }
        let scan = try kernel("cad_scan")
        let tris = try kernel("cad_tris")
        let faces = try kernel("cad_faces")
        let settings = try StageCadImport.parseOptions(options)

        let url = URL(fileURLWithPath: inputPath)
        let name = url.lastPathComponent
        let cleanStem = String(url.deletingPathExtension().lastPathComponent.lowercased().map { ($0.isLetter || $0.isNumber) ? $0 : "_" }.prefix(24))
        let taskId = "cad_import_\(cleanStem)"
        _ = progress.start(id: taskId, title: "Importing \(name)", detail: "reading file…", progress: 0.05)

        // Every buffer made here is disposed unless it is handed to the caller.
        var owned: [String] = []
        var kept: Set<String> = []
        defer {
            for id in owned where !kept.contains(id) { _ = buffers.dispose(id: id) }
        }

        do {
            let file = try buffers.loadFile(pathOrToken: inputPath, dtype: "u8")
            owned.append(file.id)
            guard file.length > 0 else {
                throw LamHostError.invalidRequest("`\(name)` is empty")
            }
            guard file.length <= Int(Int32.max) else {
                throw LamHostError.invalidRequest("`\(name)` is larger than 2 GiB, which cad_import cannot take")
            }
            let inputs: [String: Any] = [
                "file": file.id,
                "tol": settings.tolerance,
                "relTol": settings.relativeTolerance,
                "maxEdge": settings.maxEdge,
                "flags": Int(settings.flags),
            ]
            let fileDim = Int32(file.length)

            // The plugin's kernels are CPU code; the C entry point runs them without a GPU round trip.
            _ = progress.upsert(id: taskId, detail: "reading and tessellating…", progress: 0.15)
            let scanned = try await executor.call(LamCallRequest(
                bundle: bundleName, kernel: scan.name, backend: .c, dims: ["NB": fileDim], inputs: inputs
            ))
            guard let infoKey = scan.meta.outputs.first(where: { $0.kind != "buf" })?.jsKey,
                  let info = scanned.outputs[infoKey] as? [String: Any] else {
                throw LamHostError.abiMismatch("cad_scan did not return its info record")
            }
            func whole(_ key: String) -> Int { (info[key] as? NSNumber)?.intValue ?? 0 }
            func real(_ key: String) -> Double { (info[key] as? NSNumber)?.doubleValue ?? 0 }

            let status = whole("status")
            guard status == 0 else { throw StageCadImport.failure(status: status, name: name) }
            let triangleCount = whole("triangles")
            let faceCount = whole("faces")
            guard triangleCount > 0 else { throw StageCadImport.failure(status: 3, name: name) }

            // The plugin keeps the tessellated model for the same bytes and options, so these two calls do not read the file again.
            _ = progress.upsert(id: taskId, detail: "\(triangleCount) triangles…", progress: 0.7)
            let meshed = try await executor.call(LamCallRequest(
                bundle: bundleName, kernel: tris.name, backend: .c,
                dims: ["NB": fileDim, "NT": Int32(triangleCount)], inputs: inputs
            ))
            let meshBuffers = tris.meta.outputs.filter { $0.kind == "buf" }.compactMap { meshed.outputBufs[$0.jsKey]?.id }
            owned.append(contentsOf: meshed.outputBufs.values.map(\.id))
            guard meshBuffers.count >= 2 else {
                throw LamHostError.abiMismatch("cad_tris did not return its triangle and face buffers")
            }
            let faceTable = try await executor.call(LamCallRequest(
                bundle: bundleName, kernel: faces.name, backend: .c,
                dims: ["NB": fileDim, "NF": Int32(max(faceCount, 1))], inputs: inputs
            ))
            owned.append(contentsOf: faceTable.outputBufs.values.map(\.id))
            guard let facesId = faces.meta.outputs.first(where: { $0.kind == "buf" }).flatMap({ faceTable.outputBufs[$0.jsKey]?.id }) else {
                throw LamHostError.abiMismatch("cad_faces did not return its face table")
            }
            let trisId = meshBuffers[0]
            let faceId = meshBuffers[1]

            let format = StageCadImport.formatName(whole("format"))
            let warnings = whole("warnings")
            let tolerance = real("tolerance")
            var summary = "\(format) · \(triangleCount) tris · \(faceCount) face\(faceCount == 1 ? "" : "s")"
                + " · tol \(StageCadImport.describe(length: tolerance, inMetres: settings.inMetres))"
            if warnings > 0 { summary += " · \(warnings) warning\(warnings == 1 ? "" : "s")" }

            var out: [String: Any] = [
                "artifactKind": "mesh",
                "buffers": ["tris": trisId, "face": faceId, "faces": facesId],
                "triangleCount": triangleCount,
                "faceCount": faceCount,
                "bodyCount": whole("bodies"),
                "layerCount": whole("layers"),
                "format": format,
                "boundsMin": [real("minX"), real("minY"), real("minZ")],
                "boundsMax": [real("maxX"), real("maxY"), real("maxZ")],
                "area": real("area"),
                "volume": real("volume"),
                "units": settings.inMetres ? "m" : "file",
                "unitScale": real("unitScale"),
                "tolerance": tolerance,
                "warnings": warnings,
                "reversedFaces": whole("reversedFaces"),
                "kernelInputs": [
                    "tol": settings.tolerance,
                    "relTol": settings.relativeTolerance,
                    "maxEdge": settings.maxEdge,
                    "flags": Int(settings.flags),
                ],
                "summary": summary,
            ]

            // The view the caller asked for, or the open view of this file's own row, which follows the file.
            if let vid = resultViewId(requested: viewId, openView: openView, rowViewId: rowViewId, base: "cad_\(cleanStem)", distinctBy: inputPath) {
                let mesh = try StageMeshLoader.fromTriangleBuffer(bufferID: trisId, label: name, buffers: buffers)
                let renderer: StageViewRenderer
                do {
                    (renderer, _) = try views.openOrGetView(id: vid, title: name, width: 860, height: 640, stealFocus: openView && focus)
                } catch {
                    // The view never took the mesh, so the normals made for it are still this function's to release.
                    if mesh.ownsNormalsBuffer { _ = buffers.dispose(id: mesh.normalsBufferID) }
                    throw error
                }
                renderer.setMesh(
                    mesh,
                    hud: StageHudSpec(
                        title: name,
                        subtitle: "\(triangleCount) triangles · \(faceCount) face\(faceCount == 1 ? "" : "s") · cad_import.lamp"
                    )
                )
                out["viewId"] = vid
            }

            kept = [trisId, faceId, facesId]
            progress.finish(id: taskId, detail: summary)
            return out
        } catch {
            progress.finish(id: taskId, detail: error.localizedDescription, isError: true)
            throw error
        }
    }
}
