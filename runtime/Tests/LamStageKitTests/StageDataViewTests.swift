import AppKit
import Foundation
import LamCore
@testable import LamStageKit
import XCTest

/// The rows of the Hub's file list are data, and viewers show them: a row that holds a mesh, an SDF brick or
/// a field can be looked at whatever made it, and a view follows the row it shows.
final class StageDataViewTests: XCTestCase {
    private func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("lam_stage_views_\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func json(_ res: StageToolResult, file: StaticString = #filePath, line: UInt = #line) throws -> [String: Any] {
        let text = try XCTUnwrap(res.content.first?.text, file: file, line: line)
        XCTAssertFalse(res.isError, text, file: file, line: line)
        return try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any], text, file: file, line: line)
    }

    /// A format-v2 two-level SDF brick on disk: `<name>.json` and its three `.bin` files. Returns the `.json`.
    private func writeBrick(named name: String, in dir: URL) throws -> URL {
        let base = dir.appendingPathComponent(name).path
        let meta: [String: Any] = [
            "formatVersion": 2,
            "dims": [16, 8, 8], "origin": [-1.0, 0.0, -0.2], "spacing": [0.1, 0.1, 0.1],
            "symAxis": 1, "symValue": 0.0, "band": 0.25,
            "blockSize": 8, "blockDims": [2, 1, 1], "activeBlockCount": 1, "epsSdf": 0.17,
            "coarse": ["dims": [8, 4, 4], "origin": [-1.1, 0.0, -0.3], "spacing": [0.2, 0.2, 0.2]],
        ]
        try JSONSerialization.data(withJSONObject: meta).write(to: URL(fileURLWithPath: base + ".json"))
        let pool = [Float](repeating: 0.1, count: 1000)
        let slots = [Int32](repeating: 0, count: 2)
        let coarse = [Float](repeating: 0.2, count: 10 * 6 * 6)
        try pool.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: URL(fileURLWithPath: base + ".pool.bin"))
        try slots.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: URL(fileURLWithPath: base + ".blocks.bin"))
        try coarse.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: URL(fileURLWithPath: base + ".coarse.bin"))
        return URL(fileURLWithPath: base + ".json")
    }

    private func writeField(_ name: String, shape: [Int], in dir: URL) throws -> URL {
        let values = (0..<shape.reduce(1, *)).map(Float.init)
        let url = dir.appendingPathComponent(name)
        try StageNpy.encode(bytes: values.withUnsafeBufferPointer { Data(buffer: $0) }, dtype: "f32", shape: shape).write(to: url)
        return url
    }

    private func compile(_ bundles: [(String, String)], into controller: StageController) async {
        for (bundle, source) in bundles {
            let compiled = await controller.callTool(name: "compile_lay", arguments: ["bundle": bundle, "source": source])
            XCTAssertFalse(compiled.isError, compiled.content.first?.text ?? "")
        }
    }

    private func views(_ controller: StageController) async throws -> [String: [String: Any]] {
        let listed = try json(await controller.callTool(name: "list_views", arguments: [:]))
        let all = try XCTUnwrap(listed["views"] as? [[String: Any]])
        return Dictionary(uniqueKeysWithValues: all.compactMap { view in (view["id"] as? String).map { ($0, view) } })
    }

    // MARK: - An artifact that was made without a view

    func testARowThatHoldsDataCanBeShownWhateverMadeIt() async throws {
        let tmp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: tmp) }
        let controller = try StageController(config: StageConfig(allowRoots: [tmp.path], cacheDir: tmp))
        try controller.loader.registerStaticBundle(descriptor: CadStandIn.descriptor, metalSource: "")
        await compile([("sdf_mesh_bake", CadStandIn.bakeSource), ("sdf_raymarch", CadStandIn.raymarchSource)], into: controller)
        func bound(_ view: String) throws -> Set<String> { try controller.views.renderer(id: view).boundBufferIDs() }

        let step = tmp.appendingPathComponent("fitting.step")
        try Data("ISO-10303-21; stand-in".utf8).write(to: step)
        let mesh = try await controller.openUserFileAsync(step.path)
        XCTAssertEqual(controller.dataViewers(for: mesh).map(\.id), ["mesh"])

        // 1. Providers make data. What can be made from the mesh is listed by kind of data, with no views among it.
        let products = controller.dataProducts(forOpenedFile: mesh)
        XCTAssertEqual(products.map(\.kind), ["mesh", "sdf_brick", "field"])
        XCTAssertEqual(products.map(\.providerId), ["import_cad", "bake_sdf", "bake_sdf"])

        // 2. A brick baked without asking for a view is a row with no view, which says how it can be looked at.
        let baked = try json(await controller.callTool(name: "provide_from_file", arguments: [
            "path": mesh.id, "bundle": "sdf_mesh_bake", "provides": "sdf_brick",
        ]))
        XCTAssertNil(baked["viewId"])
        let brick = try XCTUnwrap(baked["openedFile"] as? [String: Any])
        let brickId = try XCTUnwrap(brick["id"] as? String)
        XCTAssertNil(brick["viewId"])
        XCTAssertEqual(brick["viewers"] as? [String], ["sdf_raymarch", "sdf_orthoslice3d"])
        let details = try XCTUnwrap(brick["details"] as? [String: Any], "the row carries the brick's grid with its buffers")
        XCTAssertNotNil((details["dims"] as? [String: Any])?["nx"])
        XCTAssertNotNil((details["geom"] as? [String: Any])?["fineSpacing"])
        XCTAssertEqual((details["bodyMin"] as? [Double])?.count, 3)
        XCTAssertNil(details["buffers"], "buffers are the row's, listed once")
        let firstPool = try XCTUnwrap((brick["buffers"] as? [String: String])?["pool"])

        // 3. `open_view_data` shows it with the viewer for an SDF brick, and the view knows what it shows.
        let shown = try json(await controller.callTool(name: "open_view_data", arguments: ["path": brickId]))
        let rayView = try XCTUnwrap(shown["id"] as? String)
        XCTAssertEqual(shown["viewer"] as? String, "sdf_raymarch")
        XCTAssertEqual(shown["source"] as? String, brickId)
        XCTAssertEqual((shown["openedFile"] as? [String: Any])?["viewId"] as? String, rayView)
        XCTAssertTrue(try bound(rayView).contains(firstPool))
        let listed = try await views(controller)
        XCTAssertEqual(listed[rayView]?["source"] as? String, brickId)
        XCTAssertEqual(listed[rayView]?["viewer"] as? String, "sdf_raymarch")
        XCTAssertEqual(listed[try XCTUnwrap(mesh.viewId)]?["source"] as? String, mesh.id)
        let snap = await controller.callTool(name: "snapshot", arguments: ["id": rayView, "width": 160, "height": 120])
        XCTAssertFalse(snap.isError, snap.content.first?.text ?? "")
        let image = try XCTUnwrap(NSBitmapImageRep(data: try XCTUnwrap(Data(base64Encoded: try XCTUnwrap(snap.content[1].data)))))
        let centre = try XCTUnwrap(image.colorAt(x: image.pixelsWide / 2, y: image.pixelsHigh / 2)?.usingColorSpace(.sRGB))
        XCTAssertGreaterThan(centre.greenComponent, 0.5, "the brick is drawn from the row's description: \(centre)")

        //    Showing it again is the same view, by the row's full name too.
        let again = try json(await controller.callTool(name: "open_view_data", arguments: ["path": "fitting.step → SDF brick"]))
        XCTAssertEqual(again["id"] as? String, rayView)
        XCTAssertEqual(controller.views.listSummaries().count, 2)

        // 4. Another viewer of the same row is another view. The row lists both, the newer first.
        let slices = try json(await controller.callTool(name: "open_view_data", arguments: ["path": brickId, "viewer": "sdf_orthoslice3d"]))
        let sliceView = try XCTUnwrap(slices["id"] as? String)
        XCTAssertNotEqual(sliceView, rayView)
        XCTAssertEqual(try XCTUnwrap(controller.openedFile(id: brickId)).viewIds, [sliceView, rayView])
        let unknown = await controller.callTool(name: "open_view_data", arguments: ["path": brickId, "viewer": "mesh"])
        XCTAssertTrue(unknown.isError)
        XCTAssertTrue((unknown.content.first?.text ?? "").contains("sdf_raymarch, sdf_orthoslice3d"), unknown.content.first?.text ?? "")

        // 5. Both views follow the row when it is baked again, and the brick they showed before is released.
        let rebaked = try json(await controller.callTool(name: "provide_from_file", arguments: [
            "path": mesh.id, "bundle": "sdf_mesh_bake", "provides": "sdf_brick",
        ]))
        XCTAssertEqual((rebaked["openedFile"] as? [String: Any])?["id"] as? String, brickId)
        XCTAssertEqual(rebaked["viewId"] as? String, sliceView, "the row's newest view is reported")
        let newBuffers = try XCTUnwrap(rebaked["buffers"] as? [String: String])
        XCTAssertNotEqual(newBuffers["pool"], firstPool)
        XCTAssertTrue(try bound(rayView).contains(try XCTUnwrap(newBuffers["pool"])))
        XCTAssertTrue(try bound(sliceView).contains(try XCTUnwrap(newBuffers["densePhi"])))
        XCTAssertThrowsError(try controller.buffers.info(id: firstPool), "nothing shows the superseded brick, so it is released")
        XCTAssertEqual(try XCTUnwrap(controller.openedFile(id: brickId)).viewIds, [sliceView, rayView], "redrawing keeps their order")

        // 6. The Hub's `View` on a row brings forward the view it has, and opens one when it has none.
        let choices = controller.viewChoices(forOpenedFile: try XCTUnwrap(controller.openedFile(id: brickId)))
        XCTAssertEqual(choices.map(\.viewer), ["sdf_raymarch", "sdf_orthoslice3d"])
        let forward = try await controller.show(openedFile: brickId, as: choices[0])
        XCTAssertEqual(forward, rayView)
        XCTAssertTrue(controller.views.closeView(id: rayView))
        XCTAssertEqual(try XCTUnwrap(controller.openedFile(id: brickId)).viewIds, [sliceView])
        let reopened = try await controller.show(openedFile: brickId, as: choices[0])
        XCTAssertEqual(reopened, rayView, "a new view of the row takes the name its first one had")

        // 7. A view that is given something else to show stops being the row's.
        let meshTris = try XCTUnwrap(controller.openedFile(id: mesh.id)?.triangleBufferID)
        let taken = await controller.callTool(name: "open_view_mesh", arguments: ["buffer": meshTris, "id": sliceView])
        XCTAssertFalse(taken.isError, taken.content.first?.text ?? "")
        XCTAssertEqual(try XCTUnwrap(controller.openedFile(id: brickId)).viewIds, [rayView])
        let afterTaking = try await views(controller)
        XCTAssertNil(afterTaking[sliceView]?["source"])

        // 8. Removing the row closes the views that show it, and leaves the other alone.
        controller.removeOpenedFile(id: brickId)
        XCTAssertFalse(controller.views.isOpen(id: rayView))
        XCTAssertTrue(controller.views.isOpen(id: sliceView))
    }

    // MARK: - Files that open as data

    func testFilesOpenAsDataThatTheirViewersShow() async throws {
        let tmp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: tmp) }
        let controller = try StageController(config: StageConfig(allowRoots: [tmp.path], cacheDir: tmp))

        // 1. An SDF brick on disk opens as a brick: its buffers and its grid. Without the renderer nothing shows it, and the row says why.
        let brickFile = try writeBrick(named: "mini_hull", in: tmp)
        let brick = try controller.openUserFile(brickFile.path)
        XCTAssertEqual(brick.artifactKind, "sdf_brick")
        XCTAssertEqual(Set(brick.bufferIDs.keys), ["pool", "slots", "coarse", "dPool", "dCoarse", "waveEta"])
        XCTAssertEqual((brick.details["dims"] as? [String: Any])?["nx"] as? Int, 16)
        XCTAssertNil(brick.viewId)
        XCTAssertTrue(controller.dataViewers(for: brick).isEmpty)
        let noRenderer = await controller.callTool(name: "open_view_data", arguments: ["path": "mini_hull"])
        XCTAssertTrue(noRenderer.isError)
        XCTAssertTrue((noRenderer.content.first?.text ?? "").contains("sdf_raymarch.lamp"), noRenderer.content.first?.text ?? "")

        //    With it loaded, the same row can be shown, and opening the file from the Hub shows it in that view.
        await compile([("sdf_raymarch", CadStandIn.raymarchSource)], into: controller)
        XCTAssertEqual(controller.dataViewers(for: brick).map(\.id), ["sdf_raymarch"])
        let shown = try json(await controller.callTool(name: "open_view_data", arguments: ["path": "mini_hull"]))
        let brickView = try XCTUnwrap(shown["id"] as? String)
        XCTAssertEqual(shown["viewer"] as? String, "sdf_raymarch")
        let fromHub = try await controller.openUserFileAsync(brickFile.path)
        XCTAssertEqual(fromHub.id, brick.id)
        XCTAssertEqual(fromHub.viewIds, [brickView])

        // 2. A `.npy` grid opens as a field. A flat one is a slice or a surface, a volume is cut by planes.
        let flat = try controller.openUserFile(try writeField("eta.npy", shape: [4, 3], in: tmp).path)
        XCTAssertEqual(flat.artifactKind, "field")
        XCTAssertNil(flat.viewId)
        XCTAssertEqual(controller.dataViewers(for: flat).map(\.id), ["field_slice2d", "field_heightfield3d"])
        let slice = try json(await controller.callTool(name: "open_view_data", arguments: ["path": "eta.npy"]))
        XCTAssertEqual(slice["viewer"] as? String, "field_slice2d")
        let surface = try json(await controller.callTool(name: "open_view_data", arguments: ["path": flat.id, "viewer": "field_heightfield3d"]))
        XCTAssertNotEqual(surface["id"] as? String, slice["id"] as? String)
        let data = try XCTUnwrap(flat.bufferIDs["data"])
        for view in [slice, surface] {
            XCTAssertTrue(try controller.views.renderer(id: try XCTUnwrap(view["id"] as? String)).boundBufferIDs().contains(data))
        }
        let volume = try controller.openUserFile(try writeField("rho.npy", shape: [4, 3, 2], in: tmp).path)
        XCTAssertEqual(controller.dataViewers(for: volume).map(\.id), ["field_orthoslice3d", "field_slice2d"])
        let line = try controller.openUserFile(try writeField("trace.npy", shape: [5], in: tmp).path)
        XCTAssertEqual(controller.dataViewers(for: line).map(\.id), ["field_slice2d"])
        let hyper = try controller.openUserFile(try writeField("tensor.npy", shape: [2, 2, 2, 2], in: tmp).path)
        XCTAssertTrue(controller.dataViewers(for: hyper).isEmpty, "the field view takes two or three dimensions")

        // 3. A mesh file opens as a mesh and is shown at once, by the same viewer as any other mesh.
        let obj = tmp.appendingPathComponent("tri.obj")
        try "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n".write(to: obj, atomically: true, encoding: .utf8)
        let model = try controller.openUserFile(obj.path)
        XCTAssertEqual(model.artifactKind, "mesh")
        XCTAssertEqual(model.details["triangleCount"] as? Int, 1)
        let modelView = try XCTUnwrap(model.viewId)
        XCTAssertEqual(controller.views.source(of: modelView), StageViewSource(rowId: model.id, viewer: "mesh"))
        let altMesh = try json(await controller.callTool(name: "open_view_data", arguments: ["path": model.id, "id": "mesh_alt"]))
        XCTAssertEqual(altMesh["id"] as? String, "mesh_alt")
        _ = await controller.callTool(name: "set_view_camera", arguments: ["id": modelView, "azimuth": 1.75])
        let firstMeshPositions = try XCTUnwrap(model.bufferIDs["positions"])
        let reopenedModel = try controller.openUserFile(obj.path)
        let secondMeshPositions = try XCTUnwrap(reopenedModel.bufferIDs["positions"])
        XCTAssertNotEqual(secondMeshPositions, firstMeshPositions)
        XCTAssertTrue(try controller.views.renderer(id: modelView).boundBufferIDs().contains(secondMeshPositions))
        XCTAssertTrue(try controller.views.renderer(id: "mesh_alt").boundBufferIDs().contains(secondMeshPositions))
        XCTAssertEqual(try controller.views.renderer(id: modelView).currentCamera().azimuth, 1.75, accuracy: 1e-4, "reloading keeps the camera")
        XCTAssertThrowsError(try controller.buffers.info(id: firstMeshPositions), "superseded mesh buffers are released on re-open")
        let wsPath = tmp.appendingPathComponent("session.lamstage.json").path
        _ = try controller.saveWorkspace(to: wsPath)
        let restored = try StageController(config: StageConfig(allowRoots: [tmp.path], cacheDir: tmp))
        let wsSummary = try await restored.loadWorkspace(from: wsPath, trustWorkspaceFile: true)
        XCTAssertGreaterThanOrEqual(wsSummary.viewsRestored, 2, "mesh views retain full source path for workspace restore")

        // 4. A row that holds nothing has nothing to show, and a file that is not open is not a row.
        let step = tmp.appendingPathComponent("hull.step")
        try Data("ISO-10303-21;".utf8).write(to: step)
        let listed = try controller.openUserFile(step.path)
        XCTAssertNil(listed.artifactKind)
        XCTAssertTrue(controller.viewChoices(forOpenedFile: listed).isEmpty)
        let nothing = await controller.callTool(name: "open_view_data", arguments: ["path": listed.id])
        XCTAssertTrue(nothing.isError)
        XCTAssertTrue((nothing.content.first?.text ?? "").contains("holds no data"), nothing.content.first?.text ?? "")
        let notOpen = await controller.callTool(name: "open_view_data", arguments: ["path": tmp.appendingPathComponent("other.npy").path])
        XCTAssertTrue(notOpen.isError)
        XCTAssertTrue((notOpen.content.first?.text ?? "").contains("is not one"), notOpen.content.first?.text ?? "")

        // 5. Every row tells an agent what it holds and how it can be looked at.
        let info = try json(await controller.callTool(name: "stage_info", arguments: [:]))
        let rows = try XCTUnwrap(info["openedFiles"] as? [[String: Any]])
        let byName = Dictionary(uniqueKeysWithValues: rows.compactMap { row in (row["name"] as? String).map { ($0, row) } })
        XCTAssertEqual(byName["mini_hull.json"]?["viewers"] as? [String], ["sdf_raymarch"])
        XCTAssertEqual(byName["mini_hull.json"]?["viewIds"] as? [String], [brickView])
        XCTAssertEqual((byName["eta.npy"]?["details"] as? [String: Any])?["dims"] as? [Int], [4, 3])
        XCTAssertEqual(byName["eta.npy"]?["viewIds"] as? [String], [surface["id"] as? String, slice["id"] as? String].compactMap { $0 })
        XCTAssertNil(byName["hull.step"]?["viewers"])
        XCTAssertNil(byName["hull.step"]?["viewId"])
    }

    // MARK: - Asking a provider for a view

    func testAProviderAskedForAViewHasItsDataShownOrSaysWhyNot() async throws {
        let tmp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: tmp) }
        let controller = try StageController(config: StageConfig(allowRoots: [tmp.path], cacheDir: tmp))
        func bound(_ view: String) throws -> Set<String> { try controller.views.renderer(id: view).boundBufferIDs() }

        // 1. A provider asked for a view makes its data, and the viewer for that data shows it.
        let eta = try writeField("eta.npy", shape: [4, 3], in: tmp)
        let flat = try json(await controller.callTool(name: "provide_from_file", arguments: ["path": eta.path, "provides": "view_2d"]))
        XCTAssertEqual(flat["artifactKind"] as? String, "field")
        XCTAssertEqual(flat["viewer"] as? String, "field_slice2d")
        let sliceView = try XCTUnwrap(flat["viewId"] as? String)
        XCTAssertEqual((flat["openedFile"] as? [String: Any])?["viewIds"] as? [String], [sliceView])
        let first = try XCTUnwrap(flat["buffer"] as? String)
        XCTAssertTrue(try bound(sliceView).contains(first))

        // 2. Loading the file again without asking for a view still redraws the one that is open, and reports it.
        let again = try json(await controller.callTool(name: "provide_from_file", arguments: ["path": eta.path, "provides": "field"]))
        let second = try XCTUnwrap(again["buffer"] as? String)
        XCTAssertNotEqual(second, first)
        XCTAssertEqual(again["viewId"] as? String, sliceView)
        XCTAssertNil(again["viewer"], "nothing was opened by this call")
        XCTAssertTrue(try bound(sliceView).contains(second))
        XCTAssertThrowsError(try controller.buffers.info(id: first), "the array loaded before is released once nothing shows it")

        //    Opening the file again from the Hub's list does the same.
        let reopened = try controller.openUserFile(eta.path)
        let reopenedData = try XCTUnwrap(reopened.bufferIDs["data"])
        XCTAssertEqual(reopened.viewIds, [sliceView])
        XCTAssertTrue(try bound(sliceView).contains(reopenedData))
        XCTAssertThrowsError(try controller.buffers.info(id: second), "reopening from the Hub releases the superseded buffer")

        // 3. Naming a viewer the data does not have is an error that says the data was made, and names its viewers.
        let wrong = await controller.callTool(name: "provide_from_file", arguments: [
            "path": eta.path, "provides": "field", "open_view": true, "options": ["mode": "orthoslice3d"],
        ])
        XCTAssertTrue(wrong.isError)
        let said = wrong.content.first?.text ?? ""
        XCTAssertTrue(said.contains("was made, and could not be shown"), said)
        XCTAssertTrue(said.contains("field_slice2d, field_heightfield3d"), said)
        let stillListed = try XCTUnwrap(controller.openedFileRow(forPath: eta.path))
        XCTAssertEqual(stillListed.viewIds, [sliceView], "the row is there, and its view shows what it holds now")
        XCTAssertEqual(Array(stillListed.bufferIDs.keys), ["field"], "reloading replaces buffer keys rather than merging stale ones")
        XCTAssertThrowsError(try controller.buffers.info(id: reopenedData), "the previous 'data' buffer is released on reload")
        XCTAssertTrue(try bound(sliceView).contains(try XCTUnwrap(stillListed.bufferIDs["field"])))

        // 4. Data that no viewer shows is made all the same, and the result says why there is no view.
        let tensor = try writeField("tensor.npy", shape: [2, 2, 2, 2], in: tmp)
        let unseen = try json(await controller.callTool(name: "provide_from_file", arguments: ["path": tensor.path, "provides": "view_3d"]))
        XCTAssertEqual(unseen["artifactKind"] as? String, "field")
        XCTAssertNil(unseen["viewId"])
        XCTAssertTrue((unseen["viewUnavailable"] as? String ?? "").contains("open_view_field"), "\(unseen["viewUnavailable"] ?? "nil")")
        XCTAssertNotNil((unseen["openedFile"] as? [String: Any])?["buffers"])

        // 5. A shader .lamp declaring a data kind with open_view: true binds its own view without opening a second data view or setting viewUnavailable.
        let shaderMsl = """
        kernel void shade(
            constant LamPaneFrame& frame [[buffer(0)]],
            device const uchar* raw [[buffer(1)]],
            texture2d<float, access::write> outTex [[texture(0)]],
            uint2 gid [[thread_position_in_grid]]
        ) {
            if (gid.x >= frame.dims.x || gid.y >= frame.dims.y) return;
            float v = float(raw[0]) / 255.0f;
            outTex.write(float4(v, 0.2f, 0.4f, 1.0f), gid);
        }
        """
        let rawPath = tmp.appendingPathComponent("sample.raw")
        try Data([128, 64, 32, 16]).write(to: rawPath)
        let compShader = await controller.callTool(name: "compile_shader", arguments: [
            "bundle": "raw_shader",
            "msl": shaderMsl,
            "file_associations": [[
                "id": "raw_view",
                "label": "Raw Shader View",
                "extensions": ["raw"],
                "provides": ["buffers"],
                "strategy": "shader",
            ]],
        ])
        XCTAssertFalse(compShader.isError, compShader.content.first?.text ?? "")
        let rawProvided = try json(await controller.callTool(name: "provide_from_file", arguments: [
            "path": rawPath.path, "bundle": "raw_shader", "provides": "buffers", "open_view": true,
        ]))
        let rawViewId = try XCTUnwrap(rawProvided["viewId"] as? String)
        XCTAssertNil(rawProvided["viewUnavailable"], "shader provider already drew its own view")
        let rawRow = try XCTUnwrap(controller.openedFileRow(forPath: rawPath.path))
        XCTAssertEqual(rawRow.viewIds, [rawViewId], "shader provider view is bound to the row")
    }
}
