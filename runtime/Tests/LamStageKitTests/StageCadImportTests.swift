import AppKit
import CLamABI
import Foundation
import LamCore
@testable import LamStageKit
import XCTest

/// A stand-in for `cad_import.lamp`, which lives in the solver repository: the plugin's own manifest, and a C
/// entry point that returns a strip of triangles in place of reading a CAD file.
///
/// The first bytes of the "file" choose what the stand-in reports: `TXT` is not a CAD file (status 1), `BAD`
/// a damaged one (2), `NIL` one with no surfaces (3). Anything else is a model of 4 triangles on 2 faces,
/// one unit wide per triangle, doubled by the mirror flag and scaled by 0.001 by the metres flag.
enum CadStandIn {
    /// `manifest.json` of the real plugin, so that the host is exercised against its true interface.
    static let manifest = #"""
        {"allStageNames":[],"bundleName":"cad_import","kernelOrder":["cad.cad_scan","cad.cad_tris","cad.cad_faces"],"kernels":{"cad.cad_faces":{"dims":["NB","NF"],
        "hasGrad":false,"hostBytes":4,"hostSync":true,"index":2,"inputs":[{"bufIndex":0,"cSize":1,"dimExpr":"NB","kind":"buf","label":"file","metalSize":1,"name":"file",
        "type":"u8"},{"cSize":8,"hostOffset":0,"kind":"val","label":"tol","metalSize":8,"name":"tol","type":"f64","valIndex":0},{"cSize":8,"hostOffset":0,"kind":"val",
        "label":"relTol","metalSize":8,"name":"relTol","type":"f64","valIndex":1},{"cSize":8,"hostOffset":0,"kind":"val","label":"maxEdge","metalSize":8,"name":"maxEdge",
        "type":"f64","valIndex":2},{"cSize":4,"hostOffset":0,"kind":"val","label":"flags","metalSize":4,"name":"flags","type":"i32","valIndex":3}],"outputs":[{"bufIndex":0,
        "cSize":4,"dimExpr":"4*NF","kind":"buf","label":"faces","metalSize":4,"name":"faces","type":"i32"},{"cSize":4,"hostOffset":0,"kind":"val","label":"count",
        "metalSize":4,"name":"count","type":"i32","valIndex":0}],"package":"cad","psoNames":[],"selector":"cad_faces"},"cad.cad_scan":{"dims":["NB"],"hasGrad":false,
        "hostBytes":112,"hostSync":true,"index":0,"inputs":[{"bufIndex":0,"cSize":1,"dimExpr":"NB","kind":"buf","label":"file","metalSize":1,"name":"file","type":"u8"},
        {"cSize":8,"hostOffset":0,"kind":"val","label":"tol","metalSize":8,"name":"tol","type":"f64","valIndex":0},{"cSize":8,"hostOffset":0,"kind":"val","label":"relTol",
        "metalSize":8,"name":"relTol","type":"f64","valIndex":1},{"cSize":8,"hostOffset":0,"kind":"val","label":"maxEdge","metalSize":8,"name":"maxEdge","type":"f64",
        "valIndex":2},{"cSize":4,"hostOffset":0,"kind":"val","label":"flags","metalSize":4,"name":"flags","type":"i32","valIndex":3}],"outputs":[{"cSize":112,
        "hostOffset":0,"kind":"val","label":"info","metalSize":112,"name":"info","type":"CadInfo","valIndex":0}],"package":"cad","psoNames":[],"selector":"cad_scan"},
        "cad.cad_tris":{"dims":["NB","NT"],"hasGrad":false,"hostBytes":4,"hostSync":true,"index":1,"inputs":[{"bufIndex":0,"cSize":1,"dimExpr":"NB","kind":"buf",
        "label":"file","metalSize":1,"name":"file","type":"u8"},{"cSize":8,"hostOffset":0,"kind":"val","label":"tol","metalSize":8,"name":"tol","type":"f64","valIndex":0},
        {"cSize":8,"hostOffset":0,"kind":"val","label":"relTol","metalSize":8,"name":"relTol","type":"f64","valIndex":1},{"cSize":8,"hostOffset":0,"kind":"val",
        "label":"maxEdge","metalSize":8,"name":"maxEdge","type":"f64","valIndex":2},{"cSize":4,"hostOffset":0,"kind":"val","label":"flags","metalSize":4,"name":"flags",
        "type":"i32","valIndex":3}],"outputs":[{"bufIndex":0,"cSize":4,"dimExpr":"9*NT","kind":"buf","label":"tris","metalSize":4,"name":"tris","type":"f32"},
        {"bufIndex":1,"cSize":4,"dimExpr":"NT","kind":"buf","label":"face","metalSize":4,"name":"face","type":"i32"},{"cSize":4,"hostOffset":0,"kind":"val","label":"count",
        "metalSize":4,"name":"count","type":"i32","valIndex":0}],"package":"cad","psoNames":[],"selector":"cad_tris"}},"schemaVersion":1,"structs":{"CadInfo":{"cAlign":8,
        "cSize":112,"fields":[{"cOffset":0,"metalOffset":0,"name":"minX","type":"f64"},{"cOffset":8,"metalOffset":8,"name":"minY","type":"f64"},{"cOffset":16,
        "metalOffset":16,"name":"minZ","type":"f64"},{"cOffset":24,"metalOffset":24,"name":"maxX","type":"f64"},{"cOffset":32,"metalOffset":32,"name":"maxY","type":"f64"},
        {"cOffset":40,"metalOffset":40,"name":"maxZ","type":"f64"},{"cOffset":48,"metalOffset":48,"name":"area","type":"f64"},{"cOffset":56,"metalOffset":56,"name":"volume",
        "type":"f64"},{"cOffset":64,"metalOffset":64,"name":"unitScale","type":"f64"},{"cOffset":72,"metalOffset":72,"name":"tolerance","type":"f64"},{"cOffset":80,
        "metalOffset":80,"name":"triangles","type":"i32"},{"cOffset":84,"metalOffset":84,"name":"faces","type":"i32"},{"cOffset":88,"metalOffset":88,"name":"layers",
        "type":"i32"},{"cOffset":92,"metalOffset":92,"name":"bodies","type":"i32"},{"cOffset":96,"metalOffset":96,"name":"format","type":"i32"},{"cOffset":100,
        "metalOffset":100,"name":"warnings","type":"i32"},{"cOffset":104,"metalOffset":104,"name":"reversedFaces","type":"i32"},{"cOffset":108,"metalOffset":108,
        "name":"status","type":"i32"}],"kind":"struct","metalAlign":8,"metalSize":112}}}
        """#.split(separator: "\n").map { $0.trimmingCharacters(in: .whitespaces) }.joined()

    nonisolated(unsafe) static let descriptor: UnsafePointer<LamBundleDesc> = {
        let d = UnsafeMutablePointer<LamBundleDesc>.allocate(capacity: 1)
        d.initialize(to: LamBundleDesc())
        d.pointee.abi_version = UInt32(LAM_BUNDLE_ABI_VERSION)
        d.pointee.struct_size = UInt32(MemoryLayout<LamBundleDesc>.size)
        d.pointee.manifest_json = UnsafePointer(strdup(manifest))
        d.pointee.create_scratch = { _ in UnsafeMutableRawPointer(bitPattern: 0x10) }
        d.pointee.destroy_scratch = { _ in }
        d.pointee.call_c = { kernel, dims, inBufs, inVals, outBufs, outVals, _ in
            guard let dims, let inBufs, let inVals, let outVals, let file = inBufs[0] else { return 5 }
            let byteCount = Int(dims[0])
            let head = String(decoding: UnsafeRawBufferPointer(start: file, count: min(byteCount, 3)), as: UTF8.self)
            let tol = inVals[0]!.loadUnaligned(as: Double.self)
            let flags = inVals[3]!.loadUnaligned(as: Int32.self)
            let status: Int32 = head == "TXT" ? 1 : head == "BAD" ? 2 : head == "NIL" ? 3 : 0
            let triangles: Int32 = status == 0 ? (flags & 2 != 0 ? 8 : 4) : 0
            let faces: Int32 = status == 0 ? 2 : 0
            let scale = flags & 1 != 0 ? 0.001 : 1.0

            switch kernel {
            case 0:
                guard let info = outVals[0] else { return 5 }
                let reals: [Double] = [
                    0, 0, 0, Double(triangles) * scale, scale, 0,  // bounds
                    0.5 * Double(triangles) * scale * scale, 0,    // area, volume
                    flags & 1 != 0 ? 1 : 0.001,                    // unitScale
                    tol > 0 ? tol : 0.5 * scale,                   // tolerance
                ]
                for (i, value) in reals.enumerated() { info.storeBytes(of: value, toByteOffset: 8 * i, as: Double.self) }
                // triangles, faces, layers, bodies, format, warnings, reversedFaces, status
                let wholes: [Int32] = [triangles, faces, 0, 1, head == "ISO" ? 1 : 2, 0, 0, status]
                for (i, value) in wholes.enumerated() { info.storeBytes(of: value, toByteOffset: 80 + 4 * i, as: Int32.self) }
            case 1:
                guard let outBufs, let tris = outBufs[0], let face = outBufs[1], let count = outVals[0] else { return 5 }
                let capacity = Int(dims[1])
                for t in 0..<capacity {
                    let x = Float(Double(t) * scale), w = Float(scale)
                    let corners: [Float] = t < Int(triangles) ? [x, 0, 0, x + w, 0, 0, x, w, 0] : [Float](repeating: 0, count: 9)
                    for (i, value) in corners.enumerated() { tris.storeBytes(of: value, toByteOffset: 4 * (9 * t + i), as: Float.self) }
                    face.storeBytes(of: t < Int(triangles) ? Int32(t) / (triangles / 2) : -1, toByteOffset: 4 * t, as: Int32.self)
                }
                count.storeBytes(of: min(triangles, Int32(capacity)), as: Int32.self)
            case 2:
                guard let outBufs, let rows = outBufs[0], let count = outVals[0] else { return 5 }
                let capacity = Int(dims[1])
                for f in 0..<capacity {
                    let row: [Int32] = f < Int(faces) ? [-1, 0, Int32(f) * (triangles / 2), triangles / 2] : [-1, -1, -1, -1]
                    for (i, value) in row.enumerated() { rows.storeBytes(of: value, toByteOffset: 4 * (4 * f + i), as: Int32.self) }
                }
                count.storeBytes(of: min(faces, Int32(capacity)), as: Int32.self)
            default:
                return 1
            }
            return 0
        }
        return UnsafePointer(d)
    }()

    /// Three kernels with the names and parameters of `sdf_mesh_bake.lamp`, enough for the host's bake to run.
    static let bakeSource = """
    package test.bake_standin

    case class P3(x: F32, y: F32, z: F32)
    case class Tri(a: P3, b: P3, c: P3)
    case class I3(x: I32, y: I32, z: I32)

    kernel def sdf_mesh_eval_f32[NP, NT, NC](pts: Buf[P3, NP], tris: Buf[Tri, NT], chunkIdx: Buf[I32, NC]): Buf[F32, NP] = {
      val first = tris(0).a.x + chunkIdx(0).toF32
      pts.view.map { p => p.x - first }.toBuf
    }

    kernel def sdf_brick_pad_linear_f32[NG, NPAD](vals: Buf[F32, NG], padIdx: Buf[I32, NPAD], dims: I3, symAxis: I32): Buf[F32, NPAD] = {
      val v0 = vals(0)
      padIdx.view.map { i => v0 }.toBuf
    }

    kernel def sdf_brick_pack_pool_f32[NPAD, NA, NPOOL](fPadded: Buf[F32, NPAD], activeBlocks: Buf[I3, NA], poolIdx: Buf[I32, NPOOL], dims: I3, blockSize: I32): Buf[F32, NPOOL] = {
      val v0 = fPadded(0) + activeBlocks(0).x.toF32
      poolIdx.view.map { i => v0 }.toBuf
    }
    """

    /// A kernel with the name and the parameters of `sdf_raymarch.lamp`'s brick renderer, and like it without
    /// `@render` metadata. It paints every pixel yellow when it is given an upright pose in that plugin's
    /// layout and an image size that matches the view, and black otherwise.
    static let raymarchSource = """
    package test.ray_standin

    case class V3(x: F32, y: F32, z: F32)
    case class Cx(re: F32, im: F32)
    case class Q(wx: Cx, yz: Cx)
    case class Dims(nx: I32, ny: I32, nz: I32, blockSize: I32, bdx: I32, bdy: I32, bdz: I32, cnx: I32, cny: I32, cnz: I32, symAxis: I32)
    case class Geom(fineOrigin: V3, fineSpacing: V3, coarseOrigin: V3, coarseSpacing: V3, symValue: F32)
    case class Pose(cg: V3, pivot: V3, quat: Q, demihullOffset: F32)
    case class Wave(nx: I32, ny: I32, originX: F32, originY: F32, dx: F32, dy: F32, maxAmp: F32, ampScale: F32, symY: Bool, active: Bool)
    case class Rcfg(width: I32, height: I32, mode: I32, eye: V3, lookAt: V3, upHint: V3, tanHalfFov: F32, boxMin: V3, boxMax: V3, dx: F32, epsSdf: F32, sliceNormal: V3, sliceOffset: F32, sceneScale: F32, fineBand: F32, jitterX: F32, jitterY: F32, showWater: Bool, showLines: Bool, lineSpacing: F32, showFloor: Bool, floorZ: F32, adjScale: F32, outputLinear: Bool)

    kernel def render_two_level_sdf[P, S, C, DP, DC, W, N](pool: Buf[F32, P], slots: Buf[I32, S], coarse: Buf[F32, C], dPool: Buf[F32, DP], dCoarse: Buf[F32, DC], waveEta: Buf[F32, W], dims: Dims, geom: Geom, pose: Pose, wcfg: Wave, rcfg: Rcfg): Buf[V3, N] = {
      val unused = pool(0) * 0.0 + slots(0).toF32 * 0.0 + coarse(0) * 0.0 + dPool(0) * 0.0 + dCoarse(0) * 0.0 + waveEta(0) * 0.0 + dims.nx.toF32 * 0.0 + geom.symValue * 0.0 + wcfg.dx * 0.0
      val lit = pose.quat.wx.re + pose.cg.x + unused
      val sized = select(rcfg.width * rcfg.height == N, 1.0, 0.0)
      (0 until N).map { pix => V3(lit, lit * sized, 0.0) }.toBuf
    }
    """
}

final class StageCadImportTests: XCTestCase {
    private func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("lam_stage_cad_\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func json(_ res: StageToolResult, file: StaticString = #filePath, line: UInt = #line) throws -> [String: Any] {
        let text = try XCTUnwrap(res.content.first?.text, file: file, line: line)
        XCTAssertFalse(res.isError, text, file: file, line: line)
        return try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any], text, file: file, line: line)
    }

    private func row(_ name: String, id: String, from source: StageOpenedFile? = nil, kind: String = "file") -> StageOpenedFile {
        StageOpenedFile(
            id: id, name: name, path: "/models/" + (source?.name ?? name), kind: kind, byteLength: 1, summary: "",
            bufferIDs: [:], pluginName: nil,
            derivation: source.map {
                StageArtifactDerivation(sourceId: $0.id, sourceName: $0.name, bundle: "sdf_mesh_bake", providerId: "bake_sdf", artifactKind: "sdf_brick")
            }
        )
    }

    // MARK: - The file list as a layer list

    func testAnArtifactRowFollowsTheRowItWasMadeFrom() {
        let hull = row("hull.step", id: "a")
        let brick = row("hull.step → SDF brick", id: "b", from: hull)
        let field = row("hull.step → SDF brick → field", id: "c", from: brick)
        let other = row("keel.stl", id: "d")
        let orphan = row("gone.step → SDF brick", id: "e", from: row("gone.step", id: "zz"))

        // Stored most recent first, as the controller keeps them.
        let tree = StageController.arrangeOpenedFiles([field, orphan, other, brick, hull])
        XCTAssertEqual(tree.map(\.file.id), ["e", "d", "a", "b", "c"])
        XCTAssertEqual(tree.map(\.depth), [0, 0, 0, 1, 2], "an artifact whose source has left the list stays, at the top level")

        // A row that names itself as its source is still listed once.
        let selfMade = StageOpenedFile(
            id: "s", name: "loop", path: "/models/loop", kind: "file", byteLength: 0, summary: "", bufferIDs: [:], pluginName: nil,
            derivation: StageArtifactDerivation(sourceId: "s", sourceName: "loop", bundle: "x", providerId: "y", artifactKind: "mesh")
        )
        XCTAssertEqual(StageController.arrangeOpenedFiles([selfMade, hull]).map(\.file.id), ["s", "a"])

        XCTAssertNil(hull.artifactKind, "a file that was only listed holds nothing a provider can take")
        XCTAssertEqual(brick.artifactKind, "sdf_brick")
        let described = brick.toDictionary()
        XCTAssertEqual(described["derivedFrom"] as? String, "a")
        XCTAssertEqual(described["inMemory"] as? Bool, true)
        XCTAssertNil(hull.toDictionary()["derivedFrom"])
    }

    func testProvidersThatAcceptAnArtifactAreDeclaredAndValidated() throws {
        let bake = try LampFileAssociation.decodeFromDictionary([
            "id": "bake", "label": "Bake", "extensions": ["stl"], "provides": ["sdf_brick"],
            "strategy": "builtin", "builtin": "sdf_mesh_bake", "accepts": ["Mesh "],
        ])
        XCTAssertTrue(bake.acceptsArtifact("mesh"))
        XCTAssertFalse(bake.acceptsArtifact("sdf_brick"))
        XCTAssertFalse(bake.acceptsArtifact(nil))
        XCTAssertEqual(bake.toDictionary()["accepts"] as? [String], ["mesh"])
        XCTAssertNoThrow(try StageFileProviderRegistry.validateAssociationsStatic([bake], bundleDir: "/nowhere"))

        // A shader provider binds a file's bytes; it cannot be handed an artifact.
        let shader = LampFileAssociation(id: "view", label: "View", extensions: ["dat"], provides: ["view_2d"], strategy: "shader", accepts: ["mesh"])
        XCTAssertThrowsError(try StageFileProviderRegistry.validateAssociationsStatic([shader], bundleDir: "/nowhere")) { error in
            XCTAssertTrue(error.localizedDescription.contains("accepts"), error.localizedDescription)
        }
    }

    // MARK: - STEP, IGES and Rhino 3DM files

    func testCadOptionsBecomeTheKernelInputs() throws {
        XCTAssertEqual(try StageCadImport.parseOptions([:]), StageCadImport.Options(tolerance: 0, relativeTolerance: 0, maxEdge: 0, flags: 1), "metres unless asked otherwise")
        let all = try StageCadImport.parseOptions(["tolerance": 0.002, "relative_tolerance": 1e-4, "max_edge": 0.5, "metres": false, "mirror_y": true, "flip": true, "heal": false])
        XCTAssertEqual(all, StageCadImport.Options(tolerance: 0.002, relativeTolerance: 1e-4, maxEdge: 0.5, flags: 2 | 4 | 8))
        XCTAssertEqual(try StageCadImport.parseOptions(["flags": 3, "metres": false]).flags, 3, "explicit flags win")
        for bad: [String: Any] in [
            ["tolerance": -1], ["tolerance": "fine"], ["max_edge": Double.nan], ["flags": 16], ["mirror_y": "yes"],
            // A number is not a switch, and a switch is not a number.
            ["tolerance": true], ["flags": true], ["flags": 1.9], ["flags": -1], ["flags": 1e300], ["metres": 1],
        ] {
            XCTAssertThrowsError(try StageCadImport.parseOptions(bad), "\(bad)")
        }
        // The same holds for options as they arrive from an agent, decoded from JSON.
        func decoded(_ json: String) throws -> [String: Any] {
            try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any])
        }
        XCTAssertEqual(
            try StageCadImport.parseOptions(decoded(#"{"tolerance": 0.5, "max_edge": 2, "flags": 3}"#)),
            StageCadImport.Options(tolerance: 0.5, relativeTolerance: 0, maxEdge: 2, flags: 3)
        )
        XCTAssertEqual(try StageCadImport.parseOptions(decoded(#"{"flags": 2.0}"#)).flags, 2)
        XCTAssertEqual(try StageCadImport.parseOptions(decoded(#"{"metres": false, "flip": true}"#)).flags, 4)
        for bad in [#"{"tolerance": true}"#, #"{"flags": false}"#, #"{"flags": 2.5}"#, #"{"heal": 0}"#] {
            XCTAssertThrowsError(try StageCadImport.parseOptions(decoded(bad)), bad)
        }
        XCTAssertEqual(StageCadImport.describe(length: 2.5e-5, inMetres: true), "25 µm")
        XCTAssertEqual(StageCadImport.describe(length: 0.0125, inMetres: true), "12.5 mm")
        XCTAssertEqual(StageCadImport.describe(length: 0.0125, inMetres: false), "0.0125")
    }

    func testCadFilesOpenAsMeshesAndWhatIsMadeFromThemGetsItsOwnRow() async throws {
        let tmp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: tmp) }
        let controller = try StageController(config: StageConfig(allowRoots: [tmp.path], cacheDir: tmp))
        let step = tmp.appendingPathComponent("bracket.step")
        try Data("ISO-10303-21; stand-in".utf8).write(to: step)

        // 1. Without the plugin the file is listed, and nothing offers to read it.
        let listed = try await controller.openUserFileAsync(step.path)
        XCTAssertEqual(listed.kind, "model_3d")
        XCTAssertTrue(listed.bufferIDs.isEmpty)
        XCTAssertNil(listed.artifactKind)
        let unread = await controller.callTool(name: "provide_from_file", arguments: ["path": "bracket.step"])
        XCTAssertTrue(unread.isError)

        // 2. With it, every CAD extension has a provider that runs on open.
        try controller.loader.registerStaticBundle(descriptor: CadStandIn.descriptor, metalSource: "")
        for ext in StageCadImport.fileExtensions + ["STEP"] {
            let found = try json(await controller.callTool(name: "list_file_providers", arguments: ["extension": ext]))
            let providers = try XCTUnwrap(found["providers"] as? [[String: Any]])
            XCTAssertEqual(providers.first?["id"] as? String, "import_cad", ext)
            XCTAssertEqual(providers.first?["defaultForOpen"] as? Bool, true, ext)
        }

        // 3. Opening the file gives one row, holding the mesh, in metres, with a view.
        let opened = try await controller.openUserFileAsync(step.path)
        XCTAssertEqual(opened.id, listed.id, "a file opened again keeps its row")
        XCTAssertEqual(opened.kind, "model_3d")
        XCTAssertEqual(opened.pluginName, "cad_import")
        XCTAssertEqual(opened.artifactKind, "mesh")
        XCTAssertFalse(opened.isDerived)
        XCTAssertEqual(Set(opened.bufferIDs.keys), ["tris", "face", "faces"])
        XCTAssertEqual(opened.summary, "STEP · 4 tris · 2 faces · tol 500 µm")
        XCTAssertEqual(controller.listOpenedFiles().map(\.id), [opened.id])
        let trisId = try XCTUnwrap(opened.triangleBufferID)
        let corners = try controller.buffers.readBytes(id: trisId, offset: 0, length: nil).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        XCTAssertEqual(corners.count, 4 * 9)
        XCTAssertEqual(corners[3], 0.001, accuracy: 1e-9, "second corner of the first triangle, one millimetre along x")
        XCTAssertEqual(corners[27], 0.003, accuracy: 1e-9)
        let faceIds = try controller.buffers.readBytes(id: try XCTUnwrap(opened.bufferIDs["face"]), offset: 0, length: nil)
            .withUnsafeBytes { Array($0.bindMemory(to: Int32.self)) }
        XCTAssertEqual(faceIds, [0, 0, 1, 1])
        let faceRows = try controller.buffers.readBytes(id: try XCTUnwrap(opened.bufferIDs["faces"]), offset: 0, length: nil)
            .withUnsafeBytes { Array($0.bindMemory(to: Int32.self)) }
        XCTAssertEqual(faceRows, [-1, 0, 0, 2, -1, 0, 2, 2])
        let viewId = try XCTUnwrap(opened.viewId)
        let snap = await controller.callTool(name: "snapshot", arguments: ["id": viewId, "width": 160, "height": 120])
        XCTAssertFalse(snap.isError, snap.content.first?.text ?? "")

        // 4. The same file with other options is the same row; the mesh it held before is released.
        let finer = try json(await controller.callTool(name: "provide_from_file", arguments: [
            "path": "bracket.step", "provides": "mesh", "options": ["mirror_y": true, "metres": false, "tolerance": 0.25],
        ]))
        XCTAssertEqual(finer["triangleCount"] as? Int, 8)
        XCTAssertEqual(finer["faceCount"] as? Int, 2)
        XCTAssertEqual(finer["units"] as? String, "file")
        XCTAssertEqual(finer["tolerance"] as? Double, 0.25)
        XCTAssertEqual((finer["kernelInputs"] as? [String: Any])?["flags"] as? Int, 2)
        XCTAssertEqual((finer["boundsMax"] as? [Double])?.first, 8)
        let finerRow = try XCTUnwrap(finer["openedFile"] as? [String: Any])
        XCTAssertEqual(finerRow["id"] as? String, opened.id)
        XCTAssertEqual(finerRow["summary"] as? String, "STEP · 8 tris · 2 faces · tol 0.25")
        XCTAssertNil(finerRow["derivedFrom"])
        XCTAssertEqual(finerRow["viewId"] as? String, viewId)
        let finerTris = try XCTUnwrap(controller.listOpenedFiles().first?.triangleBufferID)
        XCTAssertTrue(try controller.views.renderer(id: viewId).boundBufferIDs().contains(finerTris), "the file's open view follows the file")
        XCTAssertThrowsError(try controller.buffers.info(id: trisId), "the superseded mesh is released")
        XCTAssertEqual(controller.listOpenedFiles().count, 1)

        //    A view that someone opened on the mesh themselves keeps the buffer it draws from.
        let own = await controller.callTool(name: "open_view_mesh", arguments: ["buffer": finerTris, "id": "my_view"])
        XCTAssertFalse(own.isError, own.content.first?.text ?? "")
        _ = try json(await controller.callTool(name: "provide_from_file", arguments: ["path": "bracket.step", "provides": "mesh"]))
        XCTAssertNotEqual(controller.listOpenedFiles().first?.triangleBufferID, finerTris)
        XCTAssertNoThrow(try controller.buffers.info(id: finerTris))
        XCTAssertTrue(controller.views.closeView(id: "my_view"))
        let meshRow = try XCTUnwrap(controller.listOpenedFiles().first)
        let meshTris = try XCTUnwrap(meshRow.triangleBufferID)

        // 5. A file the plugin cannot read says why, lists nothing, and leaves no buffers behind.
        let liveBefore = controller.buffers.liveCount
        for (name, text, reason) in [("notes.igs", "TXT", "not a STEP"), ("cut.3dm", "BAD", "damaged"), ("frame.stp", "NIL", "no surfaces")] {
            let url = tmp.appendingPathComponent(name)
            try Data(text.utf8).write(to: url)
            let res = await controller.callTool(name: "provide_from_file", arguments: ["path": url.path])
            XCTAssertTrue(res.isError, name)
            XCTAssertTrue((res.content.first?.text ?? "").contains(reason), res.content.first?.text ?? "")
            XCTAssertTrue((res.content.first?.text ?? "").contains(name), "the error names the file")
        }
        try Data().write(to: tmp.appendingPathComponent("empty.step"))
        let empty = await controller.callTool(name: "provide_from_file", arguments: ["path": tmp.appendingPathComponent("empty.step").path])
        XCTAssertTrue(empty.isError)
        XCTAssertTrue((empty.content.first?.text ?? "").contains("empty"), empty.content.first?.text ?? "")
        let badOption = await controller.callTool(name: "provide_from_file", arguments: ["path": "bracket.step", "options": ["tolerance": -1]])
        XCTAssertTrue(badOption.isError)
        XCTAssertTrue((badOption.content.first?.text ?? "").contains("tolerance"))
        XCTAssertEqual(controller.buffers.liveCount, liveBefore)
        XCTAssertEqual(controller.listOpenedFiles().count, 1)

        // 6. The mesh bake takes the row's mesh from memory. Its brick is a different kind of thing, so it is
        //    a new row under the file, as a derived layer is in a GIS.
        let compiled = await controller.callTool(name: "compile_lay", arguments: ["bundle": "sdf_mesh_bake", "source": CadStandIn.bakeSource])
        XCTAssertFalse(compiled.isError, compiled.content.first?.text ?? "")
        let forRow = try json(await controller.callTool(name: "list_file_providers", arguments: ["path": meshRow.id]))
        let rowProviders = try XCTUnwrap(forRow["providers"] as? [[String: Any]])
        XCTAssertEqual(rowProviders.map { $0["id"] as? String }, ["import_cad", "bake_sdf"], "the one that reads the file, then the one that takes the mesh")
        XCTAssertEqual(rowProviders.last?["accepts"] as? [String], ["mesh"])

        let baked = try json(await controller.callTool(name: "provide_from_file", arguments: [
            "path": meshRow.id, "bundle": "sdf_mesh_bake", "provides": "sdf_brick", "options": ["resolution": 16],
        ]))
        XCTAssertEqual(baked["artifactKind"] as? String, "sdf_brick")
        XCTAssertEqual(baked["inputArtifact"] as? String, meshRow.id)
        XCTAssertNil(baked["inputPath"])
        let brick = try XCTUnwrap(baked["openedFile"] as? [String: Any])
        let brickId = try XCTUnwrap(brick["id"] as? String)
        XCTAssertEqual(brick["name"] as? String, "bracket.step → SDF brick")
        XCTAssertEqual(brick["kind"] as? String, "sdf_brick")
        XCTAssertEqual(brick["inMemory"] as? Bool, true)
        XCTAssertEqual(brick["derivedFrom"] as? String, meshRow.id)
        XCTAssertEqual((brick["provider"] as? [String: String])?["bundle"], "sdf_mesh_bake")
        XCTAssertEqual((brick["options"] as? [String: Any])?["resolution"] as? Int, 16)
        let brickBuffers = try XCTUnwrap(brick["buffers"] as? [String: String])
        let poolId = try XCTUnwrap(brickBuffers["pool"])
        XCTAssertNoThrow(try controller.buffers.info(id: meshTris), "the bake borrowed the row's triangles")
        let tree = controller.listOpenedFileTree()
        XCTAssertEqual(tree.map(\.file.id), [meshRow.id, brickId])
        XCTAssertEqual(tree.map(\.depth), [0, 1])

        // 7. The artifact is named by id or in full. The file's short name still means the file.
        XCTAssertEqual(try controller.resolveInputPath("bracket"), LamBufferTable.canonicalPath(step.path))
        let asFile = await controller.callTool(name: "load_file", arguments: ["path": brickId, "dtype": "u8"])
        XCTAssertTrue(asFile.isError)
        XCTAssertTrue((asFile.content.first?.text ?? "").contains("held in memory"), asFile.content.first?.text ?? "")
        let byName = await controller.callTool(name: "load_file", arguments: ["path": "bracket.step → SDF brick", "dtype": "u8"])
        XCTAssertTrue((byName.content.first?.text ?? "").contains("held in memory"), byName.content.first?.text ?? "")
        let nothingRuns = await controller.callTool(name: "provide_from_file", arguments: ["path": brickId])
        XCTAssertTrue(nothingRuns.isError, "no provider takes an SDF brick from memory")
        let info = try json(await controller.callTool(name: "stage_info", arguments: [:]))
        let listedRows = try XCTUnwrap(info["openedFiles"] as? [[String: Any]])
        XCTAssertEqual(listedRows.map { $0["id"] as? String }, [meshRow.id, brickId])

        // 8. The same bake again replaces its row; other options are another artifact, with a view of its own.
        let again = try json(await controller.callTool(name: "provide_from_file", arguments: [
            "path": meshRow.id, "bundle": "sdf_mesh_bake", "provides": "sdf_brick", "options": ["resolution": 16],
        ]))
        XCTAssertEqual((again["openedFile"] as? [String: Any])?["id"] as? String, brickId)
        XCTAssertThrowsError(try controller.buffers.info(id: poolId), "the brick it replaced is released")
        let coarser = try json(await controller.callTool(name: "provide_from_file", arguments: [
            "path": meshRow.id, "bundle": "sdf_mesh_bake", "provides": "view_3d", "options": ["resolution": 20],
        ]))
        let second = try XCTUnwrap(coarser["openedFile"] as? [String: Any])
        XCTAssertNotEqual(second["id"] as? String, brickId)
        XCTAssertEqual(second["derivedFrom"] as? String, meshRow.id)
        let firstView = try json(await controller.callTool(name: "provide_from_file", arguments: [
            "path": meshRow.id, "bundle": "sdf_mesh_bake", "provides": "view_3d", "options": ["resolution": 16],
        ]))
        XCTAssertNotEqual(firstView["viewId"] as? String, coarser["viewId"] as? String)
        XCTAssertEqual(controller.listOpenedFileTree().map(\.depth), [0, 1, 1])

        // 9. Removing an artifact row removes the artifact: its view and its buffers. The file stays readable.
        let secondId = try XCTUnwrap(second["id"] as? String)
        let secondPool = try XCTUnwrap((second["buffers"] as? [String: String])?["pool"])
        let secondView = try XCTUnwrap(coarser["viewId"] as? String)
        controller.removeOpenedFile(id: secondId)
        XCTAssertThrowsError(try controller.buffers.info(id: secondPool))
        XCTAssertFalse(controller.views.listSummaries().contains { $0.id == secondView })
        XCTAssertNoThrow(try controller.resolveInputPath("bracket.step"))

        // 10. Removing the file leaves what was made from it, which no longer has a row to sit under.
        controller.removeOpenedFile(id: meshRow.id)
        let left = controller.listOpenedFileTree()
        XCTAssertEqual(left.map(\.file.id), [brickId])
        XCTAssertEqual(left.map(\.depth), [0])
        XCTAssertNoThrow(try controller.buffers.info(id: meshTris), "the file's mesh is left to whoever still uses it")

        // 11. A saved workspace records files; an artifact is not one.
        let saved = try controller.saveWorkspace(to: tmp.appendingPathComponent("w.lamstage.json").path)
        XCTAssertEqual(saved.openedFilePaths, [])
    }

    func testABrickBakedFromACadMeshOpensInTheRaymarchView() async throws {
        let tmp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: tmp) }
        let controller = try StageController(config: StageConfig(allowRoots: [tmp.path], cacheDir: tmp))
        try controller.loader.registerStaticBundle(descriptor: CadStandIn.descriptor, metalSource: "")
        for (bundle, source) in [("sdf_mesh_bake", CadStandIn.bakeSource), ("sdf_raymarch", CadStandIn.raymarchSource)] {
            let compiled = await controller.callTool(name: "compile_lay", arguments: ["bundle": bundle, "source": source])
            XCTAssertFalse(compiled.isError, compiled.content.first?.text ?? "")
        }
        let step = tmp.appendingPathComponent("fitting.step")
        try Data("ISO-10303-21; stand-in".utf8).write(to: step)
        let opened = try await controller.openUserFileAsync(step.path)

        // The stand-in part is 4 mm long: far smaller than a hull, as CAD parts in metres often are.
        let baked = try json(await controller.callTool(name: "provide_from_file", arguments: [
            "path": opened.id, "bundle": "sdf_mesh_bake", "provides": "view_3d",
        ]))
        let viewId = try XCTUnwrap(baked["viewId"] as? String)
        XCTAssertEqual((baked["openedFile"] as? [String: Any])?["viewId"] as? String, viewId)
        let span = try XCTUnwrap(baked["span"] as? [Double])
        let diagonal = (span[0] * span[0] + span[1] * span[1] + span[2] * span[2]).squareRoot()
        XCTAssertLessThan(diagonal, 0.05)
        let camera = try XCTUnwrap(controller.views.listSummaries().first { $0.id == viewId }).camera
        XCTAssertEqual(Double(camera.distance), 1.45 * diagonal, accuracy: 1e-6, "the camera stands back by the size of the part, with no fixed minimum")

        // The view is told which parameters it owns and the pose is in the plugin's layout: the image is drawn.
        let snap = await controller.callTool(name: "snapshot", arguments: ["id": viewId, "width": 160, "height": 120])
        XCTAssertFalse(snap.isError, snap.content.first?.text ?? "")
        let image = try XCTUnwrap(NSBitmapImageRep(data: try XCTUnwrap(Data(base64Encoded: try XCTUnwrap(snap.content[1].data)))))
        let centre = try XCTUnwrap(image.colorAt(x: image.pixelsWide / 2, y: image.pixelsHigh / 2)?.usingColorSpace(.sRGB))
        XCTAssertGreaterThan(centre.redComponent, 0.5, "\(centre)")
        XCTAssertGreaterThan(centre.greenComponent, 0.5, "\(centre)")
        XCTAssertLessThan(centre.blueComponent, 0.2, "\(centre)")
    }

    func testAViewFollowsItsOwnRowAndNoOther() async throws {
        let tmp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: tmp) }
        let controller = try StageController(config: StageConfig(allowRoots: [tmp.path], cacheDir: tmp))
        try controller.loader.registerStaticBundle(descriptor: CadStandIn.descriptor, metalSource: "")
        for (bundle, source) in [("sdf_mesh_bake", CadStandIn.bakeSource), ("sdf_raymarch", CadStandIn.raymarchSource)] {
            let compiled = await controller.callTool(name: "compile_lay", arguments: ["bundle": bundle, "source": source])
            XCTAssertFalse(compiled.isError, compiled.content.first?.text ?? "")
        }
        func bound(_ view: String) throws -> Set<String> { try controller.views.renderer(id: view).boundBufferIDs() }
        func tris(_ rowId: String) throws -> String {
            try XCTUnwrap(controller.listOpenedFiles().first { $0.id == rowId }?.triangleBufferID)
        }

        // Two files of the same name, in different folders.
        var paths: [String] = []
        for folder in ["a", "b"] {
            let dir = tmp.appendingPathComponent(folder, isDirectory: true)
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            let file = dir.appendingPathComponent("hull.step")
            try Data("ISO-10303-21; stand-in \(folder)".utf8).write(to: file)
            paths.append(file.path)
        }
        let first = try await controller.openUserFileAsync(paths[0])
        XCTAssertEqual(first.viewId, "mesh_hull")
        let firstTris = try tris(first.id)

        // 1. Importing the other one without a view leaves the first one's view alone.
        let quiet = try json(await controller.callTool(name: "provide_from_file", arguments: ["path": paths[1], "provides": "mesh"]))
        XCTAssertNil(quiet["viewId"])
        let second = try XCTUnwrap(quiet["openedFile"] as? [String: Any])
        let secondId = try XCTUnwrap(second["id"] as? String)
        XCTAssertNotEqual(secondId, first.id)
        XCTAssertNil(second["viewId"])
        XCTAssertEqual(try bound("mesh_hull").contains(firstTris), true, "the first file's view still shows the first file")

        // 2. Opening the other one gives it a view of its own, not the first one's.
        let shown = try await controller.openUserFileAsync(paths[1])
        XCTAssertEqual(shown.id, secondId)
        let secondView = try XCTUnwrap(shown.viewId)
        XCTAssertNotEqual(secondView, "mesh_hull")
        XCTAssertTrue(secondView.hasPrefix("mesh_hull_"), secondView)
        XCTAssertTrue(try bound("mesh_hull").contains(firstTris))
        XCTAssertTrue(try bound(secondView).contains(try tris(secondId)))
        let reopened = try await controller.openUserFileAsync(paths[1])
        XCTAssertEqual(reopened.viewId, secondView, "and keeps it when it is opened again")

        // 3. A row shown in a view the caller named is followed there, wherever its file name would point.
        let named = try json(await controller.callTool(name: "provide_from_file", arguments: ["path": first.id, "id": "my_view"]))
        XCTAssertEqual(named["viewId"] as? String, "my_view")
        XCTAssertEqual((named["openedFile"] as? [String: Any])?["viewId"] as? String, "my_view")
        let again = try json(await controller.callTool(name: "provide_from_file", arguments: [
            "path": first.id, "provides": "mesh", "options": ["mirror_y": true],
        ]))
        XCTAssertEqual(again["viewId"] as? String, "my_view")
        XCTAssertTrue(try bound("my_view").contains(try tris(first.id)), "the row's view shows the row's new mesh")
        XCTAssertEqual(again["triangleCount"] as? Int, 8)

        // 4. The same goes for an artifact row: its view follows it when it is made again without a view.
        let brick = try json(await controller.callTool(name: "provide_from_file", arguments: [
            "path": first.id, "bundle": "sdf_mesh_bake", "provides": "view_3d", "id": "brick_view",
        ]))
        XCTAssertEqual(brick["viewId"] as? String, "brick_view")
        let rebaked = try json(await controller.callTool(name: "provide_from_file", arguments: [
            "path": first.id, "bundle": "sdf_mesh_bake", "provides": "sdf_brick",
        ]))
        XCTAssertEqual(rebaked["viewId"] as? String, "brick_view")
        let pool = try XCTUnwrap((rebaked["buffers"] as? [String: String])?["pool"])
        XCTAssertTrue(try bound("brick_view").contains(pool))
        //    A brick from the other file's mesh, with the same options, is another artifact with no view yet.
        let other = try json(await controller.callTool(name: "provide_from_file", arguments: [
            "path": secondId, "bundle": "sdf_mesh_bake", "provides": "sdf_brick",
        ]))
        XCTAssertNil(other["viewId"])
        XCTAssertTrue(try bound("brick_view").contains(pool))
    }

    func testOpeningAFileAgainKeepsWhatItsRowHolds() async throws {
        let tmp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: tmp) }
        let controller = try StageController(config: StageConfig(allowRoots: [tmp.path], cacheDir: tmp))

        // A field, opened as a field.
        let values: [Float] = [0, 1, 2, 3]
        let npy = tmp.appendingPathComponent("eta.npy")
        try StageNpy.encode(bytes: values.withUnsafeBufferPointer { Data(buffer: $0) }, dtype: "f32", shape: [2, 2]).write(to: npy)
        let opened = try await controller.openUserFileAsync(npy.path)
        XCTAssertEqual(opened.artifactKind, "field")
        XCTAssertFalse(opened.bufferIDs.isEmpty)

        // A plugin arrives whose provider runs on open for .npy files and makes a mesh from them.
        let lamp = tmp.appendingPathComponent("npy_mesher.lamp", isDirectory: true)
        let bin = lamp.appendingPathComponent("bin", isDirectory: true)
        try FileManager.default.createDirectory(at: bin, withIntermediateDirectories: true)
        let script = """
        #!/bin/sh
        set -e
        printf 'v 0 0 0\\nv 1 0 0\\nv 0 1 0\\nf 1 2 3\\n' > "$LAM_OUT_DIR/tri.obj"
        printf '{"kind":"mesh","path":"tri.obj"}\\n'
        """
        let exec = bin.appendingPathComponent("mesh.sh")
        try script.write(to: exec, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: exec.path)
        let manifest: [String: Any] = [
            "schemaVersion": 1, "kind": "file_provider", "bundleName": "npy_mesher",
            "fileAssociations": [[
                "id": "mesh_npy", "label": "Mesh from field", "extensions": ["npy"], "provides": ["mesh"],
                "strategy": "adapter", "adapter": "bin/mesh.sh", "defaultForOpen": true, "priority": 100,
            ]],
        ]
        try JSONSerialization.data(withJSONObject: manifest).write(to: lamp.appendingPathComponent("manifest.json"))
        let loaded = await controller.callTool(name: "load_plugin", arguments: ["path": lamp.path])
        XCTAssertFalse(loaded.isError, loaded.content.first?.text ?? "")

        // Opening the file again runs it. The mesh is a row under the file, and the file's row still holds the field.
        let again = try await controller.openUserFileAsync(npy.path)
        XCTAssertEqual(again.id, opened.id)
        XCTAssertEqual(again.artifactKind, "field")
        XCTAssertEqual(again.bufferIDs, opened.bufferIDs)
        let tree = controller.listOpenedFileTree()
        XCTAssertEqual(tree.map(\.depth), [0, 1])
        XCTAssertEqual(tree.first?.file.id, opened.id)
        XCTAssertEqual(tree.last?.file.artifactKind, "mesh")
        XCTAssertEqual(tree.last?.file.derivation?.sourceId, opened.id)
    }

    @MainActor
    func testTheHubListsAnArtifactUnderItsFile() async throws {
        let tmp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: tmp) }
        let controller = try StageController(config: StageConfig(allowRoots: [tmp.path], cacheDir: tmp))
        try controller.loader.registerStaticBundle(descriptor: CadStandIn.descriptor, metalSource: "")
        let compiled = await controller.callTool(name: "compile_lay", arguments: ["bundle": "sdf_mesh_bake", "source": CadStandIn.bakeSource])
        XCTAssertFalse(compiled.isError, compiled.content.first?.text ?? "")
        let step = tmp.appendingPathComponent("keel.stp")
        try Data("ISO-10303-21; stand-in".utf8).write(to: step)
        let opened = try await controller.openUserFileAsync(step.path)
        _ = try json(await controller.callTool(name: "provide_from_file", arguments: ["path": opened.id, "bundle": "sdf_mesh_bake", "provides": "sdf_brick"]))

        let hub = StageHubWindowController(
            controller: controller,
            sessionCode: "TST-123",
            socketPath: tmp.appendingPathComponent("test.sock").path,
            executablePath: "/usr/local/bin/lam-stage",
            screenVisibleFrame: NSRect(x: 0, y: 70, width: 1440, height: 780)
        )
        defer { hub.window.close() }
        hub.refreshNow(force: true)
        func labels(in view: NSView) -> [String] {
            ((view as? NSTextField).map { [$0.stringValue] } ?? []) + view.subviews.flatMap { labels(in: $0) }
        }
        func buttons(in view: NSView) -> [String] {
            ((view as? NSButton).map { [$0.title] } ?? []) + view.subviews.flatMap { buttons(in: $0) }
        }
        let content = try XCTUnwrap(hub.window.contentView)
        let text = labels(in: content)
        XCTAssertTrue(text.contains("keel.stp"), "\(text)")
        XCTAssertTrue(text.contains("↳ SDF brick"), "\(text)")
        XCTAssertTrue(text.contains("STEP · 4 tris · 2 faces · tol 500 µm"), "\(text)")
        XCTAssertTrue(text.contains { $0.hasPrefix("FILES (2") }, "\(text)")
        let titles = buttons(in: content)
        XCTAssertTrue(titles.contains("Run ▾"), "the mesh row offers the bake: \(titles)")
        XCTAssertTrue(titles.contains("ID"), "an artifact row is copied by id: \(titles)")

        // Every row that holds data can be looked at, whether or not a view is open on it: the brick was baked without one.
        func tips(in view: NSView) -> [String] {
            ((view as? NSButton).flatMap { $0.title.hasPrefix("View") ? $0.toolTip : nil }.map { [$0] } ?? []) + view.subviews.flatMap { tips(in: $0) }
        }
        XCTAssertNil(controller.listOpenedFiles().first { $0.isDerived }?.viewId)
        XCTAssertEqual(tips(in: content).sorted(), ["Mesh (3D): keel.stp", "SDF slices (3D): keel.stp → SDF brick"])
        XCTAssertEqual(titles.filter { $0 == "View" }.count, 2, "\(titles)")

        // With the renderer loaded the brick can be looked at in two ways, and its button becomes a menu.
        let raymarch = await controller.callTool(name: "compile_lay", arguments: ["bundle": "sdf_raymarch", "source": CadStandIn.raymarchSource])
        XCTAssertFalse(raymarch.isError, raymarch.content.first?.text ?? "")
        hub.refreshNow(force: true)
        let after = try XCTUnwrap(hub.window.contentView)
        XCTAssertEqual(buttons(in: after).filter { $0 == "View ▾" }.count, 1, "\(buttons(in: after))")
        XCTAssertEqual(tips(in: after).sorted(), ["Choose how to look at keel.stp → SDF brick", "Mesh (3D): keel.stp"])
    }
}
