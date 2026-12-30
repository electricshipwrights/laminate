import Foundation
import LamCore
import LamStageKit
import XCTest

final class LamStageKitTests: XCTestCase {

    private func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("lam-stage-tests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func parseJSON(_ res: StageToolResult) throws -> [String: Any] {
        XCTAssertFalse(res.isError, "Unexpected tool error: \(res.content.first?.text ?? "")")
        let text = try XCTUnwrap(res.content.first(where: { $0.type == "text" })?.text)
        let data = try XCTUnwrap(text.data(using: .utf8))
        return try XCTUnwrap(try JSONSerialization.jsonObject(with: data) as? [String: Any])
    }

    private func writeTetrahedronSTL(to url: URL) throws {
        var data = Data(repeating: 0x20, count: 80)
        var count: UInt32 = 4
        withUnsafeBytes(of: &count) { data.append(contentsOf: $0) }
        let a: (Float, Float, Float) = (0, 0, 0)
        let b: (Float, Float, Float) = (1, 0, 0)
        let c: (Float, Float, Float) = (0, 1, 0)
        let d: (Float, Float, Float) = (0, 0, 1)
        let tris = [(a, c, b), (a, b, d), (a, d, c), (b, c, d)]
        for (v0, v1, v2) in tris {
            var floats: [Float] = [0, 0, 0, v0.0, v0.1, v0.2, v1.0, v1.1, v1.2, v2.0, v2.1, v2.2]
            data.append(Data(bytes: &floats, count: floats.count * 4))
            var attr: UInt16 = 0
            withUnsafeBytes(of: &attr) { data.append(contentsOf: $0) }
        }
        try data.write(to: url, options: .atomic)
    }

    func testStageInfoAndBuffersRoundTrip() async throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let ctrl = try StageController(config: StageConfig(
            allowRoots: [dir.path],
            autoDiscoverBundledPlugins: false,
            cacheDir: dir.appendingPathComponent("cache"),
            guiEnabled: false
        ))

        let info = try parseJSON(await ctrl.callTool(name: "stage_info", arguments: [:]))
        XCTAssertNotNil(info["gpuName"] as? String)
        XCTAssertEqual((info["views"] as? [Any])?.count, 0)

        let alloc = try parseJSON(await ctrl.callTool(name: "alloc_buffer", arguments: [
            "dtype": "f32",
            "length": 4,
        ]))
        let bufId = try XCTUnwrap(alloc["id"] as? String)

        let wrote = try parseJSON(await ctrl.callTool(name: "write_buffer", arguments: [
            "id": bufId,
            "values": [1.5, -2.25, 3.0, 4.75],
        ]))
        XCTAssertEqual((wrote["bytesWritten"] as? NSNumber)?.intValue, 16)

        let read = try parseJSON(await ctrl.callTool(name: "read_buffer", arguments: [
            "id": bufId,
            "count": 4,
        ]))
        let vals = try XCTUnwrap((read["values"] as? [NSNumber])?.map { $0.doubleValue })
        XCTAssertEqual(vals, [1.5, -2.25, 3.0, 4.75])

        let disp = try parseJSON(await ctrl.callTool(name: "dispose_buffer", arguments: ["id": bufId]))
        XCTAssertEqual(disp["disposed"] as? Bool, true)
    }

    func testOpenViewMeshPlotSnapshotAndClose() async throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let stlURL = dir.appendingPathComponent("tet.stl")
        try writeTetrahedronSTL(to: stlURL)

        let ctrl = try StageController(config: StageConfig(
            allowRoots: [dir.path],
            autoDiscoverBundledPlugins: false,
            cacheDir: dir.appendingPathComponent("cache"),
            guiEnabled: false
        ))

        let meshRes = try parseJSON(await ctrl.callTool(name: "open_view_mesh", arguments: [
            "id": "hull_mesh",
            "path": stlURL.path,
            "title": "Test Mesh",
            "width": 320,
            "height": 240,
            "focus": false,
        ]))
        XCTAssertEqual(meshRes["id"] as? String, "hull_mesh")
        XCTAssertEqual((meshRes["triangleCount"] as? NSNumber)?.intValue, 4)

        let snapOut = dir.appendingPathComponent("mesh.png")
        let snapRes = await ctrl.callTool(name: "snapshot", arguments: [
            "id": "hull_mesh",
            "width": 160,
            "height": 120,
            "ssaa": 1,
            "out_path": snapOut.path,
        ])
        let snapMeta = try parseJSON(snapRes)
        XCTAssertEqual((snapMeta["width"] as? NSNumber)?.intValue, 160)
        XCTAssertEqual((snapMeta["height"] as? NSNumber)?.intValue, 120)
        XCTAssertNotNil(snapRes.content.first(where: { $0.type == "image" })?.data)
        XCTAssertTrue(FileManager.default.fileExists(atPath: snapOut.path))

        let plotRes = try parseJSON(await ctrl.callTool(name: "open_view_plot", arguments: [
            "id": "gz_plot",
            "title": "GZ Curve",
            "x_label": "Heel (deg)",
            "y_label": "GZ (m)",
            "series": [
                ["name": "GZ", "kind": "line", "x": [0.0, 10.0, 20.0], "y": [0.0, 0.12, 0.21]],
            ],
            "focus": false,
        ]))
        XCTAssertEqual(plotRes["id"] as? String, "gz_plot")
        XCTAssertEqual((plotRes["seriesCount"] as? NSNumber)?.intValue, 1)

        let list1 = try parseJSON(await ctrl.callTool(name: "list_views", arguments: [:]))
        XCTAssertEqual((list1["views"] as? [Any])?.count, 2)

        let closedOne = try parseJSON(await ctrl.callTool(name: "close_view", arguments: ["id": "hull_mesh"]))
        XCTAssertEqual(closedOne["closed"] as? Bool, true)

        let closedAll = try parseJSON(await ctrl.callTool(name: "close_all_views", arguments: [:]))
        XCTAssertEqual((closedAll["closed"] as? NSNumber)?.intValue, 1)
    }

    func testLoadSdfBrickAcceptsPathAndBasePath() async throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let base = dir.appendingPathComponent("box_sdf")
        let meta: [String: Any] = [
            "formatVersion": 2,
            "dims": [8, 8, 8],
            "origin": [-1.0, 0.0, -1.0],
            "spacing": [0.25, 0.25, 0.25],
            "blockSize": 8,
            "blockDims": [1, 1, 1],
            "symAxis": 1,
            "symValue": 0.0,
            "band": 0.5,
            "coarse": [
                "dims": [4, 4, 4],
                "origin": [-1.5, 0.0, -1.5],
                "spacing": [1.0, 1.0, 1.0],
            ],
        ]
        let metaData = try JSONSerialization.data(withJSONObject: meta)
        try metaData.write(to: URL(fileURLWithPath: base.path + ".json"))
        var pool = [Float](repeating: 0.1, count: 1000)
        try Data(bytes: &pool, count: pool.count * 4).write(to: URL(fileURLWithPath: base.path + ".pool.bin"))
        var slots: [Int32] = [0]
        try Data(bytes: &slots, count: 4).write(to: URL(fileURLWithPath: base.path + ".blocks.bin"))
        var coarse = [Float](repeating: 0.5, count: 64)
        try Data(bytes: &coarse, count: coarse.count * 4).write(to: URL(fileURLWithPath: base.path + ".coarse.bin"))

        let ctrl = try StageController(config: StageConfig(
            allowRoots: [dir.path],
            autoDiscoverBundledPlugins: false,
            cacheDir: dir.appendingPathComponent("cache"),
            guiEnabled: false
        ))

        // `lamx view sdf` passes `"path"` pointing at `<stem>.json`
        let resPath = try parseJSON(await ctrl.callTool(name: "load_sdf_brick", arguments: [
            "path": base.path + ".json",
        ]))
        let bufsPath = try XCTUnwrap(resPath["buffers"] as? [String: String])
        XCTAssertNotNil(bufsPath["pool"])
        XCTAssertNotNil(bufsPath["slots"])
        XCTAssertNotNil(bufsPath["coarse"])

        // Also accept legacy `"base_path"` without `.json`
        let resBase = try parseJSON(await ctrl.callTool(name: "load_sdf_brick", arguments: [
            "base_path": base.path,
        ]))
        let bufsBase = try XCTUnwrap(resBase["buffers"] as? [String: String])
        XCTAssertNotNil(bufsBase["pool"])
    }

    func testUnixSocketServerAndSessionRegistry() async throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let sockPath = "/tmp/lam-stage-test-\(UUID().uuidString.prefix(8)).sock"
        defer { Darwin.unlink(sockPath) }

        let ctrl = try StageController(config: StageConfig(
            allowRoots: [dir.path],
            autoDiscoverBundledPlugins: false,
            cacheDir: dir.appendingPathComponent("cache"),
            socketPath: sockPath,
            guiEnabled: false
        ))
        let server = StageSocketServer(socketPath: sockPath, controller: ctrl, sessionCode: "ABC-123")
        try server.start()
        defer { server.stop() }

        let sessionsDir = dir.appendingPathComponent("sessions", isDirectory: true)
        let reg = try StageSessionRegistry.register(code: "abc123", socketPath: sockPath, sessionsDir: sessionsDir)
        XCTAssertEqual(reg.code, "ABC-123")
        XCTAssertEqual(StageSessionRegistry.lookup(code: "abc-123", sessionsDir: sessionsDir)?.socketPath, sockPath)

        let client = StageSocketClient(socketPath: sockPath)
        XCTAssertTrue(client.isReachable())
        let resp = try client.callTool(name: "stage_info", arguments: [:])
        XCTAssertEqual(resp["isError"] as? Bool, false)

        let unknown = try client.callTool(name: "run_kernel", arguments: [:])
        XCTAssertEqual(unknown["isError"] as? Bool, true)

        StageSessionRegistry.unregister(code: "ABC-123", sessionsDir: sessionsDir)
        XCTAssertNil(StageSessionRegistry.lookup(code: "ABC-123", sessionsDir: sessionsDir))
    }
}
