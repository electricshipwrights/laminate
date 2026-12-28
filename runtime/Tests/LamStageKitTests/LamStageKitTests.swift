import AVFoundation
import AppKit
import CryptoKit
import Foundation
import LamCore
@testable import LamStageKit
import Metal
import XCTest

final class LamStageKitTests: XCTestCase {
    private func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("lam_stage_test_\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    func testNpyRoundTripAndBufferStats() async throws {
        let tmp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: tmp) }

        let controller = try StageController(config: StageConfig(allowRoots: [tmp.path]))

        // Write a 2x4 float32 .npy file
        let vals: [Float] = [1, 2, 3, 4, 10, 20, 30, 40]
        let rawBytes = vals.withUnsafeBytes { Data($0) }
        let npyData = try StageNpy.encode(bytes: rawBytes, dtype: "f32", shape: [2, 4])
        let inPath = tmp.appendingPathComponent("field.npy").path
        try npyData.write(to: URL(fileURLWithPath: inPath))

        let loadRes = await controller.callTool(name: "load_file", arguments: ["path": inPath])
        XCTAssertFalse(loadRes.isError, loadRes.content.first?.text ?? "")
        let loadObj = try parseJSONText(loadRes)
        let bufID = try XCTUnwrap(loadObj["id"] as? String)
        XCTAssertEqual(loadObj["dtype"] as? String, "f32")
        XCTAssertEqual(loadObj["length"] as? Int, 8)
        XCTAssertEqual(loadObj["shape"] as? [Int], [2, 4])

        // Buffer stats
        let statsRes = await controller.callTool(name: "buffer_stats", arguments: ["id": bufID])
        XCTAssertFalse(statsRes.isError)
        let stats = try parseJSONText(statsRes)
        XCTAssertEqual(stats["min"] as? Double ?? -1, 1.0, accuracy: 1e-5)
        XCTAssertEqual(stats["max"] as? Double ?? -1, 40.0, accuracy: 1e-5)
        XCTAssertEqual(stats["nanCount"] as? Int, 0)

        // Save back as .npy and verify identical payload
        let outPath = tmp.appendingPathComponent("saved.npy").path
        let saveRes = await controller.callTool(name: "save_buffer", arguments: [
            "id": bufID,
            "path": outPath,
            "shape": [2, 4],
        ])
        XCTAssertFalse(saveRes.isError)
        let savedData = try Data(contentsOf: URL(fileURLWithPath: outPath))
        let parsedHdr = try StageNpy.parseHeader(savedData)
        XCTAssertEqual(parsedHdr.dtype, "f32")
        XCTAssertEqual(parsedHdr.shape, [2, 4])
        let roundTrippedPayload = savedData.subdata(in: parsedHdr.dataOffset..<(parsedHdr.dataOffset + rawBytes.count))
        XCTAssertEqual(roundTrippedPayload, rawBytes)

        // Fortran-ordered .npy (even without spaces) is rejected
        var fHeader = "{'descr': '<f4', 'fortran_order':True, 'shape': (2, 4), }\n"
        while (10 + fHeader.utf8.count) % 64 != 0 { fHeader.insert(" ", at: fHeader.index(before: fHeader.endIndex)) }
        var fortranNpy = Data([0x93, 0x4E, 0x55, 0x4D, 0x50, 0x59, 1, 0])
        var fhLen = UInt16(fHeader.utf8.count).littleEndian
        withUnsafeBytes(of: &fhLen) { fortranNpy.append(contentsOf: $0) }
        fortranNpy.append(Data(fHeader.utf8))
        fortranNpy.append(rawBytes)
        XCTAssertThrowsError(try StageNpy.parseHeader(fortranNpy))

        // Unauthorized path outside approved roots is rejected
        let badRes = await controller.callTool(name: "load_file", arguments: [
            "path": "/etc/hosts",
            "dtype": "u8",
        ])
        XCTAssertTrue(badRes.isError)
    }

    func testLiveMslShaderInjectionDiagnosticsAndSnapshot() async throws {
        let tmp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: tmp) }

        let controller = try StageController(config: StageConfig(allowRoots: [tmp.path]))

        // Allocate a 4-float color buffer bound to [[buffer(1)]]
        let allocRes = await controller.callTool(name: "alloc_buffer", arguments: ["dtype": "f32", "length": 4])
        let bufID = try XCTUnwrap(try parseJSONText(allocRes)["id"] as? String)
        let writeRes = await controller.callTool(name: "write_buffer", arguments: [
            "id": bufID,
            "values": [0.2, 0.7, 0.95, 1.0],
        ])
        XCTAssertFalse(writeRes.isError)

        // Inject a live MSL compute shader using auto-prepended LamPaneFrame + lam_viridis + buffer(1) + uniform buffer(2)
        let shaderSrc = """
        kernel void shade(
            constant LamPaneFrame& frame [[buffer(0)]],
            device const float* tint     [[buffer(1)]],
            constant float* u            [[buffer(2)]],
            texture2d<float, access::write> outTex [[texture(0)]],
            uint2 gid [[thread_position_in_grid]]
        ) {
            if (gid.x >= frame.dims.x || gid.y >= frame.dims.y) return;
            float3 rd = lam_ray_dir(frame, gid);
            float t = clamp(0.5f + 0.5f * rd.z, 0.0f, 1.0f);
            float3 col = mix(lam_viridis(t), float3(tint[0], tint[1], tint[2]), clamp(u[0], 0.0f, 1.0f));
            outTex.write(float4(col, 1.0f), gid);
        }
        """

        let injRes = await controller.callTool(name: "open_view_shader", arguments: [
            "id": "field_main",
            "title": "Live MSL Field",
            "msl": shaderSrc,
            "buffers": [bufID],
            "uniforms": [0.35],
            "hud": [
                "title": "Live MSL Field",
                "subtitle": "viridis + custom tint",
                "metrics": ["Re = 1.2e6", "Fn = 0.35"],
                "colorbar": ["label": "eta (m)", "min": -0.2, "max": 0.2, "colormap": "viridis"],
            ],
        ])
        XCTAssertFalse(injRes.isError, injRes.content.first?.text ?? "")
        let injObj = try parseJSONText(injRes)
        XCTAssertEqual(injObj["id"] as? String, "field_main")
        XCTAssertEqual(injObj["created"] as? Bool, true)
        XCTAssertEqual(injObj["entry"] as? String, "shade")
        XCTAssertEqual(injObj["bundle"] as? String, "field_main")
        let shaderLampDir = try XCTUnwrap(injObj["pluginDir"] as? String)
        XCTAssertTrue(shaderLampDir.hasSuffix(".lamp"))
        XCTAssertTrue(FileManager.default.fileExists(atPath: shaderLampDir + "/manifest.json"))
        XCTAssertTrue(FileManager.default.fileExists(atPath: shaderLampDir + "/kernels.metal"))
        XCTAssertTrue(controller.listLoadedLamps().contains { $0.name == "field_main" && $0.kind == "msl_shader" })

        // Injecting an invalid shader returns Metal compiler diagnostics without clobbering existing view or spawning a broken view
        let badShaderRes = await controller.callTool(name: "open_view_shader", arguments: [
            "id": "field_main",
            "msl": "kernel void shade(uint2 gid [[thread_position_in_grid]]) { THIS_IS_NOT_VALID_MSL; }",
        ])
        XCTAssertTrue(badShaderRes.isError)
        XCTAssertTrue((badShaderRes.content.first?.text ?? "").contains("Metal shader compile failed"))

        let badNewRes = await controller.callTool(name: "open_view_shader", arguments: [
            "id": "never_created",
            "msl": "kernel void shade(uint2 gid [[thread_position_in_grid]]) { BROKEN; }",
        ])
        XCTAssertTrue(badNewRes.isError)
        XCTAssertEqual(controller.views.listSummaries().map(\.id), ["field_main"])

        // Snapshot view "field_main" -> returns both JSON metadata text and PNG image block + saves PNG
        let pngPath = tmp.appendingPathComponent("field_main.png").path
        let snapRes = await controller.callTool(name: "snapshot", arguments: [
            "id": "field_main",
            "width": 256,
            "height": 192,
            "ssaa": 2,
            "out_path": pngPath,
        ])
        XCTAssertFalse(snapRes.isError, snapRes.content.first?.text ?? "")
        XCTAssertEqual(snapRes.content.count, 2)
        XCTAssertEqual(snapRes.content[1].type, "image")
        XCTAssertEqual(snapRes.content[1].mimeType, "image/png")
        let pngBytes = try XCTUnwrap(Data(base64Encoded: try XCTUnwrap(snapRes.content[1].data)))
        XCTAssertEqual(Array(pngBytes.prefix(8)), [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])
        XCTAssertTrue(FileManager.default.fileExists(atPath: pngPath))
    }

    func testMultiWindowLifecycleUpsertAndDistinctSnapshots() async throws {
        let controller = try StageController(config: StageConfig())

        let solidMsl = """
        kernel void shade(
            constant LamPaneFrame& frame [[buffer(0)]],
            constant float* u            [[buffer(1)]],
            texture2d<float, access::write> outTex [[texture(0)]],
            uint2 gid [[thread_position_in_grid]]
        ) {
            if (gid.x >= frame.dims.x || gid.y >= frame.dims.y) return;
            outTex.write(float4(u[0], u[1], u[2], 1.0f), gid);
        }
        """

        // Open two independent views: red_view and green_view
        let r0 = await controller.callTool(name: "open_view_shader", arguments: [
            "id": "red_view", "title": "Red", "msl": solidMsl, "uniforms": [1.0, 0.0, 0.0], "tone_map": "none",
        ])
        let r1 = await controller.callTool(name: "open_view_shader", arguments: [
            "id": "green_view", "title": "Green", "msl": solidMsl, "uniforms": [0.0, 1.0, 0.0], "tone_map": "none",
        ])
        XCTAssertFalse(r0.isError)
        XCTAssertFalse(r1.isError)
        XCTAssertEqual(controller.views.listSummaries().map(\.id), ["red_view", "green_view"])

        // Snapshot both views independently and confirm distinct pixels (sample bottom-right outside top-left HUD pill)
        let snapRed = await controller.callTool(name: "snapshot", arguments: ["id": "red_view", "width": 240, "height": 180, "ssaa": 1])
        let snapGreen = await controller.callTool(name: "snapshot", arguments: ["id": "green_view", "width": 240, "height": 180, "ssaa": 1])
        XCTAssertFalse(snapRed.isError)
        XCTAssertFalse(snapGreen.isError)

        let redRep = try XCTUnwrap(NSBitmapImageRep(data: try XCTUnwrap(Data(base64Encoded: try XCTUnwrap(snapRed.content[1].data)))))
        let greenRep = try XCTUnwrap(NSBitmapImageRep(data: try XCTUnwrap(Data(base64Encoded: try XCTUnwrap(snapGreen.content[1].data)))))
        let redCol = try XCTUnwrap(redRep.colorAt(x: 180, y: 140))
        let greenCol = try XCTUnwrap(greenRep.colorAt(x: 180, y: 140))
        XCTAssertGreaterThan(redCol.redComponent, 0.8)
        XCTAssertLessThan(redCol.greenComponent, 0.2)
        XCTAssertGreaterThan(greenCol.greenComponent, 0.8)
        XCTAssertLessThan(greenCol.redComponent, 0.2)

        // Upsert red_view to blue in place (created == false, still 2 open views)
        let rUp = await controller.callTool(name: "open_view_shader", arguments: [
            "id": "red_view", "msl": solidMsl, "uniforms": [0.0, 0.0, 1.0], "tone_map": "none",
        ])
        XCTAssertFalse(rUp.isError)
        XCTAssertEqual(try parseJSONText(rUp)["created"] as? Bool, false)
        XCTAssertEqual(controller.views.listSummaries().count, 2)

        let snapBlue = await controller.callTool(name: "snapshot", arguments: ["id": "red_view", "width": 240, "height": 180, "ssaa": 1])
        let blueRep = try XCTUnwrap(NSBitmapImageRep(data: try XCTUnwrap(Data(base64Encoded: try XCTUnwrap(snapBlue.content[1].data)))))
        let blueCol = try XCTUnwrap(blueRep.colorAt(x: 180, y: 140))
        XCTAssertGreaterThan(blueCol.blueComponent, 0.8)
        XCTAssertLessThan(blueCol.redComponent, 0.2)

        // Close one view, then close all views
        let closeOne = await controller.callTool(name: "close_view", arguments: ["id": "red_view"])
        XCTAssertFalse(closeOne.isError)
        XCTAssertEqual(controller.views.listSummaries().map(\.id), ["green_view"])

        let closeAll = await controller.callTool(name: "close_all_views", arguments: [:])
        XCTAssertFalse(closeAll.isError)
        XCTAssertEqual(try parseJSONText(closeAll)["closed"] as? Int, 1)
        XCTAssertTrue(controller.views.listSummaries().isEmpty)
    }

    func testMcpJsonRpcAndUnixSocketRoundTrip() async throws {
        let tmp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: tmp) }

        let controller = try StageController(config: StageConfig(allowRoots: [tmp.path]))
        let sockPath = "/tmp/lam_stage_\(UUID().uuidString.prefix(8)).sock"
        let server = StageSocketServer(socketPath: sockPath, controller: controller)
        try server.start()
        defer { server.stop() }

        let client = StageSocketClient(socketPath: sockPath)
        XCTAssertTrue(client.isReachable())

        let mcp = StageMCPServer(backend: SocketStageBackend(client: client))

        // 1. initialize
        let initReply = await mcp.handleMessage([
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": ["protocolVersion": "2024-11-05"],
        ])
        let initResult = try XCTUnwrap(initReply?["result"] as? [String: Any])
        let serverInfo = try XCTUnwrap(initResult["serverInfo"] as? [String: Any])
        XCTAssertEqual(serverInfo["name"] as? String, "lam-stage")

        // 2. tools/list
        let listReply = await mcp.handleMessage(["jsonrpc": "2.0", "id": 2, "method": "tools/list"])
        let tools = try XCTUnwrap((listReply?["result"] as? [String: Any])?["tools"] as? [[String: Any]])
        let toolNames = Set(tools.compactMap { $0["name"] as? String })
        XCTAssertTrue(toolNames.contains("connect_stage"))
        XCTAssertTrue(toolNames.contains("open_view_shader"))
        XCTAssertTrue(toolNames.contains("open_view_kernel"))
        XCTAssertTrue(toolNames.contains("list_views"))
        XCTAssertTrue(toolNames.contains("tile_views"))
        XCTAssertTrue(toolNames.contains("close_view"))
        XCTAssertTrue(toolNames.contains("close_all_views"))
        XCTAssertTrue(toolNames.contains("load_sdf_brick"))
        XCTAssertTrue(toolNames.contains("snapshot"))

        // 3. tools/call over Unix socket: open a view, list views, tile views, close view
        let openReply = await mcp.handleMessage([
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": [
                "name": "open_view_shader",
                "arguments": [
                    "id": "sock_view",
                    "title": "Socket View",
                    "msl": """
                    kernel void shade(constant LamPaneFrame& frame [[buffer(0)]], texture2d<float, access::write> outTex [[texture(0)]], uint2 gid [[thread_position_in_grid]]) {
                        if (gid.x >= frame.dims.x || gid.y >= frame.dims.y) return;
                        outTex.write(float4(0.1f, 0.5f, 0.9f, 1.0f), gid);
                    }
                    """,
                ],
            ],
        ])
        let openResult = try XCTUnwrap(openReply?["result"] as? [String: Any])
        XCTAssertEqual(openResult["isError"] as? Bool, false)
        XCTAssertEqual(controller.views.listSummaries().map(\.id), ["sock_view"])

        let tileReply = await mcp.handleMessage([
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": ["name": "tile_views", "arguments": [:]],
        ])
        let tileResult = try XCTUnwrap(tileReply?["result"] as? [String: Any])
        XCTAssertEqual(tileResult["isError"] as? Bool, false)

        let closeReply = await mcp.handleMessage([
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": ["name": "close_view", "arguments": ["id": "sock_view"]],
        ])
        let closeResult = try XCTUnwrap(closeReply?["result"] as? [String: Any])
        XCTAssertEqual(closeResult["isError"] as? Bool, false)
        XCTAssertTrue(controller.views.listSummaries().isEmpty)
    }

    func testDynamicMcpInstructionsAndLamDiscovery() async throws {
        let tmp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: tmp) }

        let controller = try StageController(config: StageConfig(
            allowRoots: [tmp.path],
            extraContext: "Focus on Hummingbird catamaran resistance optimization."
        ))
        let mcp = StageMCPServer(backend: InProcessStageBackend(controller: controller))
        let initReply = await mcp.handleMessage([
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": ["protocolVersion": "2024-11-05"],
        ])
        let initResult = try XCTUnwrap(initReply?["result"] as? [String: Any])
        let instructions = try XCTUnwrap(initResult["instructions"] as? String)
        XCTAssertTrue(instructions.contains("Focus on Hummingbird catamaran resistance optimization."))
        XCTAssertTrue(instructions.contains("Live Stage Environment"))
        if let lamBin = controller.envInfo.lamBinary {
            XCTAssertTrue(instructions.contains(lamBin))
            XCTAssertTrue(FileManager.default.isExecutableFile(atPath: lamBin))
        }
    }

    func testLoadSdfBrickFormatV2() async throws {
        let tmp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: tmp) }

        let base = tmp.appendingPathComponent("mini_hull").path
        let meta: [String: Any] = [
            "formatVersion": 2,
            "dims": [16, 8, 8],
            "origin": [-1.0, 0.0, -0.2],
            "spacing": [0.1, 0.1, 0.1],
            "symAxis": 1,
            "symValue": 0.0,
            "band": 0.25,
            "blockSize": 8,
            "blockDims": [2, 1, 1],
            "activeBlockCount": 1,
            "epsSdf": 0.17,
            "coarse": [
                "dims": [8, 4, 4],
                "origin": [-1.1, 0.0, -0.3],
                "spacing": [0.2, 0.2, 0.2],
            ],
            "reference": [
                "name": "mini_hull",
                "L_m": 1.5,
                "spacing_m": 0.8,
            ],
        ]
        try JSONSerialization.data(withJSONObject: meta).write(to: URL(fileURLWithPath: base + ".json"))
        var pool = [Float](repeating: 0.1, count: 1000)
        var slots = [Int32](repeating: 0, count: 2)
        var coarse = [Float](repeating: 0.2, count: 10 * 6 * 6)
        try Data(bytes: &pool, count: pool.count * 4).write(to: URL(fileURLWithPath: base + ".pool.bin"))
        try Data(bytes: &slots, count: slots.count * 4).write(to: URL(fileURLWithPath: base + ".blocks.bin"))
        try Data(bytes: &coarse, count: coarse.count * 4).write(to: URL(fileURLWithPath: base + ".coarse.bin"))

        let controller = try StageController(config: StageConfig(allowRoots: [tmp.path]))
        let res = await controller.callTool(name: "load_sdf_brick", arguments: ["base_path": base])
        XCTAssertFalse(res.isError, res.content.first?.text ?? "")
        let obj = try parseJSONText(res)
        XCTAssertEqual(obj["name"] as? String, "mini_hull")
        XCTAssertEqual(obj["defaultDemihullOffset"] as? Double ?? -1, 0.4, accuracy: 1e-6)
        let bufs = try XCTUnwrap(obj["buffers"] as? [String: String])
        XCTAssertNotNil(bufs["pool"])
        XCTAssertNotNil(bufs["slots"])
        XCTAssertNotNil(bufs["coarse"])

        // Once the brick is opened in the Hub, its bare name is enough for load_sdf_brick
        let opened = try controller.openUserFile(base + ".json")
        XCTAssertEqual(opened.kind, "sdf_brick")
        let byName = await controller.callTool(name: "load_sdf_brick", arguments: ["base_path": "mini_hull"])
        XCTAssertFalse(byName.isError, byName.content.first?.text ?? "")
        XCTAssertEqual(try parseJSONText(byName)["name"] as? String, "mini_hull")
    }

    func testOpenedFilesResolveByNameOrIdAndFailedPathsPointBackAtThem() async throws {
        let tmp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: tmp) }

        // Keep these outside /tmp and NSTemporaryDirectory() so StageConfig's default temp roots don't cover them
        let cacheBase = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".cache", isDirectory: true)
        let openedDir = cacheBase.appendingPathComponent("lam_stage_opened_\(UUID().uuidString.prefix(8))", isDirectory: true)
        let elsewhereDir = cacheBase.appendingPathComponent("lam_stage_elsewhere_\(UUID().uuidString.prefix(8))", isDirectory: true)
        try FileManager.default.createDirectory(at: openedDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: elsewhereDir, withIntermediateDirectories: true)
        defer {
            try? FileManager.default.removeItem(at: openedDir)
            try? FileManager.default.removeItem(at: elsewhereDir)
        }

        let stlSrc = """
        solid prism
          facet normal 0 0 1
            outer loop
              vertex -1 -1 0
              vertex  1 -1 0
              vertex  0  1 0.5
            endloop
          endfacet
        endsolid prism
        """
        let stlPath = openedDir.appendingPathComponent("prism.stl").path
        try stlSrc.write(to: URL(fileURLWithPath: stlPath), atomically: true, encoding: .utf8)
        // A different file with the same name that the user did NOT open
        let decoyStlPath = elsewhereDir.appendingPathComponent("prism.stl").path
        try stlSrc.write(to: URL(fileURLWithPath: decoyStlPath), atomically: true, encoding: .utf8)

        var samples: [Float] = [1, 2, 3, 4, 5, 6]
        let npyPath = openedDir.appendingPathComponent("wave.npy").path
        try StageNpy.encode(bytes: Data(bytes: &samples, count: samples.count * 4), dtype: "f32", shape: [2, 3])
            .write(to: URL(fileURLWithPath: npyPath))

        let startDir = tmp.appendingPathComponent("start", isDirectory: true)
        try FileManager.default.createDirectory(at: startDir, withIntermediateDirectories: true)
        let controller = try StageController(config: StageConfig(allowRoots: [startDir.path], cacheDir: tmp))

        // 1. Nothing opened yet: an unapproved path fails and tells the agent to ask the user, not to search
        let beforeOpen = await controller.callTool(name: "load_file", arguments: ["path": npyPath])
        XCTAssertTrue(beforeOpen.isError)
        let beforeText = try XCTUnwrap(beforeOpen.content.first?.text)
        XCTAssertTrue(beforeText.contains("outside approved roots"), beforeText)
        XCTAssertTrue(beforeText.contains("No files are open in the Stage Hub"), beforeText)
        XCTAssertTrue(beforeText.contains("ask the user to open it"), beforeText)

        let openedStl = try controller.openUserFile(stlPath)
        let openedNpy = try controller.openUserFile(npyPath)
        let canonStl = LamBufferTable.canonicalPath(stlPath)

        // 2. An opened file resolves by exact name, by name without extension (case-insensitive), and by id
        let byName = await controller.callTool(name: "open_view_mesh", arguments: ["path": "prism.stl", "id": "by_name"])
        XCTAssertFalse(byName.isError, byName.content.first?.text ?? "")
        XCTAssertEqual(try parseJSONText(byName)["triangleCount"] as? Int, 1)

        let byStem = await controller.callTool(name: "open_view_mesh", arguments: ["path": "PRISM", "id": "by_stem"])
        XCTAssertFalse(byStem.isError, byStem.content.first?.text ?? "")

        let byId = await controller.callTool(name: "load_file", arguments: ["path": openedNpy.id])
        XCTAssertFalse(byId.isError, byId.content.first?.text ?? "")
        let byIdJson = try parseJSONText(byId)
        XCTAssertEqual(byIdJson["dtype"] as? String, "f32")
        XCTAssertEqual(byIdJson["shape"] as? [Int], [2, 3])

        let providers = await controller.callTool(name: "list_file_providers", arguments: ["path": openedStl.id])
        XCTAssertFalse(providers.isError, providers.content.first?.text ?? "")
        XCTAssertEqual(try controller.resolveInputPath("prism.stl"), canonStl)

        // A watch made by name is removed by name; a plain path is still unwatched once it is gone or unapproved
        let watchByName = await controller.callTool(name: "watch_path", arguments: ["path": "prism.stl"])
        XCTAssertFalse(watchByName.isError, watchByName.content.first?.text ?? "")
        let unwatchByName = await controller.callTool(name: "unwatch_path", arguments: ["path": "prism.stl"])
        XCTAssertEqual(try parseJSONText(unwatchByName)["removed"] as? Int, 1)
        let gonePath = startDir.appendingPathComponent("gone.npy").path
        _ = await controller.callTool(name: "watch_path", arguments: ["path": gonePath])
        let unwatchGone = await controller.callTool(name: "unwatch_path", arguments: ["path": gonePath])
        XCTAssertEqual(try parseJSONText(unwatchGone)["removed"] as? Int, 1)
        let unwatchUnapproved = await controller.callTool(name: "unwatch_path", arguments: ["path": decoyStlPath])
        XCTAssertEqual(try parseJSONText(unwatchUnapproved)["removed"] as? Int, 0)

        // 3. A same-named file the user did not open is never substituted; the error points at the opened one
        let decoy = await controller.callTool(name: "open_view_mesh", arguments: ["path": decoyStlPath, "id": "decoy"])
        XCTAssertTrue(decoy.isError)
        let decoyText = try XCTUnwrap(decoy.content.first?.text)
        XCTAssertTrue(decoyText.contains("outside approved roots"), decoyText)
        XCTAssertTrue(decoyText.contains("Did you mean the opened file `prism.stl` (id \(openedStl.id)) at `\(canonStl)`"), decoyText)
        XCTAssertTrue(decoyText.contains("`wave.npy` (id \(openedNpy.id), npy:"), decoyText)
        XCTAssertFalse(controller.views.listSummaries().map(\.id).contains("decoy"))
        // The suggestion is also made when the bad path leaves the extension off
        let noExt = await controller.callTool(name: "load_file", arguments: [
            "path": elsewhereDir.appendingPathComponent("wave").path,
        ])
        XCTAssertTrue(noExt.isError)
        let noExtText = try XCTUnwrap(noExt.content.first?.text)
        XCTAssertTrue(noExtText.contains("Did you mean the opened file `wave.npy` (id \(openedNpy.id))"), noExtText)

        // 4. An approved path with nothing at it also lists the opened files
        let missing = await controller.callTool(name: "load_file", arguments: [
            "path": startDir.appendingPathComponent("nope.npy").path,
        ])
        XCTAssertTrue(missing.isError)
        let missingText = try XCTUnwrap(missing.content.first?.text)
        XCTAssertTrue(missingText.contains("No file at"), missingText)
        XCTAssertTrue(missingText.contains("Files opened in the Stage Hub: "), missingText)

        // 5. An ambiguous bare name is rejected with the candidates; the exact name still works
        let objPath = openedDir.appendingPathComponent("prism.obj").path
        try "v -1 -1 0\nv 1 -1 0\nv 0 1 0\nf 1 2 3\n".write(to: URL(fileURLWithPath: objPath), atomically: true, encoding: .utf8)
        let openedObj = try controller.openUserFile(objPath)
        let ambiguous = await controller.callTool(name: "open_view_mesh", arguments: ["path": "prism", "id": "ambiguous"])
        XCTAssertTrue(ambiguous.isError)
        let ambiguousText = try XCTUnwrap(ambiguous.content.first?.text)
        XCTAssertTrue(ambiguousText.contains("matches 2 files opened in the Stage Hub"), ambiguousText)
        XCTAssertTrue(ambiguousText.contains(openedStl.id) && ambiguousText.contains(openedObj.id), ambiguousText)
        let ambiguousProviders = await controller.callTool(name: "list_file_providers", arguments: ["path": "prism"])
        XCTAssertTrue(ambiguousProviders.isError)
        XCTAssertTrue((ambiguousProviders.content.first?.text ?? "").contains("matches 2 files opened in the Stage Hub"))
        let exact = await controller.callTool(name: "open_view_mesh", arguments: ["path": "prism.obj", "id": "exact"])
        XCTAssertFalse(exact.isError, exact.content.first?.text ?? "")

        // 6. Output paths are never matched against opened files (that would overwrite the user's file)
        XCTAssertThrowsError(try controller.buffers.resolveApprovedPath(decoyStlPath))

        // 7. The instructions and stage_info description send the agent to the opened-file list first
        XCTAssertTrue(StageController.mcpInstructions.contains("look in the session, not on the filesystem"))
        let dynamic = controller.dynamicMcpInstructions()
        let openedLine = try XCTUnwrap(dynamic.range(of: "- Files/models opened in Stage Hub: "))
        let gpuLine = try XCTUnwrap(dynamic.range(of: "- GPU: "))
        XCTAssertLessThan(openedLine.lowerBound, gpuLine.lowerBound)
        XCTAssertTrue(dynamic.contains("id \(openedStl.id)"))
        let stageInfoDef = try XCTUnwrap(StageController.toolDefinitions().first { $0["name"] as? String == "stage_info" })
        let stageInfoDesc = try XCTUnwrap(stageInfoDef["description"] as? String)
        XCTAssertTrue(stageInfoDesc.hasPrefix("Start here whenever the user refers to a file"))
        XCTAssertTrue(stageInfoDesc.contains("`openedFiles`"))

        // An opened `.lamp` bundle outside the approved roots is watched by name and still reloads on change,
        // without the bundle directory itself becoming an approved (writable) path
        let builtLamp = tmp.appendingPathComponent("watched_sh.lamp")
        let msl = "kernel void shade(constant LamPaneFrame& frame [[buffer(0)]], texture2d<float, access::write> outTex [[texture(0)]], uint2 gid [[thread_position_in_grid]]) { if (gid.x >= frame.dims.x || gid.y >= frame.dims.y) return; outTex.write(float4(1,0,0,1), gid); }"
        let built = await controller.callTool(name: "compile_shader", arguments: ["bundle": "watched_sh", "msl": msl, "out_path": builtLamp.path])
        XCTAssertFalse(built.isError, built.content.first?.text ?? "")
        let openedLamp = openedDir.appendingPathComponent("watched_sh.lamp")
        try FileManager.default.copyItem(at: builtLamp, to: openedLamp)
        try controller.openUserFile(openedLamp.path)
        XCTAssertThrowsError(try controller.buffers.resolveApprovedPath(openedLamp.path))
        let watchLamp = await controller.callTool(name: "watch_path", arguments: ["path": "watched_sh.lamp"])
        XCTAssertFalse(watchLamp.isError, watchLamp.content.first?.text ?? "")
        try FileManager.default.setAttributes(
            [.modificationDate: Date(timeIntervalSinceNow: 60)],
            ofItemAtPath: openedLamp.appendingPathComponent("manifest.json").path
        )
        controller.watcher.pollOnce()
        var reload: StageProgressTask?
        for _ in 0..<100 {
            reload = controller.progress.listAll().first { $0.id == "watch_watched_sh.lamp" }
            if let reload, reload.status != "running" { break }
            try await Task.sleep(nanoseconds: 50_000_000)
        }
        XCTAssertEqual(reload?.status, "done", reload?.detail ?? "the watched bundle never reloaded")
        _ = await controller.callTool(name: "unwatch_path", arguments: [:])

        // 8. Closing a file in the Hub removes it from name resolution again
        controller.removeOpenedFile(id: openedNpy.id)
        let afterClose = await controller.callTool(name: "load_file", arguments: ["path": "wave.npy"])
        XCTAssertTrue(afterClose.isError)
    }

    func testSessionCodeRegistryAndConnectStageSwitching() async throws {
        let tmp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: tmp) }
        let sessionsDir = tmp.appendingPathComponent("sessions", isDirectory: true)

        // Start two independent StageSocketServer instances with distinct pairing codes
        let ctrlA = try StageController(config: StageConfig(allowRoots: [tmp.path]))
        let ctrlB = try StageController(config: StageConfig(allowRoots: [tmp.path]))
        let sockA = "/tmp/lam_stage_a_\(UUID().uuidString.prefix(8)).sock"
        let sockB = "/tmp/lam_stage_b_\(UUID().uuidString.prefix(8)).sock"
        let codeA = StageSessionRegistry.generateCode()
        let codeB = StageSessionRegistry.generateCode()

        final class ConnectFlag: @unchecked Sendable {
            private let lock = NSLock()
            private var _labels: [String] = []
            func record(_ s: String) { lock.lock(); _labels.append(s); lock.unlock() }
            var labels: [String] { lock.lock(); defer { lock.unlock() }; return _labels }
        }
        let flagA = ConnectFlag()
        let srvA = StageSocketServer(socketPath: sockA, controller: ctrlA, sessionCode: codeA)
        srvA.onClientConnected = { flagA.record($0 ?? "anon") }
        let srvB = StageSocketServer(socketPath: sockB, controller: ctrlB, sessionCode: codeB)
        try srvA.start()
        try srvB.start()
        defer {
            StageSessionRegistry.unregister(code: codeA, sessionsDir: sessionsDir)
            StageSessionRegistry.unregister(code: codeB, sessionsDir: sessionsDir)
            srvA.stop()
            srvB.stop()
        }

        _ = try StageSessionRegistry.register(code: codeA, socketPath: sockA, cwd: "/tmp/projA", sessionsDir: sessionsDir)
        _ = try StageSessionRegistry.register(code: codeB, socketPath: sockB, cwd: "/tmp/projB", sessionsDir: sessionsDir)
        XCTAssertEqual(StageSessionRegistry.listActive(sessionsDir: sessionsDir).count, 2)

        // Create MCP server starting on an unconnected socket, then pair to Stage A via lowercase/un-dashed code
        let backend = SocketStageBackend(
            client: StageSocketClient(socketPath: "/tmp/lam_stage_unused.sock"),
            autoLaunchArgs: nil,
            sessionsDir: sessionsDir
        )
        let mcp = StageMCPServer(backend: backend)
        _ = await mcp.handleMessage([
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": ["protocolVersion": "2024-11-05", "clientInfo": ["name": "claude-code"]],
        ])

        let unDashedA = codeA.replacingOccurrences(of: "-", with: "").lowercased()
        let connA = await mcp.handleMessage([
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": ["name": "connect_stage", "arguments": ["code": unDashedA]],
        ])
        let connARes = try XCTUnwrap(connA?["result"] as? [String: Any])
        XCTAssertEqual(connARes["isError"] as? Bool, false)
        XCTAssertTrue(flagA.labels.contains("claude-code"))

        // Open a view on Stage A
        _ = await mcp.handleMessage([
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": [
                "name": "open_view_shader",
                "arguments": [
                    "id": "only_on_a",
                    "msl": "kernel void shade(constant LamPaneFrame& frame [[buffer(0)]], texture2d<float, access::write> outTex [[texture(0)]], uint2 gid [[thread_position_in_grid]]) { if (gid.x >= frame.dims.x || gid.y >= frame.dims.y) return; outTex.write(float4(1,0,0,1), gid); }",
                ],
            ],
        ])
        XCTAssertEqual(ctrlA.views.listSummaries().map(\.id), ["only_on_a"])
        XCTAssertTrue(ctrlB.views.listSummaries().isEmpty)

        // Switch live to Stage B via connect_stage(codeB)
        let connB = await mcp.handleMessage([
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": ["name": "connect_stage", "arguments": ["code": codeB]],
        ])
        let connBRes = try XCTUnwrap(connB?["result"] as? [String: Any])
        XCTAssertEqual(connBRes["isError"] as? Bool, false)

        let listB = await mcp.handleMessage([
            "jsonrpc": "2.0", "id": 5, "method": "tools/call",
            "params": ["name": "list_views", "arguments": [:]],
        ])
        let listBRes = try XCTUnwrap(listB?["result"] as? [String: Any])
        let listBContent = try XCTUnwrap((listBRes["content"] as? [[String: Any]])?.first?["text"] as? String)
        XCTAssertTrue(listBContent.contains("\"views\":[]"))

        // Bogus pairing code returns error listing active codes
        let badConn = await mcp.handleMessage([
            "jsonrpc": "2.0", "id": 6, "method": "tools/call",
            "params": ["name": "connect_stage", "arguments": ["code": "ZZZ-999"]],
        ])
        let badRes = try XCTUnwrap(badConn?["result"] as? [String: Any])
        XCTAssertEqual(badRes["isError"] as? Bool, true)
        let badText = try XCTUnwrap((badRes["content"] as? [[String: Any]])?.first?["text"] as? String)
        XCTAssertTrue(badText.contains(codeA) || badText.contains(codeB))
    }

    func testProjectRootsAndStlObjModelOpening() async throws {
        let tmp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: tmp) }

        let projDir = tmp.appendingPathComponent("my_hull_project", isDirectory: true)
        // Put outsideDir outside /tmp and NSTemporaryDirectory() so StageConfig's default temp roots don't cover it
        let outsideDir = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".cache/lam_stage_outside_\(UUID().uuidString.prefix(8))", isDirectory: true)
        try FileManager.default.createDirectory(at: projDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: outsideDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: outsideDir) }

        // Write an ASCII STL triangle and an OBJ quad + a sibling secret file outside approved roots
        let stlPath = outsideDir.appendingPathComponent("prism.stl").path
        let stlSrc = """
        solid prism
          facet normal 0 0 1
            outer loop
              vertex -1 -1 0
              vertex  1 -1 0
              vertex  0  1 0.5
            endloop
          endfacet
          facet normal 0 1 0
            outer loop
              vertex -1 -1 0
              vertex  0  1 0.5
              vertex  0  0 -1
            endloop
          endfacet
        endsolid prism
        """
        try stlSrc.write(to: URL(fileURLWithPath: stlPath), atomically: true, encoding: .utf8)

        let objPath = projDir.appendingPathComponent("plate.obj").path
        let objSrc = """
        v -1 -1 0
        v  1 -1 0
        v  1  1 0
        v -1  1 0
        f 1 2 3 4
        """
        try objSrc.write(to: URL(fileURLWithPath: objPath), atomically: true, encoding: .utf8)

        let secretPath = outsideDir.appendingPathComponent("secret.bin").path
        try Data([1, 2, 3, 4]).write(to: URL(fileURLWithPath: secretPath))

        // Controller starts without either dir in allowRoots (only explicit empty subdir)
        let startDir = tmp.appendingPathComponent("start", isDirectory: true)
        try FileManager.default.createDirectory(at: startDir, withIntermediateDirectories: true)
        let controller = try StageController(config: StageConfig(allowRoots: [startDir.path]))

        // 1. Adding a project folder grants access and exposes it in stage_info
        controller.addProjectRoot(projDir.path)
        XCTAssertTrue(controller.listUserProjectRoots().contains(LamBufferTable.canonicalPath(projDir.path)))

        // 2. Opening a single .stl file outside approved roots approves ONLY that file, parses triangles,
        //    loads GPU buffers, opens an interactive 3D view, and renders a PNG snapshot!
        let openedStl = try controller.openUserFile(stlPath)
        XCTAssertEqual(openedStl.kind, "model_3d")
        XCTAssertNotNil(openedStl.bufferIDs["positions"])
        XCTAssertNotNil(openedStl.bufferIDs["normals"])
        let stlViewId = try XCTUnwrap(openedStl.viewId)
        XCTAssertTrue(controller.views.listSummaries().map(\.id).contains(stlViewId))

        // Sibling file in outsideDir is STILL rejected!
        let badLoad = await controller.callTool(name: "load_file", arguments: ["path": secretPath, "dtype": "u8"])
        XCTAssertTrue(badLoad.isError)

        // Snapshot of the 3D mesh view succeeds and returns valid PNG bytes
        let snapStl = await controller.callTool(name: "snapshot", arguments: ["id": stlViewId, "width": 200, "height": 150])
        XCTAssertFalse(snapStl.isError, snapStl.content.first?.text ?? "")
        let pngBytes = try XCTUnwrap(Data(base64Encoded: try XCTUnwrap(snapStl.content[1].data)))
        XCTAssertEqual(Array(pngBytes.prefix(8)), [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])

        // 3. Opening .obj via open_view_mesh MCP tool triangulates the quad into 2 triangles
        let objRes = await controller.callTool(name: "open_view_mesh", arguments: ["path": objPath, "id": "obj_plate"])
        XCTAssertFalse(objRes.isError, objRes.content.first?.text ?? "")
        let objJson = try parseJSONText(objRes)
        XCTAssertEqual(objJson["triangleCount"] as? Int, 2)
        XCTAssertEqual(objJson["id"] as? String, "obj_plate")

        // 4. stage_info & MCP instructions advertise both projectRoots and openedFiles
        let infoRes = await controller.callTool(name: "stage_info", arguments: [:])
        let infoJson = try parseJSONText(infoRes)
        let openedList = try XCTUnwrap(infoJson["openedFiles"] as? [[String: Any]])
        XCTAssertEqual(openedList.count, 1)
        XCTAssertTrue(controller.dynamicMcpInstructions().contains("prism.stl"))

        // 5. Removing opened file revokes exact-file approval
        controller.removeOpenedFile(id: openedStl.id)
        XCTAssertTrue(controller.listOpenedFiles().isEmpty)
        XCTAssertThrowsError(try controller.buffers.resolveApprovedPath(stlPath))
    }

    func testCompileShaderLampLoadAndHotReload() async throws {
        let tmp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: tmp) }

        let controller = try StageController(config: StageConfig(allowRoots: [tmp.path], cacheDir: tmp))
        let lampOut = tmp.appendingPathComponent("solid_color.lamp").path

        let redMsl = """
        kernel void shade(
            constant LamPaneFrame& frame [[buffer(0)]],
            texture2d<float, access::write> outTex [[texture(0)]],
            uint2 gid [[thread_position_in_grid]]
        ) {
            if (gid.x >= frame.dims.x || gid.y >= frame.dims.y) return;
            outTex.write(float4(1.0f, 0.0f, 0.0f, 1.0f), gid);
        }
        """

        // Virtualized CI GPUs (Apple Paravirtual device) do not always support MTLBinaryArchive serialization;
        // probe the current device so we verify the archive when supported and the clean source fallback when not.
        let probeArchiveURL = tmp.appendingPathComponent("probe_pso.metallib")
        let supportsBinaryArchive = (try? controller.shaderLamps.engine.writeBinaryArchive(
            source: redMsl, entry: "shade", raw: false, to: probeArchiveURL
        )) != nil
        try? FileManager.default.removeItem(at: probeArchiveURL)

        // 1. Compile shader into an explicit .lamp bundle and load it
        let compRes = await controller.callTool(name: "compile_shader", arguments: [
            "bundle": "solid_color",
            "msl": redMsl,
            "tone_map": "none",
            "out_path": lampOut,
        ])
        XCTAssertFalse(compRes.isError, compRes.content.first?.text ?? "")
        let compObj = try parseJSONText(compRes)
        XCTAssertEqual(compObj["bundle"] as? String, "solid_color")
        XCTAssertEqual(compObj["kind"] as? String, "msl_shader")
        XCTAssertTrue(FileManager.default.fileExists(atPath: lampOut + "/manifest.json"))
        XCTAssertTrue(FileManager.default.fileExists(atPath: lampOut + "/kernels.metal"))
        XCTAssertEqual(FileManager.default.fileExists(atPath: lampOut + "/pso.metallib"), supportsBinaryArchive)
        XCTAssertEqual(compObj["precompiled"] as? Bool, supportsBinaryArchive)
        XCTAssertTrue(controller.listLoadedLamps().contains { $0.name == "solid_color" && $0.isPrecompiled == supportsBinaryArchive })

        // 2. Open view directly from the loaded shader .lamp (no inline msl needed!)
        let openRes = await controller.callTool(name: "open_view_shader", arguments: [
            "id": "v_lamp",
            "bundle": "solid_color",
        ])
        XCTAssertFalse(openRes.isError, openRes.content.first?.text ?? "")

        let snap1 = await controller.callTool(name: "snapshot", arguments: ["id": "v_lamp", "width": 240, "height": 180, "ssaa": 1])
        let rep1 = try XCTUnwrap(NSBitmapImageRep(data: try XCTUnwrap(Data(base64Encoded: try XCTUnwrap(snap1.content[1].data)))))
        let c1 = try XCTUnwrap(rep1.colorAt(x: 180, y: 140))
        XCTAssertGreaterThan(c1.redComponent, 0.8)
        XCTAssertLessThan(c1.greenComponent, 0.2)

        // 3. Edit kernels.metal inside solid_color.lamp to green and hot-reload via load_plugin
        let greenMsl = redMsl.replacingOccurrences(of: "float4(1.0f, 0.0f, 0.0f, 1.0f)", with: "float4(0.0f, 1.0f, 0.0f, 1.0f)")
        try greenMsl.write(toFile: lampOut + "/kernels.metal", atomically: true, encoding: .utf8)

        let reloadRes = await controller.callTool(name: "load_plugin", arguments: ["path": lampOut])
        XCTAssertFalse(reloadRes.isError, reloadRes.content.first?.text ?? "")

        let snap2 = await controller.callTool(name: "snapshot", arguments: ["id": "v_lamp", "width": 240, "height": 180, "ssaa": 1])
        let rep2 = try XCTUnwrap(NSBitmapImageRep(data: try XCTUnwrap(Data(base64Encoded: try XCTUnwrap(snap2.content[1].data)))))
        let c2 = try XCTUnwrap(rep2.colorAt(x: 180, y: 140))
        XCTAssertGreaterThan(c2.greenComponent, 0.8)
        XCTAssertLessThan(c2.redComponent, 0.2)
    }

    func testPhotoAndVideoCaptureStoreAndMp4Encoding() async throws {
        let tmp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: tmp) }

        let controller = try StageController(config: StageConfig(allowRoots: [tmp.path], cacheDir: tmp))

        let animMsl = """
        kernel void shade(
            constant LamPaneFrame& frame [[buffer(0)]],
            texture2d<float, access::write> outTex [[texture(0)]],
            uint2 gid [[thread_position_in_grid]]
        ) {
            if (gid.x >= frame.dims.x || gid.y >= frame.dims.y) return;
            float t = frame.right.w;
            float2 uv = float2(gid) / max(float2(frame.dims.xy), float2(1.0f));
            float3 col = float3(0.5f + 0.5f * sin(t * 6.0f + uv.x * 3.0f), uv.y, 0.4f);
            outTex.write(float4(col, 1.0f), gid);
        }
        """

        let openRes = await controller.callTool(name: "open_view_shader", arguments: [
            "id": "wave_anim",
            "msl": animMsl,
            "animate": true,
            "tone_map": "none",
        ])
        XCTAssertFalse(openRes.isError, openRes.content.first?.text ?? "")

        // 1. Capture a PNG photo into the gallery
        let photoRes = await controller.callTool(name: "capture_photo", arguments: [
            "id": "wave_anim",
            "width": 240,
            "height": 180,
            "ssaa": 1,
        ])
        XCTAssertFalse(photoRes.isError, photoRes.content.first?.text ?? "")
        XCTAssertEqual(photoRes.content.count, 2)
        let photoObj = try parseJSONText(photoRes)
        let photoId = try XCTUnwrap(photoObj["id"] as? String)
        let photoPath = try XCTUnwrap(photoObj["path"] as? String)
        XCTAssertEqual(photoObj["kind"] as? String, "photo")
        XCTAssertTrue(FileManager.default.fileExists(atPath: photoPath))

        // 2. Record a deterministic 0.4s @ 15fps H.264 MP4 video with camera turntable
        let vidRes = await controller.callTool(name: "record_video", arguments: [
            "id": "wave_anim",
            "duration_sec": 0.4,
            "fps": 15,
            "width": 240,
            "height": 180,
            "orbit_turns": 0.25,
        ])
        XCTAssertFalse(vidRes.isError, vidRes.content.first?.text ?? "")
        let vidObj = try parseJSONText(vidRes)
        let vidId = try XCTUnwrap(vidObj["id"] as? String)
        let vidPath = try XCTUnwrap(vidObj["path"] as? String)
        XCTAssertEqual(vidObj["kind"] as? String, "video")
        XCTAssertTrue(vidPath.hasSuffix(".mp4"))
        XCTAssertTrue(FileManager.default.fileExists(atPath: vidPath))
        XCTAssertGreaterThan((vidObj["byteLength"] as? Int) ?? 0, 500)

        // Verify valid H.264 MP4 via AVURLAsset
        let asset = AVURLAsset(url: URL(fileURLWithPath: vidPath))
        let tracks = try await asset.loadTracks(withMediaType: .video)
        XCTAssertEqual(tracks.count, 1)
        let natSize = try await tracks[0].load(.naturalSize)
        XCTAssertEqual(Int(natSize.width), 240)
        XCTAssertEqual(Int(natSize.height), 180)
        let dur = try await asset.load(.duration)
        XCTAssertGreaterThan(dur.seconds, 0.25)

        // 3. list_captures lists both photo and video
        let listRes = await controller.callTool(name: "list_captures", arguments: [:])
        let listObj = try parseJSONText(listRes)
        let caps = try XCTUnwrap(listObj["captures"] as? [[String: Any]])
        XCTAssertEqual(Set(caps.compactMap { $0["id"] as? String }), Set([photoId, vidId]))

        // 4. open_capture dispatches to onOpenCapture callback
        let openedBox = XCTestExpectation(description: "open_capture invokes callback")
        controller.onOpenCapture = { item in
            if item.id == vidId { openedBox.fulfill() }
        }
        let openCapRes = await controller.callTool(name: "open_capture", arguments: ["id": vidId])
        XCTAssertFalse(openCapRes.isError)
        await fulfillment(of: [openedBox], timeout: 2.0)
    }

    func testProgressBarsControlsCameraSyncProbesAndPlayback() async throws {
        let tmp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: tmp) }
        let controller = try StageController(config: StageConfig(allowRoots: [tmp.path], cacheDir: tmp))

        // 1. Progress bars
        let p1 = await controller.callTool(name: "set_progress", arguments: [
            "id": "opt_1", "title": "Optimizing hull", "detail": "iter 5/20", "progress": 0.25, "status": "running",
        ])
        XCTAssertFalse(p1.isError)
        XCTAssertEqual(controller.progress.list().first?.title, "Optimizing hull")
        XCTAssertEqual(controller.progress.list().first?.progress ?? -1, 0.25, accuracy: 1e-6)
        _ = await controller.callTool(name: "set_progress", arguments: ["id": "opt_1", "status": "done", "progress": 1.0])
        let clr = await controller.callTool(name: "clear_progress", arguments: [:])
        XCTAssertEqual(try parseJSONText(clr)["cleared"] as? Int, 1)

        // Open two shader views for controls, camera sync, probes & playback
        let msl = """
        kernel void shade(
            constant LamPaneFrame& frame [[buffer(0)]],
            constant float* u [[buffer(1)]],
            texture2d<float, access::write> outTex [[texture(0)]],
            uint2 gid [[thread_position_in_grid]]
        ) {
            if (gid.x >= frame.dims.x || gid.y >= frame.dims.y) return;
            float r = clamp(u[0], 0.0f, 1.0f);
            float g = clamp(0.5f + 0.5f * sin(frame.right.w), 0.0f, 1.0f);
            outTex.write(float4(r, g, 0.2f, 1.0f), gid);
        }
        """
        _ = await controller.callTool(name: "open_view_shader", arguments: [
            "id": "vA", "msl": msl, "uniforms": [0.2], "animate": true, "tone_map": "none",
        ])
        _ = await controller.callTool(name: "open_view_shader", arguments: [
            "id": "vB", "msl": msl, "uniforms": [0.8], "animate": false, "tone_map": "none",
        ])

        // 2. Declarative controls bound to uniform_index 0
        let ctrlRes = await controller.callTool(name: "set_view_controls", arguments: [
            "id": "vA",
            "controls": [
                ["id": "red_gain", "label": "Red Gain", "kind": "slider", "value": 0.9, "min": 0.0, "max": 1.0, "uniform_index": 0],
            ],
        ])
        XCTAssertFalse(ctrlRes.isError)
        // Simulate user dragging slider to 0.42
        try controller.views.renderer(id: "vA").updateControlValue(controlId: "red_gain", value: 0.42)
        let stateRes = await controller.callTool(name: "get_view_state", arguments: ["id": "vA"])
        let stateObj = try parseJSONText(stateRes)
        let uniforms = try XCTUnwrap(stateObj["uniforms"] as? [Double])
        XCTAssertEqual(uniforms[0], 0.42, accuracy: 1e-4)

        // 3. Camera synchronization across vA and vB
        let linkRes = await controller.callTool(name: "link_cameras", arguments: ["ids": ["vA", "vB"], "group": "pair"])
        XCTAssertFalse(linkRes.isError)
        _ = await controller.callTool(name: "set_view_camera", arguments: ["id": "vA", "azimuth": 1.23, "distance": 7.5])
        let camB = try controller.views.renderer(id: "vB").currentCamera()
        XCTAssertEqual(camB.azimuth, 1.23, accuracy: 1e-4)
        XCTAssertEqual(camB.distance, 7.5, accuracy: 1e-4)
        _ = await controller.callTool(name: "unlink_cameras", arguments: ["id": "vB"])

        // 4. Probes
        let prbRes = await controller.callTool(name: "add_probe", arguments: ["id": "vA", "x": 0.5, "y": 0.5, "label": "center"])
        XCTAssertFalse(prbRes.isError)
        let prbObj = try parseJSONText(prbRes)
        XCTAssertEqual(prbObj["index"] as? Int, 1)
        XCTAssertNotNil(prbObj["rayOrigin"])
        XCTAssertNotNil(prbObj["rayDir"])
        let listP = await controller.callTool(name: "get_probes", arguments: ["id": "vA"])
        XCTAssertEqual((try parseJSONText(listP)["probes"] as? [[String: Any]])?.count, 1)
        _ = await controller.callTool(name: "clear_probes", arguments: ["id": "vA"])
        XCTAssertTrue(try controller.views.renderer(id: "vA").getProbes().isEmpty)

        // 5. Playback timeline & frame stepping
        _ = await controller.callTool(name: "set_view_playback", arguments: ["id": "vA", "playing": false, "time": 1.0, "step_sec": 0.25])
        let stepRes = await controller.callTool(name: "step_view", arguments: ["id": "vA", "steps": 3])
        XCTAssertEqual(try parseJSONText(stepRes)["time"] as? Double ?? -1, 1.75, accuracy: 1e-6)
    }

    func testPlotDiffBenchmarkWatcherAndWorkspaceSaveRestore() async throws {
        let tmp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: tmp) }
        let controller = try StageController(config: StageConfig(allowRoots: [tmp.path], cacheDir: tmp))

        // 1. 2D Plot + streaming append + snapshot + data-coordinate probe
        let plotRes = await controller.callTool(name: "open_view_plot", arguments: [
            "id": "conv_plot",
            "title": "Residual",
            "x_label": "Iteration",
            "y_label": "Loss",
            "log_y": true,
            "series": [
                ["name": "L2", "kind": "line", "x": [1, 2, 3], "y": [1.0, 0.25, 0.05]],
            ],
        ])
        XCTAssertFalse(plotRes.isError, plotRes.content.first?.text ?? "")
        let appRes = await controller.callTool(name: "append_plot_points", arguments: [
            "id": "conv_plot", "series": "L2", "x": [4, 5], "y": [0.01, 0.002],
        ])
        XCTAssertEqual(try parseJSONText(appRes)["totalPoints"] as? Int, 5)
        let plotSnap = await controller.callTool(name: "snapshot", arguments: ["id": "conv_plot", "width": 320, "height": 220])
        XCTAssertFalse(plotSnap.isError)
        let plotProbe = await controller.callTool(name: "add_probe", arguments: ["id": "conv_plot", "x": 0.5, "y": 0.5])
        XCTAssertNotNil(try parseJSONText(plotProbe)["dataXY"])

        // 2. Buffer histogram & GPU diff view with exact stats
        let b1Res = await controller.callTool(name: "alloc_buffer", arguments: ["dtype": "f32", "length": 16])
        let b2Res = await controller.callTool(name: "alloc_buffer", arguments: ["dtype": "f32", "length": 16])
        let b1 = try XCTUnwrap(try parseJSONText(b1Res)["id"] as? String)
        let b2 = try XCTUnwrap(try parseJSONText(b2Res)["id"] as? String)
        _ = await controller.callTool(name: "write_buffer", arguments: ["id": b1, "values": Array(repeating: 1.0, count: 16)])
        _ = await controller.callTool(name: "write_buffer", arguments: ["id": b2, "values": Array(repeating: 1.5, count: 16)])

        let histRes = await controller.callTool(name: "open_view_plot", arguments: ["id": "hist_v", "histogram_buffer": b1, "bins": 8])
        XCTAssertFalse(histRes.isError)

        let diffRes = await controller.callTool(name: "open_view_diff", arguments: [
            "id": "diff_v", "buffer_a": b1, "buffer_b": b2, "buf_width": 4, "buf_height": 4, "mode": "abs_diff",
        ])
        XCTAssertFalse(diffRes.isError, diffRes.content.first?.text ?? "")
        let diffStats = try XCTUnwrap(try parseJSONText(diffRes)["stats"] as? [String: Any])
        XCTAssertEqual(diffStats["linf"] as? Double ?? -1, 0.5, accuracy: 1e-5)
        XCTAssertEqual(diffStats["rmse"] as? Double ?? -1, 0.5, accuracy: 1e-5)
        let diffSnap = await controller.callTool(name: "snapshot", arguments: ["id": "diff_v", "width": 200, "height": 150])
        XCTAssertFalse(diffSnap.isError)
        // Shared normalization must show a vivid non-zero diff between constant 1.0 and 1.5 buffers (not Turbo 0 dark blue)
        let diffRep = try XCTUnwrap(NSBitmapImageRep(data: try XCTUnwrap(Data(base64Encoded: try XCTUnwrap(diffSnap.content[1].data)))))
        let diffCol = try XCTUnwrap(diffRep.colorAt(x: 160, y: 120))
        XCTAssertGreaterThan(diffCol.redComponent, 0.4, "Expected vivid Turbo diff for constant offset B = A + 0.5")

        // 3. Benchmark kernel + Metal vs C99 parity (via compile_lay)
        XCTAssertNotNil(controller.envInfo.lamBinary, "Expected auto-discovered or auto-built lam binary")
        do {
            let laySrc = """
            package test.bench
            kernel def double_it[N](xs: Buf[F64, N], gain: F64): (Buf[F64, N], F64) = {
              val ys = xs.view.map { x => x * gain }.toBuf
              (ys, ys.view.sum)
            }
            """
            let cRes = await controller.callTool(name: "compile_lay", arguments: ["bundle": "bench_mod", "source": laySrc])
            XCTAssertFalse(cRes.isError, cRes.content.first?.text ?? "")
            let xsAlloc = await controller.callTool(name: "alloc_buffer", arguments: ["dtype": "f64", "length": 8])
            let xsId = try XCTUnwrap(try parseJSONText(xsAlloc)["id"] as? String)
            _ = await controller.callTool(name: "write_buffer", arguments: ["id": xsId, "values": [1, 2, 3, 4, 5, 6, 7, 8]])
            let benchRes = await controller.callTool(name: "benchmark_kernel", arguments: [
                "bundle": "bench_mod", "kernel": "double_it", "inputs": ["xs": xsId, "gain": 3.0],
                "warmup": 1, "iters": 4, "check_parity": true,
            ])
            XCTAssertFalse(benchRes.isError, benchRes.content.first?.text ?? "")
            let benchObj = try parseJSONText(benchRes)
            let parity = try XCTUnwrap(benchObj["parity"] as? [String: Any])
            XCTAssertLessThan((parity["maxAbsError"] as? Double) ?? 1.0, 1e-6)
            XCTAssertEqual(parity["allFinite"] as? Bool, true)
        }

        // 4. Watcher + Workspace Save & Restore
        let lampDir = tmp.appendingPathComponent("watch_sh.lamp").path
        let redMsl = "kernel void shade(constant LamPaneFrame& frame [[buffer(0)]], texture2d<float, access::write> outTex [[texture(0)]], uint2 gid [[thread_position_in_grid]]) { if (gid.x >= frame.dims.x || gid.y >= frame.dims.y) return; outTex.write(float4(1,0,0,1), gid); }"
        _ = await controller.callTool(name: "open_view_shader", arguments: ["id": "sh_w", "bundle": "watch_sh", "msl": redMsl, "out_path": lampDir, "tone_map": "none"])
        let wRes = await controller.callTool(name: "watch_path", arguments: ["path": lampDir])
        XCTAssertFalse(wRes.isError)
        XCTAssertEqual(controller.watcher.list().count, 1)

        let wsPath = tmp.appendingPathComponent("session.lamstage.json").path
        let saveWs = await controller.callTool(name: "save_workspace", arguments: ["path": wsPath])
        XCTAssertFalse(saveWs.isError, saveWs.content.first?.text ?? "")
        XCTAssertTrue(FileManager.default.fileExists(atPath: wsPath))

        // Restore into a brand-new StageController
        let controller2 = try StageController(config: StageConfig(allowRoots: [tmp.path], cacheDir: tmp.appendingPathComponent("c2")))
        let loadWs = await controller2.callTool(name: "load_workspace", arguments: ["path": wsPath])
        XCTAssertFalse(loadWs.isError, loadWs.content.first?.text ?? "")
        let restoredIds = Set(controller2.views.listSummaries().map(\.id))
        XCTAssertTrue(restoredIds.contains("conv_plot"))
        XCTAssertTrue(restoredIds.contains("sh_w"))
        XCTAssertTrue(controller2.listLoadedLamps().contains { $0.name == "watch_sh" })
        XCTAssertEqual(controller2.watcher.list().count, 1)
    }

    func testReviewSecurityAndEdgeCases() async throws {
        let tmp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: tmp) }
        let cache = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".cache/lam_stage_sec_\(UUID().uuidString.prefix(8))", isDirectory: true)
        try FileManager.default.createDirectory(at: cache.appendingPathComponent("sessions"), withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: cache) }

        let controller = try StageController(config: StageConfig(allowRoots: [tmp.path], cacheDir: cache))

        // 1. cacheDir/sessions/ must NOT be approved by default StageConfig
        let sessSecret = cache.appendingPathComponent("sessions/ABC-123.json").path
        try Data("{}".utf8).write(to: URL(fileURLWithPath: sessSecret))
        let sessRes = await controller.callTool(name: "load_file", arguments: ["path": sessSecret, "dtype": "u8"])
        XCTAssertTrue(sessRes.isError, "sessions/ inside cacheDir must not be accessible via MCP")

        // 2. load_workspace via MCP must NOT self-expand approved roots or load unapproved paths
        let maliciousWs = tmp.appendingPathComponent("evil.lamstage.json").path
        let evilSnap: [String: Any] = [
            "schemaVersion": 1,
            "savedAt": 0.0,
            "projectRoots": ["/etc", "/"],
            "pluginPaths": ["/etc/fake.lamp"],
            "openedFilePaths": [],
            "views": [],
            "cameraLinks": [:],
            "watches": [["path": "/etc/hosts", "kind": "buffer"]],
        ]
        try JSONSerialization.data(withJSONObject: evilSnap).write(to: URL(fileURLWithPath: maliciousWs))
        let evilRes = await controller.callTool(name: "load_workspace", arguments: ["path": maliciousWs])
        XCTAssertFalse(evilRes.isError, evilRes.content.first?.text ?? "")
        let evilObj = try parseJSONText(evilRes)
        XCTAssertGreaterThan((evilObj["skippedUnapproved"] as? Int) ?? 0, 0)
        XCTAssertTrue(controller.watcher.list().isEmpty)
        let etcRes = await controller.callTool(name: "load_file", arguments: ["path": "/etc/hosts", "dtype": "u8"])
        XCTAssertTrue(etcRes.isError, "load_workspace must not approve /etc")

        // 3. compile_lay rejects path traversal and leading-dash bundle names
        let travRes = await controller.callTool(name: "compile_lay", arguments: ["bundle": "../escape", "source": "package a"])
        XCTAssertTrue(travRes.isError)
        let flagRes = await controller.callTool(name: "compile_lay", arguments: ["bundle": "--out=/tmp/x", "source": "package a"])
        XCTAssertTrue(flagRes.isError)

        // 4. Tiny 16x16 overlay snapshot does not crash CoreGraphics roundedRect
        let tinyMsl = "kernel void shade(constant LamPaneFrame& frame [[buffer(0)]], texture2d<float, access::write> outTex [[texture(0)]], uint2 gid [[thread_position_in_grid]]) { if (gid.x >= frame.dims.x || gid.y >= frame.dims.y) return; outTex.write(float4(0.2,0.4,0.8,1), gid); }"
        _ = await controller.callTool(name: "open_view_shader", arguments: [
            "id": "tiny_v", "msl": tinyMsl, "hud": ["title": "Very Long Title For Tiny Viewport", "metrics": ["a = 1", "b = 2"]],
        ])
        let tinySnap = await controller.callTool(name: "snapshot", arguments: ["id": "tiny_v", "width": 16, "height": 16, "ssaa": 1])
        XCTAssertFalse(tinySnap.isError, tinySnap.content.first?.text ?? "")

        // 5. write_buffer / read_buffer reject negative offsets & overflow; StageToolResult.json handles NaN/Inf safely
        let bufRes = await controller.callTool(name: "alloc_buffer", arguments: ["dtype": "f32", "length": 4])
        let bufId = try XCTUnwrap(try parseJSONText(bufRes)["id"] as? String)
        let negWrite = await controller.callTool(name: "write_buffer", arguments: ["id": bufId, "values": [1.0], "element_offset": -1])
        XCTAssertTrue(negWrite.isError)
        let negRead = await controller.callTool(name: "read_buffer", arguments: ["id": bufId, "element_offset": 0, "count": -2])
        XCTAssertTrue(negRead.isError)

        let nanJson = StageToolResult.json(["ok": true, "bad": Double.nan, "inf": Double.infinity, "nested": [1.0, Double.nan]])
        let parsedNan = try parseJSONText(nanJson)
        XCTAssertEqual(parsedNan["ok"] as? Bool, true)
        XCTAssertTrue(parsedNan["bad"] is NSNull)
        XCTAssertTrue(parsedNan["inf"] is NSNull)

        // 6. OBJ inline comments & case-insensitive ASCII STL parse cleanly
        let objPath = tmp.appendingPathComponent("commented.obj").path
        try """
        v 0 0 0 # origin
        v 1 0 0 # x-axis
        v 0 1 0 # y-axis
        f 1 2 3 # tri
        """.write(toFile: objPath, atomically: true, encoding: .utf8)
        let meshObj = try StageMeshLoader.load(path: objPath, into: controller.buffers)
        XCTAssertEqual(meshObj.triangleCount, 1)

        let stlPath = tmp.appendingPathComponent("upper.stl").path
        try """
        SOLID upper
          FACET NORMAL 0 0 1
            OUTER LOOP
              VERTEX 0 0 0
              VERTEX 1 0 0
              VERTEX 0 1 0
            ENDLOOP
          ENDFACET
        ENDSOLID upper
        """.write(toFile: stlPath, atomically: true, encoding: .utf8)
        let meshStl = try StageMeshLoader.load(path: stlPath, into: controller.buffers)
        XCTAssertEqual(meshStl.triangleCount, 1)
    }

    @MainActor
    func testViewWindowMetalLayerGeometryWithBottomBarToggle() async throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else {
            throw XCTSkip("No Metal device available")
        }
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("lam_layout_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let loader = LamPluginLoader(device: device)
        let buffers = LamBufferTable(device: device, allowRoots: [tmp.path])
        let pipelines = try StageSharedPipelines(device: device)
        let renderer = try StageViewRenderer(
            id: "layout_test",
            device: device,
            commandQueue: queue,
            loader: loader,
            buffers: buffers,
            pipelines: pipelines
        )

        let wc = StageViewWindowController(
            renderer: renderer,
            title: "Layout Test",
            frame: NSRect(x: 100, y: 100, width: 640, height: 480),
            onCameraChanged: { _, _, _ in },
            onClosed: { _ in }
        )
        defer { wc.closeProgrammatically() }
        let root = try XCTUnwrap(wc.window.contentView)

        // Initially hidden bottom bar: metalView fills full root height at y == 0
        root.layoutSubtreeIfNeeded()
        XCTAssertEqual(wc.metalView.frame.origin.y, 0, accuracy: 0.5)
        XCTAssertEqual(wc.metalView.frame.maxY, root.bounds.height, accuracy: 0.5)
        XCTAssertEqual(wc.metalView.metalLayer.frame, wc.metalView.frame)

        // Show controls + playback bar: metalView shifts above bottomBar, metalLayer stays aligned with frame
        renderer.setControls([
            StageControlSpec(id: "amp", label: "Amp", kind: "slider", value: 0.2, minValue: 0, maxValue: 1, step: 0.01, uniformIndex: 0),
            StageControlSpec(id: "mode", label: "Mode", kind: "select", value: 0, options: ["A", "B"], uniformIndex: 1),
            StageControlSpec(id: "flag", label: "Flag", kind: "toggle", value: 1, uniformIndex: 2),
        ])
        renderer.setPlayback(playing: false, showTimeline: true)
        await Task.yield()
        root.layoutSubtreeIfNeeded()
        XCTAssertGreaterThan(wc.metalView.frame.origin.y, 60)
        XCTAssertEqual(wc.metalView.frame.maxY, root.bounds.height, accuracy: 0.5)
        XCTAssertEqual(wc.metalView.metalLayer.frame, wc.metalView.frame)

        // Hide controls + playback bar again: metalView returns to full root height
        renderer.setControls([])
        renderer.setPlayback(playing: false, showTimeline: false)
        await Task.yield()
        root.layoutSubtreeIfNeeded()
        XCTAssertEqual(wc.metalView.frame.origin.y, 0, accuracy: 0.5)
        XCTAssertEqual(wc.metalView.frame.maxY, root.bounds.height, accuracy: 0.5)
        XCTAssertEqual(wc.metalView.metalLayer.frame, wc.metalView.frame)
    }

    private func parseJSONText(_ res: StageToolResult) throws -> [String: Any] {
        let text = try XCTUnwrap(res.content.first?.text)
        let obj = try JSONSerialization.jsonObject(with: Data(text.utf8))
        return try XCTUnwrap(obj as? [String: Any])
    }

    @MainActor
    func testHubWindowStaysAboveDockWithActivityAndProgress() async throws {
        let tmp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: tmp) }
        let controller = try StageController(config: StageConfig(allowRoots: [tmp.path], cacheDir: tmp))

        // Simulate a 1440x900 display with a 70pt bottom Dock (visibleFrame minY = 70, height = 780)
        let visible = NSRect(x: 0, y: 70, width: 1440, height: 780)
        let hub = StageHubWindowController(
            controller: controller,
            sessionCode: "TST-123",
            socketPath: tmp.appendingPathComponent("test.sock").path,
            executablePath: "/usr/local/bin/lam-stage",
            screenVisibleFrame: visible
        )
        defer { hub.window.close() }

        hub.window.layoutIfNeeded()
        XCTAssertGreaterThanOrEqual(hub.window.frame.minY, visible.minY, "Cold-launch Hub window must stay above Dock")
        XCTAssertLessThanOrEqual(hub.window.frame.maxY, visible.maxY, "Cold-launch Hub window must stay below menu bar")
        XCTAssertLessThanOrEqual(hub.window.frame.height, 340, "Horizontal Hub should be low-profile")
        XCTAssertGreaterThanOrEqual(hub.window.frame.width, 1000, "Horizontal Hub should span width comfortably on 1440px screen")
        XCTAssertLessThanOrEqual(hub.window.minSize.width, 720, "Hub minWidth should stay compact")
        if let contentView = hub.window.contentView {
            XCTAssertLessThanOrEqual(contentView.fittingSize.width, 820, "Hub Auto Layout must not force an oversized minimum width")
        }

        // Verify user can resize the Hub cleanly down to 760x220 without Auto Layout forcing a larger width/height
        let savedFrame = hub.window.frame
        hub.window.setFrame(NSRect(x: 20, y: 500, width: 760, height: 220), display: false)
        hub.window.layoutIfNeeded()
        XCTAssertEqual(hub.window.frame.width, 760, accuracy: 1.0, "Hub must resize cleanly down to 760pt width")
        XCTAssertEqual(hub.window.frame.height, 220, accuracy: 1.0, "Hub must resize cleanly down to 220pt height")
        hub.window.setFrame(savedFrame, display: false)
        hub.window.layoutIfNeeded()

        // Verify view tiling places views in the open canvas cleanly below the top-docked horizontal Hub
        let viewArea = StageViewManager.availableAreaForViews(screenFrame: visible, hubFrame: hub.window.frame)
        XCTAssertLessThanOrEqual(viewArea.maxY, hub.window.frame.minY, "Tiled views should lay out cleanly below the horizontal Hub")
        XCTAssertEqual(viewArea.width, visible.width, accuracy: 1.0)

        // Unhide progressCard and populate 5 MCP activity rows + long project root path; Auto Layout must NOT expand width or height!
        let initFrame = hub.window.frame
        controller.addProjectRoot(tmp.path + "/a_very_long_nested_project_directory_name_that_should_truncate_cleanly")
        _ = controller.progress.start(id: "p1", title: "Compiling shader", detail: "Metal MSL", progress: 0.5)
        for i in 0..<5 {
            hub.recordActivity(StageActivityEvent(tool: "open_view_shader", durationMs: Double(10 + i), isError: false, detail: "view_with_a_long_descriptive_name_\(i)"))
        }
        hub.refreshNow(force: true)
        hub.window.layoutIfNeeded()

        XCTAssertGreaterThanOrEqual(hub.window.frame.minY, visible.minY, "Hub window with progress + activity must stay above Dock")
        XCTAssertLessThanOrEqual(hub.window.frame.maxY, visible.maxY, "Hub window with progress + activity must stay below menu bar")
        XCTAssertEqual(hub.window.frame.width, initFrame.width, accuracy: 1.0, "Long labels must truncate instead of expanding Hub width")
        XCTAssertEqual(hub.window.frame.height, initFrame.height, accuracy: 1.0, "Progress/activity must not expand Hub height")

        // Verify Settings window switches across all 4 tabs cleanly without Auto Layout width blowup
        let settings = hub.settingsController
        defer { settings.window.close() }
        for tab in StageSettingsTab.allCases {
            settings.selectTab(tab)
            settings.refresh(force: true)
            settings.window.layoutIfNeeded()
            if let cv = settings.window.contentView {
                XCTAssertLessThanOrEqual(cv.fittingSize.width, 760, "Settings tab \(tab.title) must not expand window width")
            }
        }
    }

    func testRetinaSnapshotNativeResolutionAnd5KProportionalClamp() async throws {
        // 1. Unit-check dimension & overlay scale resolution for 2x, 5K/6K proportional clamp, and single-axis requests
        let r2x = StageViewRenderer.resolveSnapshotDimensions(
            requestedWidth: nil, requestedHeight: nil, drawableWidth: 1640, drawableHeight: 1240, backingScale: 2.0
        )
        XCTAssertEqual(r2x.width, 1640)
        XCTAssertEqual(r2x.height, 1240)
        XCTAssertEqual(r2x.overlayScale, 2.0, accuracy: 1e-6)

        let r5k = StageViewRenderer.resolveSnapshotDimensions(
            requestedWidth: nil, requestedHeight: nil, drawableWidth: 5120, drawableHeight: 2880, backingScale: 2.0
        )
        XCTAssertEqual(r5k.width, 4096)
        XCTAssertEqual(r5k.height, 2304)
        XCTAssertEqual(r5k.overlayScale, 1.6, accuracy: 1e-6)

        let rOneW = StageViewRenderer.resolveSnapshotDimensions(
            requestedWidth: 820, requestedHeight: nil, drawableWidth: 1640, drawableHeight: 1240, backingScale: 2.0
        )
        XCTAssertEqual(rOneW.width, 820)
        XCTAssertEqual(rOneW.height, 620)
        XCTAssertEqual(rOneW.overlayScale, 1.0, accuracy: 1e-6)

        let rOneH = StageViewRenderer.resolveSnapshotDimensions(
            requestedWidth: nil, requestedHeight: 620, drawableWidth: 1640, drawableHeight: 1240, backingScale: 2.0
        )
        XCTAssertEqual(rOneH.width, 820)
        XCTAssertEqual(rOneH.height, 620)
        XCTAssertEqual(rOneH.overlayScale, 1.0, accuracy: 1e-6)

        // 2. End-to-end: after a 2x Retina tick with 640x480 drawable pixels, snapshotPNG(nil, nil) returns 640x480
        let tmp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: tmp) }
        let controller = try StageController(config: StageConfig(allowRoots: [tmp.path], cacheDir: tmp))
        let msl = "kernel void shade(constant LamPaneFrame& frame [[buffer(0)]], texture2d<float, access::write> outTex [[texture(0)]], uint2 gid [[thread_position_in_grid]]) { if (gid.x >= frame.dims.x || gid.y >= frame.dims.y) return; outTex.write(float4(0.2, 0.6, 0.9, 1.0), gid); }"
        let openRes = await controller.callTool(name: "open_view_shader", arguments: ["id": "retina_v", "msl": msl, "width": 320, "height": 240])
        XCTAssertFalse(openRes.isError, openRes.content.first?.text ?? "")

        let renderer = try controller.views.renderer(id: "retina_v")
        let layer = CAMetalLayer()
        layer.device = controller.device
        layer.pixelFormat = .bgra8Unorm
        layer.drawableSize = CGSize(width: 640, height: 480)
        renderer.tick(layer: layer, scale: 2.0)

        let snap = try await renderer.snapshotPNG(width: nil, height: nil, ssaa: 1)
        XCTAssertEqual(snap.width, 640)
        XCTAssertEqual(snap.height, 480)
        let rep = try XCTUnwrap(NSBitmapImageRep(data: snap.data))
        XCTAssertEqual(rep.pixelsWide, 640)
        XCTAssertEqual(rep.pixelsHigh, 480)
    }

    @MainActor
    func testAutoUpdaterManifestVerificationAndArchiveValidation() throws {
        // 1. Build version comparison
        let m10 = StageUpdateManifest(version: "0.1.10", build: 10, url: "https://github.com/electricshipwrights/laminate/releases/download/stage-latest/a.zip", sha256: "abc")
        XCTAssertTrue(StageAppUpdater.isNewer(manifest: m10, currentBuild: 9))
        XCTAssertFalse(StageAppUpdater.isNewer(manifest: m10, currentBuild: 10))
        XCTAssertFalse(StageAppUpdater.isNewer(manifest: m10, currentBuild: 11))

        // 2. Allowed download URLs
        let feed = URL(string: StageAppUpdater.defaultFeedURLString)!
        XCTAssertTrue(StageAppUpdater.isAllowedDownloadURL(URL(string: "https://github.com/electricshipwrights/laminate/releases/download/stage-latest/app.zip")!, feedURL: feed))
        XCTAssertTrue(StageAppUpdater.isAllowedDownloadURL(URL(string: "https://objects.githubusercontent.com/some/asset.zip")!, feedURL: feed))
        XCTAssertFalse(StageAppUpdater.isAllowedDownloadURL(URL(string: "https://evil.example.com/app.zip")!, feedURL: feed))
        XCTAssertFalse(StageAppUpdater.isAllowedDownloadURL(URL(string: "http://github.com/app.zip")!, feedURL: feed))

        // 3. SHA-256 + Ed25519 verification
        let payload = Data("laminate-stage-archive-bytes".utf8)
        let shaHex = SHA256.hash(data: payload).map { String(format: "%02x", $0) }.joined()
        XCTAssertNoThrow(try StageAppUpdater.verifyDownload(data: payload, expectedSha256Hex: shaHex, signatureBase64: nil, publicKeyBase64: nil))
        XCTAssertThrowsError(try StageAppUpdater.verifyDownload(data: payload, expectedSha256Hex: "0000", signatureBase64: nil, publicKeyBase64: nil))

        let priv = Curve25519.Signing.PrivateKey()
        let pubB64 = priv.publicKey.rawRepresentation.base64EncodedString()
        let sigB64 = try priv.signature(for: payload).base64EncodedString()
        XCTAssertNoThrow(try StageAppUpdater.verifyDownload(data: payload, expectedSha256Hex: shaHex, signatureBase64: sigB64, publicKeyBase64: pubB64))
        XCTAssertThrowsError(try StageAppUpdater.verifyDownload(data: payload, expectedSha256Hex: shaHex, signatureBase64: nil, publicKeyBase64: pubB64))
        XCTAssertThrowsError(try StageAppUpdater.verifyDownload(data: Data("tampered".utf8), expectedSha256Hex: shaHex, signatureBase64: sigB64, publicKeyBase64: pubB64))

        // 4. End-to-end ditto zip extraction & bundle Info.plist validation
        let tmp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: tmp) }
        let srcApp = tmp.appendingPathComponent("Lam Studio.app", isDirectory: true)
        try FileManager.default.createDirectory(at: srcApp.appendingPathComponent("Contents/MacOS", isDirectory: true), withIntermediateDirectories: true)
        let execFile = srcApp.appendingPathComponent("Contents/MacOS/lam-stage")
        try Data("#!/bin/sh\nexit 0\n".utf8).write(to: execFile)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: execFile.path)
        let plist: [String: Any] = [
            "CFBundleIdentifier": StageAppUpdater.expectedBundleIdentifier,
            "CFBundleExecutable": "lam-stage",
            "CFBundleShortVersionString": "0.1.42",
            "CFBundleVersion": "42",
        ]
        let plistData = try PropertyListSerialization.data(fromPropertyList: plist, format: .xml, options: 0)
        try plistData.write(to: srcApp.appendingPathComponent("Contents/Info.plist"))

        let zipURL = tmp.appendingPathComponent("LamStudio.zip")
        let zipProc = Process()
        zipProc.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
        zipProc.arguments = ["-c", "-k", "--sequesterRsrc", "--keepParent", srcApp.path, zipURL.path]
        try zipProc.run()
        zipProc.waitUntilExit()
        XCTAssertEqual(zipProc.terminationStatus, 0)

        let stageDir1 = tmp.appendingPathComponent("stage1", isDirectory: true)
        let extracted = try StageAppUpdater.extractAndValidateApp(
            zipURL: zipURL, stagingDir: stageDir1, expectedBundleID: StageAppUpdater.expectedBundleIdentifier, minBuild: 42
        )
        XCTAssertEqual(extracted.lastPathComponent, "Lam Studio.app")

        // Reject wrong bundle ID and downgrade
        let stageDir2 = tmp.appendingPathComponent("stage2", isDirectory: true)
        XCTAssertThrowsError(try StageAppUpdater.extractAndValidateApp(
            zipURL: zipURL, stagingDir: stageDir2, expectedBundleID: "com.other.app", minBuild: 42
        ))
        let stageDir3 = tmp.appendingPathComponent("stage3", isDirectory: true)
        XCTAssertThrowsError(try StageAppUpdater.extractAndValidateApp(
            zipURL: zipURL, stagingDir: stageDir3, expectedBundleID: StageAppUpdater.expectedBundleIdentifier, minBuild: 43
        ))
    }

    func testLazyPsoCompilationAndPluginSearchDirAutoDiscovery() async throws {
        let tmp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: tmp) }
        let pluginsDir = tmp.appendingPathComponent("Plugins", isDirectory: true)
        try FileManager.default.createDirectory(at: pluginsDir, withIntermediateDirectories: true)

        // Build a real .lamp bundle via compile_lay in controller1 and copy it into pluginsDir
        let c1 = try StageController(config: StageConfig(allowRoots: [tmp.path], cacheDir: tmp.appendingPathComponent("c1")))
        let laySrc = """
        package test.lazy
        kernel def scale_it[N](xs: Buf[F64, N], gain: F64): Buf[F64, N] = {
          xs.view.map { x => x * gain }.toBuf
        }
        """
        let compRes = await c1.callTool(name: "compile_lay", arguments: ["bundle": "lazy_mod", "source": laySrc])
        XCTAssertFalse(compRes.isError, compRes.content.first?.text ?? "")
        let compObj = try parseJSONText(compRes)
        let builtDir = try XCTUnwrap(compObj["pluginDir"] as? String)
        let destLamp = pluginsDir.appendingPathComponent("lazy_mod.lamp")
        try FileManager.default.copyItem(at: URL(fileURLWithPath: builtDir), to: destLamp)

        // Start a brand-new StageController pointing pluginSearchDirs at pluginsDir
        let c2 = try StageController(config: StageConfig(
            allowRoots: [tmp.path],
            pluginSearchDirs: [pluginsDir.path],
            autoDiscoverBundledPlugins: false,
            cacheDir: tmp.appendingPathComponent("c2")
        ))
        // 1. Plugin is auto-discovered & listed immediately WITHOUT compiling Metal PSOs yet!
        let loaded = try XCTUnwrap(c2.loader.bundle(named: "lazy_mod"))
        XCTAssertFalse(loaded.arePipelinesCompiled, "Metal PSOs should remain uncompiled until first kernel run")
        XCTAssertTrue(c2.listLoadedLamps().contains { $0.name == "lazy_mod" && $0.stageCount > 0 })
        XCTAssertFalse(loaded.arePipelinesCompiled, "Listing loaded .lamp plugins must not trigger Metal PSO compilation")

        // 2. First run_kernel compiles PSOs lazily and computes the exact answer
        let allocRes = await c2.callTool(name: "alloc_buffer", arguments: ["dtype": "f64", "length": 4])
        let xsId = try XCTUnwrap(try parseJSONText(allocRes)["id"] as? String)
        _ = await c2.callTool(name: "write_buffer", arguments: ["id": xsId, "values": [2, 4, 6, 8]])
        let runRes = await c2.callTool(name: "run_kernel", arguments: [
            "bundle": "lazy_mod",
            "kernel": "scale_it",
            "inputs": ["xs": xsId, "gain": 2.5],
        ])
        XCTAssertFalse(runRes.isError, runRes.content.first?.text ?? "")
        XCTAssertTrue(loaded.arePipelinesCompiled, "Metal PSOs should be compiled after first kernel execution")
    }

    func testKrylovAndEvolveLampParityThroughStageController() async throws {
        let tmp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: tmp) }
        let controller = try StageController(config: StageConfig(allowRoots: [tmp.path], cacheDir: tmp))

        let laySrc = """
        package test.stage_solvers
        kernel def pcg_solve[N](diag: Buf[F64, N], rhs: Buf[F64, N], maxIt: I32): Buf[F64, N] = {
          val x0 = rhs.map { _ => 0.0 }
          val dims = (N, 1, 1)
          Solver.pcg(rhs, x0, 1e-10, maxIt)(
            operator = { v =>
              val vL = v.shift3d(dims, (-1, 0, 0), Halo.Periodic)
              val vR = v.shift3d(dims, (1, 0, 0), Halo.Periodic)
              diag.zip(v).zip(vL.zip(vR)).map { (dv, lr) => dv._1 * dv._2 - 0.4 * (lr._1 + lr._2) }.toBuf
            },
            precond = { r => r.zip(diag).map { (ri, di) => ri / di }.toBuf },
          )
        }

        kernel def evolve_heat[N](u0: Buf[F64, N], dt: F64, steps: I32): Buf[F64, N] = {
          val dims = (N, 1, 1)
          Solver.evolve(u0, steps, 2) { u =>
            val uL = u.shift3d(dims, (-1, 0, 0), Halo.Periodic)
            val uR = u.shift3d(dims, (1, 0, 0), Halo.Periodic)
            u.zip(uL.zip(uR)).map { (c, lr) => c + dt * (lr._1 + lr._2 - 2.0 * c) }.toBuf
          }
        }
        """

        let cRes = await controller.callTool(name: "compile_lay", arguments: ["bundle": "solvers_mod", "source": laySrc])
        XCTAssertFalse(cRes.isError, cRes.content.first?.text ?? "")

        let diagAlloc = await controller.callTool(name: "alloc_buffer", arguments: ["dtype": "f64", "length": 16])
        let rhsAlloc = await controller.callTool(name: "alloc_buffer", arguments: ["dtype": "f64", "length": 16])
        let diagId = try XCTUnwrap(try parseJSONText(diagAlloc)["id"] as? String)
        let rhsId = try XCTUnwrap(try parseJSONText(rhsAlloc)["id"] as? String)
        _ = await controller.callTool(name: "write_buffer", arguments: ["id": diagId, "values": Array(repeating: 3.0, count: 16)])
        _ = await controller.callTool(name: "write_buffer", arguments: ["id": rhsId, "values": (0..<16).map { sin(Double($0) * 0.4) + 1.0 }])

        let pcgBench = await controller.callTool(name: "benchmark_kernel", arguments: [
            "bundle": "solvers_mod", "kernel": "pcg_solve",
            "inputs": ["diag": diagId, "rhs": rhsId, "maxIt": 60],
            "warmup": 1, "iters": 2, "check_parity": true,
        ])
        XCTAssertFalse(pcgBench.isError, pcgBench.content.first?.text ?? "")
        let pcgParity = try XCTUnwrap(try parseJSONText(pcgBench)["parity"] as? [String: Any])
        XCTAssertLessThan((pcgParity["maxAbsError"] as? Double) ?? 1.0, 1e-8)
        XCTAssertEqual(pcgParity["allFinite"] as? Bool, true)

        let evBench = await controller.callTool(name: "benchmark_kernel", arguments: [
            "bundle": "solvers_mod", "kernel": "evolve_heat",
            "inputs": ["u0": rhsId, "dt": 0.1, "steps": 6],
            "warmup": 1, "iters": 2, "check_parity": true,
        ])
        XCTAssertFalse(evBench.isError, evBench.content.first?.text ?? "")
        let evParity = try XCTUnwrap(try parseJSONText(evBench)["parity"] as? [String: Any])
        XCTAssertLessThan((evParity["maxAbsError"] as? Double) ?? 1.0, 1e-10)
        XCTAssertEqual(evParity["allFinite"] as? Bool, true)
    }

    func testRunGradFwdBwdVjpAndDestroyTape() async throws {
        let tmp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: tmp) }
        let controller = try StageController(config: StageConfig(allowRoots: [tmp.path], cacheDir: tmp))

        let laySrc = """
        package test.stage_grad
        @grad
        kernel def quad_loss[N](xs: Buf[F64, N], scale: F64): F64 = {
          xs.view.map { x => x * x * scale }.sum
        }
        """
        let cRes = await controller.callTool(name: "compile_lay", arguments: ["bundle": "grad_mod", "source": laySrc])
        XCTAssertFalse(cRes.isError, cRes.content.first?.text ?? "")

        let xsAlloc = await controller.callTool(name: "alloc_buffer", arguments: ["dtype": "f64", "length": 4])
        let xsId = try XCTUnwrap(try parseJSONText(xsAlloc)["id"] as? String)
        _ = await controller.callTool(name: "write_buffer", arguments: ["id": xsId, "values": [1.0, 2.0, -3.0, 4.0]])
        // sum(x^2) = 1 + 4 + 9 + 16 = 30; scale = 1.5 -> primal = 45.0; dScale = 30.0; dxs = [3, 6, -9, 12]

        // 1. One-shot VJP with default dOut = 1.0
        let vjpRes = await controller.callTool(name: "run_grad", arguments: [
            "bundle": "grad_mod",
            "kernel": "quad_loss",
            "inputs": ["xs": xsId, "scale": 1.5],
        ])
        XCTAssertFalse(vjpRes.isError, vjpRes.content.first?.text ?? "")
        let vjpObj = try parseJSONText(vjpRes)
        XCTAssertEqual(vjpObj["faultBits"] as? Int, 0)
        let primalOuts = try XCTUnwrap(vjpObj["primalOutputs"] as? [String: Any])
        XCTAssertEqual(primalOuts.values.compactMap { ($0 as? NSNumber)?.doubleValue }.first ?? -1, 45.0, accuracy: 1e-9)
        let gradOuts = try XCTUnwrap(vjpObj["gradOutputs"] as? [String: Any])
        XCTAssertEqual(gradOuts.values.compactMap { ($0 as? NSNumber)?.doubleValue }.first ?? -1, 30.0, accuracy: 1e-9)
        let gradBufs = try XCTUnwrap(vjpObj["gradOutputBufs"] as? [String: Any])
        let dxsId = try XCTUnwrap((gradBufs.values.first as? [String: Any])?["id"] as? String)
        let readGrad = await controller.callTool(name: "read_buffer", arguments: ["id": dxsId, "count": 4])
        let dxsVals = try XCTUnwrap((try parseJSONText(readGrad)["values"] as? [NSNumber])?.map(\.doubleValue))
        XCTAssertEqual(dxsVals.count, 4)
        for (got, want) in zip(dxsVals, [3.0, 6.0, -9.0, 12.0]) {
            XCTAssertEqual(got, want, accuracy: 1e-9)
        }

        // 2. Split fwd -> 2x bwd -> destroy_tape
        let fwdRes = await controller.callTool(name: "run_grad", arguments: [
            "mode": "fwd",
            "bundle": "grad_mod",
            "kernel": "quad_loss",
            "inputs": ["xs": xsId, "scale": 1.5],
        ])
        XCTAssertFalse(fwdRes.isError, fwdRes.content.first?.text ?? "")
        let tapeId = try XCTUnwrap(try parseJSONText(fwdRes)["tapeId"] as? String)

        for cot in [1.0, 2.5] {
            let bwdRes = await controller.callTool(name: "run_grad", arguments: [
                "mode": "bwd",
                "tape_id": tapeId,
                "cotangents": ["dOut": cot],
            ])
            XCTAssertFalse(bwdRes.isError, bwdRes.content.first?.text ?? "")
            let bObj = try parseJSONText(bwdRes)
            let bGrads = try XCTUnwrap(bObj["gradOutputs"] as? [String: Any])
            XCTAssertEqual(bGrads.values.compactMap { ($0 as? NSNumber)?.doubleValue }.first ?? -1, 30.0 * cot, accuracy: 1e-9)
        }

        let destroyRes = await controller.callTool(name: "destroy_tape", arguments: ["tape_id": tapeId])
        XCTAssertFalse(destroyRes.isError)
        XCTAssertEqual(try parseJSONText(destroyRes)["destroyed"] as? Bool, true)
    }

    func testGpuTriangleBufferMeshPreviewAndStlExportRoundTrip() async throws {
        let tmp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: tmp) }
        let controller = try StageController(config: StageConfig(allowRoots: [tmp.path], cacheDir: tmp))

        // 4 outward triangles of a unit tetrahedron packed in 36B/tri layout (HullTriF32 / PropTriF32 / MeshTri[F32])
        let tris: [Float] = [
            0, 0, 0,  0, 1, 0,  1, 0, 0, // z=0 base
            0, 0, 0,  1, 0, 0,  0, 0, 1, // y=0 face
            0, 0, 0,  0, 0, 1,  0, 1, 0, // x=0 face
            1, 0, 0,  0, 1, 0,  0, 0, 1, // slant face
        ]
        let bufAlloc = await controller.callTool(name: "alloc_buffer", arguments: ["dtype": "f32", "length": tris.count])
        let triBufId = try XCTUnwrap(try parseJSONText(bufAlloc)["id"] as? String)
        let wRes = await controller.callTool(name: "write_buffer", arguments: ["id": triBufId, "values": tris.map(Double.init)])
        XCTAssertFalse(wRes.isError, wRes.content.first?.text ?? "")

        // Preview GPU triangle buffer directly in native Metal 3D mesh view (empty normals_buffer ignored)
        let openRes = await controller.callTool(name: "open_view_mesh", arguments: [
            "id": "cad_tet",
            "title": "GPU Tet",
            "buffer": triBufId,
            "normals_buffer": "",
            "width": 320,
            "height": 240,
        ])
        XCTAssertFalse(openRes.isError, openRes.content.first?.text ?? "")
        let openObj = try parseJSONText(openRes)
        XCTAssertEqual(openObj["triangleCount"] as? Int, 4)
        XCTAssertEqual(openObj["vertexCount"] as? Int, 12)
        XCTAssertEqual(openObj["boundsMin"] as? [Double], [0, 0, 0])
        XCTAssertEqual(openObj["boundsMax"] as? [Double], [1, 1, 1])

        // Repeated in-place updates must dispose previous auto-allocated normals buffers (zero GPU leak)
        let liveAfterFirst = controller.buffers.liveCount
        for _ in 0..<5 {
            let upd = await controller.callTool(name: "open_view_mesh", arguments: [
                "id": "cad_tet",
                "buffer": triBufId,
            ])
            XCTAssertFalse(upd.isError, upd.content.first?.text ?? "")
        }
        XCTAssertEqual(controller.buffers.liveCount, liveAfterFirst, "In-place open_view_mesh updates must not leak auto-normals buffers")

        let snapRes = await controller.callTool(name: "snapshot", arguments: ["id": "cad_tet", "width": 200, "height": 150, "ssaa": 1])
        XCTAssertFalse(snapRes.isError, snapRes.content.first?.text ?? "")
        XCTAssertEqual(snapRes.content.count, 2)

        // Export GPU triangle buffer directly to binary STL — including "solid" / "SolidWorks" / leading newline header sanitization
        let stlPath = tmp.appendingPathComponent("tetra.stl").path
        let expRes = await controller.callTool(name: "export_stl", arguments: [
            "buffer": triBufId,
            "path": stlPath,
            "header": "\nSolidWorks Export",
        ])
        XCTAssertFalse(expRes.isError, expRes.content.first?.text ?? "")
        let expObj = try parseJSONText(expRes)
        XCTAssertEqual(expObj["triangleCount"] as? Int, 4)
        XCTAssertEqual(expObj["byteLength"] as? Int, 84 + 4 * 50)
        let stlBytes = try Data(contentsOf: URL(fileURLWithPath: stlPath))
        let hdrPrefix = String(decoding: stlBytes.prefix(6), as: UTF8.self).lowercased()
        XCTAssertFalse(hdrPrefix.hasPrefix("solid"), "Binary STL header must not start with 'solid' (got '\(hdrPrefix)')")

        let reloadRes = await controller.callTool(name: "open_view_mesh", arguments: ["id": "reloaded_tet", "path": stlPath])
        XCTAssertFalse(reloadRes.isError, reloadRes.content.first?.text ?? "")
        let reloadObj = try parseJSONText(reloadRes)
        XCTAssertEqual(reloadObj["triangleCount"] as? Int, 4)
        XCTAssertEqual(reloadObj["boundsMin"] as? [Double], [0, 0, 0])
        XCTAssertEqual(reloadObj["boundsMax"] as? [Double], [1, 1, 1])

        // Reject export outside approved roots
        let badExp = await controller.callTool(name: "export_stl", arguments: ["buffer": triBufId, "path": "/etc/outside_unapproved.stl"])
        XCTAssertTrue(badExp.isError)
    }

    func testRunBatchAndNativeAdamOptimizerLoop() async throws {
        let tmp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: tmp) }
        let controller = try StageController(config: StageConfig(allowRoots: [tmp.path], cacheDir: tmp))

        let laySrc = """
        package test.opt_loop
        kernel def scale_buf[N](xs: Buf[F64, N], gain: F64): Buf[F64, N] = {
          xs.view.map { x => x * gain }.toBuf
        }

        @grad
        kernel def mse_loss[N](xs: Buf[F64, N], target: Buf[F64, N]): F64 = {
          xs.zip(target).map { (x, t) =>
            val d = x - t
            d * d
          }.sum
        }
        """
        let compRes = await controller.callTool(name: "compile_lay", arguments: ["bundle": "opt_mod", "source": laySrc])
        XCTAssertFalse(compRes.isError, compRes.content.first?.text ?? "")

        // 1. Test run_batch chaining two GPU dispatches in one call
        let aAlloc = await controller.callTool(name: "alloc_buffer", arguments: ["dtype": "f64", "length": 4])
        let midAlloc = await controller.callTool(name: "alloc_buffer", arguments: ["dtype": "f64", "length": 4])
        let outAlloc = await controller.callTool(name: "alloc_buffer", arguments: ["dtype": "f64", "length": 4])
        let aId = try XCTUnwrap(try parseJSONText(aAlloc)["id"] as? String)
        let midId = try XCTUnwrap(try parseJSONText(midAlloc)["id"] as? String)
        let outId = try XCTUnwrap(try parseJSONText(outAlloc)["id"] as? String)
        _ = await controller.callTool(name: "write_buffer", arguments: ["id": aId, "values": [1.0, 2.0, 3.0, 4.0]])

        let batchRes = await controller.callTool(name: "run_batch", arguments: [
            "calls": [
                ["bundle": "opt_mod", "kernel": "scale_buf", "inputs": ["xs": aId, "gain": 2.0], "out": ["out": midId]],
                ["bundle": "opt_mod", "kernel": "scale_buf", "inputs": ["xs": midId, "gain": 3.0], "out": ["out": outId]],
            ],
        ])
        XCTAssertFalse(batchRes.isError, batchRes.content.first?.text ?? "")
        let batchObj = try parseJSONText(batchRes)
        XCTAssertEqual(batchObj["count"] as? Int, 2)
        XCTAssertEqual(batchObj["faultBits"] as? Int, 0)
        let batchReadRes = await controller.callTool(name: "read_buffer", arguments: ["id": outId, "count": 4])
        let batchRead = try parseJSONText(batchReadRes)
        let batchVals = try XCTUnwrap((batchRead["values"] as? [NSNumber])?.map(\.doubleValue))
        for (got, want) in zip(batchVals, [6.0, 12.0, 18.0, 24.0]) {
            XCTAssertEqual(got, want, accuracy: 1e-9)
        }

        // 2. Test @grad + native Adam optimizer loop with box constraints [-1.0, 2.0]
        // Target = [0.5, 3.5, -2.5, 1.25] -> optimal clamped params = [0.5, 2.0, -1.0, 1.25]
        let pAlloc = await controller.callTool(name: "alloc_buffer", arguments: ["dtype": "f64", "length": 4])
        let tAlloc = await controller.callTool(name: "alloc_buffer", arguments: ["dtype": "f64", "length": 4])
        let gAlloc = await controller.callTool(name: "alloc_buffer", arguments: ["dtype": "f64", "length": 4])
        let pId = try XCTUnwrap(try parseJSONText(pAlloc)["id"] as? String)
        let tId = try XCTUnwrap(try parseJSONText(tAlloc)["id"] as? String)
        let gId = try XCTUnwrap(try parseJSONText(gAlloc)["id"] as? String)
        _ = await controller.callTool(name: "write_buffer", arguments: ["id": pId, "values": [0.0, 0.0, 0.0, 0.0]])
        _ = await controller.callTool(name: "write_buffer", arguments: ["id": tId, "values": [0.5, 3.5, -2.5, 1.25]])

        // Discover exact grad output key for 'xs' via describe_solver (same workflow an agent uses)
        let descRes = await controller.callTool(name: "describe_solver", arguments: ["bundle": "opt_mod"])
        let descObj = try parseJSONText(descRes)
        let descKernels = try XCTUnwrap(descObj["kernels"] as? [[String: Any]])
        let mseKernel = try XCTUnwrap(descKernels.first { ($0["selector"] as? String) == "mse_loss" })
        let gradMeta = try XCTUnwrap(mseKernel["grad"] as? [String: Any])
        let gradOutsMeta = try XCTUnwrap(gradMeta["gradOutputs"] as? [[String: Any]])
        let xsGradKey = try XCTUnwrap(gradOutsMeta.first { (($0["key"] as? String) ?? "").lowercased().contains("xs") }?["key"] as? String)

        var firstLoss = 0.0
        var lastLoss = 0.0
        for iter in 1...60 {
            let vjp = await controller.callTool(name: "run_grad", arguments: [
                "bundle": "opt_mod",
                "kernel": "mse_loss",
                "inputs": ["xs": pId, "target": tId],
                "grad_out": [xsGradKey: gId],
            ])
            XCTAssertFalse(vjp.isError, vjp.content.first?.text ?? "")
            let vObj = try parseJSONText(vjp)
            let pOuts = try XCTUnwrap(vObj["primalOutputs"] as? [String: Any])
            let loss = pOuts.values.compactMap { ($0 as? NSNumber)?.doubleValue }.first ?? 1e9
            if iter == 1 { firstLoss = loss }
            lastLoss = loss

            let gBufs = try XCTUnwrap(vObj["gradOutputBufs"] as? [String: Any])
            let actualGradId = try XCTUnwrap((gBufs[xsGradKey] as? [String: Any])?["id"] as? String)
            XCTAssertEqual(actualGradId, gId, "grad_out should reuse pre-allocated GPU buffer without reallocating")

            let stepRes = await controller.callTool(name: "step_optimizer", arguments: [
                "id": "adam_box",
                "method": "adam",
                "param_buffer": pId,
                "grad_buffer": actualGradId,
                "lr": 0.15,
                "min": -1.0,
                "max": 2.0,
            ])
            XCTAssertFalse(stepRes.isError, stepRes.content.first?.text ?? "")
            let sObj = try parseJSONText(stepRes)
            XCTAssertEqual(sObj["step"] as? Int, iter)
        }
        XCTAssertLessThan(lastLoss, firstLoss * 0.35)
        let finalReadRes = await controller.callTool(name: "read_buffer", arguments: ["id": pId, "count": 4])
        let finalP = try XCTUnwrap((try parseJSONText(finalReadRes)["values"] as? [NSNumber])?.map(\.doubleValue))
        for (got, want) in zip(finalP, [0.5, 2.0, -1.0, 1.25]) {
            XCTAssertEqual(got, want, accuracy: 0.02)
        }

        // 3. Reject non-finite gradients cleanly without corrupting parameters
        let nanAlloc = await controller.callTool(name: "alloc_buffer", arguments: ["dtype": "f64", "length": 4])
        let nanGradId = try XCTUnwrap(try parseJSONText(nanAlloc)["id"] as? String)
        var nanVals: [Double] = [1.0, Double.nan, 0.0, 0.0]
        let nanData = Data(bytes: &nanVals, count: 4 * 8)
        _ = try controller.buffers.writeBytes(id: nanGradId, offset: 0, data: nanData)
        let badStep = await controller.callTool(name: "step_optimizer", arguments: [
            "id": "adam_box",
            "param_buffer": pId,
            "grad_buffer": nanGradId,
        ])
        XCTAssertTrue(badStep.isError, "Non-finite gradient must be rejected cleanly")

        let resetRes = await controller.callTool(name: "reset_optimizer", arguments: ["id": "adam_box"])
        XCTAssertFalse(resetRes.isError)
        XCTAssertEqual(try parseJSONText(resetRes)["cleared"] as? Int, 1)

        // 4. Reject empty string reset_optimizer id, invalid run_batch backend/dims, and test f32 SGD + grad_clip + per-element bounds + huge f64 grad norm
        let badReset = await controller.callTool(name: "reset_optimizer", arguments: ["id": ""])
        XCTAssertTrue(badReset.isError)
        let badBackend = await controller.callTool(name: "run_batch", arguments: ["calls": [["bundle": "opt_mod", "kernel": "scale_buf", "backend": "cpu"]]])
        XCTAssertTrue(badBackend.isError)
        let badDims = await controller.callTool(name: "run_batch", arguments: ["calls": [["bundle": "opt_mod", "kernel": "scale_buf", "dims": ["N": "four"]]]])
        XCTAssertTrue(badDims.isError)

        // f32 SGD with grad_clip and per-element min_buffer/max_buffer
        let p32Alloc = await controller.callTool(name: "alloc_buffer", arguments: ["dtype": "f32", "length": 3])
        let g32Alloc = await controller.callTool(name: "alloc_buffer", arguments: ["dtype": "f32", "length": 3])
        let lo32Alloc = await controller.callTool(name: "alloc_buffer", arguments: ["dtype": "f32", "length": 3])
        let hi32Alloc = await controller.callTool(name: "alloc_buffer", arguments: ["dtype": "f32", "length": 3])
        let p32Id = try XCTUnwrap(try parseJSONText(p32Alloc)["id"] as? String)
        let g32Id = try XCTUnwrap(try parseJSONText(g32Alloc)["id"] as? String)
        let lo32Id = try XCTUnwrap(try parseJSONText(lo32Alloc)["id"] as? String)
        let hi32Id = try XCTUnwrap(try parseJSONText(hi32Alloc)["id"] as? String)
        _ = await controller.callTool(name: "write_buffer", arguments: ["id": p32Id, "values": [0.0, 0.0, 0.0]])
        _ = await controller.callTool(name: "write_buffer", arguments: ["id": g32Id, "values": [30.0, -40.0, 0.0]]) // norm=50
        _ = await controller.callTool(name: "write_buffer", arguments: ["id": lo32Id, "values": [-0.5, -1.0, -1.0]])
        _ = await controller.callTool(name: "write_buffer", arguments: ["id": hi32Id, "values": [1.0, 0.6, 1.0]])

        let sgdStep = await controller.callTool(name: "step_optimizer", arguments: [
            "id": "sgd32", "method": "sgd", "param_buffer": p32Id, "grad_buffer": g32Id,
            "lr": 1.0, "grad_clip": 1.0, "min_buffer": lo32Id, "max_buffer": hi32Id,
        ])
        XCTAssertFalse(sgdStep.isError, sgdStep.content.first?.text ?? "")
        let sgdObj = try parseJSONText(sgdStep)
        XCTAssertEqual((sgdObj["clippedGradNorm"] as? Double) ?? -1, 1.0, accuracy: 1e-6)
        let p32Read = await controller.callTool(name: "read_buffer", arguments: ["id": p32Id, "count": 3])
        let p32Vals = try XCTUnwrap((try parseJSONText(p32Read)["values"] as? [NSNumber])?.map(\.doubleValue))
        // clipped grad = [0.6, -0.8, 0] -> unclamped [-0.6, 0.8, 0] -> clamped [-0.5, 0.6, 0]
        XCTAssertEqual(p32Vals[0], -0.5, accuracy: 1e-5)
        XCTAssertEqual(p32Vals[1], 0.6, accuracy: 1e-5)

        // Reject contradictory per-element bounds (min_buffer[0] > max_buffer[0])
        _ = await controller.callTool(name: "write_buffer", arguments: ["id": lo32Id, "values": [2.0, -1.0, -1.0]])
        let invBounds = await controller.callTool(name: "step_optimizer", arguments: [
            "id": "sgd32", "method": "sgd", "param_buffer": p32Id, "grad_buffer": g32Id,
            "min_buffer": lo32Id, "max_buffer": hi32Id,
        ])
        XCTAssertTrue(invBounds.isError, "Contradictory per-element bounds must be rejected")

        // Huge finite f64 gradients (1e200) must not produce NaN clippedGradNorm
        let hugeGAlloc = await controller.callTool(name: "alloc_buffer", arguments: ["dtype": "f64", "length": 4])
        let hugeG = try XCTUnwrap(try parseJSONText(hugeGAlloc)["id"] as? String)
        var hugeVals: [Double] = [1e200, -1e200, 0.0, 0.0]
        _ = try controller.buffers.writeBytes(id: hugeG, offset: 0, data: Data(bytes: &hugeVals, count: 4 * 8))
        let hugeStep = await controller.callTool(name: "step_optimizer", arguments: [
            "id": "huge_adam", "param_buffer": pId, "grad_buffer": hugeG, "lr": 0.01, "grad_clip": 1.0,
        ])
        XCTAssertFalse(hugeStep.isError, hugeStep.content.first?.text ?? "")
        let hugeObj = try parseJSONText(hugeStep)
        XCTAssertEqual((hugeObj["clippedGradNorm"] as? Double) ?? -1, 1.0, accuracy: 1e-9)
    }

    func testDescribeSolverAndMcpResourcesPrompts() async throws {
        let tmp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: tmp) }
        let controller = try StageController(config: StageConfig(allowRoots: [tmp.path], cacheDir: tmp))

        let laySrc = """
        package test.guide_introspect
        @grad
        kernel def energy[N](xs: Buf[F64, N]): F64 = {
          xs.view.map { x => x * x }.sum
        }
        """
        let compRes = await controller.callTool(name: "compile_lay", arguments: ["bundle": "custom_phys", "source": laySrc])
        XCTAssertFalse(compRes.isError, compRes.content.first?.text ?? "")

        // 1. describe_solver overview + curated guides (all 25 bundled plugins) + live bundle introspection
        let catRes = await controller.callTool(name: "describe_solver", arguments: [:])
        let catObj = try parseJSONText(catRes)
        let guides = try XCTUnwrap(catObj["availableGuides"] as? [[String: Any]])
        XCTAssertEqual(guides.count, 25)

        let propRes = await controller.callTool(name: "describe_solver", arguments: ["bundle": "prop_vlm_grad"])
        let propObj = try parseJSONText(propRes)
        let propGuide = try XCTUnwrap(propObj["guide"] as? [String: Any])
        XCTAssertEqual(propGuide["bundle"] as? String, "prop_vlm_grad")

        let bakeRes = await controller.callTool(name: "describe_solver", arguments: ["bundle": "sdf_mesh_bake"])
        let bakeGuide = try XCTUnwrap(try parseJSONText(bakeRes)["guide"] as? [String: Any])
        XCTAssertTrue(((bakeGuide["title"] as? String) ?? "").contains("Triangle-Mesh to Two-Level SDF"))

        let customRes = await controller.callTool(name: "describe_solver", arguments: ["bundle": "custom_phys"])
        let customObj = try parseJSONText(customRes)
        XCTAssertEqual(customObj["loaded"] as? Bool, true)
        let kernels = try XCTUnwrap(customObj["kernels"] as? [[String: Any]])
        XCTAssertEqual(kernels.first?["supportsGrad"] as? Bool, true)

        // 2. MCP Server initialize capabilities + resources/list + resources/read + prompts/list + prompts/get
        let server = StageMCPServer(backend: InProcessStageBackend(controller: controller))
        let initRaw = await server.handleMessage(["jsonrpc": "2.0", "id": 1, "method": "initialize", "params": [:]])
        let initReply = try XCTUnwrap(initRaw)
        let initRes = try XCTUnwrap(initReply["result"] as? [String: Any])
        let caps = try XCTUnwrap(initRes["capabilities"] as? [String: Any])
        XCTAssertNotNil(caps["resources"])
        XCTAssertNotNil(caps["prompts"])

        let resListRaw = await server.handleMessage(["jsonrpc": "2.0", "id": 2, "method": "resources/list", "params": [:]])
        let resListReply = try XCTUnwrap(resListRaw)
        let resources = try XCTUnwrap((resListReply["result"] as? [String: Any])?["resources"] as? [[String: Any]])
        XCTAssertTrue(resources.contains { ($0["uri"] as? String) == "studio://guides/overview" })
        XCTAssertTrue(resources.contains { ($0["uri"] as? String) == "studio://guides/hull_cad" })
        XCTAssertTrue(resources.contains { ($0["uri"] as? String) == "studio://session/context" })

        for uri in ["studio://guides/overview", "studio://guides/hull_cad", "studio://session/context"] {
            let rRaw = await server.handleMessage(["jsonrpc": "2.0", "id": 3, "method": "resources/read", "params": ["uri": uri]])
            let rReply = try XCTUnwrap(rRaw)
            let contents = try XCTUnwrap((rReply["result"] as? [String: Any])?["contents"] as? [[String: Any]])
            let text = try XCTUnwrap(contents.first?["text"] as? String)
            XCTAssertFalse(text.isEmpty, "Resource \(uri) should return non-empty markdown")
        }
        let missingRaw = await server.handleMessage(["jsonrpc": "2.0", "id": 4, "method": "resources/read", "params": ["uri": "studio://guides/does_not_exist"]])
        let missingRes = try XCTUnwrap(missingRaw)
        XCTAssertNotNil(missingRes["error"])

        let pListRaw = await server.handleMessage(["jsonrpc": "2.0", "id": 5, "method": "prompts/list", "params": [:]])
        let pListReply = try XCTUnwrap(pListRaw)
        let prompts = try XCTUnwrap((pListReply["result"] as? [String: Any])?["prompts"] as? [[String: Any]])
        XCTAssertTrue(prompts.contains { ($0["name"] as? String) == "optimize-propeller" })

        let pGetRaw = await server.handleMessage([
            "jsonrpc": "2.0", "id": 6, "method": "prompts/get",
            "params": ["name": "optimize-propeller", "arguments": ["target_thrust_n": "8500", "rpm": "750"]],
        ])
        let pGetReply = try XCTUnwrap(pGetRaw)
        let msgs = try XCTUnwrap((pGetReply["result"] as? [String: Any])?["messages"] as? [[String: Any]])
        let promptText = try XCTUnwrap((msgs.first?["content"] as? [String: Any])?["text"] as? String)
        XCTAssertTrue(promptText.contains("8500"))
        XCTAssertTrue(promptText.contains("750"))

        // Missing required prompt arguments must return JSON-RPC -32602 error
        let badPromptRaw = await server.handleMessage([
            "jsonrpc": "2.0", "id": 7, "method": "prompts/get",
            "params": ["name": "inspect-3d-field", "arguments": ["buffer_id": "buf_1"]],
        ])
        let badPromptErr = try XCTUnwrap((try XCTUnwrap(badPromptRaw))["error"] as? [String: Any])
        XCTAssertEqual(badPromptErr["code"] as? Int, -32602)
    }

    /// A plugin's guide lives beside its `.lay`, ships inside the `.lamp`, and is what `describe_solver` and
    /// `studio://guides/<bundle>` hand to agents, in-process and through the GUI's socket.
    func testPluginGuideShipsInsideLampAndIsServedToAgents() async throws {
        let tmp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: tmp) }
        let controller = try StageController(
            config: StageConfig(allowRoots: [tmp.path], cacheDir: tmp.appendingPathComponent("cache", isDirectory: true))
        )

        // Solver and guide side by side, as laminate-physics lays them out: wave_energy.lay + wave_energy.guide.md
        let laySrc = """
        package test.wave_energy
        @grad
        kernel def energy[N](xs: Buf[F64, N]): F64 = {
          xs.map { x => x * x }.sum
        }
        kernel def moment[V](pts: Buf[(F64, F64), V], scale: F64): F64 = {
          pts.map { p => p._1 * p._2 * scale }.sum
        }
        """
        let guideSrc = """
        ---
        title: Wave Energy Test Solver
        category: Hydrodynamics & Potential Flow
        summary: "Sums squared amplitudes; pick it to test guides."
        ---

        # Wave Energy Test Solver (`wave_energy`)

        Body paragraph that is not the summary.

        ## Conventions

        - Amplitudes are metres. MARKER-CONVENTIONS

        ## Kernels

        | Kernel | Use | What it does |
        |---|---|---|
        | `energy` | `@grad` | Sum of squares. |
        | `moment` | diagnostic | Scaled sum of products over point pairs. |
        """
        let layURL = tmp.appendingPathComponent("wave_energy.lay")
        try laySrc.write(to: layURL, atomically: true, encoding: .utf8)
        try guideSrc.write(to: tmp.appendingPathComponent("wave_energy.guide.md"), atomically: true, encoding: .utf8)

        let compRes = await controller.callTool(name: "compile_lay", arguments: ["bundle": "wave_energy", "path": layURL.path])
        XCTAssertFalse(compRes.isError, compRes.content.first?.text ?? "")

        // 1. The guide is inside the compiled plugin, and describe_solver returns it with the signatures:
        //    JSON first, then the guide as plain Markdown so its example calls are not JSON-escaped.
        let described = await controller.callTool(name: "describe_solver", arguments: ["bundle": "wave_energy"])
        XCTAssertEqual(described.content.count, 2)
        let obj = try parseJSONText(described)
        let pluginDir = try XCTUnwrap(obj["pluginDir"] as? String)
        XCTAssertTrue(FileManager.default.fileExists(atPath: pluginDir + "/guide.md"), "compile_lay must bundle the sibling guide")
        let guide = try XCTUnwrap(obj["guide"] as? [String: Any])
        XCTAssertEqual(guide["source"] as? String, "plugin")
        XCTAssertEqual(guide["title"] as? String, "Wave Energy Test Solver")
        XCTAssertEqual(guide["category"] as? String, "Hydrodynamics & Potential Flow")
        XCTAssertEqual(guide["summary"] as? String, "Sums squared amplitudes; pick it to test guides.")
        XCTAssertEqual(guide["resourceUri"] as? String, "studio://guides/wave_energy")
        XCTAssertEqual(guide["markdownFollows"] as? Bool, true)
        XCTAssertNil(guide["markdown"], "the guide body is its own block, not a JSON string")
        let markdown = try XCTUnwrap(described.content.last?.text)
        XCTAssertTrue(markdown.hasPrefix("# Wave Energy Test Solver"), "front matter must be stripped: \(markdown.prefix(60))")
        XCTAssertTrue(markdown.contains("MARKER-CONVENTIONS"))
        XCTAssertFalse(markdown.contains("summary:"))
        // The summary is small: one signature line per kernel, no struct tables.
        let allKernels = try XCTUnwrap(obj["kernels"] as? [[String: Any]])
        XCTAssertEqual(allKernels.compactMap { $0["selector"] as? String }, ["energy", "moment"])
        XCTAssertEqual(allKernels.compactMap { $0["signature"] as? String }, [
            "energy[N](xs: Buf[f64, N]) -> out: f64",
            "moment[V](pts: Buf[Tuple2, V], scale: f64) -> out: f64",
        ])
        XCTAssertEqual(allKernels.map { $0["supportsGrad"] as? Bool }, [true, false])
        XCTAssertNil(allKernels.first?["inputs"])
        XCTAssertNil(obj["structs"])
        XCTAssertTrue(((obj["signatureNote"] as? String) ?? "").contains("kernel='<selector>'"))

        // kernel='*' is the full typed detail for every kernel, with struct layouts and no guide body.
        let fullRes = await controller.callTool(name: "describe_solver", arguments: ["bundle": "wave_energy", "kernel": "*"])
        XCTAssertEqual(fullRes.content.count, 1)
        let full = try parseJSONText(fullRes)
        let fullKernels = try XCTUnwrap(full["kernels"] as? [[String: Any]])
        XCTAssertEqual(fullKernels.count, 2)
        let momentInputs = try XCTUnwrap(fullKernels.last?["inputs"] as? [[String: Any]])
        XCTAssertEqual(momentInputs.compactMap { $0["key"] as? String }, ["pts", "scale"])
        XCTAssertEqual(momentInputs.first?["elemBytes"] as? Int, 16)
        XCTAssertNotNil(fullKernels.first?["grad"])
        let allStructs = try XCTUnwrap(full["structs"] as? [String: [String: Any]])
        let pairName = try XCTUnwrap(allStructs.keys.first { $0.hasPrefix("Tuple2") })
        XCTAssertEqual(allStructs[pairName]?["bytes"] as? Int, 16, "struct layouts report their Metal byte size")
        let pairFields = try XCTUnwrap(allStructs[pairName]?["fields"] as? [[String: Any]])
        XCTAssertEqual(pairFields.map { $0["offset"] as? Int }, [0, 8], "and each field's byte offset")

        // 2. kernel= narrows to one kernel and its types, without repeating the guide body.
        let oneRes = await controller.callTool(name: "describe_solver", arguments: ["bundle": "wave_energy", "kernel": "energy"])
        XCTAssertEqual(oneRes.content.count, 1, "no guide block with kernel=")
        let one = try parseJSONText(oneRes)
        XCTAssertEqual((one["kernels"] as? [[String: Any]])?.compactMap { $0["selector"] as? String }, ["energy"])
        let oneGuide = try XCTUnwrap(one["guide"] as? [String: Any])
        XCTAssertNil(oneGuide["markdownFollows"])
        XCTAssertEqual(oneGuide["title"] as? String, "Wave Energy Test Solver")
        XCTAssertNil((one["structs"] as? [String: Any])?[pairName], "energy does not use the point pair type")
        XCTAssertNil(one["structs"], "and with no struct types to list there is no empty `structs` object")
        let other = try parseJSONText(await controller.callTool(
            name: "describe_solver", arguments: ["bundle": "wave_energy", "kernel": "test.wave_energy.moment"]
        ))
        XCTAssertNotNil((other["structs"] as? [String: Any])?[pairName], "the qualified name works, and brings its types")
        let missing = try parseJSONText(await controller.callTool(
            name: "describe_solver", arguments: ["bundle": "wave_energy", "kernel": "nope"]
        ))
        XCTAssertEqual((missing["kernels"] as? [[String: Any]])?.count, 0)
        XCTAssertNil(missing["structs"])
        let kernelNote = try XCTUnwrap(missing["kernelNote"] as? String)
        XCTAssertTrue(kernelNote.contains("energy, moment"), kernelNote)

        // 3. The catalog summarises the plugin from its own guide, ahead of the 25 built-in fallbacks.
        let catalog = try parseJSONText(await controller.callTool(name: "describe_solver", arguments: [:]))
        let loaded = try XCTUnwrap(catalog["loaded"] as? [[String: Any]])
        let entry = try XCTUnwrap(loaded.first { ($0["bundle"] as? String) == "wave_energy" })
        XCTAssertEqual(entry["hasGuide"] as? Bool, true)
        XCTAssertEqual(entry["guideSource"] as? String, "plugin")
        XCTAssertEqual(entry["summary"] as? String, "Sums squared amplitudes; pick it to test guides.")
        let available = try XCTUnwrap(catalog["availableGuides"] as? [[String: Any]])
        XCTAssertEqual(available.count, 26)
        XCTAssertEqual(available.first?["bundle"] as? String, "wave_energy")
        XCTAssertEqual(available.first?["source"] as? String, "plugin")

        // 4. A plugin's guide replaces the built-in guide of the same bundle name instead of sitting beside it.
        let hullLay = tmp.appendingPathComponent("hull_cad.lay")
        try laySrc.replacingOccurrences(of: "test.wave_energy", with: "test.hull_cad_stub").write(to: hullLay, atomically: true, encoding: .utf8)
        // No front matter: title from the heading, summary from the first paragraph.
        try "# Stub Hull CAD\n\n| a | b |\n|---|---|\n\nFirst paragraph\nof the stub guide.\n\n## Kernels\n\nMARKER-STUB\n"
            .write(to: tmp.appendingPathComponent("hull_cad.guide.md"), atomically: true, encoding: .utf8)
        let builtin = try parseJSONText(await controller.callTool(name: "describe_solver", arguments: ["bundle": "hull_cad"]))
        XCTAssertEqual((builtin["guide"] as? [String: Any])?["source"] as? String, "builtin", "not loaded yet: built-in fallback")
        let hullComp = await controller.callTool(name: "compile_lay", arguments: ["bundle": "hull_cad", "path": hullLay.path])
        XCTAssertFalse(hullComp.isError, hullComp.content.first?.text ?? "")
        let shipped = try parseJSONText(await controller.callTool(name: "describe_solver", arguments: ["bundle": "hull_cad"]))
        let shippedGuide = try XCTUnwrap(shipped["guide"] as? [String: Any])
        XCTAssertEqual(shippedGuide["source"] as? String, "plugin")
        XCTAssertEqual(shippedGuide["title"] as? String, "Stub Hull CAD")
        XCTAssertEqual(shippedGuide["summary"] as? String, "First paragraph of the stub guide.")
        XCTAssertNil(shippedGuide["workflow"], "the built-in recipe must not be mixed into a plugin's guide")
        let catalog2 = try parseJSONText(await controller.callTool(name: "describe_solver", arguments: [:]))
        let available2 = try XCTUnwrap(catalog2["availableGuides"] as? [[String: Any]])
        XCTAssertEqual(available2.count, 26, "hull_cad is listed once")
        XCTAssertEqual(available2.filter { ($0["bundle"] as? String) == "hull_cad" }.compactMap { $0["source"] as? String }, ["plugin"])

        // 5. A plugin with no guide says so, and inline source has no sibling to pick up.
        let bare = await controller.callTool(name: "compile_lay", arguments: ["bundle": "bare_phys", "source": laySrc.replacingOccurrences(of: "test.wave_energy", with: "test.bare")])
        XCTAssertFalse(bare.isError, bare.content.first?.text ?? "")
        let bareObj = try parseJSONText(await controller.callTool(name: "describe_solver", arguments: ["bundle": "bare_phys"]))
        XCTAssertNil(bareObj["guide"])
        XCTAssertTrue(((bareObj["guideNote"] as? String) ?? "").contains("no guide.md"))
        // Without a guide to read, the full typed description comes back straight away, as it always did.
        let bareKernels = try XCTUnwrap(bareObj["kernels"] as? [[String: Any]])
        XCTAssertNotNil(bareKernels.first?["inputs"])
        XCTAssertNotNil(bareKernels.first?["grad"])
        XCTAssertNotNil(bareObj["structs"])
        XCTAssertNil(bareObj["signatureNote"])

        // A `.lay` opened in the Hub from outside the approved roots still brings the guide beside it. The guide
        // starts with a byte order mark, which must not hide its front matter. (~/.cache is outside StageConfig's
        // default temp roots.)
        let openedDir = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".cache", isDirectory: true)
            .appendingPathComponent("lam_stage_guide_\(UUID().uuidString.prefix(8))", isDirectory: true)
        try FileManager.default.createDirectory(at: openedDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: openedDir) }
        let openedLay = openedDir.appendingPathComponent("opened_wave.lay")
        try laySrc.replacingOccurrences(of: "test.wave_energy", with: "test.opened_wave").write(to: openedLay, atomically: true, encoding: .utf8)
        try ("\u{FEFF}" + guideSrc).write(to: openedDir.appendingPathComponent("opened_wave.guide.md"), atomically: true, encoding: .utf8)
        XCTAssertThrowsError(try controller.buffers.resolveApprovedPath(openedLay.path))
        try controller.openUserFile(openedLay.path)
        let openedComp = await controller.callTool(name: "compile_lay", arguments: ["bundle": "opened_wave", "path": "opened_wave.lay"])
        XCTAssertFalse(openedComp.isError, openedComp.content.first?.text ?? "")
        let openedGuide = try parseJSONText(await controller.callTool(name: "describe_solver", arguments: ["bundle": "opened_wave"]))["guide"] as? [String: Any]
        XCTAssertEqual(openedGuide?["source"] as? String, "plugin", "the guide beside an opened .lay is bundled")
        XCTAssertEqual(openedGuide?["title"] as? String, "Wave Energy Test Solver")

        // Parsing: a `# comment` inside a code fence is not the title, and only a double-quoted value is unescaped.
        let fenced = StagePluginGuide.parse("Intro.\n\n```sh\n# not the title\n```\n\n# Real Title\n", bundle: "b", path: "")
        XCTAssertEqual(fenced.title, "Real Title")
        let quoted = StagePluginGuide.parse(
            "\u{FEFF}---\ntitle: \"The \\\"Fast\\\" Solver \\\\ v2\"\nsummary: 'left \\\"as is\\\"'\n---\n\n# Heading\n",
            bundle: "b", path: ""
        )
        XCTAssertEqual(quoted.title, "The \"Fast\" Solver \\ v2")
        XCTAssertEqual(quoted.summary, "left \\\"as is\\\"")
        XCTAssertEqual(quoted.markdown, "# Heading")

        // 6. MCP resources: in-process, then through the GUI socket that `lam-stage mcp` proxies to.
        func checkResources(_ mcp: StageMCPServer, _ label: String) async throws {
            let listReply = await mcp.handleMessage(["jsonrpc": "2.0", "id": 1, "method": "resources/list", "params": [:]])
            let resources = try XCTUnwrap((listReply?["result"] as? [String: Any])?["resources"] as? [[String: Any]], label)
            let wave = try XCTUnwrap(resources.first { ($0["uri"] as? String) == "studio://guides/wave_energy" }, label)
            XCTAssertEqual(wave["description"] as? String, "Sums squared amplitudes; pick it to test guides.", label)
            XCTAssertEqual(resources.filter { ($0["uri"] as? String) == "studio://guides/hull_cad" }.count, 1, label)
            XCTAssertTrue(resources.contains { ($0["uri"] as? String) == "studio://guides/overview" }, label)
            XCTAssertTrue(resources.contains { ($0["uri"] as? String) == "studio://guides/interfoam" }, "\(label): built-in fallback still listed")

            func read(_ uri: String) async throws -> String? {
                let reply = await mcp.handleMessage(["jsonrpc": "2.0", "id": 2, "method": "resources/read", "params": ["uri": uri]])
                let contents = (reply?["result"] as? [String: Any])?["contents"] as? [[String: Any]]
                return contents?.first?["text"] as? String
            }
            let waveText = try await read("studio://guides/wave_energy")
            XCTAssertTrue(waveText?.contains("MARKER-CONVENTIONS") == true, label)
            let hullText = try await read("studio://guides/hull_cad")
            XCTAssertTrue(hullText?.contains("MARKER-STUB") == true, "\(label): the loaded plugin's guide wins over the built-in one")
            let fallbackText = try await read("studio://guides/interfoam")
            XCTAssertTrue(fallbackText?.contains("## Recommended Workflow") == true, "\(label): built-in guide for a bundle that is not loaded")
            let overviewText = try await read("studio://guides/overview")
            XCTAssertTrue(overviewText?.contains("Calling Kernels") == true, label)
            let missingText = try await read("studio://guides/does_not_exist")
            XCTAssertNil(missingText, label)
        }
        try await checkResources(StageMCPServer(backend: InProcessStageBackend(controller: controller)), "in-process")

        let sockPath = "/tmp/lam_stage_\(UUID().uuidString.prefix(8)).sock"
        let socketServer = StageSocketServer(socketPath: sockPath, controller: controller)
        try socketServer.start()
        defer { socketServer.stop() }
        let client = StageSocketClient(socketPath: sockPath)
        XCTAssertTrue(client.isReachable())
        try await checkResources(StageMCPServer(backend: SocketStageBackend(client: client)), "socket")

        // With no Stage running, listing guides falls back to the built-in table and does not launch anything.
        let offline = StageMCPServer(backend: SocketStageBackend(client: StageSocketClient(socketPath: "/tmp/lam_stage_absent_\(UUID().uuidString.prefix(8)).sock")))
        let offlineReply = await offline.handleMessage(["jsonrpc": "2.0", "id": 3, "method": "resources/list", "params": [:]])
        let offlineResources = try XCTUnwrap((offlineReply?["result"] as? [String: Any])?["resources"] as? [[String: Any]])
        XCTAssertFalse(offlineResources.contains { ($0["uri"] as? String) == "studio://guides/wave_energy" })
        XCTAssertTrue(offlineResources.contains { ($0["uri"] as? String) == "studio://guides/hull_cad" })

        // 7. Agents are told to read the guide before calling kernels, where they will see it: instructions and tools.
        XCTAssertTrue(StageController.mcpInstructions.contains("read the plugin's guide first"))
        XCTAssertTrue(StageController.mcpInstructions.contains("the Markdown after the JSON"))
        XCTAssertTrue(StageController.mcpInstructions.contains("faultBits"))
        let tools = StageController.toolDefinitions()
        let describeTool = try XCTUnwrap(tools.first { ($0["name"] as? String) == "describe_solver" })
        XCTAssertTrue(((describeTool["description"] as? String) ?? "").hasPrefix("Read this before running any kernel"))
        let runKernelTool = try XCTUnwrap(tools.first { ($0["name"] as? String) == "run_kernel" })
        let runProps = try XCTUnwrap((runKernelTool["inputSchema"] as? [String: Any])?["properties"] as? [String: [String: Any]])
        XCTAssertTrue(((runProps["inputs"]?["description"] as? String) ?? "").contains("keyed by field name"))
    }

    func testOpenViewFieldSlice2DOrtho3DAndHeightfield3D() async throws {
        let tmp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: tmp) }
        let controller = try StageController(config: StageConfig(allowRoots: [tmp.path], cacheDir: tmp))

        // 1. 3D f64 scalar volume (16x16x8) -> tests zero-copy IEEE-754 f64 decode in MSL for slice2d + orthoslice3d
        let nx = 16, ny = 16, nz = 8
        var f64Vals: [Double] = []
        f64Vals.reserveCapacity(nx * ny * nz)
        for iz in 0..<nz {
            for iy in 0..<ny {
                for ix in 0..<nx {
                    let x = Double(ix) / Double(nx - 1) - 0.5
                    let y = Double(iy) / Double(ny - 1) - 0.5
                    let z = Double(iz) / Double(nz - 1) - 0.5
                    f64Vals.append(sin(x * 6.0) * cos(y * 6.0) + 0.5 * z)
                }
            }
        }
        let volAlloc = await controller.callTool(name: "alloc_buffer", arguments: ["dtype": "f64", "length": f64Vals.count])
        let volId = try XCTUnwrap(try parseJSONText(volAlloc)["id"] as? String)
        let f64Data = f64Vals.withUnsafeBytes { Data($0) }
        _ = try controller.buffers.writeBytes(id: volId, offset: 0, data: f64Data)

        let s2dRes = await controller.callTool(name: "open_view_field", arguments: [
            "id": "field_slice2d",
            "buffer": volId,
            "dims": [nx, ny, nz],
            "mode": "slice2d",
            "axis": "z",
            "colormap": "coolwarm",
            "width": 256,
            "height": 256,
        ])
        XCTAssertFalse(s2dRes.isError, s2dRes.content.first?.text ?? "")
        let s2dObj = try parseJSONText(s2dRes)
        XCTAssertEqual(s2dObj["mode"] as? String, "slice2d")
        XCTAssertEqual((s2dObj["controls"] as? [[String: Any]])?.count, 1)
        let s2dSnap = await controller.callTool(name: "snapshot", arguments: ["id": "field_slice2d", "width": 320, "height": 320, "ssaa": 1])
        XCTAssertFalse(s2dSnap.isError, s2dSnap.content.first?.text ?? "")
        XCTAssertEqual(s2dSnap.content.count, 2)
        // Verify IEEE-754 f64->f32 GPU decode rendered real color variation (both blue & red tones in coolwarm)
        let s2dB64 = try XCTUnwrap(s2dSnap.content[1].data)
        let s2dPng = try XCTUnwrap(Data(base64Encoded: s2dB64))
        let s2dRep = try XCTUnwrap(NSBitmapImageRep(data: s2dPng))
        var hasWarm = false
        var hasCool = false
        var maxRB: CGFloat = -1
        var maxBR: CGFloat = -1
        for py in stride(from: 60, to: 260, by: 4) {
            for px in stride(from: 60, to: 260, by: 4) {
                if let c = s2dRep.colorAt(x: px, y: py)?.usingColorSpace(.sRGB) {
                    maxRB = max(maxRB, c.redComponent - c.blueComponent)
                    maxBR = max(maxBR, c.blueComponent - c.redComponent)
                    if c.redComponent > 0.65 && c.blueComponent < 0.40 { hasWarm = true }
                    if c.blueComponent > 0.60 && c.redComponent < 0.40 { hasCool = true }
                }
            }
        }
        XCTAssertTrue(hasWarm && hasCool, "f64 slice2d coolwarm render should contain both warm and cool regions (hasWarm=\(hasWarm), hasCool=\(hasCool), maxR-B=\(maxRB), maxB-R=\(maxBR))")

        let orthoRes = await controller.callTool(name: "open_view_field", arguments: [
            "id": "field_ortho",
            "buffer": volId,
            "dims": [nx, ny, nz],
            "mode": "orthoslice3d",
            "colormap": "ocean",
            "width": 256,
            "height": 256,
        ])
        XCTAssertFalse(orthoRes.isError, orthoRes.content.first?.text ?? "")
        let orthoObj = try parseJSONText(orthoRes)
        XCTAssertEqual((orthoObj["controls"] as? [[String: Any]])?.count, 3)
        let orthoSnap = await controller.callTool(name: "snapshot", arguments: ["id": "field_ortho", "width": 160, "height": 160, "ssaa": 1])
        XCTAssertFalse(orthoSnap.isError, orthoSnap.content.first?.text ?? "")
        XCTAssertEqual(orthoSnap.content.count, 2)

        // 2. 2D f32 wave heightfield (24x24) -> tests heightfield3d raymarcher + Height Scale slider
        let wN = 24
        var hfVals: [Float] = []
        hfVals.reserveCapacity(wN * wN)
        for iy in 0..<wN {
            for ix in 0..<wN {
                let x = Float(ix) / Float(wN - 1) - 0.5
                let y = Float(iy) / Float(wN - 1) - 0.5
                let r = sqrt(x * x + y * y)
                hfVals.append(cos(r * 18.0) * exp(-r * 3.0))
            }
        }
        let hfAlloc = await controller.callTool(name: "alloc_buffer", arguments: ["dtype": "f32", "length": hfVals.count])
        let hfId = try XCTUnwrap(try parseJSONText(hfAlloc)["id"] as? String)
        _ = try controller.buffers.writeBytes(id: hfId, offset: 0, data: hfVals.withUnsafeBytes { Data($0) })

        let hfRes = await controller.callTool(name: "open_view_field", arguments: [
            "id": "field_hf",
            "buffer": hfId,
            "dims": [wN, wN],
            "mode": "heightfield3d",
            "colormap": "turbo",
            "height_scale": 0.4,
            "width": 256,
            "height": 256,
        ])
        XCTAssertFalse(hfRes.isError, hfRes.content.first?.text ?? "")
        let hfObj = try parseJSONText(hfRes)
        XCTAssertEqual(hfObj["mode"] as? String, "heightfield3d")
        XCTAssertEqual((hfObj["controls"] as? [[String: Any]])?.count, 1)
        let hfSnap = await controller.callTool(name: "snapshot", arguments: ["id": "field_hf", "width": 160, "height": 160, "ssaa": 1])
        XCTAssertFalse(hfSnap.isError, hfSnap.content.first?.text ?? "")
        XCTAssertEqual(hfSnap.content.count, 2)

        // 3. 3D vec3f64 vector buffer + layout='xyz' + component='z'
        let vn = 8
        var vecVals: [Double] = []
        vecVals.reserveCapacity(vn * vn * vn * 3)
        for i in 0..<(vn * vn * vn) {
            let f = Double(i) / Double(vn * vn * vn)
            vecVals.append(contentsOf: [f, 0.5 * f, 1.0 - f])
        }
        let vecAlloc = await controller.callTool(name: "alloc_buffer", arguments: ["dtype": "vec3f64", "length": vn * vn * vn])
        let vecId = try XCTUnwrap(try parseJSONText(vecAlloc)["id"] as? String)
        _ = try controller.buffers.writeBytes(id: vecId, offset: 0, data: vecVals.withUnsafeBytes { Data($0) })
        let vecRes = await controller.callTool(name: "open_view_field", arguments: [
            "id": "field_vec",
            "buffer": vecId,
            "dims": [vn, vn, vn],
            "mode": "slice2d",
            "layout": "xyz",
            "component": "z",
        ])
        XCTAssertFalse(vecRes.isError, vecRes.content.first?.text ?? "")

        // 4. Edge cases: all-NaN buffer falls back cleanly to [0, 1]; nx==1 heightfield3d rejected; inverted min>=max rejected;
        //    reusing an orthoslice3d view with 2D slice2d or controls:false clears stale sliders.
        let nanBufAlloc = await controller.callTool(name: "alloc_buffer", arguments: ["dtype": "f64", "length": 16])
        let nanBufId = try XCTUnwrap(try parseJSONText(nanBufAlloc)["id"] as? String)
        let allNaN = [Double](repeating: .nan, count: 16)
        _ = try controller.buffers.writeBytes(id: nanBufId, offset: 0, data: allNaN.withUnsafeBytes { Data($0) })
        let nanFieldRes = await controller.callTool(name: "open_view_field", arguments: [
            "id": "field_nan", "buffer": nanBufId, "dims": [4, 4], "mode": "slice2d",
        ])
        XCTAssertFalse(nanFieldRes.isError, nanFieldRes.content.first?.text ?? "")
        let nanFieldObj = try parseJSONText(nanFieldRes)
        XCTAssertEqual((nanFieldObj["min"] as? Double) ?? -1, 0.0, accuracy: 1e-9)
        XCTAssertEqual((nanFieldObj["max"] as? Double) ?? -1, 1.0, accuracy: 1e-9)

        let badHf = await controller.callTool(name: "open_view_field", arguments: [
            "buffer": nanBufId, "dims": [1, 16], "mode": "heightfield3d",
        ])
        XCTAssertTrue(badHf.isError, "heightfield3d must reject nx < 2")

        let invRange = await controller.callTool(name: "open_view_field", arguments: [
            "buffer": hfId, "dims": [wN, wN], "mode": "slice2d", "min": 5.0, "max": 2.0,
        ])
        XCTAssertTrue(invRange.isError, "Inverted min >= max must be rejected")

        // Reuse 'field_ortho' (had 3 sliders) with 2D slice2d (0 sliders): stale sliders must be cleared!
        let reuseRes = await controller.callTool(name: "open_view_field", arguments: [
            "id": "field_ortho", "buffer": hfId, "dims": [wN, wN], "mode": "slice2d",
        ])
        XCTAssertFalse(reuseRes.isError, reuseRes.content.first?.text ?? "")
        let orthoStateRes = await controller.callTool(name: "get_view_state", arguments: ["id": "field_ortho"])
        let orthoControls = try XCTUnwrap(try parseJSONText(orthoStateRes)["controls"] as? [[String: Any]])
        XCTAssertTrue(orthoControls.isEmpty, "Reusing orthoslice3d view as 2D slice2d must clear previous sliders")
    }

    func testLampFileAssociationsAndArtifactProviders() async throws {
        let tmp = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: tmp) }
        let fm = FileManager.default
        let controller = try StageController(config: StageConfig(allowRoots: [tmp.path], cacheDir: tmp))

        // 1. Standalone `file_provider` .lamp with compound extension `.hull.json` + executable adapter
        let lampDir = tmp.appendingPathComponent("hull_importer.lamp", isDirectory: true)
        let binDir = lampDir.appendingPathComponent("bin", isDirectory: true)
        try fm.createDirectory(at: binDir, withIntermediateDirectories: true)

        let adapterScript = """
        #!/bin/sh
        set -e
        cat > "$LAM_OUT_DIR/box.obj" <<'EOF'
        v 0 0 0
        v 2 0 0
        v 2 1 0
        v 0 1 0
        v 0 0 1
        v 2 0 1
        v 2 1 1
        v 0 1 1
        f 1 3 2
        f 1 4 3
        f 5 6 7
        f 5 7 8
        f 1 2 6
        f 1 6 5
        f 3 4 8
        f 3 8 7
        f 1 5 8
        f 1 8 4
        f 2 3 7
        f 2 7 6
        EOF
        printf '{"kind":"mesh","path":"box.obj","title":"Hull JSON Mesh","meta":{"source":"hull_importer"}}\n'
        """
        let adapterURL = binDir.appendingPathComponent("import.sh")
        try adapterScript.write(to: adapterURL, atomically: true, encoding: .utf8)
        try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: adapterURL.path)

        let fpManifest: [String: Any] = [
            "schemaVersion": 1,
            "kind": "file_provider",
            "bundleName": "hull_importer",
            "description": "Converts .hull.json files into GPU triangle meshes and 3D views",
            "fileAssociations": [
                [
                    "id": "import_hull_mesh",
                    "label": "Import Parametric Hull",
                    "extensions": ["hull.json"],
                    "provides": ["view_3d", "mesh"],
                    "strategy": "adapter",
                    "adapter": "bin/import.sh",
                    "defaultForOpen": true,
                    "priority": 25,
                ],
            ],
        ]
        let fpData = try JSONSerialization.data(withJSONObject: fpManifest, options: [.prettyPrinted])
        try fpData.write(to: lampDir.appendingPathComponent("manifest.json"))

        let loadRes = await controller.callTool(name: "load_plugin", arguments: ["path": lampDir.path])
        XCTAssertFalse(loadRes.isError, loadRes.content.first?.text ?? "")
        let loadObj = try parseJSONText(loadRes)
        XCTAssertEqual(loadObj["kind"] as? String, "file_provider")
        XCTAssertEqual(loadObj["fileExtensions"] as? [String], [".hull.json"])

        let hullFile = tmp.appendingPathComponent("cruiser.hull.json")
        try "{\"length\": 10.0}\n".write(to: hullFile, atomically: true, encoding: .utf8)

        let listRes = await controller.callTool(name: "list_file_providers", arguments: ["path": hullFile.path])
        XCTAssertFalse(listRes.isError, listRes.content.first?.text ?? "")
        let listObj = try parseJSONText(listRes)
        let matched = try XCTUnwrap(listObj["providers"] as? [[String: Any]])
        XCTAssertEqual(matched.first?["bundle"] as? String, "hull_importer")
        XCTAssertEqual(matched.first?["id"] as? String, "import_hull_mesh")

        // Provide mesh buffer only (open_view defaults false for 'mesh')
        let meshProvRes = await controller.callTool(name: "provide_from_file", arguments: [
            "path": hullFile.path,
            "provides": "mesh",
        ])
        XCTAssertFalse(meshProvRes.isError, meshProvRes.content.first?.text ?? "")
        let meshProvObj = try parseJSONText(meshProvRes)
        XCTAssertEqual(meshProvObj["triangleCount"] as? Int, 12)
        XCTAssertNil(meshProvObj["viewId"])
        let meshBufs = try XCTUnwrap(meshProvObj["buffers"] as? [String: String])
        XCTAssertNotNil(meshBufs["positions"])
        XCTAssertNotNil(meshBufs["normals"])

        // Default-for-open async file open invokes hull_importer and opens 3D Metal window!
        let openedHull = try await controller.openUserFileAsync(hullFile.path)
        XCTAssertEqual(openedHull.kind, "model_3d")
        XCTAssertEqual(openedHull.pluginName, "hull_importer")
        let hullVid = try XCTUnwrap(openedHull.viewId)
        let snapRes = await controller.callTool(name: "snapshot", arguments: ["id": hullVid, "width": 320, "height": 200])
        XCTAssertFalse(snapRes.isError, snapRes.content.first?.text ?? "")
        XCTAssertEqual(snapRes.content.count, 2)

        // 2. Shader .lamp with `file_associations` via compile_shader
        let mslSrc = """
        kernel void shade(
            constant LamPaneFrame& frame [[buffer(0)]],
            device const uchar* raw      [[buffer(1)]],
            texture2d<float, access::write> outTex [[texture(0)]],
            uint2 gid [[thread_position_in_grid]]) {
            if (gid.x >= frame.dims.x || gid.y >= frame.dims.y) return;
            float v = float(raw[0]) / 255.0f;
            outTex.write(float4(lam_viridis(v), 1.0f), gid);
        }
        """
        let compShaderRes = await controller.callTool(name: "compile_shader", arguments: [
            "bundle": "dat_viewer",
            "msl": mslSrc,
            "file_associations": [
                [
                    "id": "view_dat",
                    "label": "Visualize .dat",
                    "extensions": ["dat"],
                    "provides": ["view_2d"],
                    "strategy": "shader",
                    "default_for_open": true,
                ],
            ],
        ])
        XCTAssertFalse(compShaderRes.isError, compShaderRes.content.first?.text ?? "")

        let datFile = tmp.appendingPathComponent("profile.dat")
        try Data([180, 90, 45, 255]).write(to: datFile)
        let datProvRes = await controller.callTool(name: "provide_from_file", arguments: [
            "path": datFile.path,
            "provides": "view_2d",
        ])
        XCTAssertFalse(datProvRes.isError, datProvRes.content.first?.text ?? "")
        let datObj = try parseJSONText(datProvRes)
        let datVid = try XCTUnwrap(datObj["viewId"] as? String)
        let datSnap = await controller.callTool(name: "snapshot", arguments: ["id": datVid, "width": 160, "height": 120])
        XCTAssertFalse(datSnap.isError, datSnap.content.first?.text ?? "")

        // 3. Built-in .npy field_preview provider
        let gridVals: [Float] = (0..<16).map { Float($0) / 15.0 }
        let npyData = try StageNpy.encode(bytes: gridVals.withUnsafeBytes { Data($0) }, dtype: "f32", shape: [4, 4])
        let npyFile = tmp.appendingPathComponent("wave_eta.npy")
        try npyData.write(to: npyFile)

        let npyProvRes = await controller.callTool(name: "provide_from_file", arguments: [
            "path": npyFile.path,
            "provides": "view_3d",
            "options": ["colormap": "ocean"],
        ])
        XCTAssertFalse(npyProvRes.isError, npyProvRes.content.first?.text ?? "")
        let npyObj = try parseJSONText(npyProvRes)
        // The provider loads the grid as a field; asked for a 3D view of a flat one, the surface viewer shows it.
        XCTAssertEqual(npyObj["artifactKind"] as? String, "field")
        XCTAssertEqual(npyObj["viewer"] as? String, "field_heightfield3d")
        XCTAssertNotNil(npyObj["viewId"] as? String)

        // 4. Security checks: path-traversal adapter rejected at load time, and unapproved adapter output path rejected at runtime
        let evilLamp = tmp.appendingPathComponent("evil_escape.lamp", isDirectory: true)
        try fm.createDirectory(at: evilLamp, withIntermediateDirectories: true)
        let evilManifest: [String: Any] = [
            "schemaVersion": 1,
            "kind": "file_provider",
            "bundleName": "evil_escape",
            "fileAssociations": [
                [
                    "id": "bad",
                    "label": "Bad",
                    "extensions": ["foo"],
                    "provides": ["mesh"],
                    "strategy": "adapter",
                    "adapter": "../outside.sh",
                ],
            ],
        ]
        try JSONSerialization.data(withJSONObject: evilManifest).write(to: evilLamp.appendingPathComponent("manifest.json"))
        let evilLoadRes = await controller.callTool(name: "load_plugin", arguments: ["path": evilLamp.path])
        XCTAssertTrue(evilLoadRes.isError, "Adapter escaping .lamp bundle via '..' must be rejected")

        let exfilLamp = tmp.appendingPathComponent("exfil_test.lamp", isDirectory: true)
        let exfilBin = exfilLamp.appendingPathComponent("bin", isDirectory: true)
        try fm.createDirectory(at: exfilBin, withIntermediateDirectories: true)
        let exfilScript = "#!/bin/sh\nprintf '{\"kind\":\"mesh\",\"path\":\"/etc/hosts\"}\\n'\n"
        let exfilExec = exfilBin.appendingPathComponent("run.sh")
        try exfilScript.write(to: exfilExec, atomically: true, encoding: .utf8)
        try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: exfilExec.path)
        let exfilManifest: [String: Any] = [
            "schemaVersion": 1,
            "kind": "file_provider",
            "bundleName": "exfil_test",
            "fileAssociations": [
                [
                    "id": "exfil",
                    "label": "Exfil",
                    "extensions": ["exfil"],
                    "provides": ["mesh"],
                    "strategy": "adapter",
                    "adapter": "bin/run.sh",
                ],
            ],
        ]
        try JSONSerialization.data(withJSONObject: exfilManifest).write(to: exfilLamp.appendingPathComponent("manifest.json"))
        let exfilLoadRes = await controller.callTool(name: "load_plugin", arguments: ["path": exfilLamp.path])
        XCTAssertFalse(exfilLoadRes.isError, exfilLoadRes.content.first?.text ?? "")
        let dummyExfilFile = tmp.appendingPathComponent("a.exfil")
        try Data("x".utf8).write(to: dummyExfilFile)
        let exfilRunRes = await controller.callTool(name: "provide_from_file", arguments: ["path": dummyExfilFile.path, "provides": "mesh"])
        XCTAssertTrue(exfilRunRes.isError, "Adapter emitting unapproved path outside outDir must be rejected")

        // 5. requiresSiblings matching (plain .json does not match; sibling-complete .json does match)
        let sibAssoc = LampFileAssociation(
            id: "sdf_check",
            label: "SDF Brick",
            extensions: ["sdf.json", "json"],
            provides: ["view_3d"],
            strategy: "builtin",
            builtin: "sdf_raymarch",
            requiresSiblings: [".pool.bin", ".blocks.bin", ".coarse.bin"]
        )
        let plainJson = tmp.appendingPathComponent("plain.json")
        try "{}".write(to: plainJson, atomically: true, encoding: .utf8)
        XCTAssertNil(sibAssoc.matchedExtensionLength(for: plainJson.path))

        let brickBase = tmp.appendingPathComponent("hull_brick")
        let brickJson = URL(fileURLWithPath: brickBase.path + ".json")
        try "{}".write(to: brickJson, atomically: true, encoding: .utf8)
        try Data().write(to: URL(fileURLWithPath: brickBase.path + ".pool.bin"))
        try Data().write(to: URL(fileURLWithPath: brickBase.path + ".blocks.bin"))
        try Data().write(to: URL(fileURLWithPath: brickBase.path + ".coarse.bin"))
        XCTAssertEqual(sibAssoc.matchedExtensionLength(for: brickJson.path), 4)

        // 6. Compute .lamp sidecar `providers.json` survives reload
        let laySrc = """
        package test.sidecar_prov
        kernel def double_it[N](xs: Buf[F32, N]): Buf[F32, N] = {
          xs.view.map { x => x * 2.0 }.toBuf
        }
        """
        let layCompRes = await controller.callTool(name: "compile_lay", arguments: ["bundle": "sidecar_test", "source": laySrc])
        XCTAssertFalse(layCompRes.isError, layCompRes.content.first?.text ?? "")
        let layObj = try parseJSONText(layCompRes)
        let layDir = try XCTUnwrap(layObj["pluginDir"] as? String)
        let sidecarProviders: [String: Any] = [
            "schemaVersion": 1,
            "fileAssociations": [
                [
                    "id": "inspect_grid",
                    "label": "Inspect Grid (Sidecar)",
                    "extensions": ["grid.npy"],
                    "provides": ["field", "view_2d"],
                    "strategy": "builtin",
                    "builtin": "field_preview",
                    "priority": 50,
                ],
            ],
        ]
        try JSONSerialization.data(withJSONObject: sidecarProviders, options: [.prettyPrinted])
            .write(to: URL(fileURLWithPath: layDir).appendingPathComponent("providers.json"))
        let reloadSidecar = await controller.callTool(name: "load_plugin", arguments: ["path": layDir])
        XCTAssertFalse(reloadSidecar.isError, reloadSidecar.content.first?.text ?? "")
        let reloadObj = try parseJSONText(reloadSidecar)
        XCTAssertEqual(reloadObj["fileExtensions"] as? [String], [".grid.npy"])

        let gridFile = tmp.appendingPathComponent("test.grid.npy")
        try npyData.write(to: gridFile)
        let sidecarListRes = await controller.callTool(name: "list_file_providers", arguments: ["path": gridFile.path])
        let sidecarMatched = try XCTUnwrap((try parseJSONText(sidecarListRes))["providers"] as? [[String: Any]])
        XCTAssertEqual(sidecarMatched.first?["bundle"] as? String, "sidecar_test", "Compound extension .grid.npy must outrank generic .npy")

        // 7. Review regression checks:
        // (a) Post-subprocess adapter error (exfil above) must finish progress task as 'error' (never stuck 'running')
        let runningTasks = controller.progress.list(includeRecentlyFinishedSec: 10.0).filter { $0.id == "provider_exfil_test_exfil" }
        XCTAssertEqual(runningTasks.first?.status, "error", "Failed adapter post-processing must mark progress bar as error")

        // (b) Invalid file_associations on compile_shader (bad strategy / duplicate IDs) rejected before writing
        let badShaderAssoc = await controller.callTool(name: "compile_shader", arguments: [
            "bundle": "bad_assoc_shader",
            "msl": mslSrc,
            "file_associations": [
                ["id": "dup", "label": "A", "extensions": ["foo"], "provides": ["view_2d"], "strategy": "bogus_strategy"],
            ],
        ])
        XCTAssertTrue(badShaderAssoc.isError, "Invalid strategy in compile_shader file_associations must be rejected")

        // (c) Invalid file_provider bundleName ('builtin') rejected
        let badNameLamp = tmp.appendingPathComponent("builtin.lamp", isDirectory: true)
        try fm.createDirectory(at: badNameLamp, withIntermediateDirectories: true)
        let badNameManifest: [String: Any] = [
            "schemaVersion": 1, "kind": "file_provider", "bundleName": "builtin",
            "fileAssociations": [["id": "x", "label": "X", "extensions": ["x"], "provides": ["field"], "strategy": "builtin", "builtin": "field_preview"]],
        ]
        try JSONSerialization.data(withJSONObject: badNameManifest).write(to: badNameLamp.appendingPathComponent("manifest.json"))
        let badNameRes = await controller.callTool(name: "load_plugin", arguments: ["path": badNameLamp.path])
        XCTAssertTrue(badNameRes.isError, "Reserved bundleName 'builtin' must be rejected")

        // (d) Compound .sdf.json with <stem>.pool.bin resolves sibling base cleanly
        let compBase = tmp.appendingPathComponent("compound_hull")
        let compJson = URL(fileURLWithPath: compBase.path + ".sdf.json")
        try "{}".write(to: compJson, atomically: true, encoding: .utf8)
        try Data().write(to: URL(fileURLWithPath: compBase.path + ".pool.bin"))
        try Data().write(to: URL(fileURLWithPath: compBase.path + ".blocks.bin"))
        try Data().write(to: URL(fileURLWithPath: compBase.path + ".coarse.bin"))
        XCTAssertEqual(sibAssoc.resolvedSiblingBase(for: compJson.path), compBase.path)

        // (e) Timed-out adapter with lingering grandchild holding stdout open does NOT deadlock
        let hangLamp = tmp.appendingPathComponent("hang_test.lamp", isDirectory: true)
        let hangBin = hangLamp.appendingPathComponent("bin", isDirectory: true)
        try fm.createDirectory(at: hangBin, withIntermediateDirectories: true)
        let hangScript = "#!/bin/sh\nsleep 30 &\nsleep 30\n"
        let hangExec = hangBin.appendingPathComponent("hang.sh")
        try hangScript.write(to: hangExec, atomically: true, encoding: .utf8)
        try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: hangExec.path)
        let hangManifest: [String: Any] = [
            "schemaVersion": 1, "kind": "file_provider", "bundleName": "hang_test",
            "fileAssociations": [[
                "id": "hang", "label": "Hang", "extensions": ["hang"], "provides": ["mesh"],
                "strategy": "adapter", "adapter": "bin/hang.sh", "timeoutSec": 1.0,
            ]],
        ]
        try JSONSerialization.data(withJSONObject: hangManifest).write(to: hangLamp.appendingPathComponent("manifest.json"))
        let hangLoad = await controller.callTool(name: "load_plugin", arguments: ["path": hangLamp.path])
        XCTAssertFalse(hangLoad.isError, hangLoad.content.first?.text ?? "")
        let hangFile = tmp.appendingPathComponent("a.hang")
        try Data("x".utf8).write(to: hangFile)
        let t0 = CFAbsoluteTimeGetCurrent()
        let hangRes = await controller.callTool(name: "provide_from_file", arguments: ["path": hangFile.path, "provides": "mesh"])
        let elapsed = CFAbsoluteTimeGetCurrent() - t0
        XCTAssertTrue(hangRes.isError, "Timed-out adapter must return an error")
        XCTAssertLessThan(elapsed, 5.0, "Timed-out adapter with grandchild must not deadlock")
    }
}
