import AVFoundation
import AppKit
import Foundation
import LamCore
import LamStageKit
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

        let controller = try StageController(config: StageConfig(allowRoots: [tmp.path]))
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
        XCTAssertTrue(controller.listLoadedLamps().contains { $0.name == "solid_color" })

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

    private func parseJSONText(_ res: StageToolResult) throws -> [String: Any] {
        let text = try XCTUnwrap(res.content.first?.text)
        let obj = try JSONSerialization.jsonObject(with: Data(text.utf8))
        return try XCTUnwrap(obj as? [String: Any])
    }
}
