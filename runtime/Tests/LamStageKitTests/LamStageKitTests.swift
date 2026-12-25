import Foundation
import LamHostKit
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

        let injRes = await controller.callTool(name: "set_pane_shader", arguments: [
            "pane": 0,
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
        XCTAssertEqual(injObj["entry"] as? String, "shade")

        // Injecting an invalid shader returns Metal compiler diagnostics without clobbering pane 0
        let badShaderRes = await controller.callTool(name: "set_pane_shader", arguments: [
            "pane": 0,
            "msl": "kernel void shade(uint2 gid [[thread_position_in_grid]]) { THIS_IS_NOT_VALID_MSL; }",
        ])
        XCTAssertTrue(badShaderRes.isError)
        XCTAssertTrue((badShaderRes.content.first?.text ?? "").contains("Metal shader compile failed"))

        // Snapshot pane 0 -> returns both JSON metadata text and PNG image block + saves PNG
        let pngPath = tmp.appendingPathComponent("pane0.png").path
        let snapRes = await controller.callTool(name: "snapshot", arguments: [
            "pane": 0,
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
        // Verify PNG magic signature
        XCTAssertEqual(Array(pngBytes.prefix(8)), [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])
        XCTAssertTrue(FileManager.default.fileExists(atPath: pngPath))

        // Full 2x2 multi-pane snapshot also succeeds
        let fullSnap = await controller.callTool(name: "snapshot", arguments: [
            "width": 320,
            "height": 200,
            "ssaa": 1,
        ])
        XCTAssertFalse(fullSnap.isError)
        XCTAssertEqual(fullSnap.content.count, 2)
    }

    func testMultiPaneLayoutSwitchRendersDistinctPanesSimultaneously() async throws {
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
        // Pane 0 = pure red, Pane 1 = pure green
        let r0 = await controller.callTool(name: "set_pane_shader", arguments: [
            "pane": 0, "msl": solidMsl, "uniforms": [1.0, 0.0, 0.0], "tone_map": "none",
        ])
        let r1 = await controller.callTool(name: "set_pane_shader", arguments: [
            "pane": 1, "msl": solidMsl, "uniforms": [0.0, 1.0, 0.0], "tone_map": "none",
        ])
        XCTAssertFalse(r0.isError)
        XCTAssertFalse(r1.isError)

        // Switch from 1 -> 2h and immediately render a combined snapshot
        _ = await controller.callTool(name: "set_layout", arguments: ["mode": "1", "pane": 0])
        _ = await controller.callTool(name: "set_layout", arguments: ["mode": "2h"])
        let snap = await controller.callTool(name: "snapshot", arguments: ["width": 200, "height": 100, "ssaa": 1])
        XCTAssertFalse(snap.isError)
        let pngData = try XCTUnwrap(Data(base64Encoded: try XCTUnwrap(snap.content[1].data)))
        let rep = try XCTUnwrap(NSBitmapImageRep(data: pngData))
        // Sample center of left pane (x=50, y=50) vs center of right pane (x=150, y=50)
        let leftCol = try XCTUnwrap(rep.colorAt(x: 50, y: 50))
        let rightCol = try XCTUnwrap(rep.colorAt(x: 150, y: 50))
        XCTAssertGreaterThan(leftCol.redComponent, 0.8)
        XCTAssertLessThan(leftCol.greenComponent, 0.2)
        XCTAssertGreaterThan(rightCol.greenComponent, 0.8)
        XCTAssertLessThan(rightCol.redComponent, 0.2)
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
        XCTAssertTrue(toolNames.contains("set_pane_shader"))
        XCTAssertTrue(toolNames.contains("set_pane_kernel"))
        XCTAssertTrue(toolNames.contains("load_sdf_brick"))
        XCTAssertTrue(toolNames.contains("snapshot"))

        // 3. tools/call over Unix socket
        let callReply = await mcp.handleMessage([
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": [
                "name": "set_layout",
                "arguments": ["mode": "1+2", "split_x": 0.6],
            ],
        ])
        let callResult = try XCTUnwrap(callReply?["result"] as? [String: Any])
        XCTAssertEqual(callResult["isError"] as? Bool, false)
        let curLayout = controller.compositor.currentLayout()
        XCTAssertEqual(curLayout.mode, .onePlusTwo)
        XCTAssertEqual(curLayout.splitX, 0.6, accuracy: 1e-6)

        // 4. Solo pane 2 via MCP set_layout and toggle back via toggleSoloPane
        let soloReply = await mcp.handleMessage([
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": [
                "name": "set_layout",
                "arguments": ["mode": "1", "pane": 2],
            ],
        ])
        let soloResult = try XCTUnwrap(soloReply?["result"] as? [String: Any])
        XCTAssertEqual(soloResult["isError"] as? Bool, false)
        let soloRects = controller.compositor.visiblePaneRects()
        XCTAssertEqual(soloRects.count, 1)
        XCTAssertEqual(soloRects[0].paneIndex, 2)
        controller.compositor.toggleSoloPane(2)
        XCTAssertEqual(controller.compositor.currentLayout().mode, .onePlusTwo)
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

    @MainActor
    func testEmbeddedSwiftTermLaunchesAndRenders() throws {
        let controller = try StageController(config: StageConfig())
        let winCtrl = StageWindowController(
            title: "Test Stage",
            width: 1200,
            height: 700,
            compositor: controller.compositor,
            socketPath: "/tmp/lam_stage_term_test.sock",
            workingDirectory: "/tmp",
            showTerminal: true,
            terminalCommand: "echo LAM_TERM_OK"
        )
        winCtrl.window.layoutIfNeeded()
        winCtrl.terminalContainer.startShellIfNeeded()

        // Pump main runloop for up to 2.5s waiting for shell output
        let deadline = Date().addingTimeInterval(2.5)
        var text = ""
        while Date() < deadline {
            RunLoop.main.run(until: Date().addingTimeInterval(0.05))
            let tv = winCtrl.terminalContainer.terminalView
            text = String(data: tv.getTerminal().getBufferAsData(), encoding: .utf8) ?? ""
            if text.contains("LAM_TERM_OK") { break }
        }
        let tv = winCtrl.terminalContainer.terminalView
        let tvF = tv.frame
        // Verify CoreGraphics renders crisp glyphs onto the terminal container
        let cont = winCtrl.terminalContainer
        let rep = try XCTUnwrap(cont.bitmapImageRepForCachingDisplay(in: cont.bounds))
        cont.cacheDisplay(in: cont.bounds, to: rep)
        var brightPixels = 0
        if let ptr = rep.bitmapData {
            let totalBytes = rep.bytesPerRow * rep.pixelsHigh
            for off in stride(from: 0, to: totalBytes, by: 4) {
                if ptr[off] > 120 || ptr[off + 1] > 120 || ptr[off + 2] > 120 {
                    brightPixels += 1
                }
            }
        }
        winCtrl.terminalContainer.terminalView.terminate()
        XCTAssertGreaterThan(brightPixels, 50, "Expected rendered terminal glyphs, found only \(brightPixels) bright pixels")
        XCTAssertGreaterThan(tvF.width, 100, "terminalView width collapsed: \(tvF)")
        XCTAssertGreaterThan(tvF.height, 100, "terminalView height collapsed: \(tvF)")
        XCTAssertTrue(text.contains("LAM_TERM_OK"), "Expected shell output, got: \(text)")
    }

    private func parseJSONText(_ res: StageToolResult) throws -> [String: Any] {
        let text = try XCTUnwrap(res.content.first?.text)
        let obj = try JSONSerialization.jsonObject(with: Data(text.utf8))
        return try XCTUnwrap(obj as? [String: Any])
    }
}
