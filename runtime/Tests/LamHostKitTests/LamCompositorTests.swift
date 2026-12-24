import Foundation
import Metal
import XCTest
@testable import LamHostKit

final class LamCompositorTests: XCTestCase {
    private static func findLamBinary() throws -> String {
        try LamHostKitTests.findLamBinary()
    }

    private static func runtimeJSDir() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("js/packages/runtime")
    }

    private static func buildRenderPlugin(in tmpDir: URL) throws -> URL {
        let lamBin = try findLamBinary()
        let layURL = tmpDir.appendingPathComponent("m3_render.lay")
        let src = """
        package test.m3

        case class RGB(r: F32, g: F32, b: F32)
        case class RGBA(r: F32, g: F32, b: F32, a: F32)
        case class RenderCfg(
          width:        I32,
          height:       I32,
          jitterX:      F32,
          jitterY:      F32,
          tanHalfFov:   F32,
          outputLinear: Bool,
        )

        @render(
          width = rcfg.width,
          height = rcfg.height,
          format = RGB32F,
          jitter = (rcfg.jitterX, rcfg.jitterY),
          outputLinear = rcfg.outputLinear,
          toneMap = AcesNarkowicz(exposure = 1.12),
        )
        kernel def render_diag_edge[N](rcfg: RenderCfg): Buf[RGB, N] = {
          (0 until N).map { pix =>
            val px = pix % rcfg.width
            val py = pix / rcfg.width
            val u = (px * 1.0f + rcfg.jitterX) / (rcfg.width * 1.0f)
            val v = (py * 1.0f + rcfg.jitterY) / (rcfg.height * 1.0f)
            // Crisp diagonal edge with HDR linear radiance to exercise SSAA + ACES Narkowicz + sRGB
            val inside = (u * 0.85f + v * 0.52f) < 0.68f
            val r = select(inside, 1.40f, 0.12f)
            val g = select(inside, 0.72f, 0.28f)
            val b = select(inside, 0.24f, 0.55f)
            RGB(r, g, b)
          }.toBuf
        }

        @render(
          width = rcfg.width,
          height = rcfg.height,
          format = RGBA32F,
          jitter = (rcfg.jitterX, rcfg.jitterY),
          outputLinear = rcfg.outputLinear,
          toneMap = None,
        )
        kernel def render_alpha_badge[N](rcfg: RenderCfg): Buf[RGBA, N] = {
          (0 until N).map { pix =>
            val px = pix % rcfg.width
            val u = (px * 1.0f + rcfg.jitterX) / (rcfg.width * 1.0f)
            RGBA(0.2f + 0.6f * u, 0.8f, 0.4f, 0.5f)
          }.toBuf
        }
        """
        try src.write(to: layURL, atomically: true, encoding: .utf8)
        let pluginDir = tmpDir.appendingPathComponent("m3_render.lamplugin")
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: lamBin)
        proc.arguments = ["compile", "-target", "web", "-plugin", "-bundle", "m3_render", "-out", pluginDir.path, layURL.path]
        let pipe = Pipe()
        proc.standardError = pipe
        proc.standardOutput = pipe
        try proc.run()
        proc.waitUntilExit()
        if proc.terminationStatus != 0 {
            let out = String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
            throw LamHostError.metalFailure("lam compile failed: \(out)")
        }
        return pluginDir
    }

    private static func acesNarkowicz(_ v: Double, exposure: Double = 1.12) -> Double {
        let x = max(v, 0.0) * exposure
        return min(max((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0), 1.0)
    }

    private static func linToSrgb(_ x: Double) -> Double {
        let c = min(max(x, 0.0), 1.0)
        return (c <= 0.0031308) ? (12.92 * c) : min(max(1.055 * pow(c, 1.0 / 2.4) - 0.055, 0.0), 1.0)
    }

    private static func evalDiagReference(w: Int, h: Int, jitters: [(Float, Float)]) -> [Double] {
        var out = [Double](repeating: 0, count: w * h * 3)
        let n = Double(jitters.count)
        for py in 0..<h {
            for px in 0..<w {
                var r = 0.0, g = 0.0, b = 0.0
                for (jx, jy) in jitters {
                    let u = (Float(px) + jx) / Float(w)
                    let v = (Float(py) + jy) / Float(h)
                    let inside = (u * 0.85 + v * 0.52) < 0.68
                    r += inside ? 1.40 : 0.12
                    g += inside ? 0.72 : 0.28
                    b += inside ? 0.24 : 0.55
                }
                let idx = (py * w + px) * 3
                out[idx + 0] = linToSrgb(acesNarkowicz(r / n, exposure: 1.12))
                out[idx + 1] = linToSrgb(acesNarkowicz(g / n, exposure: 1.12))
                out[idx + 2] = linToSrgb(acesNarkowicz(b / n, exposure: 1.12))
            }
        }
        return out
    }

    // MARK: - 1. Multi-Viewport Underlay, Scale Reset, Idle 0% GPU, Overscan & 4-pass/8-pass SSAA Parity

    func testCompositorMultiViewportSSAAIdleZeroGPUAndParity() throws {
        guard let dev = MTLCreateSystemDefaultDevice(),
              let queue = dev.makeCommandQueue() else {
            throw XCTSkip("No Metal device")
        }
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("lam_m3_comp_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let pluginDir = try Self.buildRenderPlugin(in: tmp)
        let loader = LamPluginLoader(device: dev, cacheDir: tmp.appendingPathComponent("cache"))
        _ = try loader.loadPlugin(directory: pluginDir.path)
        let buffers = LamBufferTable(device: dev)
        let comp = try LamCompositor(device: dev, commandQueue: queue, loader: loader, buffers: buffers)

        // Create shared drawable-sized offscreen texture (256 x 128 @ 1x)
        let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: 256, height: 128, mipmapped: false)
        td.usage = [.renderTarget, .shaderRead]
        td.storageMode = .shared
        let targetTex = try XCTUnwrap(dev.makeTexture(descriptor: td))

        comp.setClearColor(r: 0.0, g: 0.0, b: 0.0, a: 1.0)
        comp.createViewport(id: "left")
        comp.createViewport(id: "right")
        comp.setLayouts([
            LamViewportLayout(id: "left", x: 0, y: 0, w: 128, h: 128, dpr: 1.0, visible: true),
            LamViewportLayout(id: "right", x: 128, y: 0, w: 128, h: 128, dpr: 1.0, cornerRadius: 12, visible: true),
        ])

        let baseCfg: [String: Any] = [
            "width": 128, "height": 128, "jitterX": 0.5, "jitterY": 0.5, "tanHalfFov": 0.267949, "outputLinear": true,
        ]
        let jitter4: [(Float, Float)] = [(0.25, 0.125), (0.875, 0.25), (0.125, 0.75), (0.75, 0.875)]

        try comp.bind(id: "left", binding: LamViewportBinding(
            bundle: "m3_render", kernel: "render_diag_edge", params: ["rcfg": baseCfg],
            quality: LamViewportQuality(interactiveScale: 0.5, idleSamples: 4, adaptiveScale: false, jitterTable: jitter4)
        ))
        try comp.bind(id: "right", binding: LamViewportBinding(
            bundle: "m3_render", kernel: "render_alpha_badge", params: ["rcfg": baseCfg],
            quality: LamViewportQuality(interactiveScale: 0.5, idleSamples: 2, adaptiveScale: false)
        ))

        // A. Interactive scale -> Idle scale reset (low-res sample must NOT mix into full-res mean)
        try comp.update(id: "left", interactive: true)
        let interStats = try comp.renderFrame(into: targetTex, drawableScale: 1.0)
        XCTAssertEqual(interStats.viewportsRendered, 2)
        XCTAssertEqual(interStats.viewportsComposited, 2)
        XCTAssertEqual(interStats.faultBits, 0)
        XCTAssertEqual(comp.viewportStateSummary(id: "left")?.renderW, 64)

        // Transition to idle -> snaps to 128x128 and runs exact 4-pass render_sdf_craft.py jitter
        try comp.update(id: "left", interactive: false)
        for passIdx in 0..<4 {
            let st = try comp.renderFrame(into: targetTex, drawableScale: 1.0)
            XCTAssertEqual(st.faultBits, 0)
            XCTAssertEqual(comp.viewportStateSummary(id: "left")?.sampleCount, passIdx + 1)
            XCTAssertEqual(comp.viewportStateSummary(id: "left")?.renderW, 128)
        }

        // B. Verify exact 4-pass ACES Narkowicz 1.12 + sRGB parity within 1/255 per channel!
        var bgra = [UInt8](repeating: 0, count: 256 * 128 * 4)
        targetTex.getBytes(&bgra, bytesPerRow: 256 * 4, from: MTLRegionMake2D(0, 0, 256, 128), mipmapLevel: 0)
        let ref4 = Self.evalDiagReference(w: 128, h: 128, jitters: jitter4)
        var maxErr255 = 0.0
        for py in 0..<128 {
            for px in 0..<128 {
                let texOff = (py * 256 + px) * 4
                let rGot = Double(bgra[texOff + 2])
                let gGot = Double(bgra[texOff + 1])
                let bGot = Double(bgra[texOff + 0])
                let rIdx = (py * 128 + px) * 3
                maxErr255 = max(maxErr255, abs(rGot - ref4[rIdx + 0] * 255.0))
                maxErr255 = max(maxErr255, abs(gGot - ref4[rIdx + 1] * 255.0))
                maxErr255 = max(maxErr255, abs(bGot - ref4[rIdx + 2] * 255.0))
            }
        }
        XCTAssertLessThanOrEqual(maxErr255, 1.05, "4-pass ACES+sRGB max channel error \(maxErr255)/255 exceeded 1/255")

        // Verify right viewport's rounded corner (pixel (128, 0) is outside r=12 corner -> black clear color!)
        let cornerOff = (0 * 256 + 128) * 4
        XCTAssertEqual(bgra[cornerOff + 0], 0)
        XCTAssertEqual(bgra[cornerOff + 1], 0)
        XCTAssertEqual(bgra[cornerOff + 2], 0)
        // Center of right viewport (192, 64) has linear g=0.8 with outputLinear=true & toneMap=None -> linToSrgb(0.8) blended at alpha=0.5 over black
        let centerOff = (64 * 256 + 192) * 4
        let expectGreen = Self.linToSrgb(0.8) * 0.5 * 255.0
        XCTAssertEqual(Double(bgra[centerOff + 1]), expectGreen, accuracy: 2.0)

        // C. Zero GPU dispatches once converged (0% idle GPU!)
        let dispatchesBefore = comp.totalViewportDispatches
        XCTAssertFalse(comp.hasPendingWork())
        let idleStats = try comp.renderFrame(into: targetTex, drawableScale: 1.0)
        XCTAssertFalse(idleStats.didDispatchAny)
        XCTAssertEqual(comp.totalViewportDispatches, dispatchesBefore)

        // D. Hidden tab (visible = false) skips rendering completely
        comp.setLayouts([
            LamViewportLayout(id: "left", x: 0, y: 0, w: 128, h: 128, dpr: 1.0, visible: false),
            LamViewportLayout(id: "right", x: 128, y: 0, w: 128, h: 128, dpr: 1.0, visible: false),
        ])
        comp.invalidate(id: "left")
        let hiddenStats = try comp.renderFrame(into: targetTex, drawableScale: 1.0)
        XCTAssertEqual(hiddenStats.viewportsRendered, 0)
        XCTAssertEqual(hiddenStats.viewportsComposited, 0)

        // E. Symmetric overscan (pad = 16 px) + asymmetric scissor clip
        comp.setLayouts([
            LamViewportLayout(
                id: "left", x: 32, y: 16, w: 96, h: 96, dpr: 1.0,
                clip: LamViewportClip(x: 32, y: 16, w: 64, h: 96), // clipped on right at x=96
                overscanCssPx: 16, visible: true
            ),
        ])
        _ = try comp.renderFrame(into: targetTex, drawableScale: 1.0)
        XCTAssertEqual(comp.viewportStateSummary(id: "left")?.renderW, 96 + 32)
        XCTAssertEqual(comp.viewportStateSummary(id: "left")?.renderH, 96 + 32)
        targetTex.getBytes(&bgra, bytesPerRow: 256 * 4, from: MTLRegionMake2D(0, 0, 256, 128), mipmapLevel: 0)
        // Pixel at (110, 64) is inside panel rect (32..128) but outside asymmetric clip (32..96) -> must be clear color (0)
        let clippedOff = (64 * 256 + 110) * 4
        XCTAssertEqual(bgra[clippedOff + 0], 0)
        XCTAssertEqual(bgra[clippedOff + 1], 0)
        XCTAssertEqual(bgra[clippedOff + 2], 0)

        // F. 8-spp R2 progressive SSAA vs 64-spp reference (tolerance check)
        try comp.bind(id: "left", binding: LamViewportBinding(
            bundle: "m3_render", kernel: "render_diag_edge", params: ["rcfg": baseCfg],
            quality: LamViewportQuality(idleSamples: 8, adaptiveScale: false)
        ))
        comp.setLayouts([LamViewportLayout(id: "left", x: 0, y: 0, w: 128, h: 128, dpr: 1.0, visible: true)])
        for _ in 0..<8 { _ = try comp.renderFrame(into: targetTex, drawableScale: 1.0) }
        targetTex.getBytes(&bgra, bytesPerRow: 256 * 4, from: MTLRegionMake2D(0, 0, 256, 128), mipmapLevel: 0)
        var grid64: [(Float, Float)] = []
        for iy in 0..<8 {
            for ix in 0..<8 {
                grid64.append(((Float(ix) + 0.5) / 8.0, (Float(iy) + 0.5) / 8.0))
            }
        }
        let ref64 = Self.evalDiagReference(w: 128, h: 128, jitters: grid64)
        var sqErr = 0.0
        for py in 0..<128 {
            for px in 0..<128 {
                let texOff = (py * 256 + px) * 4
                let rIdx = (py * 128 + px) * 3
                let dr = Double(bgra[texOff + 2]) / 255.0 - ref64[rIdx + 0]
                let dg = Double(bgra[texOff + 1]) / 255.0 - ref64[rIdx + 1]
                let db = Double(bgra[texOff + 0]) / 255.0 - ref64[rIdx + 2]
                sqErr += dr * dr + dg * dg + db * db
            }
        }
        let rmse = sqrt(sqErr / Double(128 * 128 * 3))
        XCTAssertLessThan(rmse, 0.025, "8-spp R2 RMSE \(rmse) vs 64-spp reference exceeded 0.025")
    }

    // MARK: - 2. <lam-viewport> Custom Element + Snapshot End-to-End in Headless WKWebView

    @MainActor
    func testViewportElementAndSnapshotInHeadlessWKWebView() async throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("lam_m3_wv_\(UUID().uuidString)")
        let webDir = tmp.appendingPathComponent("web")
        try FileManager.default.createDirectory(at: webDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let pluginDir = try Self.buildRenderPlugin(in: tmp)
        let rtSrc = Self.runtimeJSDir().appendingPathComponent("index.js")
        try FileManager.default.copyItem(at: rtSrc, to: webDir.appendingPathComponent("runtime.js"))
        try FileManager.default.copyItem(at: pluginDir.appendingPathComponent("kernels.js"), to: webDir.appendingPathComponent("kernels.js"))

        let html = """
        <!doctype html>
        <html><body style="margin:0;background:transparent">
        <lam-viewport id="cad" style="width:160px;height:120px;border-radius:8px"></lam-viewport>
        <script type="module">
        import { lam } from "./runtime.js";
        import { bindM3RenderBundle } from "./kernels.js";
        async function run() {
          const vp = document.getElementById("cad");
          const bundle = bindM3RenderBundle(lam);
          const diag = bundle["test.m3.render_diag_edge"];
          const renderFormat = diag.render?.format ?? null;
          const handle = await vp.bind(diag, {
            params: { rcfg: { width: 160, height: 120, jitterX: 0.5, jitterY: 0.5, tanHalfFov: 0.2679, outputLinear: true } },
            quality: { interactiveScale: 0.65, idleSamples: 4 }
          });
          await lam.setClearColor(0.05, 0.07, 0.1, 1.0);
          await lam.flushLayout({ dragging: true, overscanCssPx: 64 });
          // Observer-style flushLayout() with no args must preserve active drag overscan!
          await lam.flushLayout();
          const dragOverscanPreserved = lam._dragging === true && lam._dragOverscanCssPx === 64;
          await handle.setParams({ rcfg: { width: 160, height: 120, jitterX: 0.5, jitterY: 0.5, tanHalfFov: 0.30, outputLinear: true } }, { interactive: true });
          await handle.setInteractive(false);
          await lam.flushLayout({ dragging: false });
          await lam.batch(b => { b.invalidateViewport(handle); });

          const snap = await handle.snapshot({ width: 64, height: 48, ssaa: 4, format: "png" });
          const bytes = new Uint8Array(await snap.readBytes());
          const isPng = bytes.length > 32 && bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4e && bytes[3] === 0x47;
          await handle.unbind();
          await lam.transport.rpc("test.done", { isPng, byteLength: bytes.length, width: snap.width, height: snap.height, renderFormat, dragOverscanPreserved });
        }
        run().catch(e => lam.transport.rpc("test.done", { error: String(e) }));
        </script></body></html>
        """
        try html.write(to: webDir.appendingPathComponent("index.html"), atomically: true, encoding: .utf8)

        let cfg = LamHostConfig(webSource: .directory(webDir.path), pluginPaths: [pluginDir.path], headless: true)
        let host = try LamHostApp(config: cfg)

        let exp = expectation(description: "headless viewport + snapshot suite")
        var jsRes: [String: Any] = [:]
        host.bridge.onCustomRPC = { method, params in
            if method == "test.done" {
                jsRes = params
                exp.fulfill()
                return ["ok": true]
            }
            return nil
        }

        host.startWebView()
        await fulfillment(of: [exp], timeout: 20.0)

        if let err = jsRes["error"] as? String {
            XCTFail("JS viewport test failed: \(err)")
            return
        }
        XCTAssertEqual(jsRes["isPng"] as? Bool, true)
        XCTAssertEqual(jsRes["renderFormat"] as? String, "rgb32f")
        XCTAssertEqual(jsRes["dragOverscanPreserved"] as? Bool, true)
        XCTAssertEqual((jsRes["width"] as? NSNumber)?.intValue, 64)
        XCTAssertEqual((jsRes["height"] as? NSNumber)?.intValue, 48)
        XCTAssertGreaterThan((jsRes["byteLength"] as? NSNumber)?.intValue ?? 0, 100)
    }
}
