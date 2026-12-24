import Foundation
import Metal
import XCTest
@testable import LamHostKit

final class LamHostKitTests: XCTestCase {
    private static let lamBinLock = NSLock()
    nonisolated(unsafe) private static var cachedLamBin: String? = nil

    static func findLamBinary() throws -> String {
        if let envBin = ProcessInfo.processInfo.environment["LAM_BIN"],
           !envBin.isEmpty,
           FileManager.default.isExecutableFile(atPath: envBin) {
            return envBin
        }
        lamBinLock.lock()
        defer { lamBinLock.unlock() }
        if let cached = cachedLamBin, FileManager.default.isExecutableFile(atPath: cached) {
            return cached
        }
        // Always build current Go sources into a process-scoped temporary binary (never silently reuse stale repoRoot/lam).
        let thisFile = URL(fileURLWithPath: #filePath)
        let repoRoot = thisFile
            .deletingLastPathComponent() // LamHostKitTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // runtime
            .deletingLastPathComponent() // laminate root
        let tmpLam = FileManager.default.temporaryDirectory
            .appendingPathComponent("lam_test_cli_\(ProcessInfo.processInfo.processIdentifier)").path
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        proc.arguments = ["go", "build", "-o", tmpLam, "./cmd/lam"]
        proc.currentDirectoryURL = repoRoot
        try proc.run()
        proc.waitUntilExit()
        guard proc.terminationStatus == 0 else {
            throw LamHostError.metalFailure("Failed to build lam CLI")
        }
        cachedLamBin = tmpLam
        return tmpLam
    }

    private static func runtimeJSDir() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("js/packages/runtime")
    }

    private static func buildTestPlugin(in tmpDir: URL) throws -> URL {
        let lamBin = try findLamBinary()
        let layURL = tmpDir.appendingPathComponent("m2_suite.lay")
        let src = """
        package test.m2

        case class RGB(r: F32, g: F32, b: F32)

        kernel def scale_rgb[N](src: Buf[RGB, N], gain: F32): Buf[RGB, N] = {
          src.view.map { p => RGB(p.r * gain, p.g * gain, p.b * gain) }.toBuf
        }

        kernel def weighted_f64[N](xs: Buf[F64, N], w: F64): (Buf[F64, N], F64) = {
          val scaled = xs.view.map { x => x * w + 1.0 }.toBuf
          val total = scaled.view.sum
          (scaled, total)
        }

        kernel def converge_sqrt(target: F64): F64 = {
          Solver.converge(1.0d, 1e-11d, 40) { x =>
            val next = 0.5d * (x + target / x)
            val diff = next - x
            val res = select(diff < 0.0d, -diff, diff)
            (next, res)
          }
        }

        @grad
        kernel def quad_energy[N](xs: Buf[F64, N], scale: F64): F64 = {
          xs.view.map { x => x * x * scale }.sum
        }
        """
        try src.write(to: layURL, atomically: true, encoding: .utf8)
        let pluginDir = tmpDir.appendingPathComponent("m2_suite.lamplugin")
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: lamBin)
        proc.arguments = ["compile", "-target", "web", "-plugin", "-bundle", "m2_suite", "-out", pluginDir.path, layURL.path]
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

    // MARK: - 1. Buffer Table COW, Deferred Disposal & Security

    func testBufferTableCOWDeferredDisposeAndPathSecurity() throws {
        guard let dev = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device")
        }
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("lam_m2_buf_\(UUID().uuidString)")
        let approvedDir = tmp.appendingPathComponent("approved")
        let outsideDir = tmp.appendingPathComponent("outside")
        try FileManager.default.createDirectory(at: approvedDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: outsideDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let goodFile = approvedDir.appendingPathComponent("data.bin")
        let secretFile = outsideDir.appendingPathComponent("secret.bin")
        let escapeLink = approvedDir.appendingPathComponent("escape.bin")
        var fVals: [Float] = [1.5, 2.5, 3.5, 4.5]
        let rawBytes = Data(bytes: &fVals, count: fVals.count * 4)
        try rawBytes.write(to: goodFile)
        try rawBytes.write(to: secretFile)
        try FileManager.default.createSymbolicLink(at: escapeLink, withDestinationURL: secretFile)

        let table = LamBufferTable(device: dev, allowRoots: [approvedDir.path])

        // Approved file loads cleanly
        let loaded = try table.loadFile(pathOrToken: goodFile.path, dtype: "f32")
        XCTAssertEqual(loaded.length, 4)
        XCTAssertEqual(loaded.byteLength, 16)

        // Outside file and symlink escape are rejected
        XCTAssertThrowsError(try table.loadFile(pathOrToken: secretFile.path, dtype: "f32"))
        XCTAssertThrowsError(try table.loadFile(pathOrToken: escapeLink.path, dtype: "f32"))

        // Explicit file-dialog token allows loading outside file
        let tok = table.registerApprovedFile(secretFile.path)
        let fromTok = try table.loadFile(pathOrToken: tok, dtype: "f32")
        XCTAssertEqual(fromTok.length, 4)
        XCTAssertTrue(table.dispose(id: fromTok.id))

        // COW double buffering: reader pins v1 while writer performs partial write -> reader still sees v1!
        let (readBufV1, _, v1) = try table.acquireReader(id: loaded.id)
        XCTAssertEqual(v1, 1)
        var newElem: Float = 99.0
        let v2 = try table.writeBytes(id: loaded.id, offset: 4, data: Data(bytes: &newElem, count: 4))
        XCTAssertEqual(v2, 2)

        // Old reader still sees 2.5 at index 1
        let oldVal = readBufV1.contents().load(fromByteOffset: 4, as: Float.self)
        XCTAssertEqual(oldVal, 2.5)

        // New read sees partial-copied [1.5, 99.0, 3.5, 4.5]
        let freshData = try table.readBytes(id: loaded.id, offset: 0, length: 16)
        freshData.withUnsafeBytes { raw in
            let p = raw.bindMemory(to: Float.self)
            XCTAssertEqual(p[0], 1.5)
            XCTAssertEqual(p[1], 99.0)
            XCTAssertEqual(p[2], 3.5)
            XCTAssertEqual(p[3], 4.5)
        }

        // Writer-first then reader isolation + abortWriter does not bump version
        let (wBufPending, _, wSwapped) = try table.acquireWriter(id: loaded.id, partial: true)
        XCTAssertTrue(wSwapped)
        var pendingVal: Float = 777.0
        memcpy(wBufPending.contents(), &pendingVal, 4)
        let (rBufDuringWrite, _, vDuringWrite) = try table.acquireReader(id: loaded.id)
        XCTAssertEqual(vDuringWrite, 2)
        XCTAssertEqual(rBufDuringWrite.contents().load(fromByteOffset: 0, as: Float.self), 1.5)
        table.abortWriter(id: loaded.id)
        XCTAssertEqual(try table.info(id: loaded.id).version, 2)
        table.releaseReader(id: loaded.id)

        // Integer overflow checks throw invalidRequest instead of trapping
        XCTAssertThrowsError(try table.alloc(dtype: "f64", length: Int.max))
        XCTAssertThrowsError(try table.readBytes(id: loaded.id, offset: 8, length: Int.max))
        XCTAssertThrowsError(try table.writeBytes(id: loaded.id, offset: Int.max, data: Data([1])))

        // Deferred disposal: dispose while reader holds buffer -> stays alive until releaseReader
        XCTAssertTrue(table.dispose(id: loaded.id))
        XCTAssertEqual(table.liveCount, 1)
        table.releaseReader(id: loaded.id)
        XCTAssertEqual(table.liveCount, 0)
    }

    // MARK: - 2. Origin Security Policy

    func testOriginSecurityPolicy() {
        let p = LamSecurityPolicy(allowedOrigin: "http://127.0.0.1:5173/some/path")
        XCTAssertEqual(p.allowedOrigin, "http://127.0.0.1:5173")
        XCTAssertTrue(p.isAllowed(url: URL(string: "http://127.0.0.1:5173/index.html")))
        XCTAssertFalse(p.isAllowed(url: URL(string: "http://127.0.0.1:5174/index.html")))
        XCTAssertFalse(p.isAllowed(url: URL(string: "https://evil.example/")))
        XCTAssertFalse(p.isAllowedOriginHeader("http://localhost:5173"))
        XCTAssertTrue(p.isAllowedOriginHeader("http://127.0.0.1:5173"))
    }

    // MARK: - 3. Plugin Loading, Metal vs C99, hostSync Batch Splitting, Cancel & Split-Tape @grad

    func testPluginExecutorBatchCancelAndGrad() async throws {
        guard let dev = MTLCreateSystemDefaultDevice(),
              let queue = dev.makeCommandQueue() else {
            throw XCTSkip("No Metal device")
        }
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("lam_m2_exec_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let pluginDir = try Self.buildTestPlugin(in: tmp)
        let loader = LamPluginLoader(device: dev, cacheDir: tmp.appendingPathComponent("cache"))
        let loaded = try loader.loadPlugin(directory: pluginDir.path)
        XCTAssertEqual(loaded.name, "m2_suite")
        XCTAssertTrue(loaded.manifest.kernels["test.m2.converge_sqrt"]?.hostSync == true)
        XCTAssertTrue(loaded.manifest.kernels["test.m2.scale_rgb"]?.hostSync == false)

        let buffers = LamBufferTable(device: dev)
        let exec = try LamExecutor(device: dev, commandQueue: queue, loader: loader, buffers: buffers)

        // A. F32 struct buffer Metal vs C99 parity
        let nRgb = 8
        let rgbIn = try buffers.alloc(dtype: "vec3f32", length: nRgb)
        var rgbArr = [Float](repeating: 0, count: nRgb * 3)
        for i in 0..<(nRgb * 3) { rgbArr[i] = Float(i + 1) * 0.25 }
        _ = try buffers.writeBytes(id: rgbIn.id, offset: 0, data: Data(bytes: &rgbArr, count: rgbArr.count * 4))

        let rgbM = try await exec.call(LamCallRequest(bundle: "m2_suite", kernel: "scale_rgb", backend: .metal, inputs: ["src": rgbIn.id, "gain": 2.5]))
        let rgbC = try await exec.call(LamCallRequest(bundle: "m2_suite", kernel: "scale_rgb", backend: .c, inputs: ["src": rgbIn.id, "gain": 2.5]))
        XCTAssertEqual(rgbM.faultBits, 0)
        XCTAssertEqual(rgbC.faultBits, 0)
        let outMId = try XCTUnwrap(rgbM.outputs["out"] as? String)
        let outCId = try XCTUnwrap(rgbC.outputs["out"] as? String)
        XCTAssertNotNil(rgbM.outputBufs["out"])
        let mBytes = try buffers.readBytes(id: outMId, offset: 0, length: nil)
        let cBytes = try buffers.readBytes(id: outCId, offset: 0, length: nil)
        mBytes.withUnsafeBytes { mr in
            cBytes.withUnsafeBytes { cr in
                let mp = mr.bindMemory(to: Float.self)
                let cp = cr.bindMemory(to: Float.self)
                for i in 0..<(nRgb * 3) {
                    XCTAssertEqual(mp[i], cp[i], accuracy: 1e-5)
                    XCTAssertEqual(mp[i], rgbArr[i] * 2.5, accuracy: 1e-5)
                }
            }
        }

        // A2. Intra-batch COW read-after-write chaining while an active reader pins the shared buffer
        let chainBuf = try buffers.alloc(dtype: "vec3f32", length: nRgb)
        let (pinnedOld, _, _) = try buffers.acquireReader(id: chainBuf.id)
        let chainRes = try await exec.batch([
            LamCallRequest(bundle: "m2_suite", kernel: "scale_rgb", backend: .metal, inputs: ["src": rgbIn.id, "gain": 2.0], outBuffers: ["out": chainBuf.id]),
            LamCallRequest(bundle: "m2_suite", kernel: "scale_rgb", backend: .metal, inputs: ["src": chainBuf.id, "gain": 3.0]),
        ])
        XCTAssertEqual(pinnedOld.contents().load(as: Float.self), 0.0, accuracy: 1e-6)
        buffers.releaseReader(id: chainBuf.id)
        let chainOutId = try XCTUnwrap(chainRes[1].outputs["out"] as? String)
        let chainBytes = try buffers.readBytes(id: chainOutId, offset: 0, length: nil)
        chainBytes.withUnsafeBytes { cr in
            let cp = cr.bindMemory(to: Float.self)
            for i in 0..<(nRgb * 3) {
                XCTAssertEqual(cp[i], rgbArr[i] * 6.0, accuracy: 1e-4)
            }
        }

        // B. Batch mixing ordinary Metal + hostSync (converge_sqrt) + ordinary Metal matches separate calls!
        let nF64 = 16
        let xsBuf = try buffers.alloc(dtype: "f64", length: nF64)
        var xs = (0..<nF64).map { Double($0 + 1) * 0.5 }
        _ = try buffers.writeBytes(id: xsBuf.id, offset: 0, data: Data(bytes: &xs, count: xs.count * 8))

        let sepSqrt = try await exec.call(LamCallRequest(bundle: "m2_suite", kernel: "converge_sqrt", backend: .metal, inputs: ["target": 9.0]))
        let sepWeighted = try await exec.call(LamCallRequest(bundle: "m2_suite", kernel: "weighted_f64", backend: .metal, inputs: ["xs": xsBuf.id, "w": 3.0]))
        let batchRes = try await exec.batch([
            LamCallRequest(bundle: "m2_suite", kernel: "scale_rgb", backend: .metal, inputs: ["src": rgbIn.id, "gain": 2.5]),
            LamCallRequest(bundle: "m2_suite", kernel: "converge_sqrt", backend: .metal, inputs: ["target": 9.0]),
            LamCallRequest(bundle: "m2_suite", kernel: "weighted_f64", backend: .metal, inputs: ["xs": xsBuf.id, "w": 3.0]),
        ])
        XCTAssertEqual(batchRes.count, 3)
        let sqrtVal = try XCTUnwrap(batchRes[1].outputs["out"] as? Double)
        let sepSqrtVal = try XCTUnwrap(sepSqrt.outputs["out"] as? Double)
        XCTAssertEqual(sqrtVal, 3.0, accuracy: 1e-10)
        XCTAssertEqual(sqrtVal, sepSqrtVal, accuracy: 1e-12)
        let wSum = try XCTUnwrap(batchRes[2].outputs["out_1"] as? Double)
        let sepWSum = try XCTUnwrap(sepWeighted.outputs["out_1"] as? Double)
        XCTAssertEqual(wSum, sepWSum, accuracy: 1e-12)

        // C. Chunked solve cancellation between command buffers
        final class StepBox: @unchecked Sendable {
            private let lock = NSLock()
            private var _value = 0
            var value: Int {
                get { lock.lock(); defer { lock.unlock() }; return _value }
                set { lock.lock(); _value = newValue; lock.unlock() }
            }
        }
        let cancelJob = "job_cancel_test"
        let stepsBox = StepBox()
        exec.onProgress = { jid, step, _ in
            if jid == cancelJob {
                stepsBox.value = step
                if step >= 2 { exec.cancel(jobId: cancelJob) }
            }
        }
        let manyHostSync = (0..<12).map { _ in
            LamCallRequest(bundle: "m2_suite", kernel: "converge_sqrt", backend: .metal, inputs: ["target": 25.0], jobId: cancelJob)
        }
        do {
            _ = try await exec.batch(manyHostSync, jobId: cancelJob)
            XCTFail("Expected batch to be cancelled")
        } catch let LamHostError.cancelled(cid) {
            XCTAssertEqual(cid, cancelJob)
            XCTAssertGreaterThanOrEqual(stepsBox.value, 2)
            XCTAssertLessThan(stepsBox.value, 12)
        }
        exec.onProgress = nil

        // D. Split-tape @grad (fwd + bwd auto-alloc + destroyTape)
        let fwd = try await exec.callFwd(LamCallRequest(bundle: "m2_suite", kernel: "quad_energy", inputs: ["xs": xsBuf.id, "scale": 2.0]))
        XCTAssertEqual(fwd.faultBits, 0)
        let expectSumSq = xs.reduce(0.0) { $0 + $1 * $1 }
        XCTAssertEqual(try XCTUnwrap(fwd.outputs["out_0"] as? Double), 2.0 * expectSumSq, accuracy: 1e-9)

        let bwd = try await exec.callBwd(LamBwdRequest(tapeId: fwd.tapeId, cotangents: ["dOut": 1.5]))
        XCTAssertEqual(bwd.faultBits, 0)
        let dScale = try XCTUnwrap(bwd.outputs["out_scale"] as? Double)
        XCTAssertEqual(dScale, 1.5 * expectSumSq, accuracy: 1e-9)
        let dxId = try XCTUnwrap(bwd.outputs["out_xs"] as? String)
        let dxData = try buffers.readBytes(id: dxId, offset: 0, length: nil)
        dxData.withUnsafeBytes { raw in
            let p = raw.bindMemory(to: Double.self)
            for i in 0..<nF64 {
                XCTAssertEqual(p[i], 2.0 * 2.0 * xs[i] * 1.5, accuracy: 1e-9)
            }
        }
        XCTAssertTrue(exec.destroyTape(id: fwd.tapeId))
    }

    // MARK: - 4. Headless End-to-End WKWebView + @laminate/runtime + Security Rejection

    @MainActor
    func testHeadlessWKWebViewBridgeEndToEnd() async throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("lam_m2_wv_\(UUID().uuidString)")
        let webDir = tmp.appendingPathComponent("web")
        let dataDir = tmp.appendingPathComponent("data")
        try FileManager.default.createDirectory(at: webDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: dataDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let pluginDir = try Self.buildTestPlugin(in: tmp)
        // Copy @laminate/runtime/index.js into webDir so lam-app://app/runtime.js loads directly
        let rtSrc = Self.runtimeJSDir().appendingPathComponent("index.js")
        try FileManager.default.copyItem(at: rtSrc, to: webDir.appendingPathComponent("runtime.js"))

        // Write an approved binary file in dataDir
        var diskVals: [Double] = [1.0, 2.0, 3.0, 4.0]
        let diskFile = dataDir.appendingPathComponent("vec.bin")
        try Data(bytes: &diskVals, count: 32).write(to: diskFile)

        let html = """
        <!doctype html>
        <html><body><script type="module">
        import { lam } from "./runtime.js";
        async function run() {
          const out = {};
          const info = await lam.info();
          out.gpuName = info.gpuName;
          out.hasBundle = Boolean(info.bundles["m2_suite"]);

          // Load approved file directly into GPU buffer
          const buf = await lam.io.loadBuffer(\(String(reflecting: diskFile.path)), "f64");
          out.loadedLen = buf.length;

          // Call Metal + C99 via runtime kernel wrapper
          const weighted = lam.kernel("m2_suite", "weighted_f64");
          const sqrtK = lam.kernel("m2_suite", "converge_sqrt", { hostSync: true });
          const quadK = lam.kernel("m2_suite", "quad_energy", { hasGrad: true });

          const rM = await weighted.call({ xs: buf, w: 2.0 }, { backend: "metal" });
          const rC = await weighted.call({ xs: buf, w: 2.0 }, { backend: "c" });
          out.metalSum = rM.outputs.out_1;
          out.cSum = rC.outputs.out_1;
          out.metalFault = rM.faultBits;
          // Verify buffer output is wrapped as a real LamBuffer instance
          const scaledVals = await rM.outputs.out_0.readFloat64();
          out.scaledFirst = scaledVals[0];
          // Verify caller-supplied opts.out LamBuffer is returned by exact identity (never double-registered in FinalizationRegistry)
          const preDst = await lam.alloc("f64", 4);
          const rReuse = await weighted.call({ xs: buf, w: 2.0 }, { backend: "metal", out: { out_0: preDst } });
          out.reusedExactIdentity = (rReuse.outputs.out_0 === preDst);
          await preDst.dispose();

          // Mixed hostSync + ordinary batch
          const bRes = await lam.batch(b => {
            b.call(sqrtK, { target: 16.0 });
            b.call(weighted, { xs: buf, w: 2.0 });
          });
          out.batchSqrt = bRes.results[0].outputs.out;
          out.batchSum = bRes.results[1].outputs.out_1;

          // @grad end-to-end (verify grad buffer output is wrapped as LamBuffer matching kernels.d.ts)
          const gRes = await quadK.grad({ xs: buf, scale: 3.0 }, { dOut: 1.0 });
          out.gradPrimal = gRes.outputs.out_0;
          out.gradDScale = gRes.grads.out_scale;
          const dxVals = await gRes.grads.out_xs.readFloat64();
          out.gradDx0 = dxVals[0];

          // Verify unapproved path rejection
          try {
            await lam.io.loadBuffer("/etc/hosts", "u8");
            out.unapprovedRejected = false;
          } catch (e) {
            out.unapprovedRejected = String(e).includes("Unauthorized");
          }

          // Verify missing X-Lam-Token on lam-data:// is rejected with 403
          const badResp = await fetch(`lam-data://buf/${buf.id}?offset=0&len=8`);
          out.missingTokenStatus = badResp.status;

          // Verify malformed ?len=abc returns 400 (never silently reads full buffer)
          const badLenResp = await fetch(`lam-data://buf/${buf.id}?offset=0&len=abc`, {
            headers: { "X-Lam-Token": window.__LAM_HOST_TOKEN__ }
          });
          out.badLenStatus = badLenResp.status;

          // Dispose buffer
          await buf.dispose();
          out.disposed = buf.disposed;
          await lam.transport.rpc("test.done", { out });
        }
        run().catch(e => lam.transport.rpc("test.done", { error: String(e) }));
        </script></body></html>
        """
        try html.write(to: webDir.appendingPathComponent("index.html"), atomically: true, encoding: .utf8)

        let cfg = LamHostConfig(
            webSource: .directory(webDir.path),
            pluginPaths: [pluginDir.path],
            allowRoots: [dataDir.path],
            headless: true
        )
        let host = try LamHostApp(config: cfg)

        let exp = expectation(description: "headless WKWebView JS suite")
        var jsResult: [String: Any] = [:]
        host.bridge.onCustomRPC = { method, params in
            if method == "test.done" {
                jsResult = params
                exp.fulfill()
                return ["ok": true]
            }
            return nil
        }

        host.startWebView()
        await fulfillment(of: [exp], timeout: 20.0)

        if let err = jsResult["error"] as? String {
            XCTFail("JS suite failed: \(err)")
            return
        }
        let out = try XCTUnwrap(jsResult["out"] as? [String: Any])
        XCTAssertEqual(out["hasBundle"] as? Bool, true)
        XCTAssertEqual(out["loadedLen"] as? Int, 4)
        // [1,2,3,4]*2 + 1 = [3,5,7,9] -> sum = 24
        XCTAssertEqual((out["metalSum"] as? NSNumber)?.doubleValue ?? -1, 24.0, accuracy: 1e-10)
        XCTAssertEqual((out["cSum"] as? NSNumber)?.doubleValue ?? -1, 24.0, accuracy: 1e-10)
        XCTAssertEqual((out["scaledFirst"] as? NSNumber)?.doubleValue ?? -1, 3.0, accuracy: 1e-10)
        XCTAssertEqual(out["reusedExactIdentity"] as? Bool, true)
        XCTAssertEqual((out["batchSqrt"] as? NSNumber)?.doubleValue ?? -1, 4.0, accuracy: 1e-10)
        XCTAssertEqual((out["batchSum"] as? NSNumber)?.doubleValue ?? -1, 24.0, accuracy: 1e-10)
        // sum(x^2) = 1+4+9+16 = 30 -> primal = 90, dScale = 30, dx[0] = 2 * 3 * 1 = 6
        XCTAssertEqual((out["gradPrimal"] as? NSNumber)?.doubleValue ?? -1, 90.0, accuracy: 1e-9)
        XCTAssertEqual((out["gradDScale"] as? NSNumber)?.doubleValue ?? -1, 30.0, accuracy: 1e-9)
        XCTAssertEqual((out["gradDx0"] as? NSNumber)?.doubleValue ?? -1, 6.0, accuracy: 1e-9)
        XCTAssertEqual(out["unapprovedRejected"] as? Bool, true)
        XCTAssertEqual((out["missingTokenStatus"] as? NSNumber)?.intValue, 403)
        XCTAssertEqual((out["badLenStatus"] as? NSNumber)?.intValue, 400)
        XCTAssertEqual(out["disposed"] as? Bool, true)
    }
}
