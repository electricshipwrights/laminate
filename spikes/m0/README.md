# M0 Spikes — Web UI & Metal Viewport Validation

Two standalone SwiftPM spikes validating the assumptions in the Web UI design spec before locking the M1 ABI and frame budget.

## M0(a): Transparent `WKWebView` over `CAMetalLayer` + `lam-data://` Bulk IPC

```bash
# Headless IPC / scheme / CORS / throughput suite (works in Background / CI sessions):
swift run --package-path spikes/m0/webkit-spike -c release M0WebKitSpike --headless

# Automated GUI run (measures display CADisplayLink Hz, DOM rAF Hz, and splitter drag sync; run from an Aqua macOS terminal):
swift run --package-path spikes/m0/webkit-spike -c release M0WebKitSpike

# Interactive GUI run (drag the splitter manually to visually check overscan and HUD compositing):
swift run --package-path spikes/m0/webkit-spike -c release M0WebKitSpike --interactive
```

## M0(b): Pooled-Scratch `render_two_level_sdf` Metal Viewport Benchmark

Generates Swift 6 Metal bindings for `lam_sdf_brick/sdf_raymarch.lay`, then benchmarks unpooled vs pooled (`storageModeShared` / `storageModePrivate`) scratch, per-stage GPU profile, `LamPresent.metal` progressive SSAA + ACES/sRGB, 1-pixel pick latency, and 2× simultaneous docked viewports sharing one scratch pool:

```bash
go build -o ./lam ./cmd/lam
mkdir -p spikes/m0/viewport-bench/Sources/M0ViewportBench/Generated
./lam compile -target swift ../laminate-physics/lam_sdf_brick/sdf_raymarch.lay \
  -out spikes/m0/viewport-bench/Sources/M0ViewportBench/Generated
swift run --package-path spikes/m0/viewport-bench M0ViewportBench \
  ../laminate-physics/validation/bricks/athena_5365
```
