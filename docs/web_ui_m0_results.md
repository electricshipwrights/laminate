# M0 Spike Results: Web UI Bridge & Metal Viewport Budget

**Date:** 2026-12-24
**Compiler base:** `30c471c` (`feat/web-ui-m0`)
**Hardware:** Apple M4 Max (unified memory, 20,736 MB max buffer), macOS 15, Swift 6.2.4
**Test hull:** `laminate-physics/validation/bricks/athena_5365` (`P=742,000`, `S=980`, `C=92,862`, `3.3 MB` total)

---

## 1. M0(a) — WebKit IPC, `lam-data://` Scheme & Loopback Comparison

Measured via `spikes/m0/webkit-spike` (`M0WebKitSpike --headless`) serving the test page from `http://127.0.0.1:<port>/` (simulating Vite dev server) against `WKURLSchemeHandler` (`lam-data://`) and a token-gated `127.0.0.1` loopback HTTP server.

### 1.1 Control RPC (`WKScriptMessageHandlerWithReply`)
- **200 sequential `ping` round-trips:** `18.0 ms` total → **`0.09 ms` mean** (90 µs/call).

### 1.2 Bulk Binary `GET` & `PUT` (`lam-data://` vs Loopback HTTP)

| Payload | `lam-data://` GET | `lam-data://` PUT | Loopback HTTP GET | Loopback HTTP PUT |
|---:|---:|---:|---:|---:|
| 4 KB | 1 ms (`ok`) | 3–16 ms (`ok`) | 1 ms (`ok`) | 3 ms (`ok`) |
| 1 MB | 1 ms (`0.98 GB/s`) | 1–9 ms (`0.98 GB/s` warm) | 1 ms (`0.98 GB/s`) | 3 ms (`0.33 GB/s`) |
| 10 MB | **6 ms (`1.63 GB/s`)** | **10–27 ms (`0.37–0.98 GB/s`)** | 7 ms (`1.40 GB/s`) | 16 ms (`0.61 GB/s`) |
| 32 MB | **20–33 ms (`0.95–1.56 GB/s`)** | **34 ms (`0.94 GB/s`)** | 19 ms (`1.65 GB/s`) | 46 ms (`0.68 GB/s`) |

### 1.3 Live GUI Display-Link, DOM rAF & Splitter Drag Results
Measured via `M0WebKitSpike` (GUI Aqua session, `backingScaleFactor = 2`, 60 Hz display):
- **DOM `requestAnimationFrame`:** `60.28 Hz` (`p50 = 17 ms`, `p95 = 17 ms`, `max = 18 ms`, 90 samples).
- **Host `CADisplayLink`:** `58.56 Hz` (`median = 16.67 ms`, `p95 = 17.27 ms`, 378 samples).
- **Splitter drag (60 frames):**
  - JS→Host `setLayout` RPC: **`p50 = 2 ms`, `p95 = 3 ms`**.
  - Host `setLayout` → Metal commit: **`p50 = 7.07 ms`, `p95 = 8.11 ms`**.
  - Host `setLayout` → Metal GPU complete: **`p50 = 8.16 ms`, `p95 = 10.37 ms`** (< 1 frame at 60 Hz).
- **Live GUI `lam-data://` throughput:** `GET 10 MB` = **7 ms (`1.40 GB/s`)**, `GET 32 MB` = **22 ms (`1.42 GB/s`)**; `PUT 1 MB` = **2 ms**, `PUT 10 MB` = **8 ms (`1.22 GB/s`)**, `PUT 32 MB` = **29 ms (`1.08 GB/s`)** (1.6–2.4× faster than loopback HTTP `PUT`: `19 ms` / `46 ms`).
- **Main-thread contention catch:** Under live GUI rendering on `@MainActor`, `rpcPing` showed `p50 = 0 ms` but `p95 = 17 ms` (`max = 33 ms`) because `CAMetalLayer.nextDrawable()` blocked the main thread. **Decision for M2/M3:** run `nextDrawable()` + Metal encoding on a dedicated compositor queue off the main thread so control RPCs remain `< 0.2 ms`.

### 1.4 Key WebKit Behavioral & Security Findings
1. **`lam-data://` `PUT` works cleanly up to 32 MB** on macOS 15 WebKit: `request.httpBody` arrives complete (`hasHttpBody: true`, `hasHttpBodyStream: false`, `patternOk: true` at every size). **Decision: Lock bulk `GET` and `PUT` to `lam-data://` — no loopback TCP binary server needed.**
2. **No `OPTIONS` preflight was sent on `lam-data://` `PUT`**, even with custom headers (`Content-Type: application/octet-stream`, `X-Lam-Token`). However, WebKit **does** send both `Origin: http://127.0.0.1:<port>` and `Referer` and `X-Lam-Token` directly on the `PUT` request.
   - **Security requirement for M2:** `LamDataSchemeHandler` must validate `Origin` against the exact allowed origin **and** verify a per-launch random `X-Lam-Token` directly on every `GET`/`PUT` (and still return `204` + CORS headers on `OPTIONS` for forward compatibility).
3. **Overscan width locked:** Total DOM→Metal layout lag is ~1 frame (`8–10 ms` complete), so **`64 CSS px` symmetric overscan** during active splitter drags covers fast drags up to ~3,800 CSS px/s at 60 Hz with zero visible seam.

---

## 2. M0(b) — Pooled-Scratch `render_two_level_sdf` Benchmark & Kernel Profile

Measured via `spikes/m0/viewport-bench` (`M0ViewportBench`) using unmodified `-target swift` generated shaders (`SdfRaymarchKernels.swift` + `LaminateRuntime.swift`), median of 6 runs after 2 warmups.

### 2.1 Metal Compilation & Startup Latency

| Operation | Measured Time | Takeaway |
|---|---:|---|
| `xcrun -sdk macosx metal` CLI | **Failed** (`missing MetalToolchain`) | Do **not** require `xcrun metal` for dev builds; compile from MSL source + cache with `MTLBinaryArchive` |
| Cold `makeLibrary(source:)` (164k lines, 3 kernels) | **8.17–10.13 s** | Never bundle unused kernels in one monolithic MSL compile; split or compile lazily per kernel |
| Warm `makeLibrary(source:)` (macOS shader cache) | **0.07–0.09 s** | Fast warm restarts automatically via system cache |
| Warm 19-PSO load from `MTLBinaryArchive` (`2.7 MB`) | **1.10–1.43 ms** | Near-instant PSO reload when cached on disk |
| Brick disk → `MTLBuffer` load (`athena_5365`, 3.3 MB) | **2.66–3.02 ms** | Host-side direct disk loading is effectively instant |

### 2.2 Resolution Sweep (`mode=0` studio+water, 1 spp)

| Resolution | Pixels | Scratch (144 B/px) | Unpooled GPU / Wall | Pooled (Shared) GPU / Wall | Pooled (Private) GPU / Wall | `LamPresent` GPU |
|---|---:|---:|---:|---:|---:|---:|
| `480×360` | 172,800 | 23.7 MB | 2.62 / 6.67 ms | 2.61 / 2.83 ms | **1.44 / 1.60 ms** | 0.012 ms |
| `640×480` | 307,200 | 42.2 MB | 2.05 / 13.10 ms | 2.12 / 2.40 ms | **2.10 / 2.34 ms** | 0.019 ms |
| `832×832` | 692,224 | 95.1 MB | 3.80 / 19.37 ms | 4.15 / 4.79 ms | **4.13 / 4.35 ms** | 0.040 ms |
| `1280×720` | 921,600 | 126.6 MB | 6.29 / 26.65 ms | 6.29 / 6.50 ms | **5.67 / 5.86 ms** | 0.058 ms |
| `1280×1280` | 1,638,400 | 225.0 MB | 7.31 / 41.95 ms | 7.24 / 7.85 ms | **7.14 / 7.33 ms** | 0.216 ms |
| `1920×1200` | 2,304,000 | 316.4 MB | 10.21 / 72.48 ms | 10.24 / 10.48 ms | **10.20 / 10.43 ms** | 0.323 ms |

Render sanity (`640×480`): `meanRGB = 0.6624`, `nonFinite = 0`, `fault = 0x0`.

**Critical finding:** **~80% of the previously measured 17–72 ms frame time was per-frame `MTLBuffer` allocation/page-zeroing** (`newBufferWithLength:` for 8 scratch buffers totaling 144 B/px). With pooled `storageModePrivate` scratch:
- Single `1920×1200` viewport runs at **~96 fps** (`10.20 ms` GPU / `10.43 ms` wall).
- Single `1280×1280` viewport runs at **~136 fps** (`7.14 ms` GPU / `7.33 ms` wall).
- Single `832×832` viewport runs at **~230 fps** (`4.13 ms` GPU / `4.35 ms` wall).
- `LamPresent.metal` (progressive R2 SSAA running mean + ACES Narkowicz `1.12` + sRGB) adds **`0.04–0.32 ms`**.

### 2.3 Mode Sweep (`832×832`, Pooled Private)

| Mode | GPU | Wall |
|---|---:|---:|
| `mode=0` studio + water | 3.56 ms | 4.20 ms |
| `mode=0` studio + floor | 2.42 ms | 2.86 ms |
| `mode=1` cut-cell DDA | 3.45 ms | 3.80 ms |
| `mode=2` cutaway slice | 2.28 ms | 2.74 ms |
| `mode=3` zebra fairness | 2.41 ms | 2.67 ms |
| `mode=4` brick diagnostics | 2.47 ms | 2.82 ms |

### 2.4 Per-Stage GPU Profile (`832×832`, Pooled Private)

| Stage | `mode=0` studio+water | `mode=2` cutaway |
|---|---:|---:|
| `s3` (Stage 1 sphere-trace) | 0.887 ms (26.4%) | 0.782 ms (37.7%) |
| `s5` (Stage 2 bisect + grad + adj) | 0.133 ms (4.0%) | 0.132 ms (6.4%) |
| `s7` (Stage 3a hull shade) | 0.465 ms (13.8%) | 0.380 ms (18.3%) |
| `s11` (Stage 3b cutaway) | < 0.05 ms | 0.161 ms (7.7%) |
| `s17` + `ifbmux_18` (Stage 4 pass-through + mux) | 0.246 ms (7.3%) | 0.247 ms (11.9%) |
| `s20` (Stage 5 water / floor / tonemap) | **1.470 ms (43.7%)** | 0.247 ms (11.9%) |
| **Sum** | **3.36 ms** | **2.08 ms** |

### 2.5 Dual Simultaneous Docked Viewports (1 Shared Scratch Pool, 1 Command Buffer)

Studio+Water (`mode=0`) + Cutaway Slice (`mode=2`) encoded sequentially into **one `MTLCommandBuffer`** sharing **one `storageModePrivate` scratch pool** (each viewport using its own 3.5 KB `hostBuf`):

| Viewport Pair | Combined GPU | Combined Wall | Effective FPS |
|---|---:|---:|---:|
| `2 × 640×480` | 3.36 ms | 3.65 ms | **274 fps** |
| `2 × 832×832` | 5.87 ms | 6.18 ms | **162 fps** |
| `2 × 1280×720` | 7.76 ms | 8.32 ms | **120 fps** |

### 2.6 1-Pixel Pick Proxy (`N = 1`, Pooled)
- **`0.069 ms` GPU / `0.196 ms` wall** — confirms 1-ray Laminate CAD picking over RPC (`~0.09 ms`) completes in **< 0.3 ms total**.

---

## 3. Decisions Locked by M0

1. **Bulk binary transport:** Lock to **`lam-data://` (`WKURLSchemeHandler`)** for both `GET` and `PUT` (0.94–1.63 GB/s, zero open TCP ports, `httpBody` intact up to 32 MB). Enforce both `Origin` allowlist and per-launch `X-Lam-Token` directly on `GET`/`PUT`.
2. **Shader packaging:** Ship `kernels.metal` (do **not** require `xcrun metal` / `MetalToolchain`, which is absent by default on Xcode 26) and cache compiled PSOs per bundle/kernel in `MTLBinaryArchive` (`1.1–1.4 ms` warm reload). Do not embed monolithic multi-megabyte MSL strings in Swift code.
3. **ABI (`LamBundleDesc`):** Separate the **shared large GPU scratch pool** (`storageModePrivate`, reused sequentially across viewports in one command buffer) from a **per-encode `hostBuf` slab** (3.5 KB per dispatch), so multiple viewports or batched kernel steps can encode into a single `MTLCommandBuffer` without clobbering each other's scalar/struct arguments.
4. **Frame budget & adaptive scaling:** With pooled scratch, 1–2 docked viewports comfortably hit **60–120 fps** at `0.75–1.0×` scale (`12 ms` interactive budget at 60 Hz, `7 ms` at 120 Hz; start `interactiveScale` at `0.75` and adapt from measured `gpuEndTime - gpuStartTime`).
5. **Solver GPU chunk limit:** Keep target `<= 8 ms` per solver command buffer (`<= 5 ms` when targeting 120 Hz ProMotion) so interactive orbits stay smooth during live solves.
6. **Overscan & compositor threading:** Lock active splitter-drag symmetric overscan to **`64 CSS px`** (`p95` DOM→Metal GPU complete is `10.4 ms`, ~1 frame at 60 Hz). Run `CAMetalLayer.nextDrawable()` and viewport encoding on a dedicated Metal compositor queue off `@MainActor` so control RPCs are never delayed by vsync drawable waits.
