# Design Spec: Web-Based UIs & Render-Kernel Viewports for Laminate

**Status:** M0 spikes complete (`docs/web_ui_m0_results.md`). ABI, bulk binary transport (`lam-data://`), shader caching (`MTLBinaryArchive`), drag overscan (`64 CSS px`), off-main-thread Metal compositor queue, and pooled-scratch frame budgets are locked. M1 implementation in progress.

### Locked Design Decisions
1. **Repository**: All components (`lam -target web` codegen, `LamHostKit`, `lam-app`, `@laminate/runtime`) live together inside `electricshipwrights/laminate` so compiler codegen, ABI manifest, native runtime, and JS SDK evolve in lock-step.
2. **Platform & Portability**: macOS-first (`Swift` + `WKWebView` + `Metal`), with a clean `LamTransport` boundary in `@laminate/runtime` so generated JS/TS kernel bindings remain backend-portable.
3. **Distribution**: Single `LamHostKit` SwiftPM library powering both a generic dev shell (`lam-app` with `.lamplugin` dynamic loading + Vite/HMR) and standalone macOS `.app` bundles (statically linked kernels + bundled web assets).
4. **Panel Layout Constraint**: Panels are **strictly docked/tiled** (only HTML menus, popovers, modals, tooltips, drag indicators, and HUD overlays float over panels). A single full-window `CAMetalLayer` underlay behind a transparent `WKWebView` handles 100% of live viewport compositing—no live in-DOM `<canvas>` streaming fallback is needed (snapshots/exports use an on-demand `viewport.snapshot()` path).
5. **Render Contract**: Kernels outputting `Buf[Vec3[F32], N]` or `Buf[Vec4[F32], N]` (`N = width * height`) with optional `@render(...)` metadata for resolution, subpixel jitter, and linear/sRGB mode.
6. **Execution Backend**: Defaults to **Metal** (`f32` and `df64`) for all kernels; callers can explicitly request `{ backend: "c" }` per call (or per kernel in config) when IEEE-754 `F64` CPU execution is desired. `F32` buffers are converted at the C boundary (§2.3). Dense LU already runs on the CPU in the generated Swift/Metal path, so LU alone is not a reason to choose `c`.
7. **Shared Metal plan**: `-target web` reuses the stage planning, struct layouts, and host-sync analysis behind `-target swift` (`pkg/lam/swift_metal_plan.go`). It adds a manifest, JS bindings, and a C dispatch surface, not a second Metal lowering.

---

## 1. End-to-End Architecture

One shared `MTLDevice`, one GPU `LamBuffer` handle table, and no field or pixel round-trips through JavaScript for Metal kernels and live viewports:

```mermaid
flowchart LR
    subgraph WebContent["WKWebView (WebContent Process, drawsBackground = false)"]
        UI["Docked Web Panel System + HTML HUDs / Menus / Modals"]
        VP["<lam-viewport> Docked CAD Panel (transparent hole + DOM input)"]
        SDK["@laminate/runtime + Generated Typed Bindings"]
        UI --> SDK
        UI --> VP
        VP --> SDK
    end

    subgraph Host["Native Host Process (LamHostKit — Swift + Metal)"]
        RPC["Control RPC (WKScriptMessageHandlerWithReply)"]
        BIN["Bulk Binary Scheme (lam-data:// WKURLSchemeHandler)"]
        BUF["GPU Buffer Table (MTLBuffer StorageModeShared)"]
        EXEC["Kernel Executor (Metal Default + Optional C99 Pool)"]
        COMP["Viewport Compositor (Single Full-Window CAMetalLayer + GPU SSAA)"]
        DISK["Host Asset Loader (.pool.bin / .blocks.bin / .coarse.bin)"]

        RPC --> EXEC
        RPC --> COMP
        BIN <--> BUF
        DISK --> BUF
        BUF <--> EXEC
        BUF --> COMP
    end

    SDK <-->|"Small JSON / Structs / Handles"| RPC
    SDK <-->|"TypedArray ArrayBuffers (on-demand)"| BIN
    COMP -.->|"Zero-copy 120Hz Metal Underlay"| VP
    COMP -.->|"On-demand PNG/RGBA snapshots"| BIN
```

### Repository Layout (`electricshipwrights/laminate`)

```text
laminate/
  pkg/lam/web_compile.go      # `lam compile -target web`: manifest.json, .d.ts/.js, C-ABI registry (on swift_metal_plan.go)
  runtime/
    Package.swift             # SwiftPM package exporting `LamHostKit` library + `lam-app` executable
    Sources/
      CLamABI/                # Public C header `lam_bundle_abi.h` shared by codegen & Swift
      LamHostKit/
        LamHost.swift         # App/window controller, WKWebView setup, file dialogs
        LamBridge.swift       # Control RPC (WKScriptMessageHandlerWithReply) + lam-data:// scheme
        LamBufferTable.swift  # MTLBuffer (StorageModeShared) registry + disk loader
        LamExecutor.swift     # Batch splitting, chunked solves, cancellation, scratch pools, C99 fallback
        LamPluginLoader.swift # Dynamic dlopen (.lamplugin) + static bundle registration
        LamCompositor.swift   # Single full-window CAMetalLayer, CADisplayLink, progressive SSAA
        Shaders/
          LamPresent.metal    # Accumulate + ACES/sRGB (Vec3/Vec4) + rounded-rect/scissor composite
      LamAppCLI/              # `lam-app` generic dev shell (--url, --web, --plugin, --watch)
    js/
      packages/runtime/       # `@laminate/runtime`: LamTransport, LamBuffer, lam.batch, <lam-viewport>
```

---

## 2. Compiler Codegen (`lam compile -target web`)

```bash
# Emit bundle sources (for static linking into a standalone .app)
lam compile -target web -out build/my_kernels lam_sdf_brick/sdf_raymarch.lay lam_hydro/hydrostatics.lay

# Emit a ready-to-load macOS dev plugin (.lamplugin: libkernels.dylib + kernels.metallib + manifest.json)
lam compile -target web -plugin -out build/physics.lamplugin lam_sdf_brick/sdf_raymarch.lay lam_hydro/hydrostatics.lay
```

### 2.1 Generated Outputs

| File | Role |
|---|---|
| `manifest.json` | Canonical ABI metadata for all primal & `@grad` kernels, structs, symbolic dims, and `@render` bindings. |
| `kernels.d.ts` + `kernels.js` | Strongly typed TypeScript interfaces for `.lam` `case class`es and typed async kernel + `.grad` functions built on `@laminate/runtime`. |
| `kernels.metal` | Combined Metal compute shader source (compiled via `MTLDevice.makeLibrary(source:)` + cached on disk in `MTLBinaryArchive`, ~1.2 ms warm PSO load; does **not** require optional `xcrun metal` / `MetalToolchain`). |
| `kernels_c.h` / `kernels_c.c` | C99 kernels (used when caller passes `{ backend: "c" }`). |
| `lam_bundle_registry.m` | Generated Objective-C dispatch glue (it encodes Metal commands) behind a C ABI, exposing `const LamBundleDesc* lam_bundle_descriptor(void)` with **per-context** scratch buffers (no `static` globals, safe for concurrent viewports/solvers). |

### 2.2 Canonical `manifest.json` Schema

```json
{
  "schemaVersion": 1,
  "bundleName": "physics",
  "structs": {
    "Vec3_F32": {
      "metalSize": 12, "metalAlign": 4,
      "cSize": 24, "cAlign": 8,
      "fields": [
        { "name": "x", "type": "f32", "metalOffset": 0, "cOffset": 0 },
        { "name": "y", "type": "f32", "metalOffset": 4, "cOffset": 8 },
        { "name": "z", "type": "f32", "metalOffset": 8, "cOffset": 16 }
      ]
    },
    "SdfRenderCfg": { "...": "..." }
  },
  "kernels": {
    "geom.sdf_raymarch.render_two_level_sdf": {
      "index": 0,
      "hasGrad": false,
      "hostSync": false,
      "dims": ["P", "S", "C", "DP", "DC", "W", "N"],
      "psoNames": ["lam_geom__sdf_raymarch__render_two_level_sdf_s0", "..."],
      "inputs": [
        { "name": "pool",   "kind": "buf", "elem": "f32", "dimExpr": "P" },
        { "name": "slots",  "kind": "buf", "elem": "i32", "dimExpr": "S" },
        { "name": "rcfg",   "kind": "val", "type": "SdfRenderCfg" }
      ],
      "outputs": [
        { "name": "out", "kind": "buf", "elem": "Vec3_F32", "dimExpr": "N" }
      ],
      "render": {
        "format": "rgb32f",
        "widthPath": "rcfg.width",
        "heightPath": "rcfg.height",
        "pixelDim": "N",
        "jitterXPath": "rcfg.jitterX",
        "jitterYPath": "rcfg.jitterY",
        "outputLinearPath": "rcfg.outputLinear",
        "toneMap": { "curve": "aces-narkowicz", "exposure": 1.12 }
      }
    }
  }
}
```

`hostSync` is `true` for kernels containing `luSolve`, `pcg`, `bicgstab`, `converge`, or any other stage the Metal plan marks `HasHostSync`. These commit and wait mid-kernel, so the executor must treat them as batch boundaries (§3.3).

### 2.3 Unified C-ABI Descriptor (`lam_bundle_abi.h`)

Both static `.app` builds and dynamically `dlopen`'d `.lamplugin` bundles expose the exact same entry point:

```c
typedef struct {
    // Fixed prefix: the host checks these two fields before reading anything else.
    uint32_t    abi_version;
    uint32_t    struct_size;
    const char* manifest_json;

    void*       (*create_scratch)(void* mtl_device);
    void        (*destroy_scratch)(void* scratch);
    // Encodes all compute stages for kernel `kernel_index` into caller's MTLCommandBuffer/Encoder.
    // `host_mtl_buf` + `host_offset` is a caller-owned uniform slab (distinct per encode in a batch/multi-viewport CB);
    // `scratch` is a shared `storageModePrivate` GPU scratch pool reused sequentially across dispatches.
    // `hostSync` kernels commit and wait internally, and may replace `*cb_io` / `*enc_io`.
    // All `in_bufs` must already be committed when calling a `hostSync` kernel.
    // `in_bufs` / `out_bufs` are `id<MTLBuffer>` (bridged void*); `in_vals` / `out_vals` are packed struct pointers.
    int32_t     (*encode_metal)(
        uint32_t kernel_index,
        void* mtl_device, void* mtl_queue, void** cb_io, void** enc_io,
        void* host_mtl_buf, size_t host_offset,
        void* fault_mtl_buf, void* scratch, const void* const* psos,
        const int32_t* dims,
        const void* const* in_bufs, const void* const* in_vals,
        void* const* out_bufs, void* const* out_vals
    );
    // Synchronous C99 execution (for `{ backend: "c" }`).
    int32_t     (*call_c)(
        uint32_t kernel_index,
        const int32_t* dims,
        const void* const* in_bufs, const void* const* in_vals,
        void* const* out_bufs, void* const* out_vals,
        uint32_t* fault_bits
    );
    // Split-tape @grad: `fwd` creates a tape, `bwd` may run many times, the host then frees it.
    // `in_flight` work must complete before `destroy_tape`. One-shot vjp uses `encode_metal`.
    int32_t     (*encode_fwd)(
        uint32_t kernel_index, void* mtl_device, void* mtl_queue, void** cb_io, void** enc_io,
        void* fault_mtl_buf, void* scratch, const void* const* psos, const int32_t* dims,
        const void* const* in_bufs, const void* const* in_vals,
        void* const* out_bufs, void* const* out_vals, void** tape_out
    );
    int32_t     (*encode_bwd)(
        uint32_t kernel_index, void* mtl_device, void* mtl_queue, void** cb_io, void** enc_io,
        void* fault_mtl_buf, void* scratch, const void* const* psos,
        void* tape, const void* const* cot_bufs, const void* const* cot_vals,
        void* const* grad_bufs, void* const* grad_vals
    );
    void        (*destroy_tape)(uint32_t kernel_index, void* tape);
} LamBundleDesc;

const LamBundleDesc* lam_bundle_descriptor(void);
```

**Type marshaling** (per `docs/language.md` §6.1):

| Type | Metal buffer | C99 buffer | Sharing one `MTLBuffer` |
|---|---|---|---|
| `F64` | 8-byte IEEE `double` | 8-byte IEEE `double` | Zero-copy |
| `I32`, `Bool` | `int32_t`, `uint8_t` | `int32_t`, `uint8_t` | Zero-copy |
| `F32` | 4-byte `float` | 8-byte `double` | **Convert** |
| Structs | `metalSize` / `metalOffset` | `cSize` / `cOffset` | Zero-copy only if the layouts are identical |

- `LamHostKit` packs JS objects using the manifest offsets for the chosen backend. `F64` is always written as an IEEE `double`; generated shaders convert to and from `df64` internally, so the host never packs `(hi, lo)` pairs.
- For `{ backend: "c" }`, the executor widens `F32`-bearing inputs into temporary C buffers and narrows outputs back. GPU-visible buffers always keep the Metal layout. A true-`f32` C target could remove this copy later.

---

## 3. App Wrapper & JS↔Native Bridge (`LamHostKit` + `@laminate/runtime`)

### 3.1 Dev Shell (`lam-app`) vs. Standalone `.app`

| Mode | How it runs | Web assets | Kernels |
|---|---|---|---|
| **Dev shell (`lam-app`)** | `lam-app --url http://localhost:5173 --plugin build/physics.lamplugin --watch` | Vite / dev server (full HMR) or `--web ./dist` | `dlopen` `.lamplugin`; `--watch` triggers `lam compile -target web -plugin` and hot-reloads pipelines. Each build loads from a unique path, since `dlclose` may not unload Objective-C images; old images stay mapped until exit |
| **Standalone `.app`** | SwiftPM / Xcode app linking `LamHostKit` + generated `.o`/`.metallib` | Bundled `dist/` served via `lam-app://app/index.html` (`WKURLSchemeHandler`) | Statically registered `lam_bundle_descriptor()` |

### 3.2 Portable `LamTransport` & Dual-Channel IPC

`@laminate/runtime` talks exclusively to a minimal `LamTransport` interface:
- **Control RPC (`WKScriptMessageHandlerWithReply` → `window.webkit.messageHandlers.lam`)**:
  - `buffer.alloc({ dtype, length }) -> { id, byteLength }`
  - `buffer.dispose({ id })`
  - `buffer.loadFile({ path, dtype, offset?, length? }) -> { id, length, byteLength }` (`path` must be under an approved root or be a file-dialog token, §3.4; host reads `.pool.bin` / `.blocks.bin` / `.coarse.bin` straight into `MTLBuffer`—zero IPC copy)
  - `kernel.call({ bundle, kernel, backend?: "metal"|"c", dims, inputs, outBuffers? }) -> { outputs, gpuMs, faultBits }`
  - `job.cancel({ jobId })`, with progress events `{ jobId, step, residual?, gpuMs }` (callers supply `jobId` on `kernel.call` / `kernel.batch`)
  - `kernel.batch({ ops: [...], backend?: "metal"|"c" }) -> { results, gpuMs, faultBits }` (runs a sequence of kernel dispatches + viewport invalidations in one RPC, using as few command buffers as §3.3 allows)
  - `viewport.create({ id })` / `viewport.dispose({ id })`
  - `viewport.setLayout({ rects: [{ id, x, y, w, h, dpr, clip, cornerRadius, visible }] })` (single batched message for all docked viewports)
  - `viewport.bind({ id, bundle, kernel, buffers, params, quality })`
  - `viewport.update({ id, params?, buffers?, interactive? })` (coalesced per vsync—rapid pointer moves never queue up)
  - `viewport.snapshot({ id, width, height, ssaa, format: "png"|"rgba8" }) -> { url }`
  - `host.setClearColor({ r, g, b, a })` (syncs `CAMetalLayer` clear color to web theme)
  - `host.openFileDialog(...)` / `host.saveFileDialog(...)`
- **Bulk Binary Channel (`lam-data://` `WKURLSchemeHandler`)**:
  - `GET lam-data://buf/{id}?offset=...&len=...` → raw `ArrayBuffer` (for reading small diagnostics, curves, or picked values back to JS)
  - `PUT lam-data://buf/{id}?offset=...` → writes a JS `TypedArray` directly into `[mtlBuffer contents]`
  - `GET lam-data://snapshot/{token}` → raw PNG/RGBA bytes from `viewport.snapshot()`

### 3.3 Resource Safety & Execution Semantics
- `LamBuffer<T>` supports explicit `buf.dispose()` plus a `FinalizationRegistry` backup.
- Symbolic `dim_*` constraints from `manifest.json` are validated on the host before any Metal dispatch.
- **Batch splitting**: consecutive kernels with `hostSync: false` share a command buffer. The executor commits before each `hostSync` kernel, runs it, then starts a new one. A batch is ordered, but not atomic.
- **GPU time limits**: running off the main thread protects the DOM, not the GPU. Long dispatches can still delay viewport frames. The executor targets at most ~8 ms of solver work per command buffer (tune in M0), and JS expresses long solves as repeated short steps. A single stage that exceeds the limit cannot be split by the host; it is reported in `gpuMs` and needs a kernel change.
- **Cancellation** takes effect between command buffers.
- **Buffer ownership**: each `LamBuffer` has a version and tracks in-flight readers and writers. If a solver, `PUT`, or C kernel writes a buffer that a viewport is reading, the write goes to a second backing buffer, which becomes current on completion. Partial writes first copy the current contents. Viewports always sample one consistent version.
- **Ordering**: work on different queues is ordered with `MTLSharedEvent`; CPU access waits for the relevant GPU work.
- **Disposal** is deferred until in-flight work completes.
- `@grad` kernels expose `.fwd(inputs) -> { outputs, tape }`, `.bwd(tape, cotangents)`, `tape.dispose()`, and one-shot `.grad(inputs, cotangents, { out? })`, producing `LamBuffer`s directly bindable into `render_two_level_sdf` (`dPool`, `dCoarse`, `mode = 5`).

### 3.4 Bridge Security

- The bridge and `lam-data://` accept requests only from the main frame of an allowed origin: `lam-app://app`, or the exact origin passed to `--url`. Navigation to any other origin is blocked or opens in the default browser.
- `buffer.loadFile` accepts paths under roots approved at launch (`--allow-root`) or opaque tokens from `host.openFileDialog`. Paths are resolved, including symlinks, before the check.
- `lam-data://` responses send CORS headers for the allowed origin only. Because macOS WebKit skips `OPTIONS` preflight on custom schemes while still forwarding `Origin` and custom headers, `LamDataSchemeHandler` validates `Origin` **and** a per-launch random `X-Lam-Token` directly on every `GET` and `PUT` (while still answering `OPTIONS` with `204`). Buffer and snapshot IDs are unguessable.
- Offsets and lengths are bounds-checked on every `GET`, `PUT`, and `loadFile`.

---

## 4. Docked CAD Viewports (`<lam-viewport>` & Single-Layer Metal Underlay)

Because panels are strictly docked/tiled, the window hierarchy is simple, and live pixels never leave the GPU:

```text
NSWindow.contentView
 ├── [bottom] LamMetalHostView (single full-window CAMetalLayer, 120Hz CADisplayLink)
 └── [top]    WKWebView (drawsBackground = false, receives all DOM pointer/wheel/key events)
```

### 4.1 Integration Contract with Your Web Panel System

1. **Minimal CSS transparency contract**:
   - `html, body` and the panel system's outer docking/split layout containers have `background: transparent` (the Metal layer's clear color is synced to your CSS `--workspace-bg` via `host.setClearColor`).
   - All non-CAD panels, tab bars, panel headers, split gutters, dropdown menus, context menus, modals, tooltips, and CAD HUD overlays keep their normal opaque/translucent CSS backgrounds—so they automatically cover or alpha-blend *on top* of the Metal layer!
   - The docked panel body containing `<lam-viewport>` clears its background:
     ```css
     .panel-body:has(lam-viewport) { background: transparent !important; }
     ```
2. **Automatic geometry & tab-visibility tracking (`<lam-viewport>`)**:
   - `<lam-viewport>` observes its own `getBoundingClientRect()`, `devicePixelRatio`, `border-radius`, and ancestor `overflow: hidden` clip rects via `ResizeObserver` + `IntersectionObserver` + explicit layout events from the panel system. `ResizeObserver` misses panels that move without resizing, so the panel system must call `lam.flushLayout()` during splitter drags and after any dock change.
   - Hidden tabs (`display: none` / zero-area / unmounted) set `visible: false`, dropping that viewport's GPU cost to **0%**.
   - Multiple docked CAD panels (e.g., 4-up quad view or Studio + Cutaway + Adjoint) all composite into **one `CAMetalDrawable`** in **one `MTLCommandBuffer`** per vsync.
3. **Smooth splitter drag & resize**:
   - WebKit composites web content from another process, so `presentsWithTransaction` can sync Metal with window resizing but not with a CSS splitter. Instead, during active splitter drags, each viewport renders with **symmetric overscan** (`pad = 64 CSS px`, `W' = W + 2·pad`, `H' = H + 2·pad`, scaling `tanHalfFov' = tanHalfFov · H'/H`) so the inner `W × H` camera rays and HTML/SVG overlays stay pixel-identical with zero kernel changes, while `LamPresent.metal` applies an **asymmetric** scissor clip (extending past edges with opaque neighbours and splitting adjacent viewports at the gutter centre). Once idle, `pad` drops to `0` so converged 8-spp stills waste no pixels. Run `CAMetalLayer.nextDrawable()` and viewport encoding on a dedicated compositor queue off `@MainActor` so vsync waits never stall control RPCs.
4. **Frame budget (locked by M0 on Apple M4 Max, `athena_5365`, 1 spp)**:
   - Pooling the 8 `storageModePrivate` scratch buffers (144 B/px) eliminates ~80% of the unpooled wall time (which was `newBufferWithLength:` page-zeroing):
     - `832×832`: **4.13 ms GPU / 4.35 ms wall** (vs 19.37 ms unpooled)
     - `1280×720`: **5.67 ms GPU / 5.86 ms wall** (vs 26.65 ms unpooled)
     - `1280×1280`: **7.14 ms GPU / 7.33 ms wall** (vs 41.95 ms unpooled)
     - `1920×1200`: **10.20 ms GPU / 10.43 ms wall** (vs 72.48 ms unpooled)
     - `LamPresent.metal` (progressive SSAA + ACES + sRGB): **0.04–0.32 ms**
     - Dual simultaneous docked viewports (Studio+Water + Cutaway, 1 shared scratch pool, 1 CB): **`2 × 832×832` in 5.87 ms GPU / 6.18 ms wall (162 fps)**; **`2 × 1280×720` in 7.76 ms GPU / 8.32 ms wall (120 fps)**.
     - 1-pixel pick proxy (`N = 1`, pooled): **0.069 ms GPU / 0.196 ms wall** (+ 0.09 ms control RPC = < 0.3 ms total).
   - While `interactive: true`, the host adapts `interactiveScale` (starting at `0.75`) from measured GPU time so all visible viewports stay within budget (12 ms at 60 Hz, 7 ms at 120 Hz).
   - Viewports render sequentially sharing one `storageModePrivate` scratch pool sized for the largest viewport, with per-viewport 3.5 KB `hostBuf` slabs.

### 4.2 Render Kernel Contract (`@render`) & GPU Presentation Pipeline

Any Laminate kernel returning `Buf[Vec3[F32], N]` (`rgb32f`) or `Buf[Vec4[F32], N]` (`rgba32f`) with `N = width * height` works with `<lam-viewport>`:

```scala
@render(
  width = rcfg.width,
  height = rcfg.height,
  format = RGB32F,
  jitter = (rcfg.jitterX, rcfg.jitterY),
  outputLinear = rcfg.outputLinear,
  toneMap = AcesNarkowicz(exposure = 1.12),
)
kernel def render_two_level_sdf[P, S, C, DP, DC, W, N](...): Buf[Vec3[F32], N]
```

`@render` is a language change: the parser currently accepts only `@grad`. It needs a grammar and semantics entry in `docs/language.md`, plus checks that its paths exist and have the right types.

**Host-side Metal pipeline (`LamPresent.metal`)** — zero CPU/JS pixel copies:
1. **Per-viewport state**: `rawOutBuf` (`MTLBuffer`, `width * height * (12 or 16)` bytes), `accumTex` (`MTLTexture`, `rgba32Float`), `sampleCount`, `epoch`.
2. **Interactive frame (`interactive == true` or `sampleCount == 0`)**:
   - Dispatches the Laminate render kernel at `interactiveScale` (if dragging) or `1.0×` DPR with `jitter = (0.5, 0.5)`, `outputLinear = true`.
   - Copies linear RGB(A) into `accumTex`, applies the kernel's declared `toneMap` + sRGB (skipped if kernel has no `outputLinear` and outputs display color directly), clips to viewport rect + `cornerRadius`, and composites into the `CAMetalDrawable` (alpha-blending if `RGBA32F`).
3. **Progressive idle SSAA (`interactive == false`, `sampleCount < idleSamples`)**:
   - A change of render scale resets `accumTex`; low-resolution interactive samples are never mixed into the full-resolution mean.
   - On each subsequent `CADisplayLink` tick—with **zero JS round-trips**—dispatches 1 more pass with R2 quasi-random subpixel jitter `(jitterX, jitterY)`, updates running mean in `accumTex`, and re-blits to the drawable.
   - Once `sampleCount == idleSamples` (default `8`), the compositor stops dispatching for that viewport (**0% idle GPU**).
4. **Live simulation coupling**:
   - When `lam.batch(...)` mutates `waveEta`, `dPool`, or `pose` and calls `b.invalidateViewport(vp)`, `sampleCount` resets to `0` and the new frame renders from the new buffer version with no field data crossing IPC.
5. **3D Picking & HTML Overlays**:
   - Camera orbit/pan/zoom run in JS/TS on `<lam-viewport>`'s standard DOM pointer/wheel events.
   - Surface picking uses a tiny 1-ray Laminate kernel (`pick_two_level_sdf`) invoked via normal RPC (latency to be measured in M0), returning `{ hit, pos, normal, phi, adjVal }` to drive cutaway slice placement, orbit pivots, and projected HTML/SVG HUD labels.

---

## 5. Phased Implementation Roadmap (in `electricshipwrights/laminate`)

| Phase | Deliverables | Verification Gate |
|---|---|---|
| **M0 — Spikes** | (a) Transparent `WKWebView` over `CAMetalLayer`: splitter drag, DOM refresh rate, and `fetch` `GET`/`PUT` (including CORS preflight) to `lam-data://` from a localhost page. (b) One viewport through the existing `-target swift` bindings with pooled scratch, plus a kernel profile. | Written results that set overscan width, GPU time limits, target frame rate, and the bulk-write path. If `PUT` fails (e.g. dropped `httpBody` or preflight issues in `WKURLSchemeHandler`), fall back to a loopback `127.0.0.1` binary HTTP endpoint gated by a per-launch random bearer token before M2. ABI and frame budget are then locked. |
| **M1 — `lam -target web` Codegen** | `pkg/lam/web_compile.go` emitting `manifest.json`, `kernels.d.ts`/`kernels.js`, `kernels.metal`, `kernels_c.{h,c}`, instance-scoped `lam_bundle_registry.m`, `@render` parsing + `docs/language.md` entry, and `-plugin` `.lamplugin` builder. | `lam compile -target web -plugin` succeeds on `lam_hydro/hydrostatics.lay` and `lam_sdf_brick/sdf_raymarch.lay`; C test harness invokes both Metal (`df64`/`f32`) and C99 via `lam_bundle_descriptor()` and matches fixtures, including an `F32` buffer passed between both backends and a split `fwd`/`bwd` on a `@grad` kernel. |
| **M2 — `LamHostKit` + `lam-app` + `@laminate/runtime`** | SwiftPM package (`LamHostKit` + `lam-app` CLI), `WKScriptMessageHandlerWithReply` RPC, `lam-data://` binary scheme, `LamBufferTable` (with direct disk file loading), `lam.batch()` with `hostSync` splitting, buffer versioning, cancellation, bridge security, `dlopen` plugin loader + `--watch`, and `@laminate/runtime` TS package. | Web app running inside `lam-app` executes `lam_hydro` (2-DOF GZ curve on Metal `df64`) and `lam_rankine` (`{ backend: "c" }`), verifies `faultBits` and `LamBuffer` disposal, and survives Vite HMR without losing GPU state. A batch mixing `hostSync` and ordinary kernels gives the same results as separate calls; a chunked solve can be cancelled; disallowed origins and paths are rejected. |
| **M3 — `<lam-viewport>` Metal Underlay & Progressive SSAA** | Single full-window `CAMetalLayer` behind transparent `WKWebView`, `LamPresent.metal` (Vec3/Vec4 + R2 progressive SSAA + ACES/sRGB + rounded-rect clip), `<lam-viewport>` custom element with layout events and overscan, GPU-time-driven `interactiveScale`. | Docked multi-panel CAD demo running 2 simultaneous `render_two_level_sdf` viewports (Studio + Cutaway Slice) with HTML menus/modals/HUDs on top; the orbit frame rate set in M0 (target 60 fps), no viewport dispatches once converged, and no visible gaps during splitter drags. With the script's 4 jitter offsets, a still matches `laminate-physics/scripts/render_sdf_craft.py` within 1/255 per channel; the 8-spp R2 result is compared against a high-sample reference with a stated tolerance. |
| **M4 — Snapshots, Live Solver Coupling, Picking & Standalone `.app`** | `viewport.snapshot()` PNG export via `lam-data://`, `pick_two_level_sdf` 1-ray kernel + HTML callouts, `lam.batch()` live solver → viewport demo (`waveEta` / `@grad` `dPool`), and standalone `.app` SwiftPM template. | Live solver updates `waveEta` / `dPool` on GPU and renders with no field data transferred through JS, and orbiting stays responsive during the solve; exported PNG matches live viewport; standalone `.app` launches cleanly with no dev server. |
