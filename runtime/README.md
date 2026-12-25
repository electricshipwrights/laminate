# Laminate macOS Runtime (`lam-stage` & `lam-app`)

This Swift package provides two native macOS Metal apps built on `LamHostKit`:

1. **`lam-stage`** — A native 4-pane Metal physics & shader stage with CoreText HUD overlays, an
   embedded collapsible `SwiftTerm` terminal (for running `agy` / `claude` / `codex` in the same
   window), and a built-in MCP server supporting live Metal shader injection (~10 ms compile via
   `MTLDevice.makeLibrary(source:)`).
2. **`lam-app`** — A `WKWebView` + single-layer `CAMetalLayer` underlay host for full web UIs such
   as Morphable (`examples/laminate`).

---

## 1. Prerequisites (macOS)

- **macOS 15+** on Apple Silicon (or Metal-capable Mac)
- **Xcode Command Line Tools** (`xcode-select --install`) — provides `swift`, `clang`, and Metal
- **Go 1.22+** (`brew install go`) — for `lam compile -target web -plugin`
- **Node.js 20+** (`brew install node`) — only needed for `lam-app` + Morphable
- **Python 3 + NumPy** — only needed if baking reference hull bricks in `laminate-physics`

---

## 2. `lam-stage`: 4-Pane Metal Stage + Embedded Terminal + MCP

### Build

```bash
cd ~/projects/laminate/runtime
swift build --product lam-stage
```

### Launch the window (with embedded terminal)

```bash
.build/debug/lam-stage \
  --allow-root ~/projects \
  --title "Laminate Stage"
```

- **Left**: 4 Metal-rendered panes:
  - **Layouts**: `⌘1`–`⌘4` (or `1`–`4` when stage is focused) switch between `1`, `2h`, `1+2`, `2x2`; drag splitters to resize.
  - **Solo any pane**: `⌘⇧1`–`⌘⇧4` solos/unsolos pane 0–3, `⌘Return` (or `F` / `Space` / `Shift+Double-Click`) toggles solo on the active pane, and **`^⌘F`** toggles native macOS Full Screen (`⌘T` hides/shows the terminal sidebar).
  - **Camera**: left-drag to orbit, right-drag / Shift+drag to pan, scroll to zoom, double-click or `R` to reset camera.
- **Right**: Collapsible `SwiftTerm` terminal (`⌘T` to toggle) with `LAM_STAGE_SOCKET`, `LAM_BIN`, `LAM_STAGE_CONTEXT_FILE`, and `lam`'s bin directory automatically prepended to `PATH`. Pass `--cmd claude` or `--cmd agy` to start your agent inside the window, `--context <file-or-text>` to pre-load domain context into MCP `initialize` instructions, or `--no-terminal` to hide the drawer on launch.
- **Built-in `lam` compiler**: On startup `lam-stage` automatically locates `lam` (or builds it once via `go build` into `~/.cache/lam-stage/bin/lam`), puts it on `PATH` / `$LAM_BIN` in the embedded terminal, and advertises its exact path + discovered `laminate-physics` bricks in MCP `initialize` instructions so the agent won't download Go or rebuild `lam`.

### Register `lam-stage` as an MCP server in your agent harness

`lam-stage mcp` speaks stdio MCP (JSON-RPC 2.0) and connects over the user-only Unix socket
(`$LAM_STAGE_SOCKET`, default `~/Library/Caches/lam-stage/stage.sock`) to the open window (or
auto-launches the GUI window if none is running; pass `--headless` for CI/SSH with no window).

**Claude Code:**
```bash
claude mcp add --scope user lam-stage -- \
  /Users/<you>/projects/laminate/runtime/.build/debug/lam-stage mcp \
  --allow-root /Users/<you>/projects
```

**Codex CLI:**
```bash
codex mcp add lam-stage -- \
  /Users/<you>/projects/laminate/runtime/.build/debug/lam-stage mcp \
  --allow-root /Users/<you>/projects
```

**Generic MCP config** (`agy`, Gemini CLI, Cursor, etc.):
```json
{
  "mcpServers": {
    "lam-stage": {
      "command": "/Users/<you>/projects/laminate/runtime/.build/debug/lam-stage",
      "args": ["mcp", "--allow-root", "/Users/<you>/projects"]
    }
  }
}
```

### MCP tools exposed by `lam-stage`

- **File IO & GPU buffers** (root-scoped to `cwd` + `/tmp` + `~/.cache/lam-stage` + `--allow-root`,
  or unrestricted with `--allow-all-files`):
  - `load_file(path, dtype?)` — zero-copy load of `.bin` or NumPy `.npy` (auto dtype/shape) into `MTLBuffer`
  - `load_sdf_brick(base_path)` — loads `laminate-physics` format-v2 `<base>.{json,pool.bin,blocks.bin,coarse.bin}` in one call
  - `alloc_buffer`, `write_buffer`, `read_buffer`, `buffer_stats`, `save_buffer` (`.bin` / `.npy`), `list_buffers`, `dispose_buffer`
- **Physics execution**:
  - `load_plugin(path)` — load or hot-reload a `.lamplugin` bundle
  - `compile_lay(bundle, path | source)` — invoke `lam compile -target web -plugin` and hot-load live
  - `list_kernels`, `run_kernel` (Metal or C99)
- **4-pane display & live shader injection**:
  - `set_layout(mode: "1" | "2h" | "2v" | "1+2" | "2x2", pane?: 0..3, split_x?, split_y?)`
  - `set_pane_kernel(pane, bundle, kernel, buffers, params, render?, camera?, camera_paths?, quality?, hud?)`
  - `set_pane_shader(pane, msl, entry?, buffers?, uniforms?, tone_map?, exposure?, animate?, idle_samples?, camera?, hud?)` — compiles raw MSL in ~10 ms via `MTLDevice.makeLibrary(source:)`, auto-prepending `LamPaneFrame` (camera/dims/jitter/time), `lam_ray_dir`, `lam_viridis`, `lam_coolwarm`, and `lam_turbo`. Compile errors preserve the previous working shader and return exact Metal diagnostics.
  - `set_pane_uniforms`, `set_pane_camera`, `set_pane_hud` (CoreText title, subtitle, metrics lines, colorbar legend), `clear_pane`
  - `snapshot(pane?, width?, height?, ssaa?, out_path?)` — renders a pane or full multi-pane grid to PNG and returns an MCP `image` block directly so multimodal agents can inspect their output and iterate.

---

## 3. `lam-app`: Web UI Host (Morphable + `laminate-physics`)

### One-command launcher (Morphable + `laminate-physics`)

Assuming `laminate`, `laminate-physics`, and `morphable-ui` (`feat/laminate-integration`) are
sibling checkouts with bricks baked (`python3 scripts/bake_reference_bricks.py`):

```bash
cd ~/projects/morphable-ui
npm --workspace=@morphable/example-laminate run lam-app
```

### Manual build & launch

```bash
cd ~/projects/laminate
go run ./cmd/lam compile -target web -plugin -bundle sdf_raymarch \
  -out /tmp/sdf_raymarch.lamplugin \
  ~/projects/laminate-physics/lam_sdf_brick/sdf_raymarch.lay

cd ~/projects/laminate/runtime
swift build --product lam-app
.build/debug/lam-app \
  --url http://127.0.0.1:5173 \
  --plugin /tmp/sdf_raymarch.lamplugin \
  --watch \
  --title "Laminate Physics Studio" \
  --width 1400 --height 900
```

### Connecting an agent harness to Morphable (`morphable-connect`)

Build the local connector once in `~/projects/morphable-ui`:

```bash
npm --workspace=@morphable/connect run build
```

Then add it to your harness (e.g. Claude Code):

```bash
claude mcp add --scope user morphable-laminate -- \
  node ~/projects/morphable-ui/packages/connect/dist/connect.cjs \
  --origin http://127.0.0.1:5173
```

Open the **Chat** panel in `lam-app`, switch to **External AI**, and paste the one-time pairing
code into your agent conversation.
