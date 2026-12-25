# Laminate macOS Runtime (`lam-stage` & `lam-app`)

This zero-dependency Swift package provides two native macOS Metal apps built on `LamHostKit`:

1. **`lam-stage`** — A dynamic multi-window native Metal physics & live-shader stage with CoreText
   HUD overlays and a built-in MCP server (~10 ms live MSL compile via `MTLDevice.makeLibrary(source:)`).
   Every visualization opens in its own native macOS window that you can move, resize, full-screen,
   tile, keep around, or close with `⌘W` while working in your preferred terminal (`Ghostty`, `iTerm`,
   `claude`, `agy`, `codex`, etc.).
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

## 2. `lam-stage`: Multi-Window Metal Stage + MCP

### Build

```bash
cd ~/projects/laminate/runtime
swift build --product lam-stage
```

Zero third-party SwiftPM dependencies — links only Apple system frameworks (`AppKit`, `Metal`,
`QuartzCore`, `CoreGraphics`, `CoreText`).

### Register `lam-stage` as an MCP server in your agent harness

`lam-stage mcp` speaks stdio MCP (JSON-RPC 2.0) and connects over a user-only Unix socket
(`$LAM_STAGE_SOCKET`, default `~/Library/Caches/lam-stage/stage.sock`) to the `lam-stage gui`
daemon, **auto-launching it in the background on the first tool call** (pass `--headless` for
CI/SSH with no GUI windows).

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

You can also start the GUI daemon explicitly (e.g., to pre-load plugins or pass `--context`):

```bash
.build/debug/lam-stage gui \
  --allow-root ~/projects \
  --context "Focus on catamaran hull resistance optimization"
```

### Window & camera controls

- **Per-view native macOS windows**: Each `open_view_shader` / `open_view_kernel` call spawns a
  window (cascaded, without stealing keyboard focus from your terminal) or updates an existing
  window in place when reusing the same `id`.
- **Shortcuts**:
  - `⌘W` — close active view window (daemon stays alive for future views)
  - `⌘⇧W` — close all open view windows
  - `⌘⇧T` — auto-tile all open view windows on screen
  - `^⌘F` — native macOS Full Screen on any view window
  - `⌘Q` — quit `lam-stage`
- **Camera**: left-drag to orbit, right-drag / Shift+drag to pan, scroll to zoom, double-click or `R` to reset camera.
- **Built-in `lam` compiler & context discovery**: On startup `lam-stage` automatically locates `lam`
  (or builds it once via `go build` into `~/.cache/lam-stage/bin/lam`) and advertises its exact path
  + discovered `laminate-physics` baked bricks in MCP `initialize` instructions so agents don't
  re-download Go or rebuild `lam`.

### MCP tools exposed by `lam-stage`

- **File IO & GPU buffers** (root-scoped to `cwd` + `/tmp` + `~/.cache/lam-stage` + `--allow-root`,
  or unrestricted with `--allow-all-files`):
  - `stage_info` — inspect open views, loaded plugins, buffers, approved roots, and discovered `lam` binary/bricks
  - `load_file(path, dtype?)` — zero-copy load of `.bin` or NumPy `.npy` (auto dtype/shape) into `MTLBuffer`
  - `load_sdf_brick(base_path)` — loads `laminate-physics` format-v2 `<base>.{json,pool.bin,blocks.bin,coarse.bin}` in one call
  - `alloc_buffer`, `write_buffer`, `read_buffer`, `buffer_stats`, `save_buffer` (`.bin` / `.npy`), `list_buffers`, `dispose_buffer`
- **Physics execution**:
  - `load_plugin(path)` — load or hot-reload a `.lamplugin` bundle
  - `compile_lay(bundle, path | source)` — invoke `lam compile -target web -plugin` and hot-load live
  - `list_kernels`, `run_kernel` (Metal or C99)
- **Multi-window display & live shader injection**:
  - `open_view_kernel(id?, title?, width?, height?, focus?, bundle, kernel, buffers, params, render?, camera?, camera_paths?, quality?, hud?)`
  - `open_view_shader(id?, title?, width?, height?, focus?, msl, entry?, buffers?, uniforms?, tone_map?, exposure?, animate?, idle_samples?, camera?, hud?)` — compiles raw MSL in ~10 ms via `MTLDevice.makeLibrary(source:)`, auto-prepending `LamPaneFrame` (camera/dims/jitter/time), `lam_ray_dir`, `lam_viridis`, `lam_coolwarm`, and `lam_turbo`. Compile errors preserve any existing working view and return exact Metal diagnostics.
  - `update_view_uniforms`, `set_view_camera`, `set_view_hud` (CoreText title, subtitle, metrics lines, colorbar legend)
  - `list_views`, `tile_views`, `close_view(id)`, `close_all_views`
  - `snapshot(id, width?, height?, ssaa?, out_path?)` — renders a view offscreen to PNG and returns an MCP `image` block directly so multimodal agents can inspect their output and iterate.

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
