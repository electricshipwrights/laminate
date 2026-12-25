# Laminate macOS Runtime (`lam-stage` & `LamCore`)

A zero-dependency native macOS Metal runtime for Laminate:

- **`LamCore`** — Pure `Foundation` + `Metal` compute library (`CLamABI`, manifest decoding, COW
  `MTLBuffer` table with root-scoped file IO, `.lamplugin` `dlopen` loader, Metal/C99 kernel
  executor).
- **`lam-stage`** — Dynamic multi-window native Metal physics & live-shader stage with CoreText
  HUD overlays and a built-in MCP server (~10 ms live MSL compile via `MTLDevice.makeLibrary(source:)`).
  Every visualization opens in its own native macOS window that you can move, resize, full-screen,
  tile, keep around, or close with `⌘W` while working in your preferred terminal (`Ghostty`, `iTerm`,
  `claude`, `agy`, `codex`, etc.).

---

## 1. Prerequisites (macOS)

- **macOS 15+** on Apple Silicon (or Metal-capable Mac)
- **Xcode Command Line Tools** (`xcode-select --install`) — provides `swift`, `clang`, and Metal
- **Go 1.22+** (`brew install go`) — for `lam compile -target web -plugin`
- **Python 3 + NumPy** — only needed if baking reference hull bricks in `laminate-physics`

---

## 2. Build

```bash
cd ~/projects/laminate/runtime
swift build --product lam-stage
```

Zero third-party SwiftPM dependencies and no WebKit — links only Apple system frameworks (`AppKit`,
`Metal`, `QuartzCore`, `CoreGraphics`, `CoreText`).

---

## 3. Register `lam-stage` as an MCP Server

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

---

## 4. Window & Camera Controls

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

---

## 5. MCP Tools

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
