# Laminate macOS Runtime (`lam-stage` & `LamCore`)

A zero-dependency native macOS Metal runtime for Laminate:

- **`LamCore`** — Pure `Foundation` + `Metal` compute library (`CLamABI`, manifest decoding, COW
  `MTLBuffer` table with root-scoped file IO, `.lamp` plugin `dlopen` loader, Metal/C99 kernel
  executor).
- **`lam-stage`** — Native macOS Metal physics & live-shader stage with a persistent **Stage Hub**
  window (pairing code, one-click MCP setup, live open-views manager, and tool activity feed) plus
  dynamic per-view Metal windows with CoreText HUD overlays and ~10 ms live MSL compile via
  `MTLDevice.makeLibrary(source:)`. Every visualization opens in its own native macOS window that
  you can move, resize, full-screen, tile, keep around, or close with `⌘W`.

---

## 1. Install `Lam Studio.app` (Prebuilt + Auto-Updating + Bundled Physics)

Every merge to `main` builds a native Apple Silicon **`Lam Studio.app`** (bundling `lam-stage`,
the `lam` compiler, and all 25 `laminate-physics` `.lamp` solver & CAD plugins:
`cad_import`, `froude`, `hull_cad`, `hullwave`, `hullwave_coupled`, `hullwave_grad`,
`hullwave_grad_2dof`, `hullwave_grad_foiling`, `hullwave_rk4`, `hullwave_steady`,
`hullwave_surface`, `hullwave_vlm`, `hullwave_vlm_grad`, `hydrostatics`, `interfoam`, `kochin`,
`kochin_ad`, `les`, `prop_cad`, `prop_vlm_grad`, `sdf_mesh_bake`, `sdf_raymarch`, `seakeeping`,
`seakeeping_fsi_grad`, and `vof3d`) and publishes it to
the rolling `studio-latest` GitHub Release.

A plugin change in `laminate-physics` reaches a release too. Every half hour the
`studio-plugin-watch` workflow compares the `laminate-physics` commit the published release was
built from (`physicsCommit` in its `update.json`) with the tip of `laminate-physics` `main`, and
starts a build when a plugin source changed in between: a `.lay` or `.lam` file, a plugin guide, a
native plugin's Swift sources, or a Bazel build file. The rules are in
`scripts/studio_plugin_watch.py`.

```bash
curl -fsSL https://github.com/electricshipwrights/laminate/releases/download/studio-latest/install.sh | bash
open -a "Lam Studio"
```

- **Auto-updates**: When running from `/Applications/Lam Studio.app`, the app automatically
  checks for new `main` builds on launch and every 4 hours (or via **Lam Studio → Check for
  Updates…**), verifies the SHA-256 (and optional Ed25519 signature), swaps the bundle, and
  relaunches cleanly.
- **Zero startup cost**: Bundled `.lamp` plugins compile their Metal PSOs lazily on first kernel
  invocation (with persistent `MTLBinaryArchive` caching), so all solvers appear in the Hub and
  MCP `list_kernels` immediately with ~0 ms GPU startup overhead.
- **Build `.app` locally**:
  `LAMINATE_PHYSICS_DIR=../laminate-physics ./scripts/build_stage_app.sh` writes `dist/Lam Studio.app`.

---

## 2. Prerequisites (Building from Source)

- **macOS 15+** on Apple Silicon (or Metal-capable Mac)
- **Xcode Command Line Tools** (`xcode-select --install`) — provides `swift`, `clang`, and Metal
- **Go 1.22+** (`brew install go`) — for `lam compile -target lamp`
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

## 3. Launch the Stage Hub & Connect via MCP

Launch the persistent **Stage Hub** window directly:

```bash
.build/debug/lam-stage --allow-root ~/projects
```

The Stage Hub window displays:
- **Live Progress Bars** — automatically shown during `.lay` / MSL shader compiles, video recording, kernel benchmarks, auto-reloads, or agent `set_progress` optimization loops.
- A live **6-character pairing code** (e.g. `K7M-429`) with **Copy Code** and **Copy Prompt** buttons — paste into your agent chat to attach to that specific window via `connect_stage(code)` (useful if you run multiple Stage windows side-by-side).
- One-click **Copy `claude mcp add`**, **Copy `codex mcp add`**, and **Copy JSON** buttons pre-filled with the exact `lam-stage` binary path and configured project folders.
- **Project & Files** picker (`+ Folder…` / `⌘⇧O`, `Open File / 3D…` / `⌘O`, or **drag-and-drop** onto the window) — add project directories on the fly or open `.stl`/`.obj` 3D models (instant native Metal 3D preview + GPU vertex/normal buffers), `.npy` arrays, SDF bricks, `.lamp` plugins, `.lay` files, or any other file to share directly with your agent. Each row of the list is data: **View** shows it with the viewer for its kind (a mesh, an SDF brick, a field; **View ▾** when there is more than one way to look at it), and **Run ▾** lists what the loaded `.lamp` providers can make from it, each result becoming a row of its own under its source.
- **`.lamp` Plugins** list — shows all loaded Laminate (`.lay` → `.lamp`) and MSL shader `.lamp` plugins with one-click **Load `.lamp`…**, **View**, **Reload** (hot-reloads open views), and **Show** (reveal in Finder).
- **Open Views** list — focus, tile, **Link Cams / Unlink Cams**, close, plus one-click **Photo** and **● Rec / ■ Stop** video capture per window.
- **Captures gallery** — lists all captured `.png` photos and H.264 `.mp4` videos with one-click **View** (native photo viewer & `AVPlayerView` video player), **Show** in Finder, and delete.

`lam-stage mcp` speaks stdio MCP (JSON-RPC 2.0) and connects over a user-only Unix socket
(`$LAM_STAGE_SOCKET`, default `~/Library/Caches/lam-stage/stage.sock`) to the running Stage Hub
(or auto-launches it in the background on the first tool call; pass `--code <XXX-XXX>` to target a
specific Hub window, or `--headless` for CI/SSH with no GUI windows).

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
  - `⌘O` — open a file or 3D model (`.stl`/`.obj` opens a live 3D Metal preview immediately)
  - `⌘⇧O` — add a project folder
  - `⌘S` / `⌘⇧L` — save / load session workspace (`.lamstage.json`)
  - `⌘0` — show/focus the Stage Hub window (also re-opens when clicking the Dock icon)
  - `⌘W` — close active window (app stays alive for future views)
  - `⌘⇧W` — close all open view windows
  - `⌘⇧T` — auto-tile all open view windows on screen
  - `⌘⇧P` — capture a PNG photo of the active view into the Captures gallery
  - `⌘⇧R` — start / stop live H.264 MP4 video recording of the active view
  - `^⌘F` — native macOS Full Screen on any view window
  - `⌘Q` — quit `lam-stage`
- **View interaction**:
  - **Camera**: left-drag to orbit, right-drag / Shift+drag to pan, scroll to zoom, double-click or `R` to reset camera (synced across linked views!).
  - **Probes**: `⌥+Click` drops a numbered probe crosshair (samples pixel RGBA, 2D plot data coordinates, and 3D ray); `⌥+Delete` clears probes.
  - **Playback**: `Space` play/pause, `←`/`→` step frames, `0` reset `t = 0`.
  - **A/B Wipe Diff**: drag horizontally to slide the split curtain.
- **Built-in `lam` compiler & context discovery**: On startup `lam-stage` automatically locates `lam`
  (or builds it once via `go build` into `~/.cache/lam-stage/bin/lam`) and advertises its exact path
  + discovered `laminate-physics` baked bricks in MCP `initialize` instructions so agents don't
  re-download Go or rebuild `lam`.

---

## 5. MCP Tools

- **Pairing & inspection**:
  - `connect_stage(code)` — attach to a specific running Stage Hub window using its 6-character pairing code
  - `stage_info` — inspect open views, loaded plugins, buffers, approved roots, and discovered `lam` binary/bricks
- **File IO & GPU buffers** (root-scoped to `cwd` + `/tmp` + `~/.cache/lam-stage` + `--allow-root`,
  or unrestricted with `--allow-all-files`):
  - `load_file(path, dtype?)` — zero-copy load of `.bin` or NumPy `.npy` (auto dtype/shape) into `MTLBuffer`
  - `load_sdf_brick(base_path)` — loads `laminate-physics` format-v2 `<base>.{json,pool.bin,blocks.bin,coarse.bin}` in one call
  - `alloc_buffer`, `write_buffer`, `read_buffer`, `buffer_stats`, `save_buffer` (`.bin` / `.npy`), `list_buffers`, `dispose_buffer`
- **Physics & shader `.lamp` plugins**:
  - `load_plugin(path)` — load or hot-reload any `.lamp` plugin bundle (Laminate compute, MSL shader, or standalone `file_provider`) and refresh open views
  - `compile_lay(bundle, path | source)` — invoke `lam compile -target lamp` (precompiling `kernels.metallib` when Xcode Metal Toolchain is installed, plus bundled `pso.metallib` binary archive) and hot-load the resulting `.lamp` bundle
  - `compile_shader(bundle, msl | metallib_path, entry?, tone_map?, exposure?, animate?, idle_samples?, uniforms?, file_associations?, out_path?)` — compile raw MSL (or package an existing precompiled `.metallib`) into a `.lamp` bundle with bundled `pso.metallib` and optional `file_associations`, load it into the Stage Hub, and hot-reload open views
  - `list_kernels`, `run_kernel` (Metal or C99)
- **File-type associations & typed artifact providers (`.lamp`)**:
  - Any `.lamp` can declare `fileAssociations` (in `manifest.json` for `msl_shader` / `file_provider` bundles, or in a sidecar `providers.json` alongside a `lam compile -target lamp` bundle) mapping extensions (including compound extensions like `hull.json` and optional `requiresSiblings`) to the kinds of data they make (`mesh`, `sdf_brick`, `field`, `buffers`; `view_3d` / `view_2d` say the data is worth showing in a 3D or 2D view) using `"adapter"` (bundle-contained executable), `"shader"`, or `"builtin"` (`cad_import`, `sdf_mesh_bake`, `sdf_raymarch`, `field_preview`) strategies. A built-in provider may also list `accepts` (e.g. `["mesh"]`): artifact kinds it can take from an opened entry's GPU buffers in place of a file.
  - **CAD files:** with `cad_import.lamp` loaded, `.step` / `.stp` / `.p21`, `.iges` / `.igs` and `.3dm` files open as triangle meshes: `buffers.tris` (9 `f32` per triangle, the layout of `open_view_mesh`, `export_stl` and `sdf_mesh_bake`), `buffers.face` (CAD face of each triangle) and `buffers.faces` (layer, body, first triangle, triangle count per face), in metres. Options: `tolerance`, `relative_tolerance`, `max_edge`, `metres` (default `true`), `mirror_y`, `flip`, `heal`, or the plugin's raw `flags`.
  - **The file list is a layer list.** Every result of `provide_from_file` is recorded in `stage_info.openedFiles` and returned as `openedFile`. A file is one entry, carrying what it was loaded as; loading it again (or with other options) updates that entry and releases the buffers it held before. Making a *different* kind of artifact from an entry, such as an SDF brick baked from a mesh, adds a new entry under it with `inMemory: true`, `derivedFrom` (its source's `id`), `provider` and `options`. Such an entry has buffers and no file: pass its `id` as `path` to `provide_from_file` to make something further from it. Removing it from the Hub releases its buffers and closes its views.
  - **Entries are data, and viewers show them.** A provider makes data and does not draw it. Each entry carries its `buffers`, `details` (what describes them: a brick's grid and bounds, a field's `dims`, a mesh's triangle count) and `viewers`, the ways it can be looked at, the default first: `mesh`; `sdf_raymarch` and `sdf_orthoslice3d` for an SDF brick; `field_slice2d`, `field_orthoslice3d` and `field_heightfield3d` for a field. The same viewers apply whatever made the entry, so a brick baked from a mesh is looked at the same way as one opened from disk. A view knows the entry it shows (`list_views[*].source` and `viewer`; the entry's `viewIds`) and follows it: when the entry is loaded or made again, its views are redrawn from the new data. The one exception is a shader `.lamp` bound to a file, which draws its own view.
  - `open_view_data(path, viewer?, id?, title?, colormap?, focus?)` — show an entry of `stage_info.openedFiles` (by name or `id`) with one of its `viewers`. Calling it again for the same entry and viewer redraws that view.
  - `list_file_providers(path?, extension?, provides?, bundle?)` — discover matching `.lamp` file providers ranked by extension specificity and priority
  - `provide_from_file(path, provides?, bundle?, provider_id?, options?, id?, open_view?, focus?)` — run a matching `.lamp` provider on an approved file, or on an entry of `stage_info.openedFiles` named by `id`, to produce GPU buffers, SDF bricks, meshes or fields. With `open_view` (the default when `provides` is `view_3d` / `view_2d`) the result is also shown with the viewer for its kind, as `open_view_data` does, and `viewId` names the view
- **Multi-window display**:
  - `open_view_kernel(id?, title?, width?, height?, focus?, bundle, kernel, buffers, params, render?, camera?, camera_paths?, quality?, hud?)`
  - `open_view_shader(id?, bundle?, msl?, title?, width?, height?, focus?, entry?, buffers?, uniforms?, tone_map?, exposure?, animate?, idle_samples?, out_path?, camera?, hud?)` — display a loaded shader `.lamp` plugin (or compile `msl` into a `.lamp` bundle and load it first, ~10 ms via Metal, auto-prepending `LamPaneFrame`, `lam_ray_dir`, `lam_viridis`, `lam_coolwarm`, and `lam_turbo`). Compile errors preserve any existing `.lamp` and view and return exact Metal diagnostics.
  - `open_view_mesh(path, id?, title?, width?, height?, focus?)` — load a `.stl` (binary/ASCII) or `.obj` 3D mesh into GPU vertex/normal buffers and open a native interactive Metal 3D window.
  - `update_view_uniforms`, `set_view_camera`, `set_view_hud` (CoreText title, subtitle, metrics lines, colorbar legend)
  - `list_views`, `tile_views`, `close_view(id)`, `close_all_views`
  - `snapshot(id, width?, height?, ssaa?, out_path?, save_capture?)` — renders a view offscreen to PNG and returns an MCP `image` block directly so multimodal agents can inspect their output and iterate.
- **Photo & video capture**:
  - `capture_photo(id?, width?, height?, ssaa?, out_path?)` — captures a PNG photo, saves it to the Captures gallery, and returns metadata + inline PNG image
  - `start_recording(id?, fps?, width?, height?, out_path?)` / `stop_recording(id?)` — live H.264 MP4 recording of an open view window (captures interactive camera motion & live animations)
  - `record_video(id?, duration_sec?, fps?, width?, height?, ssaa?, orbit_turns?, out_path?)` — deterministic offscreen H.264 MP4 capture (advances shader time and optionally orbits the camera `orbit_turns` full revolutions)
  - `list_captures`, `open_capture(id)` — list saved photos/videos and open them in a native preview/player window
- **Interactive workbench, plots, diffs, profiling & workspaces**:
  - `set_progress(id, title?, detail?, progress?, status?)`, `clear_progress(id?)` — drive live progress bars in the Stage Hub
  - `set_view_controls(id, controls)`, `get_view_state(id)` — attach interactive sliders/toggles/selects bound to uniforms or kernel params and read user-adjusted state
  - `link_cameras(ids?, group?)`, `unlink_cameras(id?)` — synchronize cameras across open view windows
  - `add_probe(id, x, y, label?)`, `get_probes(id)`, `clear_probes(id)` — numbered inspection probes
  - `set_view_playback(id, playing?, time?, speed?, step_sec?, show_bar?)`, `step_view(id, steps?)` — animation timeline control
  - `open_view_plot(...)`, `append_plot_points(...)` — native Retina 2D line/scatter/bar plots, log axes, GPU buffer plotting & histograms, live streaming curves
  - `open_view_diff(...)` — interactive A/B split-wipe curtain or GPU abs/signed diff heatmap with L2/L∞/RMSE/MAE stats
  - `benchmark_kernel(bundle, kernel, inputs, warmup?, iters?, check_parity?)` — GPU timing percentiles (min/p50/p95/max) + Metal vs C99 parity check
  - `watch_path(path, ...)`, `unwatch_path(path?)`, `list_watches` — auto-recompile/reload `.lay`, `.lamp`, meshes, and buffers on save
  - `save_workspace(path)`, `load_workspace(path)` — save & restore full session workspaces
