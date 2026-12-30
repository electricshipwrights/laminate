# Laminate macOS Viewer Runtime (`lam-stage` & `LamCore`)

A zero-dependency native macOS Metal viewer runtime backing **`lamx view`**:

- **`LamCore`** — Pure `Foundation` + `Metal` compute library (`CLamABI`, manifest decoding, COW `MTLBuffer` table with root-scoped file IO, `.lamp` plugin loader, Metal/C99 kernel executor).
- **`lam-stage`** — Native macOS Metal viewer (`Lam Studio.app`) listening on a user-only Unix domain socket (`~/Library/Caches/lam-stage/stage.sock` or `$LAM_STAGE_SOCKET`). Drives interactive 3D mesh windows, live `sdf_raymarch` 3D SDF+wave raymarcher windows, animated wave-sequence playback, Retina 2D plots, and offscreen PNG snapshots for `lamx view`.

## 1. Install `Lam Studio.app`

```bash
curl -fsSL https://github.com/electricshipwrights/laminate/releases/download/studio-latest/install.sh | bash
open -a "Lam Studio"
```

- Bundles `lam-stage`, the auto-updater (**Lam Studio → Check for Updates…**), and `sdf_raymarch.lamp` for `lamx view sdf` / `lamx view play`.
- Build locally with `LAMINATE_PHYSICS_DIR=../laminate-physics ./scripts/build_stage_app.sh`.

## 2. Build & Test from Source

```bash
cd runtime
swift test
swift build --product lam-stage
python3 ../scripts/smoke_test_stage.py .build/debug/lam-stage
```

## 3. Usage with `lamx view`

Launch the Hub (`open -a "Lam Studio"` or `.build/debug/lam-stage --allow-root ~/projects`), then drive it from `lamx`:

```bash
lamx view status
lamx view mesh hull.stl --id hull_mesh --title "Hull"
lamx view sdf hull_sdf --wave wake.wave.json --mode shaded --show-lines
lamx view play hull_sdf --waves-dir tank_snaps --fps 15 --loops 2
lamx view plot gz.table.json --x heel_deg --y gz_m --id gz_plot
lamx view snapshot --id hull_mesh -o /tmp/hull.png --ssaa 4
lamx view close --all
```

### Socket Protocol (`lamx view`)

Newline-delimited JSON over the Unix domain socket (`{"tool": ..., "arguments": ...}\n`):
- `stage_info`
- `alloc_buffer`, `write_buffer`, `read_buffer`, `dispose_buffer`
- `load_sdf_brick` (`path` or `base_path`)
- `open_view_mesh`, `open_view_kernel`, `open_view_plot`
- `snapshot`, `list_views`, `tile_views`, `close_view`, `close_all_views`
