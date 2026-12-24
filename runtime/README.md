# `lam-app` & `LamHostKit` (macOS Web UI Runtime)

`lam-app` is a native macOS `WKWebView` + Metal host for web UIs backed by Laminate kernels. It
embeds a single full-window `CAMetalLayer` underlay behind transparent `<lam-viewport>` cutouts,
serves binary GPU buffer transfers over `lam-data://`, and dispatches compiled `.lamplugin`
Metal/C99 kernel bundles with progressive R2 SSAA.

This guide covers running `lam-app` on macOS together with the Morphable `laminate-physics` hull
studio and connecting an external AI agent harness (Claude Code, Codex, Gemini CLI, etc.) over MCP
so the agent can inspect and modify the live UI and documents.

---

## 1. Prerequisites (macOS)

- **macOS 14+** on Apple Silicon (or Metal-capable Mac)
- **Xcode Command Line Tools** (`xcode-select --install`) — provides `swift`, `clang`, and Metal
- **Go 1.22+** (`brew install go`) — for `lam compile -target web -plugin`
- **Node.js 20+** (`brew install node`) — for Morphable + `morphable-connect` MCP bridge
- **Python 3 + NumPy** (only if baking reference hull bricks in `laminate-physics`)

Check out the three repositories as siblings (or override paths via `LAMINATE_DIR` and
`LAMINATE_PHYSICS_DIR`):

```bash
mkdir -p ~/projects && cd ~/projects
git clone https://github.com/electricshipwrights/laminate.git
git clone https://github.com/electricshipwrights/laminate-physics.git
git clone https://github.com/electricshipwrights/morphable-ui.git
```

Install dependencies and bake the reference SDF hull bricks (one-time, ~30–60 s):

```bash
cd ~/projects/laminate-physics
python3 scripts/bake_reference_bricks.py

cd ~/projects/morphable-ui
git checkout feat/laminate-integration
npm install
```

---

## 2. Running `lam-app`

### Option A: One-command launcher (Morphable + `laminate-physics`)

From `~/projects/morphable-ui`:

```bash
npm --workspace=@morphable/example-laminate run lam-app
```

This script (`examples/laminate/scripts/run-lam-app.sh`):
1. Compiles `laminate-physics/lam_sdf_brick/sdf_raymarch.lay` into a Metal `.lamplugin` bundle
   (`/tmp/morphable-laminate-plugins/sdf_raymarch.lamplugin`, cached across runs).
2. Builds `lam-app` via `swift build --product lam-app` in `laminate/runtime`.
3. Starts Vite on `http://127.0.0.1:5173` (serving `/bricks/*` from
   `laminate-physics/validation/bricks`) and opens `lam-app`.

### Option B: Manual build & launch (any web UI or custom `.lamplugin`)

1. Compile a Laminate `.lay` file into a `.lamplugin` bundle:

```bash
cd ~/projects/laminate
go run ./cmd/lam compile -target web -plugin -bundle sdf_raymarch \
  -out /tmp/sdf_raymarch.lamplugin \
  ~/projects/laminate-physics/lam_sdf_brick/sdf_raymarch.lay
```

2. Build and launch `lam-app`:

```bash
cd ~/projects/laminate/runtime
swift build --product lam-app

# Against a dev server (Vite, etc.):
.build/debug/lam-app \
  --url http://127.0.0.1:5173 \
  --plugin /tmp/sdf_raymarch.lamplugin \
  --watch \
  --title "Laminate Physics Studio" \
  --width 1400 --height 900

# Or against a static production build (served over lam-app://app/):
.build/debug/lam-app \
  --web ~/projects/morphable-ui/examples/laminate/dist \
  --plugin /tmp/sdf_raymarch.lamplugin
```

Useful `lam-app` flags:
- `--plugin <dir.lamplugin>` — load one or more compiled bundles (repeatable)
- `--watch` — hot-reload `.lamplugin` dylibs automatically on rebuild
- `--allow-root <dir>` — authorize directories for native zero-copy `buffer.loadFile`
- `--headless` — run `WKWebView` without creating a window (useful for CI/smoke tests)

---

## 3. Connecting an Agent Harness via MCP (`morphable-connect`)

Morphable includes a built-in stdio MCP server (`@morphable/connect`) that opens a local loopback
WebSocket (`ws://127.0.0.1:19747/tab`) to the running app inside `lam-app`. Once paired, an
external agent can inspect the workspace, edit documents, and author/update UI panels and plugins
live (with full TypeScript typings for `laminateViewport`, `morph.ext.laminate`, and
`morph.ext.hullBricks`).

### Step 1: Build the local MCP connector (once)

```bash
cd ~/projects/morphable-ui
npm --workspace=@morphable/connect run build
```

This produces `~/projects/morphable-ui/packages/connect/dist/connect.cjs`.

> **Tip:** You can also copy the ready-to-paste `npx` command directly from the app's **Chat**
> panel (**External AI** mode); using the local `connect.cjs` path below works offline and starts
> instantaneously.

### Step 2: Register the MCP server in your agent harness

Pick the harness you use (assuming Vite runs on `http://127.0.0.1:5173`):

**Claude Code:**
```bash
claude mcp add --scope user morphable-laminate -- \
  node ~/projects/morphable-ui/packages/connect/dist/connect.cjs \
  --origin http://127.0.0.1:5173
```

**Codex CLI:**
```bash
codex mcp add morphable-laminate -- \
  node ~/projects/morphable-ui/packages/connect/dist/connect.cjs \
  --origin http://127.0.0.1:5173
```

**Generic MCP config** (Gemini CLI, Cursor, Windsurf, custom harnesses):
```json
{
  "mcpServers": {
    "morphable-laminate": {
      "command": "node",
      "args": [
        "/Users/<you>/projects/morphable-ui/packages/connect/dist/connect.cjs",
        "--origin",
        "http://127.0.0.1:5173"
      ]
    }
  }
}
```

**Claude Desktop:** Open the app's **Chat** panel, switch to **External AI**, and download the
`.mcpb` extension bundle for Claude Desktop directly from the setup UI.

### Step 3: Pair and control the live app

1. Launch `lam-app` (Section 2). The **Chat** panel is docked in the lower-right column (or open it
   via **View → Chat**).
2. In the **Chat** panel, choose **External AI** to display a one-time pairing code (e.g.
   `ABCD-EFGH`).
3. Start your agent harness and send the code, e.g.:
   > Connect to Laminate Physics Studio with the Morphable code `ABCD-EFGH`, then switch to the
   > `athena_5365` hull in Cutaway SDF Slice mode and add a quick-preset toolbar button for bow
   > wave inspection.
4. The agent calls `morphable_connect(code)` and then `morphable_call(session, tool, args)` using
   Morphable's live tools (`inspect_workspace`, `inspect_document`, `inspect_plugin`, `read_guide`,
   `check_plugin`, `propose_plugin`, `propose_document_edit`).
5. Review and click **Apply** / **Install** on proposals in the app's **Chat** panel (or enable
   **Auto** in the Chat panel for hands-free iteration).

### Troubleshooting

- **Origin mismatch:** `--origin` passed to `morphable-connect` must exactly match the URL origin
  loaded in `lam-app` (default `http://127.0.0.1:5173`; pass multiple `--origin` flags if you use
  multiple ports).
- **Port conflict on `19747`:** Pass `--port <port>` to `morphable-connect` if another connector is
  already listening on `127.0.0.1:19747`.
- **Re-pairing after reload:** Reloading `lam-app` invalidates the previous session; copy the new
  one-time code from the **Chat** panel.
- **DevTools / Web Inspector:** `lam-app` enables Safari Web Inspector (`inspectable: true`). Right-click
  any non-viewport UI area → **Inspect Element** to inspect console logs, WebSocket traffic, or
  `<lam-viewport>` layout bounds.
