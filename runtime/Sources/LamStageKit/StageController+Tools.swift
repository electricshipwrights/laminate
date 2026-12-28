import Foundation
import LamCore

// MARK: - Workbench Tools: Progress, Controls, Camera Sync, Probes, Playback, Plots, Diffs, Benchmarks, Watcher & Workspaces

extension StageController {
    static func extendedToolDefinitions() -> [[String: Any]] {
        [
            // Progress bars
            toolDef(
                name: "set_progress",
                description: "Create or update a live progress bar in the Stage Hub window (ideal during multi-step optimizations, sweeps, shader builds, or long runs).",
                properties: [
                    "id": ["type": "string", "description": "Task identifier (reusing an ID updates that bar in place)."],
                    "title": ["type": "string", "description": "Short task title (e.g. 'Optimizing hull')."],
                    "detail": ["type": "string", "description": "Status detail (e.g. 'iter 12/50 · loss=0.0142')."],
                    "progress": ["type": "number", "description": "Fraction in [0, 1] for a determinate bar; omit for an indeterminate progress indicator."],
                    "status": ["type": "string", "enum": ["running", "done", "error"], "description": "Task state (default 'running')."],
                ],
                required: ["id"]
            ),
            toolDef(
                name: "clear_progress",
                description: "Clear a specific progress bar by ID, or clear all completed/errored tasks if ID is omitted.",
                properties: [
                    "id": ["type": "string", "description": "Optional task ID."],
                ],
                required: []
            ),

            // Declarative controls & view state
            toolDef(
                name: "set_view_controls",
                description: "Attach interactive sliders, toggles, or dropdowns to a view window bound directly to shader uniforms (uniform_index) or kernel params (param_path). User adjustments update the GPU live at 60-120 FPS.",
                properties: [
                    "id": ["type": "string", "description": "Open view window ID."],
                    "controls": [
                        "type": "array",
                        "description": "Array of { id, label?, kind ('slider'|'toggle'|'select'), value, min?, max?, step?, options?, uniform_index?, param_path? }.",
                        "items": ["type": "object", "additionalProperties": true],
                    ],
                ],
                required: ["id", "controls"]
            ),
            toolDef(
                name: "get_view_state",
                description: "Read back an open view window's full live state including user-adjusted control values, camera, playback time, probes, uniforms, and camera link group.",
                properties: [
                    "id": ["type": "string", "description": "Open view window ID."],
                ],
                required: ["id"]
            ),

            // Synchronized cameras
            toolDef(
                name: "link_cameras",
                description: "Synchronize orbit/pan/zoom cameras across two or more open view windows so moving one moves all linked views in lockstep.",
                properties: [
                    "ids": ["type": "array", "items": ["type": "string"], "description": "List of view IDs to link (omit to link all currently open views)."],
                    "group": ["type": "string", "description": "Optional link group name (default 'default')."],
                ],
                required: []
            ),
            toolDef(
                name: "unlink_cameras",
                description: "Unlink a view's camera from its sync group, or clear all camera links if id is omitted.",
                properties: [
                    "id": ["type": "string", "description": "Optional view ID to unlink."],
                ],
                required: []
            ),

            // Interactive probes
            toolDef(
                name: "get_probes",
                description: "Read all numbered probe markers dropped in a view window (via Option-click or add_probe), including pixel RGBA, 2D plot data coordinates, and 3D ray origin/direction.",
                properties: [
                    "id": ["type": "string", "description": "Open view window ID."],
                ],
                required: ["id"]
            ),
            toolDef(
                name: "add_probe",
                description: "Drop a numbered crosshair probe marker at normalized (x, y) in [0, 1] from top-left and return sampled pixel/data/ray metadata.",
                properties: [
                    "id": ["type": "string", "description": "Open view window ID."],
                    "x": ["type": "number", "description": "Normalized horizontal position [0, 1] from left."],
                    "y": ["type": "number", "description": "Normalized vertical position [0, 1] from top."],
                    "label": ["type": "string", "description": "Optional short probe label."],
                ],
                required: ["id", "x", "y"]
            ),
            toolDef(
                name: "clear_probes",
                description: "Clear all probe markers from a view window.",
                properties: [
                    "id": ["type": "string", "description": "Open view window ID."],
                ],
                required: ["id"]
            ),

            // Timeline / playback
            toolDef(
                name: "set_view_playback",
                description: "Control playback time, play/pause, speed, and step size for an animated view (and show/hide its playback bar).",
                properties: [
                    "id": ["type": "string", "description": "Open view window ID."],
                    "playing": ["type": "boolean", "description": "True to play, false to pause."],
                    "time": ["type": "number", "description": "Explicit shader time in seconds."],
                    "speed": ["type": "number", "description": "Playback speed multiplier (e.g. 0.5, 1.0, 2.0)."],
                    "step_sec": ["type": "number", "description": "Step increment in seconds for step_view / arrow keys (default 1/60)."],
                    "show_bar": ["type": "boolean", "description": "Show or hide the view's playback bar."],
                ],
                required: ["id"]
            ),
            toolDef(
                name: "step_view",
                description: "Pause and advance (or rewind) an animated view by N steps (default +1).",
                properties: [
                    "id": ["type": "string", "description": "Open view window ID."],
                    "steps": ["type": "integer", "description": "Signed frame steps (default 1)."],
                ],
                required: ["id"]
            ),

            // 2D Plots & Histograms
            toolDef(
                name: "open_view_plot",
                description: "Open (or update) a native Retina 2D plot/chart window (line, scatter, bar, linear/log10 axes) from inline series, a GPU buffer slice (y_buffer), or a GPU buffer histogram (histogram_buffer).",
                properties: [
                    "id": ["type": "string", "description": "Optional view window ID."],
                    "title": ["type": "string"],
                    "x_label": ["type": "string"],
                    "y_label": ["type": "string"],
                    "log_x": ["type": "boolean"],
                    "log_y": ["type": "boolean"],
                    "x_min": ["type": "number"],
                    "x_max": ["type": "number"],
                    "y_min": ["type": "number"],
                    "y_max": ["type": "number"],
                    "series": [
                        "type": "array",
                        "description": "Array of { name, kind ('line'|'scatter'|'bar'), x?: number[], y: number[], color?: '#rrggbb' }.",
                        "items": ["type": "object", "additionalProperties": true],
                    ],
                    "y_buffer": ["type": "string", "description": "Optional GPU buffer ID to plot directly as a 1D line series."],
                    "x_buffer": ["type": "string", "description": "Optional GPU buffer ID for X coordinates when y_buffer is set."],
                    "histogram_buffer": ["type": "string", "description": "Optional GPU buffer ID to plot as a bar histogram."],
                    "bins": ["type": "integer", "description": "Histogram bin count (default 32)."],
                    "width": ["type": "integer"],
                    "height": ["type": "integer"],
                    "focus": ["type": "boolean"],
                ],
                required: []
            ),
            toolDef(
                name: "append_plot_points",
                description: "Stream new (x, y) data points into an open 2D plot view (ideal for live optimization or solver residual curves).",
                properties: [
                    "id": ["type": "string", "description": "Open plot view ID."],
                    "series": ["type": "string", "description": "Series name (created if not present)."],
                    "x": ["type": "array", "items": ["type": "number"]],
                    "y": ["type": "array", "items": ["type": "number"]],
                    "kind": ["type": "string", "enum": ["line", "scatter", "bar"]],
                    "color": ["type": "string"],
                ],
                required: ["id", "series", "x", "y"]
            ),

            // A/B Split-Wipe & GPU Diff
            toolDef(
                name: "open_view_diff",
                description: "Open a GPU A/B comparison view comparing two open views (view_a, view_b) or two 2D buffers (buffer_a, buffer_b) as an interactive split-wipe curtain or abs/signed difference heatmap with L2/Linf/MAE error metrics.",
                properties: [
                    "id": ["type": "string"],
                    "title": ["type": "string"],
                    "view_a": ["type": "string", "description": "First open view ID."],
                    "view_b": ["type": "string", "description": "Second open view ID."],
                    "buffer_a": ["type": "string", "description": "First GPU buffer ID (requires buffer_b, buf_width, buf_height)."],
                    "buffer_b": ["type": "string", "description": "Second GPU buffer ID."],
                    "buf_width": ["type": "integer"],
                    "buf_height": ["type": "integer"],
                    "mode": ["type": "string", "enum": ["wipe", "abs_diff", "signed_diff"], "description": "Comparison mode (default 'wipe')."],
                    "split": ["type": "number", "description": "Initial wipe divider position [0, 1] (default 0.5)."],
                    "gain": ["type": "number", "description": "Difference magnification multiplier for abs_diff/signed_diff (default 4.0)."],
                    "width": ["type": "integer"],
                    "height": ["type": "integer"],
                    "focus": ["type": "boolean"],
                ],
                required: []
            ),

            // GPU Benchmark & Metal/C99 Parity
            toolDef(
                name: "benchmark_kernel",
                description: "Benchmark a Laminate kernel over warmup + N timed GPU iterations (reporting min/p50/p95/max/mean GPU ms) and optionally verify exact Metal vs C99 numerical parity.",
                properties: [
                    "bundle": ["type": "string"],
                    "kernel": ["type": "string"],
                    "inputs": ["type": "object", "additionalProperties": true],
                    "dims": ["type": "object", "additionalProperties": ["type": "integer"]],
                    "warmup": ["type": "integer", "description": "Warmup runs (default 3)."],
                    "iters": ["type": "integer", "description": "Timed iterations (default 20)."],
                    "check_parity": ["type": "boolean", "description": "If true, also run C99 backend and compute maxAbsError / maxRelError."],
                ],
                required: ["bundle", "kernel"]
            ),

            // File Watcher
            toolDef(
                name: "watch_path",
                description: "Watch a .lay source file, .lamp plugin directory, .stl/.obj 3D mesh, or .npy/.bin data file and automatically recompile/reload/re-render on save.",
                properties: [
                    "path": ["type": "string", "description": "Path to watch within approved roots, or the name / id of a file opened in the Stage Hub (see stage_info.openedFiles)."],
                    "bundle": ["type": "string", "description": "Bundle name when watching a .lay source file."],
                    "buffer_id": ["type": "string", "description": "Existing GPU buffer ID to update in-place when watching a .npy/.bin file."],
                    "dtype": ["type": "string", "description": "Element dtype when watching a raw .bin file."],
                    "view_id": ["type": "string", "description": "Optional view ID to update when watching a .stl/.obj mesh."],
                ],
                required: ["path"]
            ),
            toolDef(
                name: "unwatch_path",
                description: "Stop watching a specific path, or stop all active file watches if path is omitted.",
                properties: [
                    "path": ["type": "string", "description": "Watched path, or the name / id of a file opened in the Stage Hub (see stage_info.openedFiles)."],
                ],
                required: []
            ),
            toolDef(
                name: "list_watches",
                description: "List all active auto-reload file/bundle watches.",
                properties: [:],
                required: []
            ),

            // Solver Guides & Built-in 3D Field / Slice / Heightfield Viewer
            toolDef(
                name: "describe_solver",
                description: "Read this before running any kernel of a .lamp plugin. With 'bundle' it returns a short JSON summary (one signature line per kernel, @grad/@render capabilities), then the plugin's own guide as Markdown: what each kernel means, the order to call them in, buffer layouts, units and sign conventions, a worked example of calls that run, and known pitfalls. Add 'kernel' for a kernel's full typed signature and struct layouts (a plugin that ships no guide is described in full straight away). Omit 'bundle' for the catalog of loaded plugins with a one-line summary of each.",
                properties: [
                    "bundle": ["type": "string", "description": "Name of a loaded .lamp bundle (e.g. 'hydrostatics', 'hull_cad', 'interfoam'). Omit for the catalog."],
                    "kernel": ["type": "string", "description": "Optional kernel name within 'bundle', or '*' for every kernel. Returns the full typed inputs and outputs, gradient outputs, and the struct layouts (field names, byte offsets) of the types used, without the guide text. Use it before calling a kernel whose inputs are structs or struct buffers."],
                ],
                required: []
            ),
            toolDef(
                name: "open_view_field",
                description: "Open (or update) a built-in zero-copy GPU visualizer for a 2D or 3D scalar/vector buffer (supports both f32 and f64 natively!). Modes: 'slice2d' (2D cross-section + Slice slider), 'orthoslice3d' (3D tri-planar cutaway volume + X/Y/Z sliders), or 'heightfield3d' (raymarched 3D shaded wave/surface + Height Scale slider).",
                properties: [
                    "id": ["type": "string", "description": "Optional view window ID (reuse an ID to update in place)."],
                    "title": ["type": "string", "description": "Window & HUD title."],
                    "buffer": ["type": "string", "description": "GPU f32, f64, vec3f32, or vec3f64 buffer ID."],
                    "dims": [
                        "type": "array",
                        "items": ["type": "integer"],
                        "description": "Grid dimensions [nx, ny] (2D) or [nx, ny, nz] (3D).",
                    ],
                    "mode": ["type": "string", "enum": ["slice2d", "orthoslice3d", "heightfield3d"], "description": "Visualization mode (default 'orthoslice3d' for 3D, 'slice2d' for 2D)."],
                    "axis": ["type": "string", "enum": ["x", "y", "z"], "description": "Slice normal axis for 'slice2d' (default 'z')."],
                    "slice": ["type": "number", "description": "Initial normalized slice position in [0, 1] for 'slice2d' or 'heightfield3d' (default 0.5)."],
                    "slices": ["type": "array", "items": ["type": "number"], "description": "Initial normalized [sx, sy, sz] slice positions in [0, 1] for 'orthoslice3d' (default [0.5, 0.5, 0.5])."],
                    "height_scale": ["type": "number", "description": "Vertical displacement scale for 'heightfield3d' (default 0.35)."],
                    "spacing": ["type": "array", "items": ["type": "number"], "description": "Optional physical cell spacing [dx, dy] or [dx, dy, dz] (default [1, 1, 1])."],
                    "layout": ["type": "string", "enum": ["zyx", "xyz"], "description": "Memory layout: 'zyx' C-order ((iz*ny+iy)*nx+ix, default) or 'xyz' ((ix*ny+iy)*nz+iz)."],
                    "components": ["type": "integer", "description": "Components per grid cell: 1 (scalar, auto-detected for f32/f64) or 3 (vector, auto-detected for vec3f32/vec3f64)."],
                    "component": ["type": "string", "enum": ["magnitude", "x", "y", "z"], "description": "For 3-component vector buffers: visualize 'magnitude' (default), 'x', 'y', or 'z'."],
                    "colormap": ["type": "string", "enum": ["viridis", "turbo", "coolwarm", "gray", "ocean"], "description": "Color map (default 'viridis'; 'ocean' great for VOF/waves; 'coolwarm' for signed fields)."],
                    "min": ["type": "number", "description": "Optional explicit colormap minimum (auto-computed from buffer if omitted)."],
                    "max": ["type": "number", "description": "Optional explicit colormap maximum (auto-computed from buffer if omitted)."],
                    "colorbar_label": ["type": "string", "description": "Optional colorbar legend label."],
                    "controls": ["type": "boolean", "description": "Attach interactive Slice / Height Scale sliders (default true)."],
                    "camera": ["type": "object", "additionalProperties": true],
                    "hud": ["type": "object", "additionalProperties": true],
                    "width": ["type": "integer"],
                    "height": ["type": "integer"],
                    "focus": ["type": "boolean"],
                ],
                required: ["buffer", "dims"]
            ),

            // Batched Kernel Execution & Native Buffer Optimization
            toolDef(
                name: "run_batch",
                description: "Execute an ordered sequence of Laminate kernel calls in a single batched Metal submission (consecutive GPU calls share one command buffer with zero per-call MCP round-trips).",
                properties: [
                    "calls": [
                        "type": "array",
                        "description": "Ordered array of { bundle, kernel, backend? ('metal'|'c'), dims?, inputs?, out? }.",
                        "items": ["type": "object", "additionalProperties": true],
                    ],
                ],
                required: ["calls"]
            ),
            toolDef(
                name: "step_optimizer",
                description: "Perform one stateful Adam (default) or projected-SGD update directly on an f32/f64 GPU parameter buffer using an f32/f64 gradient buffer — zero JSON array round-tripping, COW-safe, and auto-redraws any live views watching the parameter buffer.",
                properties: [
                    "id": ["type": "string", "description": "Optimizer state ID (default 'default'). Reusing an ID preserves Adam moments across steps."],
                    "method": ["type": "string", "enum": ["adam", "sgd"], "description": "Optimization method (default 'adam')."],
                    "param_buffer": ["type": "string", "description": "GPU f32/f64 parameter buffer ID to update in-place (COW)."],
                    "grad_buffer": ["type": "string", "description": "GPU f32/f64 gradient buffer ID (matching dtype and length)."],
                    "lr": ["type": "number", "description": "Learning rate (default 0.01)."],
                    "beta1": ["type": "number", "description": "Adam beta1 / SGD momentum in [0, 1) (default 0.9 for adam, 0.0 for sgd)."],
                    "beta2": ["type": "number", "description": "Adam beta2 in [0, 1) (default 0.999)."],
                    "eps": ["type": "number", "description": "Adam epsilon (default 1e-8)."],
                    "weight_decay": ["type": "number", "description": "Optional decoupled L2 weight decay >= 0 (default 0.0)."],
                    "maximize": ["type": "boolean", "description": "If true, perform gradient ascent instead of descent (default false)."],
                    "grad_clip": ["type": "number", "description": "Optional global L2 gradient norm clip threshold."],
                    "min": ["type": "number", "description": "Optional scalar lower box constraint."],
                    "max": ["type": "number", "description": "Optional scalar upper box constraint."],
                    "min_buffer": ["type": "string", "description": "Optional per-element lower bound buffer ID."],
                    "max_buffer": ["type": "string", "description": "Optional per-element upper bound buffer ID."],
                    "reset": ["type": "boolean", "description": "Reset moment buffers before applying this step."],
                ],
                required: ["param_buffer", "grad_buffer"]
            ),
            toolDef(
                name: "reset_optimizer",
                description: "Reset stateful moment buffers for a specific optimizer ID, or all optimizers if 'id' is omitted.",
                properties: [
                    "id": ["type": "string", "description": "Optional optimizer ID to clear."],
                ],
                required: []
            ),

            // Automatic Differentiation (@grad) & CAD STL Export
            toolDef(
                name: "run_grad",
                description: "Execute reverse-mode automatic differentiation (@grad) on a Metal Laminate kernel. Supports mode='vjp' (default: forward + backward in one call with automatic tape cleanup), mode='fwd' (returns primal outputs + tapeId), and mode='bwd' (runs backward VJP on an existing tapeId).",
                properties: [
                    "mode": ["type": "string", "enum": ["vjp", "fwd", "bwd"], "description": "Execution mode (default 'vjp')."],
                    "bundle": ["type": "string", "description": "Loaded .lamp bundle name (required for 'vjp' and 'fwd')."],
                    "kernel": ["type": "string", "description": "Qualified or short @grad kernel name (required for 'vjp' and 'fwd')."],
                    "dims": ["type": "object", "additionalProperties": ["type": "integer"], "description": "Optional explicit symbolic dimensions."],
                    "inputs": ["type": "object", "additionalProperties": true, "description": "Primal input map for 'vjp' and 'fwd', keyed by parameter name and encoded exactly as for run_kernel (buffer IDs for buffers; inline JSON for values)."],
                    "out": ["type": "object", "additionalProperties": ["type": "string"], "description": "Optional pre-allocated primal output buffer map for 'vjp' and 'fwd'."],
                    "tape_id": ["type": "string", "description": "Tape ID from mode='fwd' (required for mode='bwd')."],
                    "cotangents": ["type": "object", "additionalProperties": true, "description": "Output cotangent seed(s) for 'vjp' or 'bwd' (supports 'dOut' shorthand for single-output kernels; defaults to dOut=1.0 for single scalar output in 'vjp')."],
                    "grad_out": ["type": "object", "additionalProperties": ["type": "string"], "description": "Optional pre-allocated gradient output buffers, keyed 'out_<inputName>'. Gradients come back in `gradOutputs` under the same keys (buffers as IDs, values inline). Pre-allocate a plain f32/f64 buffer here when the input's element type is a struct, so read_buffer and step_optimizer can use it."],
                ],
                required: []
            ),
            toolDef(
                name: "destroy_tape",
                description: "Release a forward AD tape created by run_grad(mode='fwd').",
                properties: [
                    "tape_id": ["type": "string", "description": "Tape ID to destroy."],
                ],
                required: ["tape_id"]
            ),
            toolDef(
                name: "export_stl",
                description: "Export a GPU triangle buffer (NT x 36 bytes = 3 x vec3f32 per triangle, e.g. from hull_cad, prop_cad, or open_view_mesh) directly to a binary .stl file within approved roots.",
                properties: [
                    "buffer": ["type": "string", "description": "GPU triangle buffer ID."],
                    "path": ["type": "string", "description": "Output .stl path within approved roots."],
                    "header": ["type": "string", "description": "Optional 80-byte binary STL header string."],
                ],
                required: ["buffer", "path"]
            ),

            // File-Type Associations & Typed Artifact Providers (.lamp)
            toolDef(
                name: "list_file_providers",
                description: "List all file-type associations and typed artifact providers registered by loaded .lamp plugins and built-in handlers (e.g. .step/.igs/.3dm -> mesh via cad_import, .stl/.obj or any mesh entry -> sdf_brick via sdf_mesh_bake, .sdf.json -> 3D raymarch via sdf_raymarch, .npy -> field, or custom adapter/shader .lamp plugins). A provider's `accepts` lists the artifact kinds it can take from an opened entry's buffers in place of a file.",
                properties: [
                    "path": ["type": "string", "description": "Optional file path, or the name / id of an entry of stage_info.openedFiles (a file or an in-memory artifact), to list only matching providers ranked best-first."],
                    "extension": ["type": "string", "description": "Optional extension filter (e.g. 'stl', 'hull.json', 'npy')."],
                    "provides": ["type": "string", "enum": ["view_3d", "view_2d", "mesh", "sdf_brick", "field", "buffers"], "description": "Optional artifact capability filter."],
                    "bundle": ["type": "string", "description": "Optional .lamp bundle name filter."],
                ],
                required: []
            ),
            toolDef(
                name: "open_view_data",
                description: "Show an entry of stage_info.openedFiles in a view, using the viewer for the kind of data the entry holds: a mesh as shaded triangles ('mesh'), an SDF brick through sdf_raymarch ('sdf_raymarch') or as slices of its dense field ('sdf_orthoslice3d'), a field as a slice, as slices or as a surface ('field_slice2d', 'field_orthoslice3d', 'field_heightfield3d'). It works on any entry that holds data, whatever made it: an opened file, an artifact baked or imported by provide_from_file. The entry's `viewers` lists the ones that apply, the default first. The view is bound to the entry (list_views reports it as `source`) and follows it: when the entry is loaded or made again, the view shows the new data. Calling this again for the same entry and viewer redraws that view instead of opening another.",
                properties: [
                    "path": ["type": "string", "description": "The name or id of an entry of stage_info.openedFiles (a file or an in-memory artifact), or the path of an opened file."],
                    "viewer": ["type": "string", "description": "Which of the entry's `viewers` to use (default: the first)."],
                    "id": ["type": "string", "description": "Optional view window ID. Default: the view this viewer already has open on the entry, else a new one named after it."],
                    "title": ["type": "string", "description": "Window & HUD title (default: the entry's name)."],
                    "colormap": ["type": "string", "enum": ["viridis", "turbo", "coolwarm", "gray", "ocean"], "description": "For the field viewers (default: the data's own, else viridis)."],
                    "focus": ["type": "boolean", "description": "Bring the view window to front (default false)."],
                ],
                required: ["path"]
            ),
            toolDef(
                name: "provide_from_file",
                description: "Invoke a matching file-associated .lamp plugin (or built-in GPU provider) on an approved file, or on an entry of stage_info.openedFiles, to produce data: a 'mesh', an 'sdf_brick', a 'field' or 'buffers'. Returns GPU buffer IDs and what describes them. The result is recorded in stage_info.openedFiles and returned as `openedFile`: the file's own entry when the file is being loaded (or loaded again with other options), a new in-memory entry under its source when a different kind of artifact is made from it (e.g. an SDF brick from a mesh). Providers make data and do not draw it: to look at an entry call open_view_data, or pass open_view here (or ask for 'view_3d' / 'view_2d', which is the provider's data shown by its viewer) and read `viewId`. A view already open on the entry follows it, and is reported as `viewId` too.",
                properties: [
                    "path": ["type": "string", "description": "Input file path within approved roots, or the name / id of an entry of stage_info.openedFiles. The id of an in-memory artifact works here: a provider that accepts its kind (sdf_mesh_bake takes a mesh) reads it from its buffers."],
                    "provides": ["type": "string", "enum": ["view_3d", "view_2d", "mesh", "sdf_brick", "field", "buffers"], "description": "Desired artifact kind (defaults to the best matching provider's primary output)."],
                    "bundle": ["type": "string", "description": "Optional specific .lamp bundle name to invoke."],
                    "provider_id": ["type": "string", "description": "Optional specific provider association ID within the bundle."],
                    "options": ["type": "object", "additionalProperties": true, "description": "Optional provider-specific options (e.g. { resolution: 64 } for sdf_mesh_bake, { colormap: 'ocean' } for field_preview, { tolerance: 0.001, max_edge: 0.05, metres: true, mirror_y: false, flip: false, heal: true } for cad_import, or custom JSON passed to an adapter .lamp)."],
                    "id": ["type": "string", "description": "Optional view window ID if opening a view."],
                    "open_view": ["type": "boolean", "description": "Whether to show the result with the viewer for its kind of data, as open_view_data does (defaults to true for view_3d/view_2d, false for mesh/sdf_brick/field/buffers)."],
                    "focus": ["type": "boolean", "description": "Bring opened view window to front (default false)."],
                ],
                required: ["path"]
            ),

            // Session Workspace Save / Restore
            toolDef(
                name: "save_workspace",
                description: "Save the current Stage workspace (project folders, loaded .lamp plugins, open views, cameras, controls, plots, diffs, camera links, and watches) to a JSON file.",
                properties: [
                    "path": ["type": "string", "description": "Output .lamstage.json path within approved roots."],
                ],
                required: ["path"]
            ),
            toolDef(
                name: "load_workspace",
                description: "Restore a previously saved .lamstage.json workspace file.",
                properties: [
                    "path": ["type": "string", "description": "Path to .lamstage.json file, or the name / id of a file opened in the Stage Hub (see stage_info.openedFiles)."],
                ],
                required: ["path"]
            ),
        ]
    }

    func dispatchExtendedTool(name: String, args: [String: Any]) async throws -> StageToolResult? {
        switch name {
        case "set_progress": return try handleSetProgress(args)
        case "clear_progress": return handleClearProgress(args)
        case "set_view_controls": return try handleSetViewControls(args)
        case "get_view_state": return try handleGetViewState(args)
        case "link_cameras": return handleLinkCameras(args)
        case "unlink_cameras": return handleUnlinkCameras(args)
        case "get_probes": return try handleGetProbes(args)
        case "add_probe": return try handleAddProbe(args)
        case "clear_probes": return try handleClearProbes(args)
        case "set_view_playback": return try handleSetViewPlayback(args)
        case "step_view": return try handleStepView(args)
        case "open_view_plot": return try handleOpenViewPlot(args)
        case "append_plot_points": return try handleAppendPlotPoints(args)
        case "open_view_diff": return try handleOpenViewDiff(args)
        case "benchmark_kernel": return try await handleBenchmarkKernel(args)
        case "watch_path": return try handleWatchPath(args)
        case "unwatch_path": return try handleUnwatchPath(args)
        case "list_watches": return .json(["watches": watcher.list().map { $0.toDictionary() }])
        case "describe_solver": return handleDescribeSolver(args)
        case "open_view_field": return try handleOpenViewField(args)
        case "run_batch": return try await handleRunBatch(args)
        case "step_optimizer": return try handleStepOptimizer(args)
        case "reset_optimizer": return try handleResetOptimizer(args)
        case "run_grad": return try await handleRunGrad(args)
        case "destroy_tape": return try handleDestroyTape(args)
        case "export_stl": return try handleExportSTL(args)
        case "list_file_providers": return try handleListFileProviders(args)
        case "provide_from_file": return try await handleProvideFromFile(args)
        case "open_view_data": return try handleOpenViewData(args)
        case "save_workspace": return try handleSaveWorkspace(args)
        case "load_workspace": return try await handleLoadWorkspace(args)
        default: return nil
        }
    }

    // MARK: - Progress Bars

    private func handleSetProgress(_ args: [String: Any]) throws -> StageToolResult {
        guard let id = args["id"] as? String, !id.isEmpty else {
            throw LamHostError.invalidRequest("set_progress requires 'id'")
        }
        let title = args["title"] as? String
        let detail = args["detail"] as? String
        let hasProgKey = args.keys.contains("progress")
        let prog = (args["progress"] as? NSNumber)?.doubleValue
        let clearProg = hasProgKey && (args["progress"] is NSNull)
        let status = args["status"] as? String
        let task = progress.upsert(
            id: id,
            title: title,
            detail: detail,
            progress: prog,
            clearProgress: clearProg,
            status: status
        )
        return .json(task.toDictionary())
    }

    private func handleClearProgress(_ args: [String: Any]) -> StageToolResult {
        let cleared = progress.clear(id: args["id"] as? String)
        return .json(["cleared": cleared])
    }

    // MARK: - Solver Guides & Built-in 3D Field / Slice / Heightfield Viewer

    private func handleDescribeSolver(_ args: [String: Any]) -> StageToolResult {
        let bundle = args["bundle"] as? String
        let kernel = args["kernel"] as? String
        var described = StageSolverGuides.describe(bundle: bundle, kernel: kernel, loader: loader, shaderLamps: shaderLamps)
        // A plugin's guide goes out as its own Markdown block after the JSON. Inside the JSON every quote and newline
        // of its worked example would be escaped, and an agent copies those calls.
        guard var guide = described["guide"] as? [String: Any],
              let markdown = guide.removeValue(forKey: "markdown") as? String else {
            return .json(described)
        }
        guide["markdownFollows"] = true
        described["guide"] = guide
        return StageToolResult(content: StageToolResult.json(described).content + [.text(markdown)], isError: false)
    }

    func handleOpenViewField(_ args: [String: Any]) throws -> StageToolResult {
        guard let bufId = args["buffer"] as? String, !bufId.isEmpty else {
            throw LamHostError.invalidRequest("open_view_field requires 'buffer'")
        }
        guard let rawDims = args["dims"] as? [NSNumber], rawDims.count == 2 || rawDims.count == 3 else {
            throw LamHostError.invalidRequest("open_view_field requires 'dims' as [nx, ny] or [nx, ny, nz]")
        }
        let nx = rawDims[0].intValue
        let ny = rawDims[1].intValue
        let nz = rawDims.count == 3 ? rawDims[2].intValue : 1
        guard nx >= 1 && ny >= 1 && nz >= 1 else {
            throw LamHostError.invalidRequest("open_view_field 'dims' entries must all be >= 1")
        }

        let info = try buffers.info(id: bufId)
        let isF64: Bool
        let defaultComponents: Int
        switch info.dtype {
        case "f32":
            isF64 = false
            defaultComponents = 1
        case "f64":
            isF64 = true
            defaultComponents = 1
        case "vec3f32":
            isF64 = false
            defaultComponents = 3
        case "vec3f64":
            isF64 = true
            defaultComponents = 3
        default:
            throw LamHostError.invalidRequest(
                "open_view_field supports f32, f64, vec3f32, or vec3f64 buffers (got '\(info.dtype)')"
            )
        }

        let components = (args["components"] as? NSNumber)?.intValue ?? defaultComponents
        guard components == 1 || components == 3 else {
            throw LamHostError.invalidRequest("open_view_field 'components' must be 1 or 3 (got \(components))")
        }
        let scalarBytes = isF64 ? 8 : 4
        let (xy, ov1) = nx.multipliedReportingOverflow(by: ny)
        let (cellCount, ov2) = xy.multipliedReportingOverflow(by: nz)
        let (scalarCount, ov3) = cellCount.multipliedReportingOverflow(by: components)
        let (needBytes, ov4) = scalarCount.multipliedReportingOverflow(by: scalarBytes)
        guard !ov1 && !ov2 && !ov3 && !ov4 else {
            throw LamHostError.invalidRequest("open_view_field 'dims' overflow")
        }
        guard info.byteLength >= needBytes else {
            throw LamHostError.invalidRequest(
                "Buffer '\(bufId)' has \(info.byteLength)B, but \(nx)x\(ny)x\(nz) x \(components) \(isF64 ? "f64" : "f32") requires \(needBytes)B"
            )
        }

        let defaultMode: StageFieldShaderLibrary.Mode = (nz > 1) ? .orthoslice3d : .slice2d
        let mode: StageFieldShaderLibrary.Mode
        if let mStr = args["mode"] as? String, !mStr.isEmpty {
            guard let parsed = StageFieldShaderLibrary.Mode(rawValue: mStr.lowercased()) else {
                throw LamHostError.invalidRequest("open_view_field 'mode' must be 'slice2d', 'orthoslice3d', or 'heightfield3d'")
            }
            mode = parsed
        } else {
            mode = defaultMode
        }
        if mode == .heightfield3d && (nx < 2 || ny < 2) {
            throw LamHostError.invalidRequest("open_view_field(mode='heightfield3d') requires nx >= 2 and ny >= 2 (got \(nx)x\(ny))")
        }

        let layoutStr = ((args["layout"] as? String) ?? "zyx").lowercased()
        guard let layout = StageFieldShaderLibrary.Layout(rawValue: layoutStr) else {
            throw LamHostError.invalidRequest("open_view_field 'layout' must be 'zyx' or 'xyz'")
        }

        let cmapStr = ((args["colormap"] as? String) ?? "viridis").lowercased()
        guard let colormap = StageFieldShaderLibrary.Colormap(rawValue: cmapStr) else {
            throw LamHostError.invalidRequest("open_view_field 'colormap' must be 'viridis', 'turbo', 'coolwarm', 'gray', or 'ocean'")
        }

        let compStr = ((args["component"] as? String) ?? "magnitude").lowercased()
        let componentSelect: Int
        switch compStr {
        case "magnitude", "mag": componentSelect = -1
        case "x", "0": componentSelect = 0
        case "y", "1": componentSelect = 1
        case "z", "2": componentSelect = 2
        default:
            throw LamHostError.invalidRequest("open_view_field 'component' must be 'magnitude', 'x', 'y', or 'z'")
        }

        var sxD = 1.0, syD = 1.0, szD = 1.0
        if let rawSp = args["spacing"] {
            guard let spNums = rawSp as? [NSNumber], spNums.count == 2 || spNums.count == 3 else {
                throw LamHostError.invalidRequest("open_view_field 'spacing' must be an array of 2 or 3 positive finite numbers")
            }
            let vals = spNums.map(\.doubleValue)
            for v in vals {
                guard v.isFinite && v > 0 else {
                    throw LamHostError.invalidRequest("open_view_field 'spacing' values must be finite and > 0")
                }
            }
            sxD = vals[0]
            syD = vals[1]
            szD = vals.count >= 3 ? vals[2] : 1.0
        }
        // Normalize spacing relative to max spacing in f64 before casting to Float so sub-micron or km scales keep exact aspect ratios
        let maxSp = max(sxD, max(syD, szD))
        let sx = Float(sxD / maxSp)
        let sy = Float(syD / maxSp)
        let sz = Float(szD / maxSp)

        // Validate explicit min/max and auto-range any omitted bound
        let explicitMin = (args["min"] as? NSNumber)?.doubleValue
        let explicitMax = (args["max"] as? NSNumber)?.doubleValue
        if let lo = explicitMin, !lo.isFinite {
            throw LamHostError.invalidRequest("open_view_field 'min' must be finite")
        }
        if let hi = explicitMax, !hi.isFinite {
            throw LamHostError.invalidRequest("open_view_field 'max' must be finite")
        }
        if let lo = explicitMin, let hi = explicitMax, lo >= hi {
            throw LamHostError.invalidRequest("open_view_field 'min' (\(lo)) must be strictly less than 'max' (\(hi))")
        }

        var vminArg = explicitMin
        var vmaxArg = explicitMax
        if vminArg == nil || vmaxArg == nil {
            let (autoMin, autoMax) = computeFieldRange(
                bufferID: bufId,
                cellCount: cellCount,
                isF64: isF64,
                components: components,
                componentSelect: componentSelect
            )
            if vminArg == nil { vminArg = autoMin }
            if vmaxArg == nil { vmaxArg = autoMax }
        }
        var vmin = vminArg ?? 0.0
        var vmax = vmaxArg ?? 1.0
        if vmin >= vmax {
            if explicitMin != nil && explicitMax == nil {
                vmax = vmin + 1.0
            } else if explicitMax != nil && explicitMin == nil {
                vmin = vmax - 1.0
            } else {
                vmin = 0.0
                vmax = 1.0
            }
        }
        if abs(vmax - vmin) < 1e-12 {
            vmax = vmin + 1.0
        }
        guard Float(vmin).isFinite && Float(vmax).isFinite else {
            throw LamHostError.invalidRequest("open_view_field range [\(vmin), \(vmax)] overflows Float32")
        }

        let uniforms: [Float]
        var controlSpecs: [StageControlSpec] = []
        let defaultCamera: StageOrbitCamera?
        let subtitle: String

        switch mode {
        case .slice2d:
            let axisStr = ((args["axis"] as? String) ?? "z").lowercased()
            let axisCode: Float
            switch axisStr {
            case "x": axisCode = 0
            case "y": axisCode = 1
            case "z": axisCode = 2
            default:
                throw LamHostError.invalidRequest("open_view_field 'axis' must be 'x', 'y', or 'z'")
            }
            let slicePos = Float(min(1.0, max(0.0, (args["slice"] as? NSNumber)?.doubleValue ?? 0.5)))
            uniforms = [slicePos, Float(vmin), Float(vmax), Float(nx), Float(ny), Float(nz), axisCode, sx, sy, sz]
            let sliceDim = (axisCode == 0) ? nx : ((axisCode == 1) ? ny : nz)
            if sliceDim > 1 {
                if let c = StageControlSpec.parse([
                    "id": "slice_\(axisStr)",
                    "label": "Slice \(axisStr.uppercased())",
                    "kind": "slider",
                    "value": Double(slicePos),
                    "min": 0.0,
                    "max": 1.0,
                    "step": 1.0 / Double(max(1, sliceDim - 1)),
                    "uniform_index": 0,
                ]) { controlSpecs.append(c) }
            }
            defaultCamera = nil
            subtitle = nz > 1
                ? "slice2d (\(axisStr.uppercased())) · \(nx)×\(ny)×\(nz) \(info.dtype)"
                : "slice2d · \(nx)×\(ny) \(info.dtype)"

        case .orthoslice3d:
            let rawSlices = (args["slices"] as? [NSNumber])?.map { Float(min(1.0, max(0.0, $0.doubleValue))) } ?? []
            let sX = rawSlices.count >= 1 ? rawSlices[0] : 0.5
            let sY = rawSlices.count >= 2 ? rawSlices[1] : 0.5
            let sZ = rawSlices.count >= 3 ? rawSlices[2] : 0.5
            uniforms = [sX, sY, sZ, Float(vmin), Float(vmax), Float(nx), Float(ny), Float(nz), sx, sy, sz]
            for (idx, item) in [("slice_x", "Slice X", sX, nx), ("slice_y", "Slice Y", sY, ny), ("slice_z", "Slice Z", sZ, nz)].enumerated() {
                if let c = StageControlSpec.parse([
                    "id": item.0,
                    "label": item.1,
                    "kind": "slider",
                    "value": Double(item.2),
                    "min": 0.0,
                    "max": 1.0,
                    "step": 1.0 / Double(max(1, item.3 - 1)),
                    "uniform_index": idx,
                ]) { controlSpecs.append(c) }
            }
            defaultCamera = StageOrbitCamera(
                target: SIMD3<Float>(0, 0, 0),
                azimuth: -2.35,
                elevation: 0.42,
                distance: 1.85,
                tanHalfFov: 0.42
            )
            subtitle = "orthoslice3d · \(nx)×\(ny)×\(nz) \(info.dtype)"

        case .heightfield3d:
            let hScaleD = (args["height_scale"] as? NSNumber)?.doubleValue ?? 0.35
            guard hScaleD.isFinite && hScaleD > 0 else {
                throw LamHostError.invalidRequest("open_view_field 'height_scale' must be finite and > 0")
            }
            let hScale = Float(max(0.005, hScaleD))
            let sliceZ = Float(min(1.0, max(0.0, (args["slice"] as? NSNumber)?.doubleValue ?? 0.5)))
            uniforms = [hScale, Float(vmin), Float(vmax), sliceZ, Float(nx), Float(ny), Float(nz), sx, sy]
            if let c = StageControlSpec.parse([
                "id": "height_scale",
                "label": "Height Scale",
                "kind": "slider",
                "value": Double(hScale),
                "min": 0.02,
                "max": 2.0,
                "step": 0.01,
                "uniform_index": 0,
            ]) { controlSpecs.append(c) }
            if nz > 1, let cz = StageControlSpec.parse([
                "id": "slice_z",
                "label": "Slice Z",
                "kind": "slider",
                "value": Double(sliceZ),
                "min": 0.0,
                "max": 1.0,
                "step": 1.0 / Double(max(1, nz - 1)),
                "uniform_index": 3,
            ]) { controlSpecs.append(cz) }
            defaultCamera = StageOrbitCamera(
                target: SIMD3<Float>(0, 0, 0),
                azimuth: -2.25,
                elevation: 0.52,
                distance: 1.75,
                tanHalfFov: 0.42
            )
            subtitle = nz > 1
                ? "heightfield3d · \(nx)×\(ny)×\(nz) \(info.dtype)"
                : "heightfield3d · \(nx)×\(ny) \(info.dtype)"
        }

        let compiled = try fieldShaders.compiledShader(
            mode: mode,
            isF64: isF64,
            components: components,
            componentSelect: componentSelect,
            layout: layout,
            colormap: colormap,
            bufferID: bufId,
            uniforms: uniforms
        )

        let reqId = args["id"] as? String
        let explicitTitle = (args["title"] as? String) ?? (args["hud"] as? [String: Any])?["title"] as? String
        let winTitle = explicitTitle ?? "\(mode.rawValue): \(bufId)"
        let hudColorbarCmap: String = colormap.rawValue
        let cbLabel = (args["colorbar_label"] as? String) ?? (components == 3 ? "\(compStr)" : info.dtype)

        var hud: StageHudSpec
        if let rawHud = args["hud"] as? [String: Any] {
            var parsed = StageHudSpec(
                title: (rawHud["title"] as? String) ?? winTitle,
                subtitle: (rawHud["subtitle"] as? String) ?? subtitle,
                metrics: (rawHud["metrics"] as? [String]) ?? [],
                colorbar: StageColorbarSpec(label: cbLabel, minVal: vmin, maxVal: vmax, colormap: hudColorbarCmap),
                showStats: (rawHud["show_stats"] as? Bool) ?? (rawHud["showStats"] as? Bool) ?? true
            )
            if let rawCb = rawHud["colorbar"] as? [String: Any] {
                parsed.colorbar = StageColorbarSpec(
                    label: (rawCb["label"] as? String) ?? cbLabel,
                    minVal: (rawCb["min"] as? NSNumber)?.doubleValue ?? vmin,
                    maxVal: (rawCb["max"] as? NSNumber)?.doubleValue ?? vmax,
                    colormap: (rawCb["colormap"] as? String) ?? hudColorbarCmap
                )
            }
            hud = parsed
        } else {
            hud = StageHudSpec(
                title: winTitle,
                subtitle: subtitle,
                metrics: [String(format: "range: [%.4g, %.4g]", vmin, vmax)],
                colorbar: StageColorbarSpec(label: cbLabel, minVal: vmin, maxVal: vmax, colormap: hudColorbarCmap),
                showStats: true
            )
        }

        let width = (args["width"] as? NSNumber)?.intValue ?? 860
        let height = (args["height"] as? NSNumber)?.intValue ?? 640
        let focus = (args["focus"] as? Bool) ?? false
        let (renderer, created) = try views.openOrGetView(
            id: reqId,
            title: winTitle,
            width: width,
            height: height,
            stealFocus: focus
        )

        let explicitCam: StageOrbitCamera?
        if let camDict = args["camera"] as? [String: Any] {
            var cam = defaultCamera ?? renderer.currentCamera()
            if let arr = camDict["target"] as? [NSNumber], arr.count == 3 {
                cam.target = SIMD3<Float>(arr[0].floatValue, arr[1].floatValue, arr[2].floatValue)
            }
            if let az = (camDict["azimuth"] as? NSNumber)?.floatValue { cam.azimuth = az }
            if let el = (camDict["elevation"] as? NSNumber)?.floatValue { cam.elevation = StageOrbitCamera.clampElevation(el) }
            if let dist = (camDict["distance"] as? NSNumber)?.floatValue { cam.distance = max(1e-3, dist) }
            if let fov = ((camDict["tan_half_fov"] ?? camDict["tanHalfFov"]) as? NSNumber)?.floatValue { cam.tanHalfFov = max(1e-3, fov) }
            explicitCam = cam
        } else {
            explicitCam = created ? defaultCamera : nil
        }

        renderer.setShader(compiled, camera: explicitCam, hud: hud)
        let attachControls = (args["controls"] as? Bool) ?? true
        renderer.setControls(attachControls ? controlSpecs : [])

        return .json([
            "id": renderer.id,
            "created": created,
            "title": winTitle,
            "mode": mode.rawValue,
            "buffer": bufId,
            "dtype": info.dtype,
            "dims": nz > 1 ? [nx, ny, nz] : [nx, ny],
            "components": components,
            "colormap": colormap.rawValue,
            "min": vmin,
            "max": vmax,
            "controls": attachControls ? controlSpecs.map { $0.toDictionary() } : [],
            "compileMs": compiled.compileMs,
        ])
    }

    private func computeFieldRange(
        bufferID: String,
        cellCount: Int,
        isF64: Bool,
        components: Int,
        componentSelect: Int
    ) -> (Double, Double) {
        guard let (mtlBuf, byteLen, _) = try? buffers.acquireReader(id: bufferID) else {
            return (0.0, 1.0)
        }
        defer { buffers.releaseReader(id: bufferID) }
        let strideBytes = components * (isF64 ? 8 : 4)
        let availCells = min(cellCount, byteLen / max(1, strideBytes))
        guard availCells > 0 else { return (0.0, 1.0) }
        // Subsample large 3D volumes evenly so auto-range stays instant (<2 ms even for 128^3 f64)
        let step = max(1, availCells / 65536)
        let raw = mtlBuf.contents()
        let f64 = isF64 ? raw.assumingMemoryBound(to: Double.self) : nil
        let f32 = isF64 ? nil : raw.assumingMemoryBound(to: Float.self)

        func readAt(_ idx: Int) -> Double {
            isF64 ? f64![idx] : Double(f32![idx])
        }

        var foundFinite = false
        var lo = Double.greatestFiniteMagnitude
        var hi = -Double.greatestFiniteMagnitude
        var i = 0
        while i < availCells {
            let v: Double
            if components == 3 {
                let base = i * 3
                if componentSelect >= 0 && componentSelect < 3 {
                    v = readAt(base + componentSelect)
                } else {
                    let x = readAt(base)
                    let y = readAt(base + 1)
                    let z = readAt(base + 2)
                    v = sqrt(x * x + y * y + z * z)
                }
            } else {
                v = readAt(i)
            }
            if v.isFinite {
                foundFinite = true
                if v < lo { lo = v }
                if v > hi { hi = v }
            }
            i += step
        }
        if !foundFinite || !lo.isFinite || !hi.isFinite || lo > hi { return (0.0, 1.0) }
        if abs(hi - lo) < 1e-12 { return (lo, lo + 1.0) }
        return (lo, hi)
    }

    // MARK: - Batched Kernel Execution & Native Buffer Optimizer

    private func handleRunBatch(_ args: [String: Any]) async throws -> StageToolResult {
        guard let rawCalls = args["calls"] as? [[String: Any]], !rawCalls.isEmpty else {
            throw LamHostError.invalidRequest("run_batch requires a non-empty 'calls' array")
        }
        var reqs: [LamCallRequest] = []
        reqs.reserveCapacity(rawCalls.count)
        for (idx, c) in rawCalls.enumerated() {
            guard let bundle = c["bundle"] as? String, !bundle.isEmpty,
                  let kernel = c["kernel"] as? String, !kernel.isEmpty else {
                throw LamHostError.invalidRequest("run_batch calls[\(idx)] requires 'bundle' and 'kernel'")
            }
            let backend: LamBackend
            if let rawB = c["backend"] {
                guard let bStr = rawB as? String, let parsed = LamBackend(rawValue: bStr) else {
                    throw LamHostError.invalidRequest("run_batch calls[\(idx)] 'backend' must be 'metal' or 'c'")
                }
                backend = parsed
            } else {
                backend = .metal
            }
            var dims: [String: Int32] = [:]
            if let rawDimsObj = c["dims"] {
                guard let rawDims = rawDimsObj as? [String: Any] else {
                    throw LamHostError.invalidRequest("run_batch calls[\(idx)] 'dims' must be an object mapping dim names to integers")
                }
                for (k, v) in rawDims {
                    guard let num = v as? NSNumber, CFGetTypeID(num) != CFBooleanGetTypeID() else {
                        throw LamHostError.invalidRequest("run_batch calls[\(idx)] dims['\(k)'] must be an integer")
                    }
                    dims[k] = num.int32Value
                }
            }
            let inputs: [String: Any]
            if let rawIn = c["inputs"] {
                guard let inDict = rawIn as? [String: Any] else {
                    throw LamHostError.invalidRequest("run_batch calls[\(idx)] 'inputs' must be an object")
                }
                inputs = inDict
            } else {
                inputs = [:]
            }
            var outBufs: [String: String] = [:]
            if let rawOutObj = c["out"] {
                guard let rawOut = rawOutObj as? [String: Any] else {
                    throw LamHostError.invalidRequest("run_batch calls[\(idx)] 'out' must be an object mapping output keys to buffer IDs")
                }
                for (k, v) in rawOut {
                    guard let bid = v as? String, !bid.isEmpty else {
                        throw LamHostError.invalidRequest("run_batch calls[\(idx)] out['\(k)'] must be a non-empty buffer ID string")
                    }
                    outBufs[k] = bid
                }
            }
            reqs.append(LamCallRequest(bundle: bundle, kernel: kernel, backend: backend, dims: dims, inputs: inputs, outBuffers: outBufs))
        }
        defer { views.markAllNeedsComposite() }
        let results = try await executor.batch(reqs)
        var outList: [[String: Any]] = []
        outList.reserveCapacity(results.count)
        var totalGpuMs = 0.0
        var allFaultBits: UInt32 = 0
        for r in results {
            totalGpuMs += r.gpuMs
            allFaultBits |= r.faultBits
            var bufInfos: [String: Any] = [:]
            for (k, v) in r.outputBufs { bufInfos[k] = encodeBufferInfo(v) }
            outList.append([
                "outputs": r.outputs,
                "outputBufs": bufInfos,
                "gpuMs": r.gpuMs,
                "faultBits": Int(r.faultBits),
            ])
        }
        return .json([
            "count": results.count,
            "totalGpuMs": totalGpuMs,
            "faultBits": Int(allFaultBits),
            "results": outList,
        ])
    }

    private func handleStepOptimizer(_ args: [String: Any]) throws -> StageToolResult {
        guard let paramBuf = args["param_buffer"] as? String, !paramBuf.isEmpty,
              let gradBuf = args["grad_buffer"] as? String, !gradBuf.isEmpty else {
            throw LamHostError.invalidRequest("step_optimizer requires 'param_buffer' and 'grad_buffer'")
        }
        let optId = (args["id"] as? String).flatMap { $0.isEmpty ? nil : $0 } ?? "default"
        let method = ((args["method"] as? String) ?? "adam").lowercased()
        let defaultBeta1 = (method == "sgd") ? 0.0 : 0.9
        let cfg = StageOptimizerStepConfig(
            id: optId,
            method: method,
            paramBufferID: paramBuf,
            gradBufferID: gradBuf,
            lr: (args["lr"] as? NSNumber)?.doubleValue ?? 1e-2,
            beta1: (args["beta1"] as? NSNumber)?.doubleValue ?? defaultBeta1,
            beta2: (args["beta2"] as? NSNumber)?.doubleValue ?? 0.999,
            eps: (args["eps"] as? NSNumber)?.doubleValue ?? 1e-8,
            weightDecay: (args["weight_decay"] as? NSNumber)?.doubleValue ?? 0.0,
            maximize: (args["maximize"] as? Bool) ?? false,
            gradClip: (args["grad_clip"] as? NSNumber)?.doubleValue,
            minVal: (args["min"] as? NSNumber)?.doubleValue,
            maxVal: (args["max"] as? NSNumber)?.doubleValue,
            minBufferID: (args["min_buffer"] as? String).flatMap { $0.isEmpty ? nil : $0 },
            maxBufferID: (args["max_buffer"] as? String).flatMap { $0.isEmpty ? nil : $0 },
            reset: (args["reset"] as? Bool) ?? false
        )
        let res = try optimizers.step(cfg, buffers: buffers)
        views.markAllNeedsComposite()
        return .json(res.toDictionary())
    }

    private func handleResetOptimizer(_ args: [String: Any]) throws -> StageToolResult {
        let id: String?
        if let rawId = args["id"] {
            guard let str = rawId as? String, !str.isEmpty else {
                throw LamHostError.invalidRequest("reset_optimizer 'id' must be a non-empty string when provided")
            }
            id = str
        } else {
            id = nil
        }
        let cleared = optimizers.reset(id: id)
        return .json(["cleared": cleared, "id": id ?? "all"])
    }

    // MARK: - Automatic Differentiation (@grad) & STL Export

    private func handleRunGrad(_ args: [String: Any]) async throws -> StageToolResult {
        let mode = ((args["mode"] as? String) ?? "vjp").lowercased()
        switch mode {
        case "fwd":
            let req = try parseGradFwdRequest(args)
            let res = try await executor.callFwd(req)
            views.markAllNeedsComposite()
            var bufInfos: [String: Any] = [:]
            for (k, v) in res.outputBufs { bufInfos[k] = encodeBufferInfo(v) }
            return .json([
                "mode": "fwd",
                "tapeId": res.tapeId,
                "outputs": res.outputs,
                "outputBufs": bufInfos,
                "gpuMs": res.gpuMs,
                "faultBits": Int(res.faultBits),
            ])

        case "bwd":
            guard let tapeId = args["tape_id"] as? String, !tapeId.isEmpty else {
                throw LamHostError.invalidRequest("run_grad(mode='bwd') requires 'tape_id'")
            }
            let cots = args["cotangents"] as? [String: Any] ?? [:]
            let gradOut = args["grad_out"] as? [String: String] ?? [:]
            let res = try await executor.callBwd(LamBwdRequest(tapeId: tapeId, cotangents: cots, outBuffers: gradOut))
            views.markAllNeedsComposite()
            var gradBufInfos: [String: Any] = [:]
            for (k, v) in res.outputBufs { gradBufInfos[k] = encodeBufferInfo(v) }
            return .json([
                "mode": "bwd",
                "tapeId": tapeId,
                "gradOutputs": res.outputs,
                "gradOutputBufs": gradBufInfos,
                "gpuMs": res.gpuMs,
                "faultBits": Int(res.faultBits),
            ])

        case "vjp":
            let req = try parseGradFwdRequest(args)
            let fwd = try await executor.callFwd(req)
            defer { _ = executor.destroyTape(id: fwd.tapeId) }
            var cots = args["cotangents"] as? [String: Any] ?? [:]
            if cots.isEmpty {
                cots["dOut"] = 1.0
            }
            let gradOut = args["grad_out"] as? [String: String] ?? [:]
            let bwd = try await executor.callBwd(LamBwdRequest(tapeId: fwd.tapeId, cotangents: cots, outBuffers: gradOut))
            views.markAllNeedsComposite()
            var primalBufInfos: [String: Any] = [:]
            for (k, v) in fwd.outputBufs { primalBufInfos[k] = encodeBufferInfo(v) }
            var gradBufInfos: [String: Any] = [:]
            for (k, v) in bwd.outputBufs { gradBufInfos[k] = encodeBufferInfo(v) }
            return .json([
                "mode": "vjp",
                "primalOutputs": fwd.outputs,
                "primalOutputBufs": primalBufInfos,
                "gradOutputs": bwd.outputs,
                "gradOutputBufs": gradBufInfos,
                "fwdGpuMs": fwd.gpuMs,
                "bwdGpuMs": bwd.gpuMs,
                "gpuMs": fwd.gpuMs + bwd.gpuMs,
                "faultBits": Int(fwd.faultBits | bwd.faultBits),
            ])

        default:
            throw LamHostError.invalidRequest("run_grad 'mode' must be 'vjp', 'fwd', or 'bwd' (got '\(mode)')")
        }
    }

    private func parseGradFwdRequest(_ args: [String: Any]) throws -> LamCallRequest {
        guard let bundle = args["bundle"] as? String,
              let kernel = args["kernel"] as? String else {
            throw LamHostError.invalidRequest("run_grad requires 'bundle' and 'kernel'")
        }
        var dims: [String: Int32] = [:]
        if let rawDims = args["dims"] as? [String: NSNumber] {
            for (k, v) in rawDims { dims[k] = v.int32Value }
        }
        let inputs = args["inputs"] as? [String: Any] ?? [:]
        let outBufs = args["out"] as? [String: String] ?? [:]
        return LamCallRequest(bundle: bundle, kernel: kernel, backend: .metal, dims: dims, inputs: inputs, outBuffers: outBufs)
    }

    private func handleDestroyTape(_ args: [String: Any]) throws -> StageToolResult {
        guard let tapeId = args["tape_id"] as? String, !tapeId.isEmpty else {
            throw LamHostError.invalidRequest("destroy_tape requires 'tape_id'")
        }
        return .json(["tapeId": tapeId, "destroyed": executor.destroyTape(id: tapeId)])
    }

    private func handleExportSTL(_ args: [String: Any]) throws -> StageToolResult {
        guard let bufId = args["buffer"] as? String, !bufId.isEmpty,
              let path = args["path"] as? String, !path.isEmpty else {
            throw LamHostError.invalidRequest("export_stl requires 'buffer' and 'path'")
        }
        let header = args["header"] as? String
        let meta = try StageMeshLoader.exportBinarySTL(bufferID: bufId, path: path, header: header, buffers: buffers)
        return .json(meta)
    }

    // MARK: - Declarative Controls & State

    private func handleSetViewControls(_ args: [String: Any]) throws -> StageToolResult {
        guard let id = args["id"] as? String else {
            throw LamHostError.invalidRequest("set_view_controls requires 'id'")
        }
        guard let rawList = args["controls"] as? [[String: Any]] else {
            throw LamHostError.invalidRequest("set_view_controls requires 'controls' array")
        }
        let renderer = try views.renderer(id: id)
        let specs = rawList.compactMap { StageControlSpec.parse($0) }
        for s in specs {
            if let uIdx = s.uniformIndex, uIdx < 0 || uIdx >= 1024 {
                throw LamHostError.invalidRequest("Control '\(s.id)' uniform_index \(uIdx) out of range [0, 1023]")
            }
        }
        renderer.setControls(specs)
        return .json([
            "id": id,
            "controls": renderer.getControls().map { $0.toDictionary() },
        ])
    }

    private func handleGetViewState(_ args: [String: Any]) throws -> StageToolResult {
        guard let id = args["id"] as? String else {
            throw LamHostError.invalidRequest("get_view_state requires 'id'")
        }
        let renderer = try views.renderer(id: id)
        return .json(renderer.getStateDictionary(linkedGroup: views.cameraGroup(for: id)))
    }

    // MARK: - Camera Sync

    private func handleLinkCameras(_ args: [String: Any]) -> StageToolResult {
        let group = (args["group"] as? String) ?? "default"
        let requested = (args["ids"] as? [String]) ?? views.listSummaries().map(\.id)
        let linked = views.linkCameras(viewIds: requested, group: group)
        return .json([
            "group": group,
            "linked": linked,
            "allGroups": views.listCameraLinks(),
        ])
    }

    private func handleUnlinkCameras(_ args: [String: Any]) -> StageToolResult {
        views.unlinkCameras(viewId: args["id"] as? String)
        return .json(["allGroups": views.listCameraLinks()])
    }

    // MARK: - Probes

    private func handleGetProbes(_ args: [String: Any]) throws -> StageToolResult {
        guard let id = args["id"] as? String else {
            throw LamHostError.invalidRequest("get_probes requires 'id'")
        }
        let renderer = try views.renderer(id: id)
        return .json([
            "id": id,
            "probes": renderer.getProbes().map { $0.toDictionary() },
        ])
    }

    private func handleAddProbe(_ args: [String: Any]) throws -> StageToolResult {
        guard let id = args["id"] as? String,
              let x = (args["x"] as? NSNumber)?.doubleValue,
              let y = (args["y"] as? NSNumber)?.doubleValue else {
            throw LamHostError.invalidRequest("add_probe requires 'id', 'x', and 'y'")
        }
        let renderer = try views.renderer(id: id)
        let probe = renderer.dropProbe(normX: x, normY: y, label: args["label"] as? String)
        return .json(probe.toDictionary())
    }

    private func handleClearProbes(_ args: [String: Any]) throws -> StageToolResult {
        guard let id = args["id"] as? String else {
            throw LamHostError.invalidRequest("clear_probes requires 'id'")
        }
        let renderer = try views.renderer(id: id)
        renderer.clearProbes()
        return .json(["id": id, "cleared": true])
    }

    // MARK: - Playback

    private func handleSetViewPlayback(_ args: [String: Any]) throws -> StageToolResult {
        guard let id = args["id"] as? String else {
            throw LamHostError.invalidRequest("set_view_playback requires 'id'")
        }
        let renderer = try views.renderer(id: id)
        renderer.setPlayback(
            playing: args["playing"] as? Bool,
            time: (args["time"] as? NSNumber)?.doubleValue,
            speed: (args["speed"] as? NSNumber)?.doubleValue,
            stepSec: (args["step_sec"] as? NSNumber)?.doubleValue,
            showTimeline: args["show_bar"] as? Bool
        )
        let pb = renderer.playbackState()
        return .json([
            "id": id,
            "playing": pb.playing,
            "time": pb.time,
            "speed": pb.speed,
            "stepSec": pb.stepSec,
        ])
    }

    private func handleStepView(_ args: [String: Any]) throws -> StageToolResult {
        guard let id = args["id"] as? String else {
            throw LamHostError.invalidRequest("step_view requires 'id'")
        }
        let steps = (args["steps"] as? NSNumber)?.intValue ?? 1
        let renderer = try views.renderer(id: id)
        renderer.stepPlayback(steps: steps)
        let pb = renderer.playbackState()
        return .json(["id": id, "playing": pb.playing, "time": pb.time])
    }

    // MARK: - 2D Plots & Histograms

    private func readBufferAsDoubles(id: String) throws -> [Double] {
        let info = try buffers.info(id: id)
        let data = try buffers.readBytes(id: id, offset: 0, length: nil)
        return try data.withUnsafeBytes { raw in
            switch info.dtype {
            case "f32":
                let n = raw.count / 4
                return (0..<n).map { Double(raw.loadUnaligned(fromByteOffset: $0 * 4, as: Float.self)) }
            case "f64":
                let n = raw.count / 8
                return (0..<n).map { raw.loadUnaligned(fromByteOffset: $0 * 8, as: Double.self) }
            case "i32":
                let n = raw.count / 4
                return (0..<n).map { Double(raw.loadUnaligned(fromByteOffset: $0 * 4, as: Int32.self)) }
            case "u32":
                let n = raw.count / 4
                return (0..<n).map { Double(raw.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self)) }
            case "i64":
                let n = raw.count / 8
                return (0..<n).map { Double(raw.loadUnaligned(fromByteOffset: $0 * 8, as: Int64.self)) }
            case "u64":
                let n = raw.count / 8
                return (0..<n).map { Double(raw.loadUnaligned(fromByteOffset: $0 * 8, as: UInt64.self)) }
            case "u8", "bool":
                return data.map(Double.init)
            default:
                throw LamHostError.invalidRequest("Cannot plot buffer dtype '\(info.dtype)' directly")
            }
        }
    }

    private func readBufferAsScalarElements(id: String) throws -> [Double] {
        let info = try buffers.info(id: id)
        let data = try buffers.readBytes(id: id, offset: 0, length: nil)
        return try data.withUnsafeBytes { raw in
            switch info.dtype {
            case "f32", "vec3f32", "vec4f32":
                let n = raw.count / 4
                return (0..<n).map { Double(raw.loadUnaligned(fromByteOffset: $0 * 4, as: Float.self)) }
            case "f64", "vec3f64":
                let n = raw.count / 8
                return (0..<n).map { raw.loadUnaligned(fromByteOffset: $0 * 8, as: Double.self) }
            case "i32":
                let n = raw.count / 4
                return (0..<n).map { Double(raw.loadUnaligned(fromByteOffset: $0 * 4, as: Int32.self)) }
            case "u32":
                let n = raw.count / 4
                return (0..<n).map { Double(raw.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self)) }
            case "i64":
                let n = raw.count / 8
                return (0..<n).map { Double(raw.loadUnaligned(fromByteOffset: $0 * 8, as: Int64.self)) }
            case "u64":
                let n = raw.count / 8
                return (0..<n).map { Double(raw.loadUnaligned(fromByteOffset: $0 * 8, as: UInt64.self)) }
            case "u8", "bool":
                return data.map(Double.init)
            default:
                throw LamHostError.invalidRequest("Cannot compare buffer dtype '\(info.dtype)' for parity")
            }
        }
    }

    private func handleOpenViewPlot(_ args: [String: Any]) throws -> StageToolResult {
        var seriesList: [StagePlotSeries] = []

        if let rawSeries = args["series"] as? [[String: Any]] {
            for (idx, s) in rawSeries.enumerated() {
                let name = (s["name"] as? String) ?? "series_\(idx + 1)"
                let kind = (s["kind"] as? String) ?? "line"
                let y = ((s["y"] as? [NSNumber]) ?? []).map { $0.doubleValue }
                let x: [Double]
                if let rx = s["x"] as? [NSNumber] {
                    x = rx.map { $0.doubleValue }
                } else {
                    x = (0..<y.count).map(Double.init)
                }
                seriesList.append(StagePlotSeries(name: name, kind: kind, x: x, y: y, colorHex: s["color"] as? String))
            }
        }

        if let yBufID = args["y_buffer"] as? String, !yBufID.isEmpty {
            let ys = try readBufferAsDoubles(id: yBufID)
            let xs: [Double]
            if let xBufID = args["x_buffer"] as? String, !xBufID.isEmpty {
                xs = try readBufferAsDoubles(id: xBufID)
            } else {
                xs = (0..<ys.count).map(Double.init)
            }
            seriesList.append(StagePlotSeries(name: yBufID.prefix(8) + "…", kind: "line", x: xs, y: ys))
        }

        if let histBufID = args["histogram_buffer"] as? String, !histBufID.isEmpty {
            let vals = try readBufferAsDoubles(id: histBufID).filter { $0.isFinite }
            guard !vals.isEmpty else {
                throw LamHostError.invalidRequest("Histogram buffer '\(histBufID)' has no finite values")
            }
            let bins = max(2, min(256, (args["bins"] as? NSNumber)?.intValue ?? 32))
            let lo = vals.min()!
            let hi = vals.max()!
            // Scale by 0.5 to avoid overflow on extreme finite spans (e.g. -1e308 ... +1e308)
            let halfLo = lo * 0.5
            let halfHi = hi * 0.5
            let halfSpan = max(5e-13, halfHi - halfLo)
            var counts = [Double](repeating: 0, count: bins)
            for v in vals {
                let t = ((v * 0.5) - halfLo) / halfSpan
                guard t.isFinite else { continue }
                let clamped = min(Double(bins - 1), max(0.0, floor(t * Double(bins))))
                counts[Int(clamped)] += 1
            }
            let centers = (0..<bins).map { lo + (Double($0) + 0.5) * (halfSpan / Double(bins)) * 2.0 }
            seriesList.append(StagePlotSeries(name: "histogram", kind: "bar", x: centers, y: counts))
        }

        let title = (args["title"] as? String) ?? "Plot"
        let spec = StagePlotSpec(
            title: title,
            xLabel: (args["x_label"] as? String) ?? "",
            yLabel: (args["y_label"] as? String) ?? "",
            logX: (args["log_x"] as? Bool) ?? false,
            logY: (args["log_y"] as? Bool) ?? false,
            xMin: (args["x_min"] as? NSNumber)?.doubleValue,
            xMax: (args["x_max"] as? NSNumber)?.doubleValue,
            yMin: (args["y_min"] as? NSNumber)?.doubleValue,
            yMax: (args["y_max"] as? NSNumber)?.doubleValue,
            series: seriesList
        )

        let (renderer, created) = try views.openOrGetView(
            id: args["id"] as? String,
            title: title,
            width: (args["width"] as? NSNumber)?.intValue ?? 760,
            height: (args["height"] as? NSNumber)?.intValue ?? 500,
            stealFocus: (args["focus"] as? Bool) ?? false
        )
        renderer.setPlot(spec)
        return .json([
            "id": renderer.id,
            "created": created,
            "title": title,
            "seriesCount": seriesList.count,
        ])
    }

    private func handleAppendPlotPoints(_ args: [String: Any]) throws -> StageToolResult {
        guard let id = args["id"] as? String,
              let series = args["series"] as? String,
              let rawX = args["x"] as? [NSNumber],
              let rawY = args["y"] as? [NSNumber] else {
            throw LamHostError.invalidRequest("append_plot_points requires 'id', 'series', 'x', and 'y'")
        }
        let renderer = try views.renderer(id: id)
        let count = try renderer.appendPlotPoints(
            seriesName: series,
            x: rawX.map { $0.doubleValue },
            y: rawY.map { $0.doubleValue },
            kind: (args["kind"] as? String) ?? "line",
            colorHex: args["color"] as? String
        )
        return .json(["id": id, "series": series, "totalPoints": count])
    }

    // MARK: - A/B Split-Wipe & GPU Diff

    private func handleOpenViewDiff(_ args: [String: Any]) throws -> StageToolResult {
        let viewA = args["view_a"] as? String
        let viewB = args["view_b"] as? String
        let bufA = args["buffer_a"] as? String
        let bufB = args["buffer_b"] as? String
        let mode = (args["mode"] as? String).flatMap(StageDiffMode.init(rawValue:)) ?? .wipe
        let split = (args["split"] as? NSNumber)?.doubleValue ?? 0.5
        let gain = (args["gain"] as? NSNumber)?.floatValue ?? 4.0

        var stats: [String: Any] = [:]
        var metrics: [String] = []
        var bufW = (args["buf_width"] as? NSNumber)?.intValue ?? 0
        var bufH = (args["buf_height"] as? NSNumber)?.intValue ?? 0

        if let va = viewA, let vb = viewB {
            _ = try views.renderer(id: va)
            _ = try views.renderer(id: vb)
        } else if let ba = bufA, let bb = bufB {
            let aVals = try readBufferAsDoubles(id: ba)
            let bVals = try readBufferAsDoubles(id: bb)
            let n = min(aVals.count, bVals.count)
            guard n > 0 else {
                throw LamHostError.invalidRequest("Buffers '\(ba)' and '\(bb)' are empty")
            }
            if bufW <= 0 || bufH <= 0 {
                let side = max(1, Int(sqrt(Double(n)).rounded()))
                bufW = side
                bufH = max(1, (n + side - 1) / side)
            }
            var sumSq = 0.0
            var sumAbs = 0.0
            var maxAbs = 0.0
            for i in 0..<n {
                let d = abs(bVals[i] - aVals[i])
                if d.isFinite {
                    sumSq += d * d
                    sumAbs += d
                    if d > maxAbs { maxAbs = d }
                }
            }
            let l2 = sqrt(sumSq)
            let rmse = sqrt(sumSq / Double(n))
            let mae = sumAbs / Double(n)
            stats = ["count": n, "l2": l2, "linf": maxAbs, "rmse": rmse, "mae": mae]
            metrics = [
                String(format: "L∞ = %.3g", maxAbs),
                String(format: "RMSE = %.3g", rmse),
                String(format: "MAE = %.3g", mae),
            ]
        } else {
            throw LamHostError.invalidRequest("open_view_diff requires either (view_a, view_b) or (buffer_a, buffer_b)")
        }

        let cfg = StageDiffConfig(
            viewA: viewA,
            viewB: viewB,
            bufferA: bufA,
            bufferB: bufB,
            bufWidth: bufW,
            bufHeight: bufH,
            mode: mode,
            splitX: split,
            gain: gain
        )
        let defaultTitle = (viewA != nil && viewB != nil) ? "Diff: \(viewA!) vs \(viewB!)" : "Buffer Diff (\(mode.rawValue))"
        let title = (args["title"] as? String) ?? defaultTitle

        let (renderer, created) = try views.openOrGetView(
            id: args["id"] as? String,
            title: title,
            width: (args["width"] as? NSNumber)?.intValue ?? 820,
            height: (args["height"] as? NSNumber)?.intValue ?? 620,
            stealFocus: (args["focus"] as? Bool) ?? false
        )
        renderer.setDiff(cfg, hud: StageHudSpec(title: title, subtitle: mode.rawValue, metrics: metrics))
        var out: [String: Any] = [
            "id": renderer.id,
            "created": created,
            "title": title,
            "mode": mode.rawValue,
        ]
        if !stats.isEmpty { out["stats"] = stats }
        return .json(out)
    }

    // MARK: - GPU Benchmark & Metal/C99 Parity

    private func handleBenchmarkKernel(_ args: [String: Any]) async throws -> StageToolResult {
        guard let bundle = args["bundle"] as? String,
              let kernel = args["kernel"] as? String else {
            throw LamHostError.invalidRequest("benchmark_kernel requires 'bundle' and 'kernel'")
        }
        let inputs = args["inputs"] as? [String: Any] ?? [:]
        var dims: [String: Int32] = [:]
        if let rawDims = args["dims"] as? [String: NSNumber] {
            for (k, v) in rawDims { dims[k] = v.int32Value }
        }
        let warmup = max(0, min(50, (args["warmup"] as? NSNumber)?.intValue ?? 3))
        let iters = max(1, min(500, (args["iters"] as? NSNumber)?.intValue ?? 20))
        let checkParity = (args["check_parity"] as? Bool) ?? false

        let taskId = "bench_\(kernel)"
        _ = progress.start(id: taskId, title: "Benchmarking \(kernel)", detail: "warmup 0/\(warmup)", progress: 0.0)
        let totalSteps = warmup + iters + (checkParity ? 1 : 0)
        var step = 0

        let reqM = LamCallRequest(bundle: bundle, kernel: kernel, backend: .metal, dims: dims, inputs: inputs)
        var lastMetalRes: LamCallResult?
        var timesMs: [Double] = []
        timesMs.reserveCapacity(iters)

        do {
            for w in 0..<warmup {
                let r = try await executor.call(reqM)
                for (_, b) in r.outputBufs { _ = buffers.dispose(id: b.id) }
                step += 1
                _ = progress.upsert(id: taskId, detail: "warmup \(w + 1)/\(warmup)", progress: Double(step) / Double(max(1, totalSteps)))
            }
            for i in 0..<iters {
                let r = try await executor.call(reqM)
                timesMs.append(r.gpuMs)
                if let prev = lastMetalRes {
                    for (_, b) in prev.outputBufs { _ = buffers.dispose(id: b.id) }
                }
                lastMetalRes = r
                step += 1
                _ = progress.upsert(id: taskId, detail: "iter \(i + 1)/\(iters) · \(String(format: "%.2f", r.gpuMs)) ms", progress: Double(step) / Double(max(1, totalSteps)))
            }

            let sorted = timesMs.sorted()
            let mean = timesMs.reduce(0, +) / Double(timesMs.count)
            let p50 = sorted[sorted.count / 2]
            let p95 = sorted[min(sorted.count - 1, Int(Double(sorted.count) * 0.95))]

            var result: [String: Any] = [
                "bundle": bundle,
                "kernel": kernel,
                "warmup": warmup,
                "iters": iters,
                "minMs": sorted.first ?? 0,
                "p50Ms": p50,
                "p95Ms": p95,
                "maxMs": sorted.last ?? 0,
                "meanMs": mean,
                "faultBits": Int(lastMetalRes?.faultBits ?? 0),
            ]

            if checkParity, let mRes = lastMetalRes {
                let reqC = LamCallRequest(bundle: bundle, kernel: kernel, backend: .c, dims: dims, inputs: inputs)
                let cRes = try await executor.call(reqC)
                defer {
                    for (_, b) in cRes.outputBufs { _ = buffers.dispose(id: b.id) }
                }
                var maxAbs = 0.0
                var maxRel = 0.0
                var allFinite = true
                for (k, mVal) in mRes.outputs {
                    if let mNum = mVal as? NSNumber, let cNum = cRes.outputs[k] as? NSNumber {
                        let mv = mNum.doubleValue, cv = cNum.doubleValue
                        if !mv.isFinite || !cv.isFinite { allFinite = false }
                        let ae = abs(mv - cv)
                        let re = ae / max(1e-12, abs(cv))
                        maxAbs = max(maxAbs, ae)
                        maxRel = max(maxRel, re)
                    } else if let mBid = mVal as? String, let cBid = cRes.outputs[k] as? String,
                              let mArr = try? readBufferAsScalarElements(id: mBid),
                              let cArr = try? readBufferAsScalarElements(id: cBid) {
                        for idx in 0..<min(mArr.count, cArr.count) {
                            let mv = mArr[idx], cv = cArr[idx]
                            if !mv.isFinite || !cv.isFinite { allFinite = false }
                            let ae = abs(mv - cv)
                            let re = ae / max(1e-12, abs(cv))
                            maxAbs = max(maxAbs, ae)
                            maxRel = max(maxRel, re)
                        }
                    }
                }
                result["parity"] = [
                    "maxAbsError": maxAbs,
                    "maxRelError": maxRel,
                    "allFinite": allFinite,
                    "cFaultBits": Int(cRes.faultBits),
                ]
            }

            if let prev = lastMetalRes {
                for (_, b) in prev.outputBufs { _ = buffers.dispose(id: b.id) }
            }
            progress.finish(id: taskId, detail: String(format: "p50 %.2f ms · p95 %.2f ms", p50, p95))
            return .json(result)
        } catch {
            if let prev = lastMetalRes {
                for (_, b) in prev.outputBufs { _ = buffers.dispose(id: b.id) }
            }
            progress.finish(id: taskId, detail: error.localizedDescription, isError: true)
            throw error
        }
    }

    // MARK: - Auto-Watch & Hot-Reload

    func installWatcherHandler() {
        watcher.onChange = { [weak self] entry in
            guard let self else { return }
            Task {
                await self.handleWatchedPathChanged(entry)
            }
        }
    }

    private func handleWatchedPathChanged(_ entry: StageWatchEntry) async {
        let name = URL(fileURLWithPath: entry.path).lastPathComponent
        let tid = "watch_\(name)"
        _ = progress.start(id: tid, title: "Auto-reloading \(name)", detail: entry.kind)
        do {
            // Re-verify sandbox approval on every reload (in case the user revoked a root/file).
            // A `.lamp` bundle opened in the Hub is a directory, which is loaded without being approved, so a
            // watched path also passes for as long as it is one of the opened files.
            let approvedPath = listOpenedFiles().contains { $0.path == entry.path }
                ? entry.path
                : (try buffers.resolveApprovedPath(entry.path))
            switch entry.kind {
            case "lay":
                let bName = entry.bundleName ?? URL(fileURLWithPath: approvedPath).deletingPathExtension().lastPathComponent
                let res = await callTool(name: "compile_lay", arguments: ["bundle": bName, "path": approvedPath])
                if res.isError {
                    progress.finish(id: tid, detail: res.content.first?.text ?? "compile error", isError: true)
                } else {
                    progress.finish(id: tid, detail: "recompiled \(bName).lamp")
                }
            case "lamp":
                let loaded = try loadLamp(directory: approvedPath)
                progress.finish(id: tid, detail: "reloaded \(loaded.name).lamp")
            case "mesh":
                let mesh = try StageMeshLoader.load(path: approvedPath, into: buffers)
                if let vid = entry.viewID, let r = try? views.renderer(id: vid) {
                    views.bind(viewId: vid, to: nil)
                    r.setMesh(mesh, camera: r.currentCamera())
                } else {
                    let stem = URL(fileURLWithPath: approvedPath).deletingPathExtension().lastPathComponent
                    let cleanStem = stem.lowercased().map { ($0.isLetter || $0.isNumber) ? $0 : "_" }
                    let viewId = "mesh_" + String(cleanStem.prefix(24))
                    let (r, _) = try views.openOrGetView(id: viewId, title: name, width: 860, height: 640, stealFocus: false)
                    r.setMesh(mesh)
                }
                progress.finish(id: tid, detail: "reloaded \(mesh.triangleCount) tris")
            case "buffer":
                if let bid = entry.bufferID, let data = FileManager.default.contents(atPath: approvedPath) {
                    if StageNpy.isNpy(data) || approvedPath.hasSuffix(".npy") {
                        let hdr = try StageNpy.parseHeader(data)
                        let payload = data.subdata(in: hdr.dataOffset..<data.count)
                        _ = try buffers.writeBytes(id: bid, offset: 0, data: payload)
                    } else {
                        _ = try buffers.writeBytes(id: bid, offset: 0, data: data)
                    }
                    views.markAllNeedsComposite()
                }
                progress.finish(id: tid, detail: "buffer updated")
            default:
                progress.finish(id: tid, detail: "changed")
            }
        } catch {
            progress.finish(id: tid, detail: error.localizedDescription, isError: true)
        }
    }

    private func handleWatchPath(_ args: [String: Any]) throws -> StageToolResult {
        guard let path = args["path"] as? String else {
            throw LamHostError.invalidRequest("watch_path requires 'path'")
        }
        let resolved = try resolveInputPath(path, mustExist: false)
        let ext = URL(fileURLWithPath: resolved).pathExtension.lowercased()
        let kind: String
        if ext == "lay" {
            kind = "lay"
        } else if ext == "lamp" || ext == "lamplugin" {
            kind = "lamp"
        } else if StageMeshLoader.meshExtensions.contains(ext) {
            kind = "mesh"
        } else {
            kind = "buffer"
        }
        let entry = StageWatchEntry(
            path: resolved,
            kind: kind,
            bundleName: args["bundle"] as? String,
            bufferID: args["buffer_id"] as? String,
            dtype: args["dtype"] as? String,
            viewID: args["view_id"] as? String
        )
        watcher.watch(entry)
        return .json(["watching": entry.toDictionary()])
    }

    private func handleUnwatchPath(_ args: [String: Any]) throws -> StageToolResult {
        // `watch_path` registers an opened file's real path, so its name or id has to resolve here too. Any other
        // path is passed through unchecked, so a watch can be removed after its file or approval is gone.
        let path = try (args["path"] as? String).map { try openedFile(referencedBy: $0)?.path ?? $0 }
        let count = watcher.unwatch(path: path)
        return .json(["removed": count])
    }

    // MARK: - Save / Restore Session Workspace

    public func saveWorkspace(to path: String) throws -> StageWorkspaceSnapshot {
        let resolved = try buffers.resolveApprovedPath(path)
        let snap = StageWorkspaceSnapshot(
            projectRoots: listUserProjectRoots(),
            pluginPaths: listLoadedLamps().compactMap(\.sourceDirectory),
            openedFilePaths: listOpenedFiles().filter { !$0.isDerived }.map(\.path),
            views: views.allWorkspaceRecords(),
            cameraLinks: views.listCameraLinks(),
            watches: watcher.list()
        )
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try enc.encode(snap)
        let url = URL(fileURLWithPath: resolved)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: url, options: .atomic)
        return snap
    }

    /// Restores a `.lamstage.json` workspace.
    /// - Parameter trustWorkspaceFile: Must be `false` for untrusted MCP callers so a workspace JSON cannot
    ///   self-expand approved roots, load unapproved `.lamp` dylibs, or read unapproved meshes/watched files.
    ///   Interactive GUI file-picker loads pass `trustWorkspaceFile: true`.
    public func loadWorkspace(from path: String, trustWorkspaceFile: Bool = false) async throws -> StageWorkspaceLoadSummary {
        let canon = trustWorkspaceFile
            ? LamBufferTable.canonicalPath(path)
            : (try buffers.resolveApprovedPath(path))
        let data = try Data(contentsOf: URL(fileURLWithPath: canon))
        let snap = try JSONDecoder().decode(StageWorkspaceSnapshot.self, from: data)

        let tid = "workspace_load"
        _ = progress.start(id: tid, title: "Restoring workspace", detail: URL(fileURLWithPath: canon).lastPathComponent, progress: 0.1)

        var restoredRoots = 0
        var skippedUnapproved = 0
        if trustWorkspaceFile {
            for r in snap.projectRoots where FileManager.default.fileExists(atPath: r) {
                addProjectRoot(r)
                restoredRoots += 1
            }
        } else {
            for r in snap.projectRoots {
                if (try? buffers.resolveApprovedPath(r)) != nil {
                    restoredRoots += 1
                } else {
                    skippedUnapproved += 1
                }
            }
        }

        var restoredPlugins = 0
        for p in snap.pluginPaths where FileManager.default.fileExists(atPath: p) {
            if !trustWorkspaceFile {
                guard (try? buffers.resolveApprovedPath(p)) != nil else {
                    skippedUnapproved += 1
                    continue
                }
            }
            if (try? loadLamp(directory: p)) != nil {
                restoredPlugins += 1
            }
        }
        var restoredViews = 0
        for v in snap.views {
            switch v.mode {
            case "shader":
                var args: [String: Any] = [
                    "id": v.id,
                    "title": v.title,
                    "width": v.width,
                    "height": v.height,
                ]
                if let b = v.bundle, shaderLamps.shaderLamp(named: b) != nil {
                    args["bundle"] = b
                } else if let src = v.shaderSource {
                    args["msl"] = src
                    if let b = v.bundle { args["bundle"] = b }
                }
                if let e = v.shaderEntry { args["entry"] = e }
                if let u = v.uniforms { args["uniforms"] = u }
                if let tm = v.toneMap { args["tone_map"] = tm }
                if let ex = v.exposure { args["exposure"] = ex }
                if let an = v.animate { args["animate"] = an }
                let res = await callTool(name: "open_view_shader", arguments: args)
                if !res.isError, let r = try? views.renderer(id: v.id) {
                    r.setCamera(v.camera.toCamera(), setAsDefault: true)
                    if !v.controls.isEmpty { r.setControls(v.controls) }
                    r.setPlayback(playing: !v.playbackPaused, time: v.playbackTime, speed: v.playbackSpeed)
                    restoredViews += 1
                }
            case "plot":
                if let ps = v.plotSpec,
                   let (r, _) = try? views.openOrGetView(id: v.id, title: v.title, width: v.width, height: v.height) {
                    r.setPlot(ps)
                    restoredViews += 1
                }
            case "mesh":
                if let mp = v.meshPath, FileManager.default.fileExists(atPath: mp) {
                    let resolvedMesh: String
                    if trustWorkspaceFile {
                        buffers.approveFile(mp)
                        resolvedMesh = mp
                    } else if let okPath = try? buffers.resolveApprovedPath(mp) {
                        resolvedMesh = okPath
                    } else {
                        skippedUnapproved += 1
                        continue
                    }
                    if let mesh = try? StageMeshLoader.load(path: resolvedMesh, into: buffers),
                       let (r, _) = try? views.openOrGetView(id: v.id, title: v.title, width: v.width, height: v.height) {
                        r.setMesh(mesh, camera: v.camera.toCamera())
                        restoredViews += 1
                    }
                }
            case "diff":
                if let dc = v.diffConfig,
                   let (r, _) = try? views.openOrGetView(id: v.id, title: v.title, width: v.width, height: v.height) {
                    r.setDiff(dc)
                    restoredViews += 1
                }
            default:
                break
            }
        }
        for (grp, ids) in snap.cameraLinks {
            _ = views.linkCameras(viewIds: ids, group: grp)
        }
        var restoredWatches = 0
        for w in snap.watches where FileManager.default.fileExists(atPath: w.path) {
            if !trustWorkspaceFile {
                guard (try? buffers.resolveApprovedPath(w.path)) != nil else {
                    skippedUnapproved += 1
                    continue
                }
            }
            watcher.watch(w)
            restoredWatches += 1
        }

        progress.finish(id: tid, detail: "\(restoredPlugins) plugins · \(restoredViews) views")
        return StageWorkspaceLoadSummary(
            path: canon,
            projectRoots: restoredRoots,
            pluginsRestored: restoredPlugins,
            viewsRestored: restoredViews,
            cameraGroups: snap.cameraLinks.count,
            watchesRestored: restoredWatches,
            skippedUnapproved: skippedUnapproved
        )
    }

    private func handleSaveWorkspace(_ args: [String: Any]) throws -> StageToolResult {
        guard let path = args["path"] as? String else {
            throw LamHostError.invalidRequest("save_workspace requires 'path'")
        }
        let snap = try saveWorkspace(to: path)
        return .json([
            "saved": true,
            "path": LamBufferTable.canonicalPath(path),
            "views": snap.views.count,
            "plugins": snap.pluginPaths.count,
            "projectRoots": snap.projectRoots.count,
        ])
    }

    private func handleLoadWorkspace(_ args: [String: Any]) async throws -> StageToolResult {
        guard let path = args["path"] as? String else {
            throw LamHostError.invalidRequest("load_workspace requires 'path'")
        }
        let resolved = try resolveInputPath(path)
        let summary = try await loadWorkspace(from: resolved, trustWorkspaceFile: false)
        return .json(summary.toDictionary())
    }

    // MARK: - .lamp File Providers

    private func handleListFileProviders(_ args: [String: Any]) throws -> StageToolResult {
        let ext = args["extension"] as? String
        let provides = args["provides"] as? String
        let bundle = args["bundle"] as? String
        // Providers match on the file name, so an opened file's name or id is enough here. A row of the Hub's
        // list also matches the providers that accept the artifact it holds.
        let row = try (args["path"] as? String).flatMap { try openedFile(referencedBy: $0) }
        let items = row.map { listFileProviders(forOpenedFile: $0, provides: provides, bundle: bundle) }
            ?? listFileProviders(path: args["path"] as? String, extension: ext, provides: provides, bundle: bundle)
        return .json([
            "providers": items.map { $0.toDictionary() },
            "count": items.count,
        ])
    }

    private func handleProvideFromFile(_ args: [String: Any]) async throws -> StageToolResult {
        guard let path = args["path"] as? String, !path.isEmpty else {
            throw LamHostError.invalidRequest("provide_from_file requires 'path'")
        }
        let provides = args["provides"] as? String
        let bundle = args["bundle"] as? String
        let providerId = args["provider_id"] as? String
        let options = args["options"] as? [String: Any] ?? [:]
        let viewId = args["id"] as? String
        let openView = args["open_view"] as? Bool
        let focus = (args["focus"] as? Bool) ?? false
        let out = try await provideFromFile(
            path: path,
            provides: provides,
            bundle: bundle,
            providerId: providerId,
            options: options,
            viewId: viewId,
            openView: openView,
            focus: focus
        )
        return .json(out)
    }
}
