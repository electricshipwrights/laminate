import Foundation
import LamCore

/// Curated workflow guides, live bundle introspection, MCP Resources (`studio://guides/*`),
/// and MCP Prompt templates for Lam Studio agents.
public enum StageSolverGuides {
    public struct Guide: Sendable {
        public let bundle: String
        public let title: String
        public let category: String
        public let summary: String
        public let workflow: [String]
        public let keyTips: [String]
        public let suggestedViews: [String]

        public func toDictionary() -> [String: Any] {
            [
                "bundle": bundle,
                "title": title,
                "category": category,
                "summary": summary,
                "workflow": workflow,
                "keyTips": keyTips,
                "suggestedViews": suggestedViews,
            ]
        }

        public func toMarkdown() -> String {
            var lines: [String] = []
            lines.append("# \(title) (`\(bundle).lamp`)")
            lines.append("")
            lines.append("**Category:** \(category)")
            lines.append("")
            lines.append(summary)
            lines.append("")
            lines.append("## Recommended Workflow")
            for (i, step) in workflow.enumerated() {
                lines.append("\(i + 1). \(step)")
            }
            if !keyTips.isEmpty {
                lines.append("")
                lines.append("## Key Tips")
                for tip in keyTips {
                    lines.append("- \(tip)")
                }
            }
            if !suggestedViews.isEmpty {
                lines.append("")
                lines.append("## Visualization")
                for v in suggestedViews {
                    lines.append("- \(v)")
                }
            }
            return lines.joined(separator: "\n")
        }
    }

    public static let allGuides: [Guide] = [
        // CAD & Geometry
        Guide(
            bundle: "hull_cad",
            title: "Variational B-Spline Hull CAD",
            category: "CAD & Geometry",
            summary: "Generates watertight parametric B-spline ship hull meshes directly on the GPU as tightly packed `vec3f32` triangle buffers (`NT * 36` bytes) with live design parameters.",
            workflow: [
                "Inspect exact parameter struct fields with `describe_solver(bundle='hull_cad')`.",
                "Run the hull tessellation kernel via `run_kernel(bundle='hull_cad', kernel=..., inputs=...)` to obtain a GPU triangle buffer.",
                "Preview live in 3D zero-copy with `open_view_mesh(id='hull_3d', buffer=<tri_buf>, title='Hull CAD')`.",
                "Iterate parameters and re-call `run_kernel` into the same `out` buffer + `open_view_mesh(id='hull_3d', buffer=...)` for live morphing.",
                "Export watertight binary STL directly from GPU memory via `export_stl(buffer=<tri_buf>, path='hull.stl')`.",
            ],
            keyTips: [
                "Reusing `id='hull_3d'` in `open_view_mesh` preserves the user's orbit camera and auto-disposes replaced auto-normals.",
                "Combine with `hydrostatics` or `hullwave_grad` to evaluate displacement, trim, and wave resistance alongside geometry updates.",
            ],
            suggestedViews: [
                "`open_view_mesh(buffer=<tri_buf>)` for 3D shaded mesh inspection",
                "`export_stl(buffer=<tri_buf>, path=...)` for CAD/3D-printing handoff",
            ]
        ),
        Guide(
            bundle: "prop_cad",
            title: "Marine Propeller Blade & Hub CAD",
            category: "CAD & Geometry",
            summary: "Constructs multi-blade marine propeller geometry (hub + lofted hydrofoil blades with radial pitch, chord, rake, skew, and camber distributions) into GPU triangle buffers.",
            workflow: [
                "Inspect kernel signatures with `describe_solver(bundle='prop_cad')`.",
                "Pass radial pitch/chord/camber buffers (e.g. optimized by `prop_vlm_grad`) to `run_kernel` to generate the GPU triangle buffer.",
                "Open live 3D view with `open_view_mesh(id='prop_3d', buffer=<tri_buf>, title='Propeller CAD')`.",
                "Export to manufacturing STL via `export_stl(buffer=<tri_buf>, path='propeller.stl')`.",
            ],
            keyTips: [
                "Pair with `prop_vlm_grad` in a closed loop: optimize radial pitch/camber with `run_grad` + `step_optimizer`, regenerate triangles with `prop_cad`, and update `open_view_mesh` in place.",
            ],
            suggestedViews: [
                "`open_view_mesh(buffer=<tri_buf>)` for interactive 3D blade inspection",
                "`record_video(id='prop_3d', orbit_turns=1.0)` for turntable exports",
            ]
        ),
        Guide(
            bundle: "sdf_mesh_bake",
            title: "SDF-to-Triangle-Mesh Surface Baker",
            category: "CAD & Geometry",
            summary: "Extracts triangle surface meshes (`vec3f32` GPU triangle buffers) from signed distance fields or two-level SDF bricks.",
            workflow: [
                "Load an SDF brick with `load_sdf_brick` or generate an SDF grid buffer.",
                "Invoke the baking kernel via `run_kernel(bundle='sdf_mesh_bake', ...)`.",
                "Preview with `open_view_mesh(buffer=<tri_buf>)` and export via `export_stl`.",
            ],
            keyTips: [
                "Use `buffer_stats` on the SDF buffer first to confirm it spans negative (interior) and positive (exterior) values.",
            ],
            suggestedViews: [
                "`open_view_mesh(buffer=<tri_buf>)`",
            ]
        ),

        // Adjoint Optimization (@grad)
        Guide(
            bundle: "prop_vlm_grad",
            title: "Differentiable Propeller Vortex Lattice (@grad)",
            category: "Adjoint Optimization (@grad)",
            summary: "Reverse-mode differentiable vortex-lattice propeller solver computing thrust, torque, open-water efficiency, and exact gradients w.r.t. blade pitch/camber/chord.",
            workflow: [
                "Inspect inputs/outputs with `describe_solver(bundle='prop_vlm_grad')`.",
                "Allocate initial radial design parameter buffers (`alloc_buffer` + `write_buffer`).",
                "Loop: call `run_grad(bundle='prop_vlm_grad', kernel=..., inputs=..., cotangents=...)` to get primal objective + exact GPU gradient buffer.",
                "Update parameters directly on GPU with `step_optimizer(id='prop', param_buffer=..., grad_buffer=..., lr=..., min=..., max=...)` — zero JSON round-trips.",
                "Stream loss & efficiency per step into `open_view_plot` / `append_plot_points` and update a live `prop_cad` view.",
            ],
            keyTips: [
                "Use `step_optimizer(..., maximize=true)` to maximize efficiency or `maximize=false` to minimize power/loss.",
                "Use `min`/`max` or `min_buffer`/`max_buffer` in `step_optimizer` to enforce physical chord/pitch/thickness bounds.",
            ],
            suggestedViews: [
                "`open_view_plot` + `append_plot_points` for live convergence curves",
                "`open_view_mesh` on `prop_cad` output for live blade morphing",
            ]
        ),
        Guide(
            bundle: "hullwave_grad",
            title: "Differentiable Wave Resistance (@grad)",
            category: "Adjoint Optimization (@grad)",
            summary: "Reverse-mode differentiable free-surface wave resistance solver providing exact gradients of wave drag with respect to hull offsets.",
            workflow: [
                "Inspect kernel signatures with `describe_solver(bundle='hullwave_grad')`.",
                "Allocate hull offset buffer and run `run_grad(bundle='hullwave_grad', kernel=..., inputs=...)`.",
                "Drive updates with `step_optimizer(id='hullwave', param_buffer=..., grad_buffer=..., lr=..., min=..., max=...)`.",
                "Visualize the free-surface wave pattern with `open_view_field(buffer=<eta_buf>, dims=[nx, ny], mode='heightfield3d')`.",
            ],
            keyTips: [
                "Update progress bar via `set_progress(id='opt', progress=iter/total)` so the user sees live progress in the Hub.",
                "Use `grad_clip` in `step_optimizer` if early iterations have steep bow-wave gradients.",
            ],
            suggestedViews: [
                "`open_view_field(mode='heightfield3d', colormap='coolwarm')` for Kelvin wake",
                "`open_view_plot` for wave drag vs iteration",
            ]
        ),
        Guide(
            bundle: "hullwave_grad_2dof",
            title: "Differentiable 2-DOF Sinkage & Trim Wave Solver (@grad)",
            category: "Adjoint Optimization (@grad)",
            summary: "Reverse-mode differentiable wave resistance solver coupled with dynamic sinkage and trim equilibrium.",
            workflow: [
                "Inspect inputs with `describe_solver(bundle='hullwave_grad_2dof')`.",
                "Evaluate primal resistance + trim/sinkage and exact adjoints via `run_grad`.",
                "Optimize hull design variables using `step_optimizer` with box constraints.",
            ],
            keyTips: [
                "Use `hullwave_grad` first for fast rough exploration, then refine with `hullwave_grad_2dof` when dynamic trim matters (Fn > 0.3).",
            ],
            suggestedViews: [
                "`open_view_field(mode='heightfield3d')` for wave elevation",
                "`open_view_plot` for drag, sinkage, and trim history",
            ]
        ),
        Guide(
            bundle: "hullwave_vlm_grad",
            title: "Differentiable Hull + Appendage VLM Wave Solver (@grad)",
            category: "Adjoint Optimization (@grad)",
            summary: "Differentiable coupled hull wave + vortex-lattice lifting surface solver for optimizing foils, keels, and planing/foiling hulls.",
            workflow: [
                "Inspect signatures via `describe_solver(bundle='hullwave_vlm_grad')`.",
                "Run `run_grad` + `step_optimizer` to co-optimize hull offsets and foil angle/camber.",
                "Track lift, induced drag, and wave drag in `open_view_plot`.",
            ],
            keyTips: [
                "Pass explicit `cotangents` when optimizing a weighted combination of lift penalty and total drag.",
            ],
            suggestedViews: [
                "`open_view_plot` for multi-series lift/drag convergence",
                "`open_view_field(mode='slice2d')` for circulation/pressure maps",
            ]
        ),
        Guide(
            bundle: "kochin_ad",
            title: "Differentiable Michell/Kochin Thin-Ship Wave Drag (@grad)",
            category: "Adjoint Optimization (@grad)",
            summary: "Ultra-fast differentiable thin-ship Kochin function wave resistance solver for rapid preliminary hull-form optimization.",
            workflow: [
                "Run `run_grad(bundle='kochin_ad', ...)` to compute Michell wave drag and offset sensitivities in milliseconds.",
                "Step hull offsets with `step_optimizer` and plot resistance vs Froude number.",
            ],
            keyTips: [
                "Ideal for high-beam/slender hulls (L/B > 6) and rapid Froude-number sweeps using `run_batch`.",
            ],
            suggestedViews: [
                "`open_view_plot` for Cw vs Froude number",
            ]
        ),

        // Hydrodynamics & Wave Resistance
        Guide(
            bundle: "hydrostatics",
            title: "Hull Hydrostatics & Stability",
            category: "Hydrodynamics & Wave Resistance",
            summary: "Computes displaced volume, center of buoyancy (LCB/VCB), waterplane area, metacentric heights (BM/GM), and GZ righting-arm curves.",
            workflow: [
                "Inspect inputs with `describe_solver(bundle='hydrostatics')`.",
                "Evaluate across drafts or heel angles using `run_batch`.",
                "Plot GZ righting arm vs heel angle using `open_view_plot`.",
            ],
            keyTips: [
                "Always check displacement conservation before comparing wave resistance across candidate hulls.",
            ],
            suggestedViews: [
                "`open_view_plot` for GZ stability curves and hydrostatic tables",
            ]
        ),
        Guide(
            bundle: "kochin",
            title: "Michell / Kochin Wave Resistance",
            category: "Hydrodynamics & Wave Resistance",
            summary: "Fast thin-ship integral wave resistance solver over Froude numbers.",
            workflow: [
                "Prepare hull offset table and sweep speeds using `run_batch(calls=[...])`.",
                "Plot wave resistance coefficient Cw vs Froude number with `open_view_plot`.",
            ],
            keyTips: [
                "Combine with `froude` (ITTC-57 friction + form factor) for total calm-water resistance curves.",
            ],
            suggestedViews: [
                "`open_view_plot` for resistance vs speed",
            ]
        ),
        Guide(
            bundle: "froude",
            title: "ITTC-57 Frictional & Total Resistance",
            category: "Hydrodynamics & Wave Resistance",
            summary: "Computes Reynolds number, ITTC-57 friction line Cf, form-factor viscous resistance, and effective power (EHP).",
            workflow: [
                "Run across a speed range with `run_batch` and combine with wave drag from `kochin`, `rankine`, or `hullwave`.",
            ],
            keyTips: [
                "Verify water kinematic viscosity and wetted surface area match your hull scale.",
            ],
            suggestedViews: [
                "`open_view_plot` for EHP and resistance breakdown",
            ]
        ),
        Guide(
            bundle: "rankine",
            title: "3D Rankine Panel Free-Surface Solver",
            category: "Hydrodynamics & Wave Resistance",
            summary: "Higher-order 3D Rankine source panel method resolving hull pressure distribution, dynamic sinkage/trim, and nonlinear Kelvin free-surface elevation.",
            workflow: [
                "Inspect panel & free-surface inputs with `describe_solver(bundle='rankine')`.",
                "Run the panel solve with `run_kernel`.",
                "Render the free-surface elevation grid with `open_view_field(buffer=<eta>, dims=[nx, ny], mode='heightfield3d', colormap='coolwarm')`.",
            ],
            keyTips: [
                "Use `open_view_diff` to compare free-surface elevation grids between two hull designs.",
            ],
            suggestedViews: [
                "`open_view_field(mode='heightfield3d')` for 3D Kelvin wake",
                "`open_view_field(mode='slice2d')` for top-down elevation contour",
            ]
        ),
        Guide(
            bundle: "hullwave",
            title: "Hull Free-Surface Wave Solver",
            category: "Hydrodynamics & Wave Resistance",
            summary: "Computes calm-water hull wave resistance and free-surface wave elevation field on GPU.",
            workflow: [
                "Run `run_kernel(bundle='hullwave', ...)` to compute wave drag and elevation field.",
                "Visualize elevation via `open_view_field(mode='heightfield3d')`.",
            ],
            keyTips: [
                "Switch to `hullwave_grad` when you need adjoint sensitivities for optimization.",
            ],
            suggestedViews: [
                "`open_view_field(mode='heightfield3d', colormap='ocean')`",
            ]
        ),
        Guide(
            bundle: "hullwave_vlm",
            title: "Coupled Hull Wave + Lifting VLM Solver",
            category: "Hydrodynamics & Wave Resistance",
            summary: "Couples hull free-surface waves with vortex-lattice lifting surfaces (foils, rudders, keels).",
            workflow: [
                "Inspect inputs with `describe_solver(bundle='hullwave_vlm')` and run via `run_kernel` or `run_batch`.",
            ],
            keyTips: [
                "Use `hullwave_vlm_grad` for gradient-based foil/hull co-optimization.",
            ],
            suggestedViews: [
                "`open_view_plot` for lift/drag polars",
            ]
        ),
        Guide(
            bundle: "seakeeping",
            title: "Strip-Theory / 3D Seakeeping & RAO Solver",
            category: "Hydrodynamics & Wave Resistance",
            summary: "Computes added mass, radiation damping, wave excitation forces, and heave/pitch/roll Response Amplitude Operators (RAOs) across wave frequencies and headings.",
            workflow: [
                "Inspect inputs with `describe_solver(bundle='seakeeping')`.",
                "Sweep wave encounter frequencies with `run_batch`.",
                "Plot heave and pitch RAOs vs wave period/frequency using `open_view_plot`.",
            ],
            keyTips: [
                "Check natural roll/pitch resonance peaks and pair with `hydrostatics` GM.",
            ],
            suggestedViews: [
                "`open_view_plot` for RAO transfer functions",
            ]
        ),

        // 2-Phase & Viscous CFD
        Guide(
            bundle: "interfoam",
            title: "2-Phase VOF Navier-Stokes CFD (InterFoam-style)",
            category: "2-Phase & Viscous CFD",
            summary: "3D incompressible two-phase air/water Volume-of-Fluid (VOF) Navier-Stokes solver with PIMPLE/projection pressure coupling and immersed-boundary body forces.",
            workflow: [
                "Inspect field buffers (`alpha`, `u`, `v`, `w`, `p`) via `describe_solver(bundle='interfoam')`.",
                "Allocate 3D `f32`/`f64` field buffers once via `alloc_buffer` and initialize water level / SDF mask.",
                "Open a live 3D slice viewer BEFORE stepping: `open_view_field(id='vof', buffer=<alpha>, dims=[nx, ny, nz], mode='orthoslice3d', min=0, max=1, colormap='ocean')`.",
                "Advance multiple timesteps per round-trip via `run_batch` (reusing buffers in `out`) — the open `open_view_field` window updates live automatically!",
                "Track CFL, mass conservation, and drag force in `open_view_plot` + `set_progress`.",
            ],
            keyTips: [
                "Both `f32` and `f64` buffers work zero-copy in `open_view_field` (no CPU conversion needed).",
                "Check `buffer_stats` on pressure and velocity periodically to detect divergence early.",
            ],
            suggestedViews: [
                "`open_view_field(mode='orthoslice3d', min=0, max=1, colormap='ocean')` for 3D VOF alpha",
                "`open_view_field(mode='slice2d', axis='y', colormap='turbo')` for centerline velocity/pressure",
            ]
        ),
        Guide(
            bundle: "vof3d",
            title: "3D Volume-of-Fluid Free-Surface Solver",
            category: "2-Phase & Viscous CFD",
            summary: "3D VOF advection and free-surface evolution kernels on structured Cartesian grids.",
            workflow: [
                "Allocate 3D `alpha` + velocity buffers and open `open_view_field(mode='orthoslice3d')`.",
                "Step forward using `run_batch` for low-overhead multi-step GPU execution.",
            ],
            keyTips: [
                "Use `slice2d` along `axis='y'` for crisp longitudinal wave-cut profiles.",
            ],
            suggestedViews: [
                "`open_view_field(mode='orthoslice3d')` and `open_view_field(mode='slice2d')`",
            ]
        ),
        Guide(
            bundle: "wave_ib",
            title: "Immersed-Boundary Free-Surface Wave Solver",
            category: "2-Phase & Viscous CFD",
            summary: "Coupled immersed-boundary obstacle + free-surface wave propagation solver.",
            workflow: [
                "Initialize bathymetry / obstacle mask and wave elevation buffer.",
                "Visualize live free surface with `open_view_field(mode='heightfield3d', colormap='ocean')` while stepping with `run_batch`.",
            ],
            keyTips: [
                "Use `record_video` or `capture_photo` to archive wave-impact sequences.",
            ],
            suggestedViews: [
                "`open_view_field(mode='heightfield3d')`",
            ]
        ),
        Guide(
            bundle: "les",
            title: "Large-Eddy Simulation (LES) Turbulence Solver",
            category: "2-Phase & Viscous CFD",
            summary: "3D incompressible Navier-Stokes solver with Smagorinsky/subgrid-scale eddy viscosity for wake and vortex shedding studies.",
            workflow: [
                "Allocate 3D velocity/pressure/vorticity fields, attach `open_view_field(mode='slice2d', colormap='turbo')`, and batch timesteps with `run_batch`.",
            ],
            keyTips: [
                "Use `open_view_field(mode='orthoslice3d')` to inspect 3D wake vortices across X/Y/Z slices interactively.",
            ],
            suggestedViews: [
                "`open_view_field(mode='orthoslice3d', colormap='turbo')`",
            ]
        ),
        Guide(
            bundle: "urans",
            title: "Unsteady RANS (URANS) Viscous Solver",
            category: "2-Phase & Viscous CFD",
            summary: "Unsteady Reynolds-Averaged Navier-Stokes viscous flow solver for boundary layers and hull wakes.",
            workflow: [
                "Inspect kernel parameters via `describe_solver(bundle='urans')`, step with `run_batch`, and monitor residuals in `open_view_plot`.",
            ],
            keyTips: [
                "Visualize velocity/pressure fields live with `open_view_field(mode='slice2d')`.",
            ],
            suggestedViews: [
                "`open_view_field(mode='slice2d', colormap='viridis')`",
            ]
        ),

        // SDF & Rendering
        Guide(
            bundle: "sdf_raymarch",
            title: "Two-Level Brick SDF Raymarcher (@render)",
            category: "SDF & Rendering",
            summary: "Hardware-accelerated GPU raymarcher for laminate-physics two-level sparse SDF bricks with interactive orbit camera and progressive SSAA.",
            workflow: [
                "Load a baked brick with `load_sdf_brick(base_path=...)` to get `pool`, `blocks`, `coarse` buffer IDs and geometry metadata.",
                "Open interactive 3D render window with `open_view_kernel(bundle='sdf_raymarch', kernel=..., buffers=..., params=...)`.",
                "Inspect visually with `snapshot` or capture a turntable with `record_video(orbit_turns=1.0)`.",
            ],
            keyTips: [
                "Use `stage_info` to see pre-baked bricks in `validation/bricks/`.",
            ],
            suggestedViews: [
                "`open_view_kernel(bundle='sdf_raymarch', ...)`",
            ]
        ),
    ]

    public static func guide(for bundle: String) -> Guide? {
        allGuides.first { $0.bundle == bundle }
    }

    // MARK: - Live `describe_solver` Introspection

    public static func describe(
        bundle filter: String?,
        loader: LamPluginLoader,
        shaderLamps: StageShaderLampRegistry
    ) -> [String: Any] {
        let loadedLaminate = loader.allBundles().sorted { $0.name < $1.name }
        let loadedShaders = shaderLamps.allShaderLamps().sorted { $0.name < $1.name }

        if let name = filter?.trimmingCharacters(in: .whitespacesAndNewlines), !name.isEmpty {
            var out: [String: Any] = ["bundle": name]
            if let g = guide(for: name) {
                out["guide"] = g.toDictionary()
            }
            if let b = loader.bundle(named: name) {
                out["loaded"] = true
                out["kind"] = "laminate"
                out["pluginDir"] = b.sourceDirectory
                out["precompiled"] = b.isPrecompiled
                out["kernels"] = b.manifest.kernelOrder.compactMap { kName -> [String: Any]? in
                    guard let k = b.manifest.kernels[kName] else { return nil }
                    var kd: [String: Any] = [
                        "name": kName,
                        "selector": k.selector,
                        "dims": k.dims,
                        "supportsGrad": k.hasGrad,
                        "hostSync": k.hostSync,
                        "inputs": k.inputs.map { encodeParam($0) },
                        "outputs": k.outputs.map { encodeParam($0) },
                    ]
                    if let gMeta = k.grad {
                        kd["grad"] = [
                            "cotInputs": gMeta.cotInputs.map { encodeParam($0) },
                            "gradOutputs": gMeta.gradOutputs.map { encodeParam($0) },
                        ]
                    }
                    if let r = k.render {
                        kd["render"] = [
                            "format": r.format,
                            "widthPath": r.widthPath,
                            "heightPath": r.heightPath,
                            "pixelDim": r.pixelDim,
                        ]
                    }
                    return kd
                }
                if !b.manifest.structs.isEmpty {
                    var structsOut: [String: Any] = [:]
                    for (sName, sMeta) in b.manifest.structs {
                        if let fields = sMeta.fields {
                            structsOut[sName] = fields.map { f in
                                ["name": f.name, "type": f.type]
                            }
                        } else if let elem = sMeta.elem, let len = sMeta.len {
                            structsOut[sName] = ["kind": sMeta.kind, "elem": elem, "len": len]
                        }
                    }
                    out["structs"] = structsOut
                }
            } else if let s = shaderLamps.shaderLamp(named: name) {
                out["loaded"] = true
                out["kind"] = "msl_shader"
                out["shader"] = s.toDictionary()
            } else {
                out["loaded"] = false
                if out["guide"] == nil {
                    out["note"] = "Bundle '\(name)' is not currently loaded and has no built-in guide. Call stage_info or describe_solver() with no arguments to see available bundles."
                }
            }
            return out
        }

        // Overview catalog
        let loadedList: [[String: Any]] = loadedLaminate.map { b in
            let g = guide(for: b.name)
            let gradKernels = b.manifest.kernelOrder.filter { b.manifest.kernels[$0]?.hasGrad == true }
            let renderKernels = b.manifest.kernelOrder.filter { b.manifest.kernels[$0]?.render != nil }
            var item: [String: Any] = [
                "bundle": b.name,
                "kind": "laminate",
                "kernels": b.manifest.kernelOrder,
                "gradKernels": gradKernels,
                "renderKernels": renderKernels,
                "hasGuide": g != nil,
            ]
            if let g {
                item["category"] = g.category
                item["summary"] = g.summary
            }
            return item
        } + loadedShaders.map { s in
            [
                "bundle": s.name,
                "kind": "msl_shader",
                "entry": s.manifest.entry,
                "hasGuide": false,
            ] as [String: Any]
        }

        return [
            "loadedCount": loadedList.count,
            "loaded": loadedList,
            "availableGuides": allGuides.map { g in
                [
                    "bundle": g.bundle,
                    "title": g.title,
                    "category": g.category,
                    "summary": g.summary,
                    "resourceUri": "studio://guides/\(g.bundle)",
                ]
            },
            "tip": "Call describe_solver(bundle='<name>') for full kernel signatures, struct fields, and workflow steps.",
        ]
    }

    private static func encodeParam(_ p: LamManifestParam) -> [String: Any] {
        var d: [String: Any] = [
            "key": p.jsKey,
            "name": p.name,
            "kind": p.kind,
            "type": p.type,
        ]
        if let dim = p.dimExpr, !dim.isEmpty { d["dimExpr"] = dim }
        if p.metalSize > 0 { d["elemBytes"] = p.metalSize }
        return d
    }

    // MARK: - MCP Resources

    public static let overviewMarkdown: String = """
    # Lam Studio — Agent Physics & CAD Quickstart

    Lam Studio provides native macOS Metal GPU compute, reverse-mode automatic differentiation (`@grad`),
    zero-copy 3D CAD & volumetric field viewers, live plots, and STL/PNG/MP4 export over MCP.

    ## Core Agent Workflows

    ### 1. Discover Bundled Solvers
    - Call `describe_solver()` to list all loaded `.lamp` physics plugins, `@grad` kernels, and `@render` kernels.
    - Call `describe_solver(bundle='<name>')` for exact kernel inputs, outputs, struct layouts, and recipes.

    ### 2. Fast GPU Optimization Loop (`@grad` + Native Adam)
    1. Allocate parameter buffer (`alloc_buffer` + `write_buffer`) and open a convergence plot (`open_view_plot`).
    2. Each iteration:
       - Call `run_grad(bundle=..., kernel=..., inputs=...)` to compute primal loss + exact GPU gradient buffer.
       - Call `step_optimizer(id='opt', param_buffer=..., grad_buffer=..., lr=..., min=..., max=...)` — updates parameters directly in GPU memory with zero JSON array round-tripping.
       - Append loss via `append_plot_points` and update progress via `set_progress`.
    3. Use `run_batch(calls=[...])` whenever running multi-step time evolution or parameter sweeps to pack GPU dispatches into a single Metal command buffer.

    ### 3. Live 3D CAD Preview & Binary STL Export
    - Run `hull_cad`, `prop_cad`, or `sdf_mesh_bake` to produce a `NT * 36`-byte GPU triangle buffer.
    - Call `open_view_mesh(id='cad', buffer=<tri_buf>)` for instant zero-copy 3D shaded preview.
    - Re-calling `open_view_mesh(id='cad', buffer=...)` updates geometry live in place while preserving the user's orbit camera.
    - Call `export_stl(buffer=<tri_buf>, path='out.stl')` to write a watertight binary STL.

    ### 4. Built-in 3D Field, Slice & Heightfield Viewer (`open_view_field`)
    - Visualize any `f32` or `f64` 2D/3D GPU buffer zero-copy — no custom MSL required:
      - `mode='slice2d'`: crisp 2D cross-section along X/Y/Z with auto-attached Slice slider.
      - `mode='orthoslice3d'`: interactive 3D tri-planar cutaway volume with X/Y/Z slice sliders.
      - `mode='heightfield3d'`: raymarched shaded 3D surface (ideal for Kelvin wakes, waves, and loss landscapes) with Height Scale slider.
    - Auto-computes `[min, max]` range and attaches a matching CoreText colorbar HUD when bounds are omitted.
    """

    public static func mcpResources() -> [[String: Any]] {
        var list: [[String: Any]] = [
            [
                "uri": "studio://guides/overview",
                "name": "Lam Studio Agent Quickstart",
                "description": "Core workflows for GPU physics, @grad optimization, 3D CAD/STL, and volumetric field viewing.",
                "mimeType": "text/markdown",
            ],
            [
                "uri": "studio://session/context",
                "name": "Live Session Context",
                "description": "Live GPU, loaded .lamp plugins, approved file roots, and opened files for this Lam Studio session.",
                "mimeType": "text/markdown",
            ],
        ]
        for g in allGuides {
            list.append([
                "uri": "studio://guides/\(g.bundle)",
                "name": "\(g.title) Guide",
                "description": g.summary,
                "mimeType": "text/markdown",
            ])
        }
        return list
    }

    public static func readStaticResource(uri: String) -> String? {
        if uri == "studio://guides/overview" {
            return overviewMarkdown
        }
        let prefix = "studio://guides/"
        if uri.hasPrefix(prefix) {
            let slug = String(uri.dropFirst(prefix.count))
            return guide(for: slug)?.toMarkdown()
        }
        return nil
    }

    // MARK: - MCP Prompts

    public static func mcpPrompts() -> [[String: Any]] {
        [
            [
                "name": "optimize-propeller",
                "description": "Optimize a marine propeller's radial pitch/camber distribution using prop_vlm_grad (@grad) + native Adam + live prop_cad 3D preview and STL export.",
                "arguments": [
                    ["name": "target_thrust_n", "description": "Target thrust in Newtons (default 5000).", "required": false],
                    ["name": "speed_ms", "description": "Advance speed in m/s (default 6.0).", "required": false],
                    ["name": "rpm", "description": "Shaft RPM (default 600).", "required": false],
                    ["name": "iterations", "description": "Adam optimization iterations (default 40).", "required": false],
                ],
            ],
            [
                "name": "optimize-hull-cad",
                "description": "Optimize a parametric B-spline ship hull (hull_cad + hullwave_grad / hydrostatics) with live 3D morphing, wavefield visualization, and STL export.",
                "arguments": [
                    ["name": "length_m", "description": "Hull waterline length in meters (default 12.0).", "required": false],
                    ["name": "speed_ms", "description": "Design cruise speed in m/s (default 5.0).", "required": false],
                    ["name": "iterations", "description": "Optimization iterations (default 30).", "required": false],
                ],
            ],
            [
                "name": "inspect-3d-field",
                "description": "Inspect a 2D or 3D GPU simulation buffer using open_view_field (slice2d / orthoslice3d / heightfield3d), buffer_stats, probes, and visual snapshot.",
                "arguments": [
                    ["name": "buffer_id", "description": "GPU buffer ID to visualize.", "required": true],
                    ["name": "dims", "description": "Grid dimensions as 'nx,ny' or 'nx,ny,nz'.", "required": true],
                    ["name": "mode", "description": "View mode: slice2d, orthoslice3d, or heightfield3d (default orthoslice3d).", "required": false],
                ],
            ],
            [
                "name": "stl-to-seakeeping",
                "description": "Load a 3D hull STL, inspect it in 3D, run hydrostatics & seakeeping RAO sweep via run_batch, and plot heave/pitch transfer functions.",
                "arguments": [
                    ["name": "stl_path", "description": "Path to input hull .stl file.", "required": true],
                    ["name": "speed_ms", "description": "Forward speed in m/s (default 4.0).", "required": false],
                ],
            ],
        ]
    }

    public static func renderPrompt(name: String, arguments args: [String: Any]) -> (description: String, text: String)? {
        func strArg(_ k: String, default def: String) -> String {
            if let s = args[k] as? String, !s.isEmpty { return s }
            if let n = args[k] as? NSNumber { return n.stringValue }
            return def
        }
        switch name {
        case "optimize-propeller":
            let thrust = strArg("target_thrust_n", default: "5000")
            let speed = strArg("speed_ms", default: "6.0")
            let rpm = strArg("rpm", default: "600")
            let iters = strArg("iterations", default: "40")
            return (
                "Differentiable propeller optimization with prop_vlm_grad + prop_cad",
                """
                Optimize a marine propeller in Lam Studio for target thrust \(thrust) N at \(speed) m/s and \(rpm) RPM over \(iters) Adam steps:
                1. Call `describe_solver(bundle='prop_vlm_grad')` and `describe_solver(bundle='prop_cad')` to inspect exact parameter & buffer signatures.
                2. Allocate radial design variable buffers (`alloc_buffer` + `write_buffer`) and open a live convergence plot (`open_view_plot`).
                3. Track progress via `set_progress(id='prop_opt', ...)`.
                4. Run \(iters) iterations of `run_grad(bundle='prop_vlm_grad', ...)` followed by `step_optimizer(id='prop', method='adam', ...)` with physically realistic pitch/chord bounds.
                5. Periodically regenerate the 3D propeller mesh with `prop_cad` and update `open_view_mesh(id='prop_3d', buffer=...)` in place.
                6. Take a final `snapshot` of both the 3D propeller and convergence plot, and export the optimized geometry with `export_stl`.
                """
            )

        case "optimize-hull-cad":
            let len = strArg("length_m", default: "12.0")
            let speed = strArg("speed_ms", default: "5.0")
            let iters = strArg("iterations", default: "30")
            return (
                "Parametric B-spline hull optimization with hull_cad + hullwave_grad",
                """
                Optimize a \(len) m hull form for minimum wave resistance at \(speed) m/s over \(iters) iterations:
                1. Inspect `describe_solver(bundle='hull_cad')`, `describe_solver(bundle='hullwave_grad')`, and `describe_solver(bundle='hydrostatics')`.
                2. Build the baseline hull mesh with `hull_cad` and preview it via `open_view_mesh(id='hull_3d', buffer=...)`.
                3. Open a live drag/displacement plot with `open_view_plot`.
                4. Run \(iters) iterations of `run_grad` + `step_optimizer(id='hull', ...)` while preserving displacement constraints and updating `hull_3d` in place.
                5. Visualize the final Kelvin wake with `open_view_field(mode='heightfield3d', colormap='coolwarm')`, capture snapshots, and export the final hull via `export_stl`.
                """
            )

        case "inspect-3d-field":
            let buf = strArg("buffer_id", default: "<buffer_id>")
            let dims = strArg("dims", default: "64,64,64")
            let mode = strArg("mode", default: "orthoslice3d")
            return (
                "Inspect GPU 2D/3D field buffer with open_view_field",
                """
                Inspect GPU buffer `\(buf)` (dims: [\(dims)]) in Lam Studio:
                1. Call `buffer_stats(id='\(buf)')` to inspect dtype, min, max, mean, std, and NaN/Inf counts.
                2. Open a built-in GPU field view via `open_view_field(buffer='\(buf)', dims=[\(dims)], mode='\(mode)')`.
                3. Call `snapshot` to visually inspect the rendered field, drop diagnostic probes with `add_probe` if interesting features appear, and summarize the spatial structure.
                """
            )

        case "stl-to-seakeeping":
            let stl = strArg("stl_path", default: "<hull.stl>")
            let speed = strArg("speed_ms", default: "4.0")
            return (
                "STL hull inspection, hydrostatics, and seakeeping RAO sweep",
                """
                Analyze the hull geometry at `\(stl)` at forward speed \(speed) m/s:
                1. Open the mesh in 3D via `open_view_mesh(id='hull_stl', path='\(stl)')` and inspect bounds/triangles.
                2. Inspect `describe_solver(bundle='hydrostatics')` and `describe_solver(bundle='seakeeping')`.
                3. Run hydrostatic equilibrium and a wave-frequency sweep using `run_batch`.
                4. Plot heave and pitch RAOs vs wave period via `open_view_plot`, tile the windows (`tile_views`), and take snapshots to report stability and seakeeping behavior.
                """
            )

        default:
            return nil
        }
    }
}
