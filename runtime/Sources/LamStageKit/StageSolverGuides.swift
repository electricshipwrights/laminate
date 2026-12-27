import Foundation
import LamCore

/// Live bundle introspection (`describe_solver`), MCP Resources (`studio://guides/*`), and MCP Prompt templates for
/// Lam Studio agents.
///
/// A plugin's guide comes from the `guide.md` it ships (`StagePluginGuide`). The `allGuides` table below is the
/// fallback for plugins that ship none, and is not where new documentation belongs.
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
                "source": "builtin",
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

    public enum PromptRenderResult: Sendable {
        case ok(description: String, text: String)
        case unknownPrompt(String)
        case missingArguments(prompt: String, missing: [String])
    }

    /// Built-in fallback guides, used only for a bundle whose loaded plugin ships no `guide.md` (plugins built before
    /// guides shipped with them) or that is not loaded. Do not add documentation here: write `<name>.guide.md`
    /// beside the plugin's `.lay`, so it is checked against the kernels and ships inside the `.lamp`.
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
                "Bake the closed hull triangle buffer into a sparse two-level SDF brick via `sdf_mesh_bake` to feed `hullwave*`, `seakeeping`, `les`, `urans`, or `sdf_raymarch`.",
                "Export watertight binary STL directly from GPU memory via `export_stl(buffer=<tri_buf>, path='hull.stl')`.",
            ],
            keyTips: [
                "Reusing `id='hull_3d'` in `open_view_mesh` preserves the user's orbit camera and auto-disposes replaced auto-normals.",
                "Combine with `hydrostatics` or `sdf_mesh_bake` + `hullwave_grad` to evaluate displacement, trim, and wave drag alongside geometry updates.",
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
            summary: "Constructs multi-blade marine propeller geometry (hub + lofted hydrofoil blades with radial pitch, chord, rake, skew, and camber distributions) into GPU triangle buffers (`PropTriF32`, `NT * 36` bytes).",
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
            title: "GPU Triangle-Mesh to Two-Level SDF Brick Baker",
            category: "CAD & Geometry",
            summary: "Bakes arbitrary closed, outward-oriented triangle meshes (`MeshTri[F32]`, `NT * 36` bytes) directly into exact signed distance fields and sparse format-v2 two-level SDF bricks on GPU (`sdf_mesh_eval_f32`, `sdf_mesh_union_f32`, `sdf_brick_pad_linear_f32`, `sdf_brick_pack_pool_f32`).",
            workflow: [
                "Load an `.stl`/`.obj` with `open_view_mesh` (which uploads vertex positions to a GPU buffer) or generate triangles via `hull_cad` / `prop_cad`.",
                "Evaluate exact Ericson point-triangle distance + Van Oosterom–Strackee solid-angle winding via `sdf_mesh_eval_f32` (and combine multi-solid bodies with `sdf_mesh_union_f32`).",
                "Pad (`sdf_brick_pad_linear_f32`) and pack (`sdf_brick_pack_pool_f32`) into a sparse format-v2 two-level SDF brick (`pool`, `blocks`, `coarse`).",
                "Feed the resulting SDF brick directly into `sdf_raymarch`, `hullwave*`, `seakeeping`, `les`, or `urans`.",
            ],
            keyTips: [
                "Input triangles must be closed and outward-oriented (`(b - a) x (c - a)` pointing outward); winding > `2*pi` marks interior (`phi < 0`).",
                "Inspect the intermediate dense 3D SDF grid directly with `open_view_field(mode='orthoslice3d', colormap='coolwarm')`.",
            ],
            suggestedViews: [
                "`open_view_field(mode='orthoslice3d', colormap='coolwarm')` for 3D SDF level sets",
                "`open_view_kernel(bundle='sdf_raymarch', ...)` for raymarched brick inspection",
            ]
        ),

        // Adjoint Optimization (@grad)
        Guide(
            bundle: "prop_vlm_grad",
            title: "Differentiable Propeller Vortex Lattice (@grad)",
            category: "Adjoint Optimization (@grad)",
            summary: "Reverse-mode differentiable vortex-lattice propeller solver computing thrust, torque, open-water efficiency, and exact gradients w.r.t. radial blade pitch, camber, chord, rake, and skew.",
            workflow: [
                "Inspect exact `inputs`, `grad.cotInputs`, and `grad.gradOutputs` keys with `describe_solver(bundle='prop_vlm_grad')`.",
                "Allocate initial radial design parameter buffers (`alloc_buffer` + `write_buffer`).",
                "Loop: call `run_grad(bundle='prop_vlm_grad', kernel=..., inputs=..., cotangents=..., grad_out=...)` to obtain primal objective + exact GPU gradient buffer.",
                "Update parameters directly on GPU with `step_optimizer(id='prop', param_buffer=..., grad_buffer=..., lr=..., min=..., max=...)` — zero JSON round-trips.",
                "Stream loss & efficiency per step into `open_view_plot` / `append_plot_points` and refresh a live `prop_cad` 3D mesh view.",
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
            title: "Differentiable 0-DOF Cut-Cell Wave Drag (@grad)",
            category: "Adjoint Optimization (@grad)",
            summary: "End-to-end reverse-mode `@grad` differentiable cut-cell steady nonlinear wave drag solver consuming two-level SDF bricks (`P, S, C`) with SPD `Solver.pcg`, safeguarded Anderson(m=8) primal equilibrium, and factored BiCGSTAB IFT adjoints (`hw_grad_laplace_drag_f64`, `hw_grad_steady_wave_drag_f64`).",
            workflow: [
                "Load a two-level SDF brick (`load_sdf_brick`) or bake one from `hull_cad` via `sdf_mesh_bake`.",
                "Inspect exact brick (`P, S, C`) and grid inputs with `describe_solver(bundle='hullwave_grad')`.",
                "Call `run_grad(bundle='hullwave_grad', kernel='hw_grad_steady_wave_drag_f64', inputs=...)` to obtain primal wave drag and exact sensitivities w.r.t. SDF brick / shape parameters.",
                "Drive updates with `step_optimizer(id='hullwave', param_buffer=..., grad_buffer=..., lr=..., grad_clip=..., min=..., max=...)`.",
            ],
            keyTips: [
                "Update progress bar via `set_progress(id='opt', progress=iter/total)` so the user sees live progress in the Hub.",
                "Use `grad_clip` in `step_optimizer` if early iterations exhibit steep waterline sensitivities.",
            ],
            suggestedViews: [
                "`open_view_field(mode='heightfield3d', colormap='coolwarm')` for free-surface wave elevation",
                "`open_view_plot` for wave drag vs iteration",
            ]
        ),
        Guide(
            bundle: "hullwave_grad_2dof",
            title: "Differentiable 2-DOF Sinkage & Trim Cut-Cell Wave Drag (@grad)",
            category: "Adjoint Optimization (@grad)",
            summary: "End-to-end reverse-mode `@grad` cut-cell steady wave drag solver coupled with free 2-DOF dynamic sinkage and trim equilibrium over two-level SDF bricks (`hw_grad_steady_2dof_wave_drag_f64`).",
            workflow: [
                "Load or bake a two-level SDF brick (`load_sdf_brick` or `sdf_mesh_bake`).",
                "Inspect inputs with `describe_solver(bundle='hullwave_grad_2dof')`.",
                "Evaluate primal resistance + coupled sinkage/trim equilibrium and exact IFT adjoints via `run_grad`.",
                "Optimize hull design variables using `step_optimizer` with box constraints.",
            ],
            keyTips: [
                "Use `hullwave_grad` (fixed 0-DOF) for fast initial exploration, then switch to `hullwave_grad_2dof` when dynamic sinkage & trim matter (Fn > 0.3).",
            ],
            suggestedViews: [
                "`open_view_field(mode='heightfield3d', colormap='coolwarm')` for wave elevation",
                "`open_view_plot` for drag, sinkage, and trim history",
            ]
        ),
        Guide(
            bundle: "hullwave_vlm_grad",
            title: "Differentiable 3D Hydrofoil VLM (@grad)",
            category: "Adjoint Optimization (@grad)",
            summary: "Standalone reverse-mode differentiable steady 3D vortex-lattice method (`@grad` VLM) for hydrofoil planform, twist, camber, sweep, and dihedral optimization via Biot-Savart horseshoe AIC + `Solver.luSolve` IFT adjoint (`hw_vlm_grad_steady_forces_f64`, `hw_vlm_grad_multifoil_f64`).",
            workflow: [
                "Inspect spanwise station inputs `(yStat, chord, twist, camber, sweep, dihedral)` via `describe_solver(bundle='hullwave_vlm_grad')`.",
                "Allocate `f64` spanwise design buffers and run `run_grad` with `cotangents` weighting lift, induced drag (`dragI`), root bending moment (`mRoot`), and pitch moment (`pitchM`).",
                "Step station buffers directly on GPU with `step_optimizer` and box bounds; track `L/Di` and `mRoot` in `open_view_plot`.",
            ],
            keyTips: [
                "Supports optional free-surface or rigid-lid image plane via `imageMode in {-1, 0, +1}`.",
                "Coordinate convention: `+x` forward/bow, `+y` port, `+z` up; positive twist pitches leading edge up.",
            ],
            suggestedViews: [
                "`open_view_plot` for spanwise twist/chord/circulation distributions and convergence",
            ]
        ),
        Guide(
            bundle: "kochin_ad",
            title: "Differentiable Michell/Kochin Thin-Ship Wave Drag (@grad)",
            category: "Adjoint Optimization (@grad)",
            summary: "Ultra-fast differentiable thin-ship Kochin function wave resistance solver for rapid preliminary hull-form optimization.",
            workflow: [
                "Inspect signatures via `describe_solver(bundle='kochin_ad')`.",
                "Run `run_grad(bundle='kochin_ad', ...)` to compute Michell wave drag and offset sensitivities in milliseconds.",
                "Step hull offsets with `step_optimizer` and plot resistance vs Froude number.",
            ],
            keyTips: [
                "Ideal for slender hulls (L/B > 6) and rapid Froude-number sweeps using `run_batch`.",
            ],
            suggestedViews: [
                "`open_view_plot` for Cw vs Froude number",
            ]
        ),

        // Hydrodynamics, Potential Flow & Wave Resistance
        Guide(
            bundle: "hydrostatics",
            title: "Hull Hydrostatics & Stability",
            category: "Hydrodynamics & Potential Flow",
            summary: "Computes displaced volume, center of buoyancy (LCB/VCB), waterplane area, metacentric heights (BM/GM), and GZ righting-arm stability curves.",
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
            category: "Hydrodynamics & Potential Flow",
            summary: "Fast thin-ship integral wave resistance solver over Froude numbers.",
            workflow: [
                "Prepare hull offset table and sweep speeds using `run_batch(calls=[...])`.",
                "Plot wave resistance coefficient Cw vs Froude number with `open_view_plot`.",
            ],
            keyTips: [
                "Use `kochin_ad` when you want `@grad` sensitivities w.r.t. hull offsets.",
            ],
            suggestedViews: [
                "`open_view_plot` for wave resistance vs speed",
            ]
        ),
        Guide(
            bundle: "froude",
            title: "4-Image Froude-Blended Panel Potential & Jacobian",
            category: "Hydrodynamics & Potential Flow",
            summary: "Computes 4-image Froude-blended Katz-Plotkin/Morino quad-panel & wake-strip potentials and shared-tape `@grad` Jacobians (`bodyDual3`, `wakeDual3`) for panel-method hydrodynamic assembly.",
            workflow: [
                "Inspect panel/wake geometry structs (`PanelGeom`, `WakeStrip`, `BodyImageFlags`) via `describe_solver(bundle='froude')`.",
                "Assemble body and wake influence / Jacobian `Buf2D` matrices on GPU via `run_kernel` or `run_batch`.",
                "Visualize dense influence matrices directly with `open_view_field(mode='slice2d', colormap='coolwarm')`.",
            ],
            keyTips: [
                "Composes single-image `@grad` derivatives across mirror images (`ySym`, `hasZ`) for zero-copy dual assembly.",
            ],
            suggestedViews: [
                "`open_view_field(mode='slice2d', colormap='coolwarm')` for panel AIC/Jacobian heatmaps",
            ]
        ),
        Guide(
            bundle: "rankine",
            title: "3D Rankine Panel Free-Surface Solver",
            category: "Hydrodynamics & Potential Flow",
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
            title: "HullWave 3D Sigma-Grid Cut-Cell & Ghost-Row Laplace Solver",
            category: "Hydrodynamics & Potential Flow",
            summary: "Core Milestone 1 3D sigma-transformed potential-flow Laplace solver around a hull SDF brick (`hw1_cutcell_*` SPD PCG + 5-level GMG V-cycle, and `hw2_ghost_*` BiCGSTAB + GMG).",
            workflow: [
                "Load a two-level SDF brick (`load_sdf_brick` or `sdf_mesh_bake`).",
                "Assemble cut-cell operators (`hw1_cutcell_assemble_*`), coarsen GMG levels (`hw_mg_coarsen_*`), and solve (`hw1_cutcell_solve_*`) via `run_batch`.",
                "Inspect the 3D velocity potential `phi` with `open_view_field(mode='orthoslice3d', colormap='coolwarm')`.",
            ],
            keyTips: [
                "Shares zero-copy `HwCutCellData` binary layout with `hullwave_rk4`, `hullwave_coupled`, `hullwave_steady`, `hullwave_surface`, and `hullwave_vlm`.",
            ],
            suggestedViews: [
                "`open_view_field(mode='orthoslice3d', colormap='coolwarm')` for 3D potential field",
            ]
        ),
        Guide(
            bundle: "hullwave_rk4",
            title: "HullWave Zakharov Free-Surface RK4 & Bernoulli Forces",
            category: "Hydrodynamics & Potential Flow",
            summary: "Milestone 2 GPU-resident Zakharov free-surface RK4 time stepper, 2D harmonic waterplane fill (`hw_fs_waterplane_fill_*`), cut-cell RHS builder (`hw1_cutcell_rhs_*`), free-surface RHS (`hw_fs_rhs_*`), and Bernoulli force integration (`hw1_cutcell_forces_*`).",
            workflow: [
                "Pair zero-copy with `hullwave` (`hw1_cutcell_assemble_*`, `hw1_cutcell_solve_*`) inside `run_batch` for multi-stage RK4 time stepping.",
                "Open a live free-surface view with `open_view_field(id='wake', buffer=<eta>, dims=[nx, ny], mode='heightfield3d', colormap='ocean')` before stepping.",
                "Plot integrated drag/lift forces vs time in `open_view_plot`.",
            ],
            keyTips: [
                "Batch all 4 RK4 stages per timestep into one `run_batch` call to minimize MCP overhead.",
            ],
            suggestedViews: [
                "`open_view_field(mode='heightfield3d', colormap='ocean')` for live evolving wavefield",
            ]
        ),
        Guide(
            bundle: "hullwave_coupled",
            title: "HullWave 6-DOF Coupled Acceleration Potential & Added Mass",
            category: "Hydrodynamics & Potential Flow",
            summary: "Milestone 3 cut-cell 6-DOF rigid-body acceleration potential (`psi_0`, `psi_1..psi_6`), implicit 6×6 added-mass columns (`hw1_cutcell_modal_wrench_*`), and incident Airy wave fade-in (`hw1_cutcell_wave_rhs_*`).",
            workflow: [
                "Pair zero-copy with `hullwave` and `hullwave_rk4` to assemble modal RHS (`hw1_cutcell_modal_rhs_*`), solve `psi_j`, and integrate added-mass columns (`hw1_cutcell_modal_wrench_*`).",
                "Assemble `psi_0` RHS (`hw1_cutcell_psi0_rhs_*`) for coupled 6-DOF unsteady pressure forces.",
            ],
            keyTips: [
                "Uses the exact same `HwCutCellData` buffer layout as `hullwave` — zero copies between bundles.",
            ],
            suggestedViews: [
                "`open_view_plot` for 6-DOF motion time histories (heave, pitch, roll)",
            ]
        ),
        Guide(
            bundle: "hullwave_steady",
            title: "HullWave Direct Steady Nonlinear Wave Drag Preconditioner",
            category: "Hydrodynamics & Potential Flow",
            summary: "Milestone 4 flat-tank Kelvin DtN preconditioner (`hw_kelvin_precond_apply_*`), area-weighted steady residual (`hw_steady_residual_*`), and mask-reusing waterplane fill (`hw_wp_fill_from_mask_*`) for fast preconditioned Anderson/JFNK steady equilibrium.",
            workflow: [
                "Combine with `hullwave` and `hullwave_rk4` to drive the steady Zakharov + cut-cell residual to convergence in ~15–30 solves (20–50× faster than time stepping).",
                "Plot steady residual norm vs iteration in `open_view_plot(log_y=true)`.",
            ],
            keyTips: [
                "Inspect converged steady Kelvin wake elevation directly with `open_view_field(mode='heightfield3d')`.",
            ],
            suggestedViews: [
                "`open_view_plot(log_y=true)` for nonlinear residual convergence",
                "`open_view_field(mode='heightfield3d', colormap='coolwarm')` for converged Kelvin wake",
            ]
        ),
        Guide(
            bundle: "hullwave_surface",
            title: "HullWave Waterline-Clipped Surface Quadrature & Degree-3 Harmonic WLS",
            category: "Hydrodynamics & Potential Flow",
            summary: "Milestone 6 branchless Sutherland-Hodgman waterline triangle clipping (`hw_surf_clip_*`), 3-pt Gauss hydrostatics (`hw_surf_hydrostatics_*`), and 7×7×7 normal-frame degree-3 harmonic WLS evaluation (`hw_wls_eval_*`, `hw_surf_forces_*`, `hw_surf_modal_wrench_*`).",
            workflow: [
                "Clip body-frame triangles against `z = eta(x, y)` via `hw_surf_clip_*` and compute machine-precision hydrostatics via `hw_surf_hydrostatics_*`.",
                "Evaluate 2nd-order harmonic WLS surface velocity/pressure (`hw_wls_eval_*`, `hw_surf_forces_*`) on Metal GPU.",
            ],
            keyTips: [
                "Preview the wetted clipped triangle buffer directly in 3D via `open_view_mesh(buffer=...)`.",
            ],
            suggestedViews: [
                "`open_view_mesh(buffer=...)` for waterline-clipped wetted surface triangles",
            ]
        ),
        Guide(
            bundle: "hullwave_vlm",
            title: "HullWave Potential-Split Lifting Foil VLM & Frozen Wake",
            category: "Hydrodynamics & Potential Flow",
            summary: "Milestone 7 potential-split vortex-lattice method (`phi = phi_r + phi_v`) and O(1)-memory circular-buffer frozen wake for submerged lifting hydrofoils coupled two-way with `hullwave` (`hw_vlm_solve_gamma_*`, `hw_vlm_forces_*`, `hw_vlm_cutcell_rhs_*`, `hw_vlm_wake_step_*`).",
            workflow: [
                "Transform foil panels (`hw_vlm_transform_*`), solve circulation (`hw_vlm_solve_gamma_*`), compute Kutta-Joukowski + added-mass wrench (`hw_vlm_forces_*`), and couple Neumann hull RHS (`hw_vlm_cutcell_rhs_*`).",
                "Advance the circular wake buffer each step via `hw_vlm_wake_step_*`.",
            ],
            keyTips: [
                "Use `hullwave_vlm_grad` when optimizing standalone 3D hydrofoil geometry with `@grad`.",
            ],
            suggestedViews: [
                "`open_view_plot` for lift, induced drag, and circulation polars",
            ]
        ),

        // 2-Phase & Viscous CFD (VOF + D3Q19 LBM)
        Guide(
            bundle: "seakeeping",
            title: "3D 6-DOF Cut-Cell Two-Phase VOF Seakeeping CFD",
            category: "2-Phase & Viscous CFD",
            summary: "Time-domain 3D 6-DOF cut-cell two-phase air/water VOF CFD seakeeping pipeline (`sk0`..`sk6`, `sk_evolve_two_level_6dof_*`) with regular Stokes and 32-component irregular directional seas over two-level SDF hull bricks.",
            workflow: [
                "Bake or load a two-level hull SDF brick (`sdf_mesh_bake` or `load_sdf_brick`).",
                "Inspect fluid state and wave-maker structs (`SkCutFluidState`, `SkCutWave`, `SkCutSeaComp`) via `describe_solver(bundle='seakeeping')`.",
                "Open a live 3D VOF viewer (`open_view_field(id='sk_vof', buffer=<alpha>, dims=[nx, ny, nz], mode='orthoslice3d', min=0, max=1, colormap='ocean')`) and step with `run_batch`.",
                "Track 6-DOF heave/pitch/roll motion and hydrodynamic wrenches in `open_view_plot`.",
            ],
            keyTips: [
                "Both `f32` and `f64` fluid state buffers render zero-copy in `open_view_field`.",
                "Use `set_progress` during long wave-encounter runs so the user sees live simulation progress in the Hub.",
            ],
            suggestedViews: [
                "`open_view_field(mode='orthoslice3d', min=0, max=1, colormap='ocean')` for 3D VOF air/water interface",
                "`open_view_plot` for 6-DOF pose/velocity time histories",
            ]
        ),
        Guide(
            bundle: "interfoam",
            title: "2-Phase VOF Navier-Stokes CFD (InterFoam-style)",
            category: "2-Phase & Viscous CFD",
            summary: "3D incompressible two-phase air/water Volume-of-Fluid (VOF) Navier-Stokes solver with projection pressure coupling and immersed-boundary body forces.",
            workflow: [
                "Inspect field buffers (`alpha`, `u`, `v`, `w`, `p`) via `describe_solver(bundle='interfoam')`.",
                "Allocate 3D `f32`/`f64` field buffers once via `alloc_buffer` and initialize water level / SDF mask.",
                "Open a live 3D slice viewer BEFORE stepping: `open_view_field(id='vof', buffer=<alpha>, dims=[nx, ny, nz], mode='orthoslice3d', min=0, max=1, colormap='ocean')`.",
                "Advance multiple timesteps per round-trip via `run_batch` (reusing buffers in `out`) — the open `open_view_field` window updates live automatically.",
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
                "Allocate 3D `alpha` + velocity buffers and open `open_view_field(mode='orthoslice3d', min=0, max=1, colormap='ocean')`.",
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
                "`open_view_field(mode='heightfield3d', colormap='ocean')`",
            ]
        ),
        Guide(
            bundle: "les",
            title: "D3Q19 Lattice-Boltzmann LES Turbulence Solver",
            category: "2-Phase & Viscous CFD",
            summary: "3D D3Q19 Hybrid-Recursive-Regularized Lattice-Boltzmann (LBM) LES solver (`les1`..`les5`) with Vreman/WALE subgrid eddy viscosity and two-level SDF-brick Bouzidi curved-wall bounce-back (`les0_sdf_*`, `les4_sdf_*`, `les5_sdf_*`).",
            workflow: [
                "Load or bake a two-level SDF brick (`load_sdf_brick` / `sdf_mesh_bake`) for curved Bouzidi walls.",
                "Inspect D3Q19 state & collision kernels with `describe_solver(bundle='les')` and batch LBM collide+stream steps via `run_batch`.",
                "Inspect 3D wake velocity magnitude or vorticity live with `open_view_field(mode='orthoslice3d', colormap='turbo')`.",
            ],
            keyTips: [
                "Keep lattice Mach number `Ma < 0.15` for weakly-compressible accuracy.",
            ],
            suggestedViews: [
                "`open_view_field(mode='orthoslice3d', colormap='turbo')` for 3D turbulent wakes",
            ]
        ),
        Guide(
            bundle: "urans",
            title: "D3Q19 Lattice-Boltzmann Spalart-Allmaras URANS Solver",
            category: "2-Phase & Viscous CFD",
            summary: "3D D3Q19 Regularized Lattice-Boltzmann (RLBM) unsteady RANS solver (`u1`..`u6`) with Spalart-Allmaras (SA-1992) eddy-viscosity transport and SDF-brick Bouzidi curved-wall boundaries (`u0_sdf_*`, `u4_sdf_*`, `u5_sdf_*`).",
            workflow: [
                "Load or bake a two-level SDF brick (`load_sdf_brick` / `sdf_mesh_bake`).",
                "Inspect `u1`..`u6` kernels via `describe_solver(bundle='urans')`, batch steps with `run_batch`, and monitor forces/residuals in `open_view_plot`.",
            ],
            keyTips: [
                "Visualize `nuTilde` eddy viscosity and velocity slices live with `open_view_field(mode='slice2d', colormap='viridis')`.",
            ],
            suggestedViews: [
                "`open_view_field(mode='slice2d', colormap='viridis')` for boundary-layer & eddy-viscosity slices",
            ]
        ),

        // SDF & Rendering
        Guide(
            bundle: "sdf_raymarch",
            title: "Two-Level Brick SDF Raymarcher (@render)",
            category: "SDF & Rendering",
            summary: "Hardware-accelerated GPU raymarcher for laminate-physics format-v2 sparse two-level SDF bricks with interactive orbit camera and progressive SSAA.",
            workflow: [
                "Load a baked brick with `load_sdf_brick(base_path=...)` (or bake one from a mesh with `sdf_mesh_bake`) to get `pool`, `blocks`, `coarse` buffer IDs and geometry metadata.",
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

    /// Guides shipped by the loaded plugins themselves, sorted by bundle name.
    public static func pluginGuides(loader: LamPluginLoader) -> [StagePluginGuide] {
        loader.allBundles()
            .sorted { $0.name < $1.name }
            .compactMap { StagePluginGuide.load(bundle: $0.name, pluginDirectory: $0.sourceDirectory) }
    }

    // MARK: - Live `describe_solver` Introspection

    /// - Parameters:
    ///   - filter: Bundle to describe; nil or empty returns the catalog of loaded plugins.
    ///   - kernelFilter: A plugin that ships a guide is described by that guide and a one-line signature per
    ///     kernel, which keeps the answer readable in one tool result even for the largest solvers. With a kernel
    ///     name (or `*` for every kernel) the answer is the full typed signature, gradient outputs and the struct
    ///     layouts those kernels use, and leaves out the guide body (the agent has already read it). A plugin
    ///     without its own guide is always described in full, as it was before plugins shipped guides.
    public static func describe(
        bundle filter: String?,
        kernel kernelFilter: String? = nil,
        loader: LamPluginLoader,
        shaderLamps: StageShaderLampRegistry
    ) -> [String: Any] {
        let loadedLaminate = loader.allBundles().sorted { $0.name < $1.name }
        let loadedShaders = shaderLamps.allShaderLamps().sorted { $0.name < $1.name }

        if let name = filter?.trimmingCharacters(in: .whitespacesAndNewlines), !name.isEmpty {
            var out: [String: Any] = ["bundle": name]
            let wantedKernel = kernelFilter?.trimmingCharacters(in: .whitespacesAndNewlines)
            let oneKernel = wantedKernel.flatMap { $0.isEmpty ? nil : $0 }
            let loadedBundle = loader.bundle(named: name)
            var shipsGuide = false
            if let b = loadedBundle, let pg = StagePluginGuide.load(bundle: b.name, pluginDirectory: b.sourceDirectory) {
                // The plugin's own guide describes the kernels that are actually loaded, so it replaces the built-in one.
                shipsGuide = true
                var g = pg.toSummaryDictionary()
                if oneKernel == nil { g["markdown"] = pg.markdown }
                out["guide"] = g
            } else if let g = guide(for: name) {
                out["guide"] = g.toDictionary()
            } else if loadedBundle != nil {
                out["guideNote"] = "This plugin ships no guide.md. Work from the kernel signatures below and the plugin's `.lay` source, and verify conventions on a small case before relying on them."
            }
            if let b = loadedBundle {
                out["loaded"] = true
                out["kind"] = "laminate"
                out["pluginDir"] = b.sourceDirectory
                out["precompiled"] = b.isPrecompiled
                var kernelNames = b.manifest.kernelOrder
                if let wanted = oneKernel, wanted != "*" {
                    kernelNames = kernelNames.filter { $0 == wanted || b.manifest.kernels[$0]?.selector == wanted }
                    if kernelNames.isEmpty {
                        out["kernelNote"] = "Bundle '\(name)' has no kernel '\(wanted)'. Its kernels: "
                            + b.manifest.kernelOrder.compactMap { b.manifest.kernels[$0]?.selector }.joined(separator: ", ")
                    }
                }
                guard oneKernel != nil || !shipsGuide else {
                    // Guide plus summary: one readable line per kernel. Full detail is one `kernel=` call away.
                    out["kernels"] = kernelNames.compactMap { kName -> [String: Any]? in
                        guard let k = b.manifest.kernels[kName] else { return nil }
                        var kd: [String: Any] = [
                            "selector": k.selector,
                            "signature": signatureLine(k),
                            "supportsGrad": k.hasGrad,
                        ]
                        if k.render != nil { kd["render"] = true }
                        return kd
                    }
                    out["signatureNote"] = "Each `signature` lists parameters as name: type. `Buf[T, N]` parameters take a buffer ID; every other parameter takes inline JSON. Call describe_solver(bundle='\(name)', kernel='<selector>') for a kernel's full typed signature, its gradient outputs, and the struct layouts (field names, byte offsets) of the types it uses; kernel='*' returns that for every kernel."
                    return out
                }
                var usedTypes: Set<String> = []
                out["kernels"] = kernelNames.compactMap { kName -> [String: Any]? in
                    guard let k = b.manifest.kernels[kName] else { return nil }
                    for p in k.inputs + k.outputs { usedTypes.insert(p.type) }
                    if let gMeta = k.grad {
                        for p in gMeta.primalOutputs + gMeta.cotInputs + gMeta.gradOutputs { usedTypes.insert(p.type) }
                    }
                    var kd: [String: Any] = [
                        "name": kName,
                        "selector": k.selector,
                        "signature": signatureLine(k),
                        "dims": k.dims,
                        "supportsGrad": k.hasGrad,
                        "hostSync": k.hostSync,
                        "inputs": k.inputs.map { encodeParam($0) },
                        "outputs": k.outputs.map { encodeParam($0) },
                    ]
                    if let gMeta = k.grad {
                        kd["grad"] = [
                            "primalOutputs": gMeta.primalOutputs.map { encodeParam($0) },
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
                    // With a kernel filter, only the types those kernels reach (through fields and array elements).
                    var wantedTypes: Set<String>? = nil
                    if oneKernel != nil {
                        var reach: Set<String> = []
                        var frontier = Array(usedTypes)
                        while let t = frontier.popLast() {
                            guard let meta = b.manifest.structs[t], reach.insert(t).inserted else { continue }
                            frontier.append(contentsOf: (meta.fields ?? []).map(\.type))
                            if let elem = meta.elem { frontier.append(elem) }
                        }
                        wantedTypes = reach
                    }
                    var structsOut: [String: Any] = [:]
                    for (sName, sMeta) in b.manifest.structs {
                        if let wantedTypes, !wantedTypes.contains(sName) { continue }
                        // `bytes` and `offset` are the Metal buffer layout: what a flat buffer of this type must match.
                        if let fields = sMeta.fields {
                            structsOut[sName] = [
                                "kind": sMeta.kind,
                                "bytes": sMeta.metalSize,
                                "fields": fields.map { f in
                                    ["name": f.name, "type": f.type, "offset": f.metalOffset] as [String: Any]
                                },
                            ]
                        } else if let elem = sMeta.elem, let len = sMeta.len {
                            structsOut[sName] = ["kind": sMeta.kind, "bytes": sMeta.metalSize, "elem": elem, "len": len]
                        }
                    }
                    // Narrowed to kernels that use no struct types, there is nothing to list.
                    if oneKernel == nil || !structsOut.isEmpty { out["structs"] = structsOut }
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
        let shipped = pluginGuides(loader: loader)
        let shippedByBundle = Dictionary(shipped.map { ($0.bundle, $0) }, uniquingKeysWith: { a, _ in a })
        let loadedList: [[String: Any]] = loadedLaminate.map { b in
            let g = guide(for: b.name)
            let pg = shippedByBundle[b.name]
            let gradKernels = b.manifest.kernelOrder.filter { b.manifest.kernels[$0]?.hasGrad == true }
            let renderKernels = b.manifest.kernelOrder.filter { b.manifest.kernels[$0]?.render != nil }
            var item: [String: Any] = [
                "bundle": b.name,
                "kind": "laminate",
                "kernels": b.manifest.kernelOrder,
                "gradKernels": gradKernels,
                "renderKernels": renderKernels,
                "hasGuide": pg != nil || g != nil,
            ]
            if let pg {
                item["guideSource"] = "plugin"
                if let category = pg.category { item["category"] = category }
                item["summary"] = pg.summary
            } else if let g {
                item["guideSource"] = "builtin"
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
            // Guides shipped by loaded plugins first; built-in ones only for bundles that ship none.
            "availableGuides": shipped.map { $0.toSummaryDictionary() }
                + allGuides.filter { shippedByBundle[$0.bundle] == nil }.map { g in
                    [
                        "bundle": g.bundle,
                        "title": g.title,
                        "category": g.category,
                        "summary": g.summary,
                        "source": "builtin",
                        "resourceUri": "studio://guides/\(g.bundle)",
                    ] as [String: Any]
                },
            "tip": "Call describe_solver(bundle='<name>') before running a bundle's kernels: it returns a signature line per kernel, followed by the plugin's guide (what each kernel means, call order, buffer layouts, units, a worked example). Add kernel='<name>' for one kernel's full typed signature and struct layouts.",
        ]
    }

    /// `energy[N](xs: Buf[f64, N], scale: f64) -> out: f64`: a kernel's parameters as an agent passes them.
    static func signatureLine(_ k: LamManifestKernel) -> String {
        func param(_ p: LamManifestParam) -> String {
            if p.kind == "buf" {
                let dim = (p.dimExpr?.isEmpty == false) ? ", \(p.dimExpr!)" : ""
                return "\(p.jsKey): Buf[\(p.type)\(dim)]"
            }
            return "\(p.jsKey): \(p.type)"
        }
        let dims = k.dims.isEmpty ? "" : "[\(k.dims.joined(separator: ", "))]"
        let inputs = k.inputs.map(param).joined(separator: ", ")
        let outputs = k.outputs.map(param)
        let result = outputs.count == 1 ? outputs[0] : "(\(outputs.joined(separator: ", ")))"
        return "\(k.selector)\(dims)(\(inputs)) -> \(result)"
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

    ### 0. Find What the User Mentions in the Session
    - When the user names a file, model, hull, brick or plugin, call `stage_info` and resolve it against `openedFiles` (then `plugins`, `views`, `list_buffers`). Do not search the filesystem for it.
    - Opened files are already loaded: each entry carries GPU buffer IDs and usually a view ID. Input `path` arguments also accept an opened file's `name` or `id`.
    - The user can open files in the Stage Hub at any time, so re-check `stage_info` when they mention something new. If nothing matches, ask them to open it.

    ### 1. Discover Bundled Solvers and Read Their Guides
    - Call `describe_solver()` to list all loaded `.lamp` physics plugins, `@grad` kernels, and `@render` kernels.
    - Call `describe_solver(bundle='<name>')` before running a bundle's kernels. After a short JSON summary (one signature line per kernel) it returns the plugin's own guide as Markdown: what each kernel means, the order to call them in, buffer layouts, units and sign conventions, a worked example of calls that run, and known pitfalls. A plugin that ships no guide is described in full instead.
    - Call `describe_solver(bundle='<name>', kernel='<kernel>')` for one kernel's full typed inputs and outputs, `grad.gradOutputs`, and the struct layouts (field names and byte offsets) of the types it uses. `kernel='*'` returns that for every kernel.

    ### 1a. Calling Kernels
    - `inputs` is keyed by parameter name. `buf` parameters take a buffer ID. `val` parameters take inline JSON: a number or boolean; a struct as an object keyed by field name; a tuple as `{"_1": a, "_2": b}` or `[a, b]` (longer tuples nest to the right: `(a, b, c)` is `[a, [b, c]]`); a fixed-size array as a JSON array of exactly that length.
    - A buffer is raw bytes. `alloc_buffer`, `write_buffer` and `read_buffer` handle `f32`, `f64`, `i32`, `u32`, `u8` and `bool`. For a buffer of structs built from one scalar type, allocate that scalar type with `length = elements × scalars per element` and write the fields flat in the order and at the offsets `describe_solver(bundle, kernel)` lists under `structs`.
    - An output buffer whose element type is a struct is allocated with that struct as its dtype, and `read_buffer` / `buffer_stats` cannot read it. To read one, pre-allocate a plain `f32`/`f64` buffer of the right length and pass it through `out` (`grad_out` for gradients).
    - Dimensions equal to one input buffer's element count are inferred. Pass `dims` for any other.
    - Tuple results are nested pairs: `(a, b, c)` comes back as `{"_1": a, "_2": {"_1": b, "_2": c}}`.
    - Check `faultBits` in every result. Non-zero means the kernel flagged a numerical fault (no convergence, NaN, out of range) although the call succeeded and returned numbers.

    ### 2. Fast GPU Optimization Loop (`@grad` + Native Adam)
    1. Allocate parameter buffer (`alloc_buffer` + `write_buffer`) and open a convergence plot (`open_view_plot`).
    2. Each iteration:
       - Call `run_grad(bundle=..., kernel=..., inputs=..., grad_out=...)` to compute primal loss + exact GPU gradient buffer.
       - Call `step_optimizer(id='opt', param_buffer=..., grad_buffer=..., lr=..., min=..., max=...)` — updates parameters directly in GPU memory with zero JSON array round-tripping.
       - Append loss via `append_plot_points` and update progress via `set_progress`.
    3. Use `run_batch(calls=[...])` whenever running multi-step time evolution or parameter sweeps to pack GPU dispatches into a single Metal command buffer.

    ### 3. Live 3D CAD Preview, SDF Baking & Binary STL Export
    - Run `hull_cad` or `prop_cad` to produce a `NT * 36`-byte GPU triangle buffer (`vec3f32` per vertex).
    - Call `open_view_mesh(id='cad', buffer=<tri_buf>)` for instant zero-copy 3D shaded preview.
    - Re-calling `open_view_mesh(id='cad', buffer=...)` updates geometry live in place while preserving the user's orbit camera.
    - Bake closed triangle meshes into sparse two-level SDF bricks with `sdf_mesh_bake` to run `hullwave*`, `seakeeping`, `les`, `urans`, or `sdf_raymarch`.
    - Call `export_stl(buffer=<tri_buf>, path='out.stl')` to write a watertight binary STL.

    ### 4. Built-in 3D Field, Slice & Heightfield Viewer (`open_view_field`)
    - Visualize any `f32` or `f64` 2D/3D GPU buffer zero-copy — no custom MSL required:
      - `mode='slice2d'`: crisp 2D cross-section along X/Y/Z with auto-attached Slice slider.
      - `mode='orthoslice3d'`: interactive 3D tri-planar cutaway volume with X/Y/Z slice sliders.
      - `mode='heightfield3d'`: raymarched shaded 3D surface (ideal for Kelvin wakes, waves, and loss landscapes) with Height Scale slider.
    - Auto-computes `[min, max]` range and attaches a matching CoreText colorbar HUD when bounds are omitted.
    """

    /// - Parameter pluginGuides: Guides shipped by the loaded plugins. Each replaces the built-in guide of the same
    ///   bundle; without any (no Stage reachable) the list is the built-in table.
    public static func mcpResources(pluginGuides: [StagePluginGuide] = []) -> [[String: Any]] {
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
        var shippedBundles: Set<String> = []
        for pg in pluginGuides where pg.bundle != "overview" {
            shippedBundles.insert(pg.bundle)
            list.append([
                "uri": pg.resourceURI,
                "name": "\(pg.title) Guide",
                "description": pg.summary,
                "mimeType": "text/markdown",
            ])
        }
        for g in allGuides where !shippedBundles.contains(g.bundle) {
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
        readGuideResource(uri: uri) { _ in nil }
    }

    /// Reads a `studio://guides/*` resource. `pluginGuide` looks up the guide a loaded plugin ships; when it has
    /// none the built-in table answers.
    public static func readGuideResource(uri: String, pluginGuide: (String) -> StagePluginGuide?) -> String? {
        if uri == "studio://guides/overview" {
            return overviewMarkdown
        }
        let prefix = "studio://guides/"
        if uri.hasPrefix(prefix) {
            let slug = String(uri.dropFirst(prefix.count))
            if let pg = pluginGuide(slug) {
                return pg.markdown
            }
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
                "description": "Optimize a parametric B-spline ship hull (hull_cad + sdf_mesh_bake + hullwave_grad / hydrostatics) with live 3D morphing, wavefield visualization, and STL export.",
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
                "description": "Load a 3D hull STL, bake it into a two-level SDF brick via sdf_mesh_bake, run hydrostatics and 3D 6-DOF cut-cell VOF seakeeping CFD, and visualize live VOF slices + motion curves.",
                "arguments": [
                    ["name": "stl_path", "description": "Path to input hull .stl file.", "required": true],
                    ["name": "speed_ms", "description": "Forward speed in m/s (default 4.0).", "required": false],
                ],
            ],
        ]
    }

    public static func renderPrompt(name: String, arguments args: [String: Any]) -> PromptRenderResult {
        func rawArg(_ k: String) -> String? {
            if let s = args[k] as? String {
                let t = s.trimmingCharacters(in: .whitespacesAndNewlines)
                return t.isEmpty ? nil : t
            }
            if let n = args[k] as? NSNumber { return n.stringValue }
            return nil
        }
        func optArg(_ k: String, default def: String) -> String {
            rawArg(k) ?? def
        }

        switch name {
        case "optimize-propeller":
            let thrust = optArg("target_thrust_n", default: "5000")
            let speed = optArg("speed_ms", default: "6.0")
            let rpm = optArg("rpm", default: "600")
            let iters = optArg("iterations", default: "40")
            return .ok(
                description: "Differentiable propeller optimization with prop_vlm_grad + prop_cad",
                text: """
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
            let len = optArg("length_m", default: "12.0")
            let speed = optArg("speed_ms", default: "5.0")
            let iters = optArg("iterations", default: "30")
            return .ok(
                description: "Parametric B-spline hull optimization with hull_cad + sdf_mesh_bake + hullwave_grad",
                text: """
                Optimize a \(len) m hull form for minimum wave resistance at \(speed) m/s over \(iters) iterations:
                1. Inspect `describe_solver(bundle='hull_cad')`, `describe_solver(bundle='sdf_mesh_bake')`, `describe_solver(bundle='hullwave_grad')`, and `describe_solver(bundle='hydrostatics')`.
                2. Build the baseline hull mesh with `hull_cad`, preview it via `open_view_mesh(id='hull_3d', buffer=...)`, and bake a two-level SDF brick with `sdf_mesh_bake`.
                3. Open a live drag/displacement plot with `open_view_plot`.
                4. Run \(iters) iterations of `run_grad` + `step_optimizer(id='hull', ...)` while preserving displacement constraints and updating `hull_3d` in place.
                5. Visualize the final Kelvin wake with `open_view_field(mode='heightfield3d', colormap='coolwarm')`, capture snapshots, and export the final hull via `export_stl`.
                """
            )

        case "inspect-3d-field":
            let missing = ["buffer_id", "dims"].filter { rawArg($0) == nil }
            if !missing.isEmpty {
                return .missingArguments(prompt: name, missing: missing)
            }
            let buf = rawArg("buffer_id")!
            let dims = rawArg("dims")!
            let mode = optArg("mode", default: "orthoslice3d")
            return .ok(
                description: "Inspect GPU 2D/3D field buffer with open_view_field",
                text: """
                Inspect GPU buffer `\(buf)` (dims: [\(dims)]) in Lam Studio:
                1. Call `buffer_stats(id='\(buf)')` to inspect dtype, min, max, mean, std, and NaN/Inf counts.
                2. Open a built-in GPU field view via `open_view_field(buffer='\(buf)', dims=[\(dims)], mode='\(mode)')`.
                3. Call `snapshot` to visually inspect the rendered field, drop diagnostic probes with `add_probe` if interesting features appear, and summarize the spatial structure.
                """
            )

        case "stl-to-seakeeping":
            guard let stl = rawArg("stl_path") else {
                return .missingArguments(prompt: name, missing: ["stl_path"])
            }
            let speed = optArg("speed_ms", default: "4.0")
            return .ok(
                description: "STL hull inspection, SDF brick baking, hydrostatics, and 3D 6-DOF VOF seakeeping CFD",
                text: """
                Analyze the hull geometry at `\(stl)` at forward speed \(speed) m/s:
                1. Open the mesh in 3D via `open_view_mesh(id='hull_stl', path='\(stl)')` and inspect bounds/triangles and the uploaded GPU positions buffer.
                2. Inspect `describe_solver(bundle='sdf_mesh_bake')`, `describe_solver(bundle='hydrostatics')`, and `describe_solver(bundle='seakeeping')`.
                3. Bake the closed hull triangle buffer into a format-v2 two-level SDF brick using `sdf_mesh_bake`, and check hydrostatic equilibrium with `hydrostatics`.
                4. Run 3D 6-DOF cut-cell two-phase VOF seakeeping time steps (`seakeeping`) via `run_batch`, opening a live `open_view_field(mode='orthoslice3d', min=0, max=1, colormap='ocean')` on the VOF alpha buffer and plotting heave/pitch/roll motion curves in `open_view_plot`.
                5. Tile the windows (`tile_views`) and take snapshots to report stability and seakeeping behavior.
                """
            )

        default:
            return .unknownPrompt(name)
        }
    }
}
