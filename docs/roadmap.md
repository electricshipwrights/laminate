# Laminate v2 Roadmap: Split Precision, `.lam` / `.lay` Stratification, and Solver AD

Status: proposal, 2026-12-13. Companion language and compiler roadmap to [`electricshipwrights/Chine#178`](https://github.com/electricshipwrights/Chine/pull/178) (`docs/laminate-roadmap.md`); where compiler, gate, or phasing details differ, this document takes precedence (see §8).

`Chine#178` sets the adoption benchmarks (**M1, M2, V1, S1, U1**), numerical gates (**G1–G7**), and capability list (**C1–C9**) for adopting more of `laminate-physics` in Chine. This document defines the concrete Laminate v2 language, compiler, and verification mechanics that implement those gates while preserving Laminate's two core invariants:

1. **Zero-allocation, register-unboxed GPU/SIMD kernels** with transparent hardware cost ledgers (`lam stats`).
2. **Every valid program is source-to-source differentiable** (`lam grad`) without escaping to hand-written host adjoints.

---

## 1. Where Laminate v1 Hits Walls Against `Chine#178`

Evaluating Laminate v1 against **G1–G7** and **C1–C9** exposes seven structural limits in the current compiler (`pkg/lam/`):

1. **`float32`-only execution hides cancellation in `lam check` (blocks G2, G3, G4, C1):**
   - On a $10\text{ m}$ craft, $\text{ulp}_{\text{f32}}(5.0\text{ m}) \approx 4.8 \times 10^{-7}\text{ m}$. Subtracting two global `float32` vertex coordinates on a $1\text{ mm}$ foil leading-edge panel (`x1 - x0`) starts with **$4.8 \times 10^{-4}$ relative error**—48× above G2's `1e-5` gate and 480× above G4's `1e-6` AD gate.
   - In Kochin wave drag at $Fn = 0.20$ ($k_0 L = 25$), oblique wave phases reach $100\text{–}400\text{ rad}$ ($\text{ulp}_{\text{f32}}(200) \approx 1.5 \times 10^{-5}\text{ rad}$) before destructive bow/stern cancellation.
   - Because VM, C99, and Metal all run in `float32` today, all three lose the exact same digits and agree on the wrong answer in `lam check -backend all`. Worse, central finite differences (**G4**) on a `float32` primal hit a noise floor around $3 \times 10^{-5}\text{–}3 \times 10^{-4}$.
2. **Top-level `reduce` runs on a single GPU thread (blocks G7 and G2 on M1):**
   - When an entrypoint returns a scalar or tuple (such as Kochin $R_W$ or `lam_hydro` `(Vol, CB, BM_L)`), `CompileEntryNamed` (`pkg/lam/compile.go`) emits `gridThreads = 1` (or `64` for 64 Kochin modes), executing a sequential `float32` `for` loop per thread while >98% of an M-series GPU sits idle.
3. **Divergent failure semantics and fast-math flags (blocks G5, G6):**
   - Today C99 traps via `_Exit(3)` (fatal if linked into Chine) while Metal silently clamps out-of-bounds `at`, `sqrt(x < 0)`, and integer divide-by-zero. Meanwhile `lam pipeline` enables `-ffast-math` and `fastMathEnabled = YES`.
4. **Compile-time baked array sizes and flat `float32*` ABI (blocks C2, C8, C9):**
   - Array lengths are baked as integer literals into generated C/MSL, and all inputs—including `i32` and `bool`—cross a single `float32*` buffer (capping exact integers at $\pm 2^{24} = 16{,}777{,}216$ and requiring hand-written offset math in Swift).
5. **Gather-only model with $O(N \times M)$ `at` adjoints (blocks C6, C9):**
   - `at` differentiates to a one-hot array of length $N$, making reverse mode through an $M$-element neighbor gather cost $O(N \times M)$ work. There is no `scatter_add` for unstructured or cut-cell flux assembly.
6. **No convergence loops, linear solves, or checkpointed time adjoints (blocks C3, C4, C5, C7):**
   - `lam pipeline -schedule "..."` is an untyped CLI string outside the language that `lam grad` cannot differentiate, while unrolling iterative solvers onto a `scan` tape both exhausts memory and differentiates the $N$-step approximation rather than the converged root.
7. **No float/table partial evaluation or structural-zero AD pruning (bloats ABIs, `W_dyn`, and `df64` shaders):**
   - Today the compiler only folds `i32` `+ - *`. Pure constant expressions (`-1.0 15120.0 /`) and quadrature/lattice tables (`9 iota [ gauss_pt ] map` in `@g3_quad_gauss9`) execute dynamically on every thread and penalize `W_dyn`, forcing callers to pass mathematical constant tables as host input buffers (`C8` bloat). Under v2's strict IEEE mode (`MTLMathModeSafe`) and `precise` `df64`, neither C99 nor Metal can constant-fold multi-op `df64` constants or eliminate `dx + 0.0` emitted by `lam grad` on `GradZero` branches (`-0.0 + 0.0 = +0.0`).

---

## 2. Precision Model: 64-Bit C/VM Oracle + Split `f32`/`df64` Metal (`C1`, `G2–G4`)

Apple Silicon CPUs execute native 64-bit IEEE `double` at full NEON/AMX speed, whereas Apple Metal Shading Language (`MSL`) has **no native `double` type**—only 1-cycle hardware `float` (`fma`), `precise` IEEE rounding control, and native 64-bit integers (`ulong`).

Rather than adding `-prec` compiler mode flags, Laminate v2 gives each target one canonical numerical semantics and adds two explicit precision-cast primitives (`f64` and `f32`):

| Aspect | VM & Compiled C99 (`TargetC`) | Apple Metal GPU (`TargetMetal`) |
|---|---|---|
| **`f32` values** | Evaluated in 64-bit IEEE `double` (VM still tracks `f32` type tag for shape checking & `W_dyn`) | Native 32-bit `float` (4-byte buffers, 1× ALU cost) |
| **`f64` values** | Native 64-bit IEEE `double` (`f64` and `f32` casts are zero-op type transitions) | Unboxed **double-float `df64` `(float hi, float lo)`** (~48–49 bits of mantissa, ~`3.5e-15`, via `metal::precise::fma` `TwoProd`/`TwoSum` under `MTLMathModeSafe` and Cody–Waite transcendentals) |
| **`f64` buffer ABI** | `double*` (8 bytes/slot) | 8-byte IEEE-754 `double` (`device ulong*`), unpacked to `(hi, lo)` on load and packed on store in ~10 bit-ops so Swift passes `[Double]` to C99 and Metal with identical layout |
| **`f32` buffer ABI** | `double*` (8 bytes/slot—prevents `Float` input quantization in the 64-bit oracle; optional `-backend c-emu` uses `float*`) | `device float*` (4 bytes/slot, preserving VRAM bandwidth on 3D CFD grids) |

### Precision Rules

1. **Automatic G2/G3 verification in `lam check -backend all`:**
   - Because VM and C99 always evaluate in 64-bit `double`, `TargetC` is simultaneously the **ground-truth 64-bit oracle** for `lam check` (`VM vs C` checked at `1e-13`; `Metal vs C` checked against each entrypoint's `tol`) and **Chine's production CPU `float64` kernel library** where reverse-mode `_vjp` suffices.
   - **Tolerance gate (`G2` vs `G3`):** `tol` defaults to `1e-6` relative (**G2**). Setting `tol > 1e-6` in `problems.json` requires a linked written **G3** system error budget showing `< 1e-5` relative error on optimizer forces, derivatives, and assembled residuals, and `lam check` flags any loosened `tol > 1e-6` explicitly in its output.
   - **Implication for Chine Part 1 (`Kochin` vs `Panel influence`):**
     - **Kochin** is not used in Chine's `rankine_fs` Final Check, so Phase 1 collapses Kochin from 6 implementations down to **one** Laminate source (Metal `f32`/`df64` + C99 `double`), validated against Michell, catamaran interference, and closed-form single-panel analytic integrals in `laminate-physics` rather than bit-matching Chine's deleted Swift code.
     - **Panel influence** keeps its generic Swift `DualScalar` (`float64` + forward-mode `Dual3` tangent) implementation during Phase 1 solely because Stage 2's `rankine_fs` propagates forward-mode `DualScalar` tangents that cannot flow through a reverse-only `_vjp` C99 kernel; it collapses in **Phase 2 (`M2`)** when `rankine_fs` itself moves to Laminate (unless forward-mode JVP codegen is added earlier).
2. **Agent cost/accuracy feedback loop (`W_dyn`):**
   - `W_dyn` charges Metal-aligned weights according to static `f32` vs `f64` tags (`f32` ALU = `1.0`, SFU = `4.0`; `f64` ALU = `6.0`, SFU = `28.0`), while compiler-emitted fault taint ORs and `ZERO_COT` masks (§5.1) carry **`0` `W_dyn` cost** so safety instrumentation never penalizes defensive guards. Missing `f64` casts on thin panels or sums fail `lam check -backend all` against 64-bit C; blanket `f64` casts everywhere inflate `W_dyn` 6×.
3. **Polymorphic stdlib via untyped literals + strict runtime casts + tuple recursion:**
   - Float literals (`0.5`, `-0.1`, `3.141592653589793`—already parsed as `float64` in `pkg/ast/ast.go`) remain **untyped 64-bit constants** until paired with an operand (defaulting to `f32` only if unconstrained), materializing as full 2-limb `(hi, lo)` constants on Metal when paired with `f64`. Standard words (`cis`, `v3_add`, `bessel_j1_ratio`) work unmodified at both `f32` and `f64`.
   - Runtime `f32` + runtime `f64` requires an explicit `f64` or `f32` cast—preventing accidental viral `df64` promotion across a shader.
   - `f64` and `f32` recurse over arbitrarily nested pairs/tuples (leaving `i32` and `bool` leaves unchanged), so `panel f64` widens a whole composite struct in one token. Widening `x: f32 -> df64(x, 0.0f)` on Metal emits **0 GPU instructions**.
   - In `lam grad`, `(f64)† = f32` and `(f32)† = f64`.
4. **Compile-time literal exponent range guard (`[1e-28, 1e35]`):**
   - Because `df64` retains `float32`'s 8-bit exponent range (its `lo` limb underflows below $2^{-102} \approx 2 \times 10^{-31}$), the compiler rejects nonzero float *literals* outside `[1e-28, 1e35]` so literal guard epsilons (such as `1e-30`) never silently lose their `lo` limb on Metal `df64`.

---

## 3. Two-Layer Stratification Inside `lam`: `.lam` (Plies) and `.lay` (Layups)

To add runtime buffer sizes (**C2**), linear solves (**C3, C5**), convergence loops (**C4**), scatters (**C6**), and checkpointed time loops (**C7**) without escaping to Swift—and without allowing illegal GPU programs like `[ ... lu_solve ... ] map` inside a per-thread loop—Laminate splits cleanly into two file levels compiled together by `lam`:

- **`.lam` (Ply — Per-thread Register Language):** Pure, bounded per-thread math over scalars, unboxed tuples, **compile-time literal-sized** local register arrays (`9 iota` quadrature, `12 iota` per-cell root-finding, `19` LBM velocities), and read-only `at` lookups into captured buffer handles. **Zero runtime-sized loops, zero atomics, zero global barriers.**
- **`.lay` (Layup — Runtime `[N]` Buffer & Solver Language):** Point-free concatenative orchestration over **runtime-sized (`C2`) device/host buffers** (`MTLBuffer` / `double*`) and host control scalars, replacing `lam pipeline -schedule "..."`. **Zero elementwise buffer arithmetic**—all math lives in `.lam` plies (which can be invoked directly on host scalars in `.lay` for `dt`, tolerances, and counters with 0 GPU dispatches, while buffer math must go through explicit dispatch operators) so `.lay` never hides unfused temporary buffer allocations.

| Property | `.lam` (Ply) | `.lay` (Layup) |
|---|---|---|
| **Stack values** | Per-thread registers (`SymVal`) & literal-sized local arrays | Runtime-sized `[N]T` buffers & host control scalars (`i32`, `bool`, `f64`) |
| **Array sizes** | Compile-time integer literals only (`9 iota`) | Symbolic runtime dimensions (`[N]Panel`, `[M]Mode`, `[N*N]f64`) |
| **Synchronization** | None (`O(1)` static register footprint per thread) | Explicit: each `.lay` operator is a fused dispatch or solver call |
| **Codegen target** | Inlined into Metal compute shaders & SIMD C99 loops | Host/GPU command-buffer driver, buffer pool, and typed Swift API (`C8`) |
| **`lam stats` ledger** | `L_static` + `W_dyn` (per-thread ALU / SFU / `df64` ops) | Dispatches/step, DRAM bytes read+written, peak buffer & checkpoint RAM |

### 3.1 `.lam` Vocabulary Changes (v1 $\rightarrow$ v2)

- **Added (2):** `f64` and `f32` (tuple-recursive precision casts).
- **Scoped to literal-sized local register arrays:** `iota`, `map`, `zip`, `reduce`, `scan`, `rotate`, `slice`. Keeping local literal-sized `reduce` in `.lam` preserves single-pass register fusion for intra-cell work (e.g. summing 19 D3Q19 velocities into $(\rho, \mathbf{u})$ and immediately colliding $f^{\text{eq}}(\rho, \mathbf{u})$ without a DRAM round-trip, or 9-point Gauss quadrature on one panel).
- **Read-only buffer random access:** `at` and `length` work both on local register arrays and on read-only `[N]T` buffer handles captured (via `'`) from `.lay`.
- **Moved to `.lay`:** `shift3d` moves from per-thread `.lam` arrays up to runtime-sized `.lay` structured/block buffers (extended with periodic and zero-padded halo boundary modes so structured and block-AMR stencils keep their $O(1)$ coalesced `shift3d(-delta)` adjoint rather than falling back to `scatter_add`).

### 3.2 `.lay` Vocabulary

`.lay` shares `.lam`'s syntax (`import "..." ;`, `: helper ... ;`, `@entrypoint ... ;`), the **7 zero-copy routing sigils** (`^ _ ~ \ , . '`, which route buffer handles, zip-tuples of equal-length `[N]` buffers/views, and curried arguments without copying memory), direct **host-scalar `.lam` ply calls** (executing scalar/tuple `.lam` words on the host CPU for `dt`, counters, and step scaling with 0 GPU dispatches), plus **12 stage primitives**:

#### Fused Data-Parallel Dispatchers & Structured Views (0 forward intermediate DRAM buffers)

| Primitive | Stack Effect | Lowering |
|---|---|---|
| `map` | `[N]A [ ply ] -- [N]B` | 1 fused dispatch over `N` threads (`ply: A -- B`, plus curried buffers/scalars; `A` may be a `,`-packed zip-tuple of equal-length `[N]` buffers and `shift3d` views). *(Sibling `zip` / `map_iota`: `N [ ply ] -- [N]B` for index-driven kernels.)* |
| `map_2d` | `[N]A [M]B [ pair_ply ] -- [N*M]C` | 1 fused 2D dispatch over `N * M` threads (`pair_ply: A B -- C`), e.g. dense BEM matrix assembly. |
| `shift3d` | `[N]A dims delta mode -- [N]A` | Zero-copy 3D structured/block stencil view (`mode`: periodic wrap or zero-padded halo). Multiple shifted views pack via `,` into a single `map`/`reduce` forward kernel (`0` forward DRAM buffers); see §4 for reverse-mode cotangent buffer accounting. |
| `reduce` | `[N]A init [ ply ] -- acc` | Fuses `ply: A -- acc` straight into a deterministic 2-pass SIMD-group + threadgroup tree reduction (`acc` summed via `+` or associative combiner). |
| `reduce_2d` | `[M]A [P]B init [ pair_ply ] -- [M]acc` | Fuses `pair_ply: A B -- acc` into a tiled / split-K 2D GPU reduction across all `M * P` threads—fixing v1's 1-thread/64-thread occupancy bottleneck on Kochin and `froude_blended` with 0 `[M*P]` DRAM spill. |
| `scatter_add` | `[N]C [M]A [ ply ] -- [N]C` | `ply` maps each `A` to `(i32, C)` or literal-sized `[K](i32, C)` (e.g. `K = 2` for FVM face `(owner, +flux)` and `(neighbor, -flux)`). Because floating-point addition is non-associative (so atomic float accumulation varies with thread scheduling and violates **G5**, and MSL's `atomic_ulong` lacks `fetch_add`), Metal lowers `scatter_add` via **deterministic radix-sort by `(target_idx, source_rank)` + segmented tree reduction** in native `f32`/`df64`—hoisting a static **CSR transpose gather** outside solver/time loops whenever the index table is loop-invariant. |

#### Solvers & Multi-Dispatch Control Flow

| Primitive | Stack Effect | Semantics |
|---|---|---|
| `lu_solve` | `[N*N]f64 [N]f64 -- [N]f64` | Solves dense $A x = b$. **G5 determinism (#82):** Accelerate's `thread_api.h` defaults to `BLAS_THREADING_MULTI_THREADED` (where Accelerate chooses thread counts dynamically—a leading candidate for `#82`, to be confirmed by measurement in Phase 2 Step 1). `lu_solve` enforces bit-identity via `BLASSetThreading(BLAS_THREADING_SINGLE_THREADED)` (1 P-core + AMX on shared unified memory), fixed-block right-looking LU parallelized across disjoint `(row_tile, col_tile)` trailing blocks with single-threaded BLAS per tile, or **GPU mixed-precision blocked LU** (`f32` `simdgroup_matrix` LU + 2–3 `df64` iterative-refinement steps) if CPU solve time bounds **M2**'s 3× gate. Faults on singular pivot (**G6**). |
| `pcg_solve` / `bicgstab_solve` | `b x0 tol max_iters [ apply_A ] [ precond ] -- x` | Matrix-free Krylov solvers for SPD (`pcg_solve`) and nonsymmetric (`bicgstab_solve`) operators. Supports **mixed-precision defect correction** (`df64` outer defect $b - Ap$ + `df64` inner products wrapping `f32` Multigrid V-cycle sweeps) so **C5** hits `< 1e-6` relative residuals on 1000:1 air/water density jumps at `f32` VRAM bandwidth speed. Faults if relative residual `> tol` at `max_iters` (**G6**). |
| `converge` | `x0 tol max_iters [ step ] -- x*` | Runs `step: x -- x' rel_res` until dimensionless relative residual `rel_res <= tol`; faults (`FAULT_NOCONVERGE`) if `max_iters` is exhausted (**G6**). `1e-8` is the recommended default `tol` in `f64`/`df64`, with actual gradient accuracy enforced by `lam check -grad` (**G4**). |
| `evolve` | `s0 n_steps n_snaps [ step ] -- sT` | Runs `n_steps` (runtime `i32`) of `step: s -- s'` in persistent ping-pong buffers, using a fixed `n_snaps` checkpoint ring in reverse mode (**C7**, memory independent of `n_steps`). |
| `branch` | `bool [ T_stages ] [ F_stages ] -- ...` | Host-dispatched structured conditional (only dispatches the chosen arm). |

### 3.3 Compile-Time Partial Evaluation & Constant-Table Hoisting

Because `.lam` is pure, total, and acyclic, v2 runs a 64-bit partial-evaluation pass **ahead of `W_dyn` (`lam stats`), `lam grad`, and C99/Metal codegen**:

1. **Scalar constant folding (`Known op Known -> Known` in 64-bit) with value-carried `KnownFault`:**
   - Any primitive (`+ - * / % sin cos exp sqrt = < > not and or f32 f64`) whose inputs are all compile-time `Known` evaluates at compile time in 64-bit float, charging **`0` `W_dyn`** and emitting exact 2-limb `(hi, lo)` `df64` literals on Metal (which LLVM will not fold under `precise` math).
   - Compile-time domain, divide-by-zero, or OOB `at` operations produce a poisoned `KnownFault(bit)` value rather than aborting eagerly: a `Known(bool)` `select` combines `cond.fault | (cond ? t.fault : f.fault)` and `_` (drop) discards unused values, so compilation fails **only** if a `KnownFault` reaches an output or remains live behind a dynamic condition (matching runtime `select` fault semantics in §5.1).
2. **Constant `select` and `branch` specialization (IEEE-safe dead-math elimination):**
   - When a `select` or `branch` condition is `Known(bool)`, only the chosen arm is kept. Unlike `0.0 * x -> 0.0` (illegal under strict IEEE / **G6** when `x` is `NaN`), `c_x 0 = 0.0 ( ... ) select` with a `Known` stencil or lattice weight legally drops the unused expression.
3. **Constant-array hoisting to Metal `constant` memory (`static const` in C99):**
   - When a literal-sized `.lam` array (e.g. `: gauss9 9 iota [ gauss_pt ] map ;` or a 64-entry lookup table, even one computed via a compile-time Newton root-finder in `stdlib`) evaluates to all-`Known` elements:
     - `Known` index lookups substitute the scalar/tuple constants directly into registers (`0` loads).
     - Dynamic runtime index lookups (`tbl idx at`, e.g. D3Q19 bounce-back `opp[q]`) hoist to a file-scope `constant` array in Metal's hardware `constant` cache (`static const` in C99)—**zero per-thread stack RAM and zero dummy table arguments in the Swift ABI (`C8`)**.
4. **Budgeted literal-fold unrolling & structural-zero AD pruning:**
   - Unrolling small `.lam` `reduce` loops (`9 iota` quadrature, `19` D3Q19 velocities, `12 iota` Pegasus) binds the loop index to `Known(0) .. Known(N-1)` per step, specializing quadrature weights and zero lattice components (`{-1, 0, +1}`) into straight-line register SSA. To prevent nested loops (e.g. `9 × 9` `df64` quadrature) from blowing out shader instruction cache and register pressure, unrolling is gated on a **cumulative product & AST op budget** (cumulative trip product `<= 32` and expanded op count `<= 512`), keeping outer loops as compact register `for` loops when exceeded.
   - `lam grad` distinguishes **structural zero cotangents** (`0_adj` from inactive inputs and `GradZero` comparisons) from runtime floats, eliding `dx + 0_adj -> dx` and `0_adj * y -> 0_adj` at the AST level where strict IEEE compilers cannot.

---

## 4. Coupled Two-Level Reverse-Mode AD (`lam grad` on `.lay` + `.lam`)

Running `lam grad` on a `.lay` file differentiates the stage graph (`.lay -> .lay`) and automatically invokes `.lam -> .lam` reverse-mode AD on every referenced ply. Every `.lay` primitive has an exact source-to-source VJP:

| `.lay` Construct | Reverse-Mode Lowering (`lam grad`) | Memory & Determinism |
|---|---|---|
| `map` / `map_2d` | `map` $\rightarrow$ `map` of `ply_vjp`; `map_2d` $\rightarrow$ two `reduce_2d` dispatches summing row and column cotangents | Zero atomics; bit-identical (**G5**) |
| `shift3d` | `shift3d(dims, +delta, mode)` $\rightarrow$ `shift3d(dims, -delta, mode)` (for both periodic and zero-padded halo modes). For a $K$-point nonlinear stencil (`K` views feeding one `map`), reverse mode runs `map(ply_vjp)` into **1 intermediate `[N]T^K` partial-cotangent buffer** followed by a shifted-sum `map` (2 dispatches; linear constant stencils fuse to 1 zero-buffer dispatch). | Zero atomics and zero CSR tables; `.lay`'s `lam stats` ledger accounts the `[N]T^K` adjoint buffer explicitly |
| `reduce` / `reduce_2d` | `reduce` $\rightarrow$ `map` broadcasting $\overline{\text{acc}}$ into `ply_vjp`; `reduce_2d` `(M, P) -> [M]` $\rightarrow$ transposed `reduce_2d` `(P, M) -> [P]` | Generates **zero-atomic GPU parallel reverse Kochin adjoint** automatically |
| `scatter_add` $\leftrightarrow$ `at` | `(scatter_add)†` gathers $\bar{y}$ via `at` into `ply_vjp`; `.lam` `at` gathers on captured `.lay` buffers differentiate to `.lay` `scatter_add` | Drops irregular gather VJP cost from $O(N \times M)$ to **$O(N + M)$**; zero atomics via CSR / sort-and-segment-reduce (**G5**) |
| `lu_solve` | Solves $A^T \lambda = \bar{x}$ reusing saved forward $LU$ factors in $O(N^2)$; sets $\bar{b} = \lambda$; fuses $-\lambda_i x_j$ straight into `reduce_2d` over `pair_ply_vjp` | **$O(1)$ extra matrices** ($\bar{A}$ is never materialized when fused with `map_2d`) |
| `pcg_solve` / `bicgstab_solve` | Solves $A^T \lambda = \bar{x}$ (`pcg_solve` reuses SPD `[ precond ]`; `bicgstab_solve` synthesizes the zero-tape linear vector transpose `[ precond_T ]` $v \mapsto M^{-T}v$, with zero parameter gradient `GradZero` through `[ precond ]`), then runs `apply_A_bwd` **once** at $(x^*, -\lambda)$. Raises `FAULT_NOCONVERGE` if adjoint solve misses `tol`. | **Zero Krylov steps taped**; nonsymmetric preconditioners transpose cleanly without differentiating wrt design params |
| `converge` | **Implicit Function Theorem** at $x^*$: saves only $x^*$, solves $(I - J_x^T)\lambda = \bar{x}^*$ via `bicgstab_solve` on `step_vjp_x` at relative tolerance `tol_adj <= tol` (raising `FAULT_NOCONVERGE` on failure), then calls `step_vjp_theta` once at $x^*$. Because gradient error scales with $\kappa(I - J_x)\cdot\text{tol}$ (problem-dependent), `1e-8` is the default `tol` and **`lam check -grad` (`G4`) is the enforcement gate**. | **$O(1)$ memory**; gradient follows converged solution (**C4**) with FD-verified accuracy & failure reporting |
| `evolve` | **Offline Revolve binomial checkpointing** over `step_fwd` / `step_bwd` using a **fixed `n_snaps` buffer ring** (`O(1)` memory independent of `n_steps`, **C7**) | Fixed snapshot RAM: at $T = 4{,}096$ steps, `12` snapshots $\rightarrow$ `4.4×` extra forward steps ($5\cdot 4096 - \binom{17}{4} = 18{,}100$); `32` snapshots $\rightarrow$ `2.9×` ($3\cdot 4096 - \binom{35}{2} = 11{,}693$ steps) |

---

## 5. Unified Fault ABI (`G6`), Typed Swift Codegen (`C8`), and Grids (`C9`)

1. **Unified non-fatal fault word, value-carried `select` tainting, & fixture-scoped parity (`G6`):**
   - Replaces C99 `_Exit(3)` and Metal silent clamping with a shared 32-bit atomic fault bitmask (`atomic_uint*` on Metal, `uint32_t*` on C99, VM fault mask):
     - `FAULT_DIV_ZERO` (int `/` or `%` by 0, float `/` by `0.0`)
     - `FAULT_DOMAIN` (`sqrt(x < -1e-6)`)
     - `FAULT_NONFINITE` (`NaN` or `Inf` written to output—catches zero-area panels and `f32` overflow)
     - `FAULT_OOB` (`at` or `scatter_add` index outside `[0, N)`)
     - `FAULT_NOCONVERGE` (`converge`, `pcg_solve`, or `bicgstab_solve`—in either primal or adjoint pass—hit `max_iters`, or `lu_solve` hit a singular pivot)
   - **Forward fault semantics across eager `select`, `branch`, `at`, and `_` (drop):** Because `cond t f select` evaluates both arms eagerly, `/`, `%`, `sqrt`, and `at` do **not** write `fault_bits` mid-expression. Instead, they execute safely in hardware (clamped read address for `at`, dummy divisor `1` for integer `/`) and attach a per-value `uint` fault taint mask in `SymVal` (`0` on untainted SSA paths, `0` `W_dyn` cost, OR'd across arithmetic). Conditions and indices propagate their taint too:
     - `select`: `out.fault = cond.fault | (cond ? t.fault : f.fault)` (so a faulted condition like `(n d /) 0.5 >` never loses its taint)
     - `branch`: ORs `cond.fault` into every modified output
     - `at`: `out.fault = elem.fault | idx.fault | (oob ? FAULT_OOB : 0)` (and `scatter_add` ORs `idx.fault` into `fault_bits`)
     - `_` (drop): discards both value and taint
     Branchless guards like `d 0.0 = 0.0 (n / d) select` therefore never set false faults, while any tainted or non-finite value reaching a buffer store, `reduce`, or `scatter_add` atomically ORs its bits into `fault_bits`.
   - **Reverse-mode fault & `NaN` elimination across `select` (`ZERO_COT`):** In v1 (`pkg/lam/grad.go:1896`, `1713`), `select`'s adjoint passes a runtime `0.0` cotangent into the unselected arm, which for `d 0.0 = 0.0 (n d /) select` at `d = 0` evaluates `0.0 / 0.0 = NaN` and `-NaN * Inf = NaN` while tainting `d`'s cotangent with `FAULT_DIV_ZERO` (and similarly scatters `0.0` to OOB indices in guarded `at`). In v2, `lam grad` lifts exclusive single-consumer `select` producer cones into `branch` (skipping the unselected arm's adjoint completely) and carries a **`ZERO_COT` bit** in the cotangent taint state across shared DAG fanout: any primitive or `at`/`scatter_add` receiving `ZERO_COT` short-circuits to `(0.0, fault = 0, ZERO_COT)`, and `(^)†` ignores `ZERO_COT` summands rather than executing `dx + NaN`.
   - **What G6 guarantees (plus optional `-backend c-emu` for CI & debugging):**
     - **No silent clamping:** Metal never turns OOB indices, `sqrt(x < -1e-6)`, division by zero, `NaN`, or unconverged solves into finite numbers; optimizers (IPOPT) always receive a `LaminateFault` and cut their step size.
     - **Fixture-set fault parity:** Every **valid** fixture (including G2's extreme thin-panel, waterline, and transom-corner geometries) must succeed without faulting on all backends—if Metal overflows `f32` or cancels a denominator to `0.0f` while 64-bit C succeeds on valid geometry, `lam check -backend all` flags it as a missing `f64` widening. Every **invalid-input** fixture (`NaN`, OOB index, exact zero-area degenerate panel, singular/unsolvable system) must raise the same `LaminateFault` code on all backends.
     - **Explicit non-goal & `-backend c-emu`:** Inputs engineered within `f32` roundoff of a trap boundary (`x ≈ -1e-6 ± 1e-7` in `sqrt`, dynamic magnitudes `> 3.4e38`, or a solve sitting right on `iter == max_iters`) may fault on split-precision Metal where 64-bit C succeeds. Alongside the primary 64-bit `c` oracle, an optional **`-backend c-emu`** compiles `f32` as C `float` and `f64` through the shared `df64` C/MSL helpers—enabling GPU-less Linux CI checks and isolating `f32`/`df64` precision issues from Metal compiler/SFU differences (note that Metal's hardware `sin`/`cos`/`exp` ULP still differs slightly from CPU `libm`).
   - **Strict IEEE & FMA contraction control on both C99 and Metal:** C99 (`TargetC` and `c-emu`) compiles with `clang -O3 -ffp-contract=off` (without `-ffast-math`), preventing ARM64 `clang`'s default `a * b + c -> fmadd` contraction from breaking `df64` error-free transforms in `c-emu` or shifting `TargetC`. Metal compiles with `MTLCompileOptions.mathMode = .safe` + `mathFloatingPointFunctions = .precise` (replacing deprecated `fastMathEnabled`), paired with `#pragma METAL fp math_mode(safe)` and `metal::precise::fma` inside `df64` helpers. Both `c-emu` and Metal run the `TwoSum`/`TwoProd` non-contraction test suite.
2. **Typed multi-buffer ABI, Swift bindings, and command-buffer batching (`lam compile -target swift`, `C8` + `G1` + `G7`):**
   - Emits deterministic headers containing `lam` compiler version + source tree SHA-256 (**G1**).
   - Generates `@frozen public struct` Swift types for tuple buffer elements, binds `[N]f64` to `[Double]`/`MTLBuffer` on both backends, binds `[N]i32` to `[Int32]`/`MTLBuffer` (full 32-bit `Int32`, lifting v1's $\pm 2^{24}$ `float32` cap), and binds `[N]f32` to `[Float]`/`MTLBuffer` on Metal and `[Double]` on the 64-bit C99 oracle (with a generated `[Float]` convenience overload that widens `Float -> Double` when invoking the C99 oracle from `Float` host buffers). Exposes `.lay` entrypoints (plus `_vjp` adjoints) as `throws` Swift methods raising `LaminateFault`.
   - Exposes an `encode(into: MTLCommandBuffer)` path alongside synchronous `run()` so Chine's Stage 1 can batch `froude_blended`, `Kochin`, and their `_vjp` dispatches into a single command buffer per IPOPT evaluation—amortizing macOS commit/wait latency (**G7**).
3. **Exhaustive step-scanned gradient verification & `_vjp` Metal parity (`lam check -grad`, `G4` + `G2`):**
   - Every synthesized `@entry_vjp` is treated as a first-class fixture in `lam check -backend all`, enforcing `1e-6` Metal `_vjp` vs. 64-bit C99 `_vjp` parity (**G2**), bit-identical repeat runs (**G5**), and fixture fault parity (**G6**).
   - `lam check -grad` runs central finite differences on the **64-bit C99 primal** across **every active input coordinate** (all $3{,}072+$ vertex coordinates, zero sampling), scanning step sizes $h \in \{10^{-4}, 10^{-5}, 10^{-6}, 10^{-7}\} \cdot \max(1, |x_i|)$ and enforcing `<= 1e-5` relative median and `<= 1e-4` worst-case (**G4**). Independent physical validation comes from `laminate-physics`'s validation and closed-form single-panel analytic suites rather than comparing against Chine's Swift AD.
4. **Body-fitted, block-refined, and cut-cell meshes (`C9`):**
   - **Host vs. `.lay` division of labor (frozen conservative spatial lists):** `.lay` does not construct data-dependent buffer lengths. Discrete octree / block-AMR topology generation (cell boxes `[C]`, face connectivity `[F](owner, neighbor)`, structured block halos, and **conservative dilated panel-to-cell spatial candidate lists** padded beyond Stage 3's max shape displacement) lives **on the host in Swift**—built **once at the start of a Stage 3 solve** and held completely fixed across IPOPT iterations (rebuilding only on outer trust-region restarts) so discrete list/AMR changes never introduce objective jumps into IPOPT.
   - **Differentiable hull-to-grid embedding inside `.lay`:** Parametric hull and foil panels `[P]Panel` pass *into* `.lay`, where a differentiable geometry stage computes smoothed level-set / subcell-quadrature cut-cell volume fractions, face apertures, and wall normals (`[P]Panel [C]CellBox -> [C]CutGeom`, vanishing smoothly outside the $\sim \Delta x$ band for **V1**'s 5% FD gate). Bulk interior block stencils use `shift3d` (zero-padded halo mode), while irregular cut-cell and coarse-fine AMR faces use `[N]i32` index tables + `at`/`scatter_add`—allowing `lam grad` to propagate VOF fluid forces all the way back to `[P]dPanel` and design variables.

---

## 6. End-to-End Sketch Across Chine Modules

### M1: Kochin Wave Drag & Zero-Atomic GPU Adjoint (`kochin.lam` + `kochin.lay`)

```text
# kochin.lam — per-(mode, panel) df64 quadrature ply
: kochin_pair   # ( mode panel -- (re, im) )
  ... ;         # 9-pt Gauss quadrature over `9 iota` in registers (f64/df64)

: mode_drag     # ( weight (re, im) -- rw_term )
  . sq ~ sq + * ;
```

```text
# kochin.lay — parallel 2D tree reduction across all M * P threads
import "kochin.lam" ;

@kochin_rw   # ( [M]f64 [M]Mode [P]Panel -- f64 )
  (0.0, 0.0) f64 [ kochin_pair ] reduce_2d
  ~ 0.0 f64      [ mode_drag ]   zip ... reduce ;
```

Running `lam grad -corpus kochin.lay -word @kochin_rw` synthesizes `@kochin_rw_vjp`, automatically transposing `reduce_2d` from `(M, P) -> [M]` to `(P, M) -> [P]` for a zero-atomic GPU adjoint.

**Kochin precision & G7 speed budget (estimates to verify in Phase 1 Step 1):** Rather than paying `28×` `df64` SFU cost on redundant per-pair geometry, `kochin` precomputes panel quadrature geometry (`x1 - x0`, normals, areas) once in an `O(P)` `df64` `map` stage before `reduce_2d`. Inside the $O(M \times P)$ pair ply (~$128 \times 3{,}000 \times 4 \approx 1.5 \times 10^6$ quadrature evaluations), back-of-the-envelope op counts put full `df64` phase reduction + hybrid Horner `sincos`/`exp` (where tail polynomial terms $< 2^{-22}$ run as `f32` `lo`-limb FMAs) around ~0.15 GFLOPs FP32 (estimated `< 0.2 ms` of GPU ALU time on M-series silicon) while targeting **G2**'s `1e-6` Metal-vs-C99 $R_W$ parity at wave hollows. Consequently, end-to-end **G7** (`>= 1.5×` at Chine's Search stage on Balanced grids) is expected to be gated primarily by **Amdahl's Law** (Kochin's baseline share of Stage 1 CPU time) and **Metal command-buffer latency** (estimated ~`0.15–0.25 ms` per synchronous commit/wait)—both measured directly in Phase 1 Step 1.

### M2: Free-Surface Rankine BEM (`rankine.lay`)

```text
import "rankine.lam" ;

: solve_phi   # ( [N]Panel [N]BC -- [N]f64 )
  \^ [ influence_pair ] map_2d        # Metal GPU (df64) -> shared [N*N]f64 buffer
  [ [ rhs_ply ] zip ] \               # Metal GPU (df64) -> [N]f64
  ~ lu_solve ;                        # Deterministic AMX dgesv_ or mixed-prec GPU LU

@rankine_eq   # ( [N]Panel Attitude0 -- Forces )
  1e-8 40 [ eq_step ] converge        # Implicit-adjoint equilibrium (verified by check -grad)
  solve_phi ... ;
```

### V1: Mixed-Precision Defect-Correction VOF Time Polish (`vof.lay`)

```text
import "vof.lam" ;

: mg_vcycle_f32   # 4-level f32 V-cycle across block buffers using zero-padded `shift3d`
  ... ;

: pressure_poisson   # 2-3 outer df64 defect corrections wrapping f32 MG-PCG sweeps
  ... 1e-7 50 [ apply_div_grad ] [ mg_vcycle_f32 ] pcg_solve ;

: vof_step
  ... advect_cicsam momentum_pred pressure_poisson velocity_corr ;

@vof_stage3   # ( [P]Panel FixedAMRMesh State0 n_steps -- Forces )
  embed_smooth_cut_cells              # Differentiable [P]Panel -> cut-cell volumes/apertures
  32 [ vof_step ] evolve              # Fixed 32-snapshot Revolve ring (11,693 extra fwd steps at T=4096)
  hull_force_reduce ;
```

**V1 10-minute time & Revolve RAM budget:**
- **Wall time:** One optimizer polish iteration requires primal + Revolve `advance` recomputations (~`2.9×` at 32 snapshots) + the forward-tape and adjoint Poisson/flux sweep (~`3–4×`), totaling **~`7×` the cost of a single forward VOF run**—so the primal VOF run on `hb` must finish in **under ~60–80 seconds** to clear V1's 10-minute gate.
- **Snapshot RAM:** Storing 4-byte `f32` `(u_x, u_y, u_z, alpha)` + 8-byte `f64` `p` (~24 B/cell) across 32 snapshots uses **~`1.5 GB` at `2M` cells and ~`6.1 GB` at `8M` cells** in unified memory (dropping `n_snaps` to `16` halves RAM to ~`0.75–3.1 GB` at ~`3.4×` extra forward steps if needed).

---

## 7. Phased Implementation Order & Adoption-Tier Mapping

How these compiler phases map to `Chine#178`'s three module adoption tiers:

- **Experimental** (behind a Chine developer flag): Unlocked once the module's compiler phase below lands and the module passes **G1** (provenance) and **G2** (`1e-6` Metal-vs-C99 parity) in `laminate-physics`.
- **Optional** (exposed as a Studio stage/option): Requires **G1–G7** (including `lam check -grad` **G4**, **G5** determinism, **G6** fault checks, and Chine pipeline **G7**) plus every benchmark in that module's `Chine#178` validation table.
- **Default** (replaces Chine's current implementation): Requires everything for **Optional** and matching or beating Chine's recorded baseline numbers across every benchmark row (plus re-baselining Chine's M6 optimizer benchmarks where search kernels change within validation tolerance).

### Phase 0 — Immediate v1 Provenance & Standalone Validation Suite (Pre-v2)
*Unblocks `Chine#178` **Part 1 Step 1** immediately with zero v2 compiler dependencies, and decouples `laminate-physics` testing from live Chine code.*

1. **Pin v1 `froude_blended` provenance (`G1`, with re-baseline fallback):** Pin the `laminate` v1 and `laminate-physics` commits in Chine, add `scripts/gen_laminate_kernels`, and check whether that commit reproduces Chine's shipped 9,089-line `LaminateFroude*.swift` byte for byte. **Fallback:** Because Chine previously pinned no commit, if no historic commit matches byte for byte, regenerate from the pinned v1 commit, verify numerical parity and both M6 benchmarks against the shipped file, and commit that output as the CI baseline.
2. **Move validation inputs, reference tables, and analytic checks to `laminate-physics`:** Export fixed-grid input panel meshes from Chine (including `hb`), copy the reference data behind `docs/VALIDATION.md` (Michell, Kajitani, EFD tables, Lamb–Havelock, etc., verifying license attribution on third-party tables) plus the recorded "current solver" baseline constants from `Chine#178`, and add tight closed-form single-panel analytic unit integrals so sub-percent regressions smaller than Michell's 0.6% gate are caught without comparing against Chine's Swift code. Pipeline-level checks (**G7**, the M6 optimizer benchmarks, and V1's `hb` OpenFOAM optimizer-direction check) stay in Chine.

### Phase 1 — Precision, `check -grad`, Core `.lay` Map/Reduce, and Swift Codegen
*Unlocks **Default** adoption for `Chine#178` **Part 1 Step 4** (`Kochin` + `_vjp`, collapsing Kochin to one Laminate Metal + C99 `double` source) and **Experimental/Optional** foundations for **closed-form M1** (panel influence primal/`_vjp` and fixed-waterline `lam_hydro` `Volume, CB, BM_L`). Generic Swift `DualScalar` panel influence stays until Phase 2 (`M2`), and `lam_hydro`'s sinkage–trim root-finder waits for Phase 2 `converge` (`C4`).*

1. **Profile Chine Stage 1 & apply G7 stop rule:** Measure baseline CPU `Kochin` + adjoint share of Chine's Search stage on Studio Balanced grids, actual Metal command-buffer commit/wait latency, and GPU `df64` throughput. **Stop rule:** By Amdahl's Law, a `>= 1.5×` end-to-end Stage 1 speedup from Kochin alone is impossible unless Kochin + adjoint is **`> 33%` (practically `>= 40%`)** of Stage 1 wall time; if smaller, redefine M1's **G7** gate in `Chine#178` (e.g. `>= 3×` Kochin primal+adjoint speedup with non-regressing Stage 1 time, or widen the batched GPU scope) before proceeding on a stage-level G7 justification.
2. **Split precision (`C1`, `G2–G4`):** `f32`/`f64` tuple-recursive casts, 64-bit `double` VM & C99 oracle (`clang -O3 -ffp-contract=off`), optional `-backend c-emu` (`float` + `df64` in C with `-ffp-contract=off` for headless CI and divergence localization), Metal `df64` arithmetic/transcendentals + IEEE `double` (`ulong`) buffer unpack/pack, non-contraction `TwoSum`/`TwoProd` tests on **both `c-emu` and live Metal** under `MTLMathModeSafe`, `[1e-28, 1e35]` literal range guard, `W_dyn` `df64` weights (`0` cost for taint ORs), and per-problem `tol` (requiring a linked G3 budget whenever `tol > 1e-6`).
3. **Compile-time partial evaluation & AD zero-pruning:** 64-bit constant folding with condition-propagating `KnownFault` ahead of `W_dyn`/`grad`/codegen, `Known(bool)` `select`/`branch` specialization, hoisting `Known` tables to Metal `constant` / C99 `static const` memory, op-budgeted literal-fold unrolling (cumulative trip product `<= 32`, `<= 512` ops), and structural-zero (`ZERO_COT`) cotangent elision in `lam grad`.
4. **Fault, IEEE, and exhaustive gradient gates (`G4`, `G5`, `G6`):** Condition- and index-propagating `select`-safe `fault_bits` ABI + reverse-mode `ZERO_COT` `select` short-circuiting across VM, C99, `c-emu`, and Metal; `MTLMathModeSafe` + `MTLMathFloatingPointFunctionsPrecise` on Metal and `-ffp-contract=off` strict IEEE on C99; `lam check -grad` full-coordinate step-scanned central-FD harness against 64-bit C99; and `_vjp` entrypoints checked as first-class Metal parity fixtures in `lam check -backend all`.
5. **Core `.lay` compiler + AD (`C2`) & v2 corpus migration:** Runtime-sized `[N]T` buffers, native `[N]i32` ABI, host-scalar `.lam` ply execution, `map`, `zip`, `reduce`, `reduce_2d`, and coupled `.lay`/`.lam` `lam grad` + `lam stats`. Migrate `examples/` and `laminate-physics` (`froude`, `kochin`) directly to `.lam` + `.lay` (no permanent v1 array-entrypoint shim).
6. **Swift bindings, command-buffer batching & gated `froude_blended` v2 re-baseline (`C8`, `G1`, `G7`):** `lam compile -target swift` generating typed structs, Metal (`encode(into: MTLCommandBuffer)` + `run()`) and C99 `float64` dispatchers, `LaminateFault` error handling, and SHA-256 provenance headers. Re-baselining Chine's shipped `froude_blended` kernels under v2 (`MTLMathModeSafe`) is gated on: (a) validation suite pass, (b) running and re-baselining **both Chine M6 optimizer benchmarks**, and (c) verifying **no Stage 1 speed regression** below the existing ~1.8× GPU speedup.

### Phase 2 — Dense & Krylov Linear Solves and Implicit-Adjoint Convergence Loops
*Unlocks **Default** readiness for the remaining M1 row (`lam_hydro` sinkage–trim equilibrium + implicit gradients) and **Experimental $\rightarrow$ Default** progression for `Chine#178` **M2** (`rankine_fs` replacement, **C3**, **C4**), collapsing Chine's generic Swift `DualScalar` panel influence.*

1. **Profile `rankine_fs` & verify `#82` cause on Studio Balanced grids:** Measure exact CPU wall-time split between $O(N^2)$ assembly and $O(N^3)$ `dgesv_`, and test whether `BLASSetThreading(BLAS_THREADING_SINGLE_THREADED)` eliminates `#82` load sensitivity. If deterministic CPU `lu_solve` exceeds ~25% of equilibrium time—bounding end-to-end speedup below **M2**'s 3× gate by Amdahl's Law—target GPU mixed-precision blocked LU (`f32` `simdgroup_matrix` LU + 2–3 `df64` iterative-refinement steps) or near-field preconditioned GPU GMRES.
2. `map_2d` + deterministic `lu_solve` + cached-$LU^T$ matrix-free VJP.
3. `pcg_solve` (SPD) and `bicgstab_solve` (nonsymmetric, with synthesized linear vector transpose `[ precond_T ]` and `FAULT_NOCONVERGE` on primal/adjoint miss).
4. `converge` (`x0 tol max_iters [ step ]`) with relative residual `tol` (default `1e-8`, enforced via `lam check -grad`) and Implicit-Function-Theorem VJP via `bicgstab_solve` on $(I - J_x^T)\lambda = \bar{x}^*$.

### Phase 3 — Structured/Cut-Cell Stencils, Deterministic `scatter_add`, and Fixed-Budget `evolve`
*Unlocks **Experimental $\rightarrow$ Default** progression for `Chine#178` **V1, S1, U1** (VOF Stage 3, Seakeeping, URANS, **C5**, **C6**, **C7**, **C9**).*

1. `.lay` `shift3d` (periodic and zero-padded halo modes, zip-tuple multi-view forward fusion, and 2-dispatch `[N]T^K` adjoint accounting) + multi-target `[K](i32, T)` `scatter_add` lowered via deterministic sort-and-segment-reduce in `f32`/`df64` (with hoisted CSR transpose gather for loop-invariant mesh tables, **G5**), plus `at` $\leftrightarrow$ `scatter_add` $O(N + M)$ AD duality.
2. Mixed-precision defect-correction MG-PCG (`df64` outer defect + `df64` CG inner products wrapping `f32` Multigrid V-cycle sweeps, **C5**), plus host-built conservative frozen Stage 3 AMR/spatial lists paired with differentiable `.lay` cut-cell volume/aperture embedding (`[P]Panel -> [C]CutGeom`, **C9**).
3. `evolve` with a fixed `n_snaps` offline Revolve checkpoint ring (`O(1)` memory independent of step count, ~`1.5–6.1 GB` at 32 snapshots across `2M–8M` cells, targeting `<= 60–80 s` primal VOF runtime so the ~7× full-gradient polish step clears **V1**'s 10-minute gate, **C7**).

---

## 8. Companion Changes Required in `Chine#178`

To keep `Chine#178` (`docs/laminate-roadmap.md`) aligned with this v2 specification:

1. **Part 1 physics table:** Change Search hardware from `float32` to `f32/df64`.
2. **Part 1 duplicates table:**
   - **Kochin:** Target becomes **1 Laminate source** (compiled to Metal `f32`/`df64` + C99 `float64`), dropping the separate generic Swift `float64` version.
   - **Panel influence:** Keep generic Swift (`float64` + forward-mode `DualScalar` tangents for `rankine_fs`) through Phase 1; collapse to Laminate in Phase 2 (**M2**) once `rankine_fs` moves to Laminate (unless forward-mode JVP is added earlier).
3. **Part 1 order of work:**
   - **Step 1 (Provenance & validation export):** Include the fallback re-baseline rule if no historic v1 commit matches the shipped 9,089-line shader byte for byte, and export fixed-grid validation input meshes (including `hb`), `VALIDATION.md` reference data, and recorded baseline solver constants to `laminate-physics` (adding closed-form single-panel analytic checks there rather than freezing Chine `float64`/AD output fixtures).
   - **Step 3 (Remove duplicates):** Skip consolidating Kochin into a generic Swift implementation since Step 4 replaces it directly.
   - **Step 4 (Move Kochin & re-baseline `froude_blended` on v2):** Gate on **Laminate v2 Phase 1**, including a one-time re-baseline of both M6 benchmarks and a no-regression check on Stage 1's ~1.8× GPU speedup.
4. **G2, G4, and M1 row 1 (drop Chine-output parity clauses):** Delete comparisons against Chine's `float64` implementation and Chine's AD path from **G2** and **G4**, and remove **M1**'s first row (`R_W within 1e-6 of Chine's float64 value`). Numerical precision is checked by Metal vs. Laminate's 64-bit C99 oracle (`1e-6`), gradients by exhaustive step-scanned central FD on that C99 oracle (`lam check -grad`), and physics accuracy by the Michell, interference, EFD, and closed-form single-panel analytic benchmarks in `laminate-physics`.
5. **G6:** Adopt the fixture-scoped fault parity definition (no silent clamping; identical success on valid/extreme fixtures and identical `LaminateFault` codes on invalid fixtures) and state near-threshold `f32` vs `f64` boundary inputs as an explicit non-goal.
6. **M1 capabilities:** Replace `"needs no new capabilities beyond G1–G7"` with **C1, C2, and C8** for Phase 1 closed-form rows, and mark `lam_hydro`'s sinkage–trim root-finder row as requiring **C4** (Phase 2).
7. **Contingent G7 rule for M1:** Note on **G7** / **M1** that if Phase 1 Step 1's Stage 1 profile shows Kochin + adjoint is `< 33–40%` of Search stage wall time on Balanced grids (making a `1.5×` end-to-end stage speedup impossible from Kochin alone by Amdahl's Law), M1's speed gate becomes `>= 3×` on Kochin primal + adjoint with non-regressing Stage 1 time (or a wider batched GPU scope).
