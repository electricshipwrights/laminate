# Laminate v2 Roadmap: Value Smalltalk, Split Precision, `.lam` / `.lay` Stratification, and Solver AD

Status: proposal, 2026-12-13. Companion language and compiler roadmap to [`electricshipwrights/Chine#178`](https://github.com/electricshipwrights/Chine/pull/178) (`docs/laminate-roadmap.md`). Complete surface-language grammar and compiler contract: **[`docs/value-smalltalk.md`](value-smalltalk.md)**.

`Chine#178` defines the numerical gates (**G1–G7**), language capabilities (**C1–C9**), and physics benchmarks (**M1, M2, V1, S1, U1**) required before Chine relies on Laminate beyond Stage 1 `froude_blended` kernels. This document maps those requirements onto a concrete v2 design for Laminate that preserves its two core invariants:

1. **Zero-allocation, register-unboxed GPU/SIMD kernels** with transparent hardware cost ledgers (`lam stats`).
2. **Every valid program is source-to-source differentiable** (`lam grad`) without escaping to hand-written host adjoints.

---

## 1. Where Laminate v1 Hits Walls Against `Chine#178`

Evaluating Laminate v1 against **G1–G7** and **C1–C9** exposes eight structural limits in the current compiler (`pkg/ast/`, `pkg/lam/`):

1. **Concatenative stack plumbing hits an authoring, AD-bloat, and AST-optimization wall on multi-field solvers:**
   - On multi-variable physics and root-finding (`examples/geometry/geometry.lam`), **61% of tokens (`495 / 813`)** are pure stack-routing sigils (`^ _ ~ \ , . '`) and corpus-local `[plumb]` helpers (`~1`, `\^\`, `~\~\`), forcing humans and LLM agents to simulate deep tuple stacks token by token.
   - Because source-to-source `lam grad` threads its primal tape via stack-depth-indexed `bubbleDown`/`bubbleUp`/`dipN` chains, `bessel_j1_ratio` blows up from 65 primal tokens to **1,087 VJP tokens** (`@g4_clip_level_root` to **8,055 tokens**), and AST-level passes like structural-zero cotangent pruning (`0_adj`) shift stack heights and invalidate downstream tape offsets.
   - Anonymous binary pairs `(f64, (f64, f64))` and unlabeled stack inputs carry no struct, field, or parameter names for typed Swift codegen (**C8**).
2. **`float32`-only execution hides cancellation in `lam check` (blocks G2, G3, G4, C1):**
   - On a $10\text{ m}$ craft, $\text{ulp}_{\text{f32}}(5.0\text{ m}) \approx 4.8 \times 10^{-7}\text{ m}$. Subtracting two global `float32` vertex coordinates on a $1\text{ mm}$ foil leading-edge panel (`x1 - x0`) starts with **$4.8 \times 10^{-4}$ relative error**—48× above G2's `1e-5` gate and 480× above G4's `1e-6` AD gate.
   - In Kochin wave drag at $Fn = 0.20$ ($k_0 L = 25$), oblique wave phases reach $100\text{–}400\text{ rad}$ ($\text{ulp}_{\text{f32}}(200) \approx 1.5 \times 10^{-5}\text{ rad}$) before destructive bow/stern cancellation.
   - Because VM, C99, and Metal all run in `float32` today, all three lose the exact same digits and agree on the wrong answer in `lam check -backend all`. Worse, central finite differences (**G4**) on a `float32` primal hit a noise floor around $3 \times 10^{-5}\text{–}3 \times 10^{-4}$.
3. **Top-level `reduce` runs on a single GPU thread (blocks G7 and G2 on M1):**
   - When an entrypoint returns a scalar or tuple (such as Kochin $R_W$ or `lam_hydro` `(Vol, CB, BM_L)`), `CompileEntryNamed` (`pkg/lam/compile.go`) emits `gridThreads = 1` (or `64` for 64 Kochin modes), executing a sequential `float32` `for` loop per thread while >98% of an M-series GPU sits idle.
4. **Divergent failure semantics and fast-math flags (blocks G5, G6):**
   - Today C99 traps via `_Exit(3)` (fatal if linked into Chine) while Metal silently clamps out-of-bounds `at`, `sqrt(x < 0)`, and integer divide-by-zero. Meanwhile `lam pipeline` enables `-ffast-math` and `fastMathEnabled = YES`.
5. **Compile-time baked array sizes and flat `float32*` ABI (blocks C2, C8, C9):**
   - Array lengths are baked as integer literals into generated C/MSL, and all inputs—including `i32` and `bool`—cross a single `float32*` buffer (capping exact integers at $\pm 2^{24} = 16{,}777{,}216$ and requiring hand-written offset math in Swift).
6. **Gather-only model with $O(N \times M)$ `at` adjoints (blocks C6, C9):**
   - `at` differentiates to a one-hot array of length $N$, making reverse mode through an $M$-element neighbor gather cost $O(N \times M)$ work. There is no `scatter_add` for unstructured or cut-cell flux assembly.
7. **No convergence loops, linear solves, or checkpointed time adjoints (blocks C3, C4, C5, C7):**
   - `lam pipeline -schedule "..."` is an untyped CLI string outside the language that `lam grad` cannot differentiate, while unrolling iterative solvers onto a `scan` tape both exhausts memory and differentiates the $N$-step approximation rather than the converged root.
8. **No float/table partial evaluation or structural-zero AD pruning (bloats ABIs, `W_dyn`, and `df64` shaders):**
   - Today the compiler only folds `i32` `+ - *`. Pure constant expressions (`-1.0 / 15120.0`) and quadrature/lattice tables (`9 iota collect: [ :i | Geometry gaussPoint: i ]`) execute dynamically on every thread and penalize `W_dyn`, forcing callers to pass mathematical constant tables as host input buffers (`C8` bloat). Under v2's strict IEEE mode (`MTLMathModeSafe`) and `precise` `df64`, neither C99 nor Metal can constant-fold multi-op `df64` constants or eliminate `dx + 0.0` emitted by `lam grad` on `GradZero` branches (`-0.0 + 0.0 = +0.0`).

---

## 2. Value Smalltalk Frontend & Zero-Cost Static `Shape`s

Before adding v2 precision, `.lay`, or solver AD passes, Laminate replaces its concatenative frontend outright with **Value Smalltalk** (specified in [`docs/value-smalltalk.md`](value-smalltalk.md)):

- **Tonel-style definitions (`Receiver >> selector [ ... ]`) & `Shape`s:**
  - `Shape named: #Panel slots: #(p0 p1 p2 p3).` declares an unboxed compile-time `SymVal` product type (`0` SSA ops to construct via `Panel p0: ...` or read via `self p0`), while `{ a. b }` packs anonymous tuples.
  - `Type >> selector [ ... ]` defines zero-cost inlined helper plies (`self` receiver, static compile-time dispatch over an acyclic `(ReceiverShape, Selector)` DAG—supporting operator overloading like `Complex >> *` and `Vec3 >> +` with zero vtables or heap objects).
  - `Kernel >> selector [ ... ]` defines exported GPU/C99/Swift entrypoints whose keyword selectors map 1-for-1 onto labeled Swift APIs (**C8**).
- **Postcard precedence with math-safe binary sub-tiers:** **Unary** (`theta cos`, `panel f64`, `9 iota`) **> Binary** (`* / %` > `+ -` > `= ~= < > <= >=` > `& |`) **> Keyword** (`small select: maclaurin else: exact`).
- **Native Smalltalk eager MUX vs. lazy branch:** Value-argument `cond select: t else: f` lowers to an eager branchless hardware MUX (carrying per-value `fault_bits` tainting in §6.1), whereas block-argument `cond ifTrue: [ ... ] ifFalse: [ ... ]` lowers to structured control flow (`branch`).
- **Scope-local `| temps |`, immutable `[ :x | ... ]` block capture, & no non-local `^`:** `:=` binds only temporaries declared in the current method/block's `| ... |` bar (forbidding mutation of outer locals inside blocks), normalizing every ply directly into flat A-Normal Form for `SymVal` SROA, partial evaluation, and compact sigil-free `lam grad` output (`fooVjp:` / `foo:...vjp:`).

---

## 3. Precision Model: 64-Bit C/VM Oracle + Split `f32`/`df64` Metal (`C1`, `G2–G4`)

Apple Silicon CPUs execute native 64-bit IEEE `double` at full NEON/AMX speed, whereas Apple Metal Shading Language (`MSL`) has **no native `double` type**—only 1-cycle hardware `float` (`fma`), `precise` IEEE rounding control, and native 64-bit integers (`ulong`).

Rather than adding `-prec` compiler mode flags, Laminate v2 gives each target one canonical numerical semantics and adds two explicit unary precision-cast messages (`x f64` and `x f32`):

| Aspect | VM & Compiled C99 (`TargetC`) | Apple Metal GPU (`TargetMetal`) |
|---|---|---|
| **`f32` values** | Evaluated in 64-bit IEEE `double` (VM still tracks `f32` type tag for shape checking & `W_dyn`) | Native 32-bit `float` (4-byte buffers, 1× ALU cost) |
| **`f64` values** | Native 64-bit IEEE `double` (`f64` and `f32` casts are zero-op type transitions) | Unboxed **double-float `df64` `(float hi, float lo)`** (~48–49 bits of mantissa, ~`3.5e-15`, via `metal::precise::fma` `TwoProd`/`TwoSum` under `MTLMathModeSafe` and Cody–Waite transcendentals) |
| **`f64` buffer ABI** | `double*` (8 bytes/slot) | 8-byte IEEE-754 `double` (`device ulong*`), unpacked to `(hi, lo)` on load and packed on store in ~10 bit-ops so Swift passes `[Double]` to C99 and Metal with identical layout |
| **`f32` buffer ABI** | `double*` (8 bytes/slot—prevents `Float` input quantization in the 64-bit oracle; optional `-backend c-emu` uses `float*`) | `device float*` (4 bytes/slot, preserving VRAM bandwidth on 3D CFD grids) |

### Precision Rules

1. **Automatic G2/G3 verification in `lam check -backend all`:**
   - Because VM and C99 always evaluate in 64-bit `double`, `TargetC` is simultaneously the **ground-truth 64-bit oracle** for `lam check` (`VM vs C` checked at `1e-13`; `Metal vs C` checked against each entrypoint's `tol`) and **Chine's production CPU `float64` kernel library** where reverse-mode `vjp:` suffices.
   - **Tolerance gate (`G2` vs `G3`):** `tol` defaults to `1e-6` relative (**G2**). Setting `tol > 1e-6` in `problems.json` requires a linked written **G3** system error budget showing `< 1e-5` relative error on optimizer forces, derivatives, and assembled residuals, and `lam check` flags any loosened `tol > 1e-6` explicitly in its output.
   - **Implication for Chine Part 1 (`Kochin` vs `Panel influence`):**
     - **Kochin** is not used in Chine's `rankine_fs` Final Check, so Phase 1 collapses Kochin from 6 implementations down to **one** Laminate source (Metal `f32`/`df64` + C99 `double`), **after first exporting and freezing Chine's reference `float64` + AD fixtures** into version control.
     - **Panel influence** keeps its generic Swift `DualScalar` (`float64` + forward-mode `Dual3` tangent) implementation during Phase 1 because Stage 2's `rankine_fs` propagates forward-mode `DualScalar` tangents that cannot flow through a reverse-only `vjp:` C99 kernel; it collapses in **Phase 2 (`M2`)** when `rankine_fs` itself moves to Laminate (unless forward-mode JVP codegen is added earlier).
2. **Agent cost/accuracy feedback loop:**
   - `W_dyn` charges Metal-aligned weights according to static `f32` vs `f64` tags (`f32` ALU = `1.0`, SFU = `4.0`; `f64` ALU = `6.0`, SFU = `28.0`). Missing `f64` casts on thin panels or sums fail `lam check -backend all` against 64-bit C; blanket `f64` casts everywhere inflate `W_dyn` 6×.
3. **Polymorphic stdlib via untyped literals + strict runtime casts + `Shape`/tuple recursion:**
   - Float literals (`0.5`, `-0.1`, `3.141592653589793`) remain **untyped 64-bit constants** until paired with an operand (defaulting to `f32` only if unconstrained), materializing as full 2-limb `(hi, lo)` constants on Metal when paired with `f64`. Standard plies (`Float >> cis`, `Vec3 >> +`, `Geometry >> besselJ1K:dz:`) work unmodified at both `f32` and `f64`.
   - Runtime `f32` + runtime `f64` requires an explicit `f64` or `f32` unary message—preventing accidental viral `df64` promotion across a shader.
   - `f64` and `f32` recurse over arbitrarily nested `Tuple`s and `Shape`s (leaving `i32` and `bool` slots unchanged), so `panel f64` widens a whole composite `Panel` in one unary send. Widening `x: f32 -> df64(x, 0.0f)` on Metal emits **0 GPU instructions**.
   - In `lam grad`, `(f64)† = f32` and `(f32)† = f64`.
4. **Compile-time literal exponent range guard (`[1e-28, 1e35]`):**
   - Because `df64` retains `float32`'s 8-bit exponent range (its `lo` limb underflows below $2^{-102} \approx 2 \times 10^{-31}$), the compiler rejects nonzero float *literals* outside `[1e-28, 1e35]` so literal guard epsilons (such as `1e-30`) never silently lose their `lo` limb on Metal `df64`.

---

## 4. Two-Layer Stratification Inside `lam`: `.lam` (Plies) and `.lay` (Layups)

To add runtime buffer sizes (**C2**), linear solves (**C3, C5**), convergence loops (**C4**), scatters (**C6**), and checkpointed time loops (**C7**) without escaping to Swift—and without allowing illegal GPU programs like `[ :p | A luSolve: p ]` inside a per-thread `collect:`—Laminate splits cleanly into two file levels sharing the exact same Value Smalltalk grammar and compiled together by `lam`:

- **`.lam` (Ply — Per-thread Register Language):** Pure, bounded per-thread math over scalars, unboxed `Shape`s/`Tuple`s, **compile-time literal-sized** local register arrays (`9 iota` quadrature, `12 iota` per-cell root-finding, `19` LBM velocities), and read-only `at:` lookups into lexically captured buffer handles. **Zero runtime-sized loops, zero atomics, zero global barriers.**
- **`.lay` (Layup — Runtime `[N]` Buffer & Solver Language):** Value Smalltalk orchestration over **runtime-sized (`C2`) device/host buffers** (`MTLBuffer` / `double*`) and host control scalars, replacing `lam pipeline -schedule "..."`. **Zero elementwise buffer arithmetic**—all math lives in `.lam` plies (which can be sent directly to host scalars in `.lay` for `dt`, tolerances, and counters with 0 GPU dispatches, while buffer math must go through explicit dispatch messages) so `.lay` never hides unfused temporary buffer allocations.

| Property | `.lam` (Ply) | `.lay` (Layup) |
|---|---|---|
| **Values** | Per-thread registers (`SymVal`), `Shape`s/`Tuple`s & literal-sized local arrays | Runtime-sized `[N]T` buffers & host control scalars (`i32`, `bool`, `f64`) |
| **Array sizes** | Compile-time integer literals only (`9 iota`) | Symbolic runtime dimensions (`[N]Panel`, `[M]Mode`, `[N*N]f64`) |
| **Synchronization** | None (`O(1)` static register footprint per thread) | Explicit: each `.lay` stage message is a fused dispatch or solver call |
| **Codegen target** | Inlined into Metal compute shaders & SIMD C99 loops | Host/GPU command-buffer driver, buffer pool, and typed Swift API (`C8`) |
| **`lam stats` ledger** | `L_static` + `W_dyn` (per-thread ALU / SFU / `df64` ops) | Dispatches/step, DRAM bytes read+written, peak buffer & checkpoint RAM |

### 4.1 `.lam` Vocabulary Summary

- **Precision casts:** `x f64` and `x f32` (`Shape`- and `Tuple`-recursive unary messages).
- **Scoped to literal-sized local register arrays:** `n iota`, `arr collect: [ :x | ... ]`, `a with: b collect: [ :x :y | ... ]`, `arr inject: init into: [ :acc :x | ... ]`, `arr scan: init into: [ :acc :x | ... ]`, `arr rotate: k`, `arr sliceFrom: start dropLast: dropEnd`. Keeping local literal-sized `inject:into:` in `.lam` preserves single-pass register fusion for intra-cell work (e.g. summing 19 D3Q19 velocities into $(\rho, \mathbf{u})$ and immediately colliding $f^{\text{eq}}(\rho, \mathbf{u})$ without a DRAM round-trip, or 9-point Gauss quadrature on one panel).
- **Read-only buffer random access:** `at:` and `length` work both on local register arrays and on read-only `[N]T` buffer handles lexically captured from `.lay`.
- **Moved to `.lay`:** `shift3d:by:halo:` moves from per-thread `.lam` arrays up to runtime-sized `.lay` structured/block buffers (extended with `#periodic` and `#zero` halo boundary modes so structured and block-AMR stencils keep their $O(1)$ coalesced `shift3d: dims by: delta negated halo: mode` adjoint rather than falling back to `scatterAddFrom:using:`).

### 4.2 `.lay` Stage Vocabulary

`.lay` shares `.lam`'s syntax (`Corpus import: '...'.`, `Shape named:slots:.`, `Type >> selector [ ... ]`, `Kernel >> selector [ ... ]`), `{ ... }` zero-copy tuple routing (which packs equal-length `[N]` buffers and `shift3d:` views without copying memory), direct **host-scalar `.lam` ply sends** (executing scalar/`Shape` `.lam` methods on the host CPU for `dt`, counters, and step scaling with 0 GPU dispatches), plus **12 stage primitives**:

#### Fused Data-Parallel Dispatchers & Structured Views (0 forward intermediate DRAM buffers)

| Message Signature | Lowering |
|---|---|
| `buf collect: [ :a \| ... ]`<br>*(plus `a with: b collect: [ :x :y \| ... ]` and `n collectIota: [ :i \| ... ]`)* | 1 fused dispatch over `N` threads (`[ :a \| ... ]` maps `A -> B`, capturing outer buffers/scalars lexically; `buf` may be a `{ buf1. view2 }` zip-tuple of equal-length `[N]` buffers and `shift3d:` views). |
| `bufA collect2dWith: bufB do: [ :a :b \| ... ]` | 1 fused 2D dispatch over `N * M` threads (`A -> B -> C` $\rightarrow$ `[N*M]C`), e.g. dense BEM matrix assembly. |
| `buf shift3d: dims by: delta halo: mode` | Zero-copy 3D structured/block stencil view (`mode`: `#periodic` wrap or `#zero` padded halo). Multiple shifted views pack via `{ ... }` into a single `collect:`/`inject:into:` forward kernel (`0` forward DRAM buffers); see §5 for reverse-mode cotangent buffer accounting. |
| `buf inject: init into: [ :acc :a \| ... ]` | Fuses `[ :acc :a \| ... ]` straight into a deterministic 2-pass SIMD-group + threadgroup tree reduction. |
| `modes reduce2dWith: panels init: zero into: [ :m :p \| ... ]` | Fuses pair evaluation into a tiled / split-K 2D GPU reduction across all `M * P` threads (`-> [M]acc`)—fixing v1's 1-thread/64-thread occupancy bottleneck on Kochin and `froude_blended` with 0 `[M*P]` DRAM spill. |
| `dest scatterAddFrom: src using: [ :a \| ... ]` | Block maps each `A` in `[M]A` to `{ idx. delta }` or literal-sized `[K]{ idx. delta }` (e.g. `K = 2` for FVM face `{ owner. flux }` and `{ neighbor. flux negated }`). Because floating-point addition is non-associative (so atomic float accumulation varies with thread scheduling and violates **G5**, and MSL's `atomic_ulong` lacks `fetch_add`), Metal lowers `scatterAddFrom:using:` via **deterministic radix-sort by `(target_idx, source_rank)` + segmented tree reduction** in native `f32`/`df64`—hoisting a static **CSR transpose gather** outside solver/time loops whenever the index table is loop-invariant. |

#### Solvers & Multi-Dispatch Control Flow

| Message Signature | Semantics |
|---|---|
| `mat luSolve: rhs` | Solves dense $A x = b$ (`[N*N]f64`, `[N]f64 -> [N]f64`). **G5 determinism (#82):** Accelerate's `thread_api.h` defaults to `BLAS_THREADING_MULTI_THREADED` (where Accelerate chooses thread counts dynamically—a leading candidate for `#82`, to be confirmed by measurement in Phase 2 Step 1). `luSolve:` enforces bit-identity via `BLASSetThreading(BLAS_THREADING_SINGLE_THREADED)` (1 P-core + AMX on shared unified memory), fixed-block right-looking LU parallelized across disjoint `(row_tile, col_tile)` trailing blocks with single-threaded BLAS per tile, or **GPU mixed-precision blocked LU** (`f32` `simdgroup_matrix` LU + 2–3 `df64` iterative-refinement steps) if CPU solve time bounds **M2**'s 3× gate. Faults on singular pivot (**G6**). |
| `b pcgFrom: x0 tol: tol maxIters: maxIt operator: [ :x \| ... ] precond: [ :r \| ... ]`<br>`b bicgstabFrom: x0 tol: tol maxIters: maxIt operator: [ :x \| ... ] precond: [ :r \| ... ]` | Matrix-free Krylov solvers for SPD (`pcgFrom:...`) and nonsymmetric (`bicgstabFrom:...`) operators. Supports **mixed-precision defect correction** (`df64` outer defect $b - Ap$ + `df64` inner products wrapping `f32` Multigrid V-cycle sweeps) so **C5** hits `< 1e-6` relative residuals on 1000:1 air/water density jumps at `f32` VRAM bandwidth speed. Faults if relative residual `> tol` at `maxIt` (**G6**). |
| `x0 convergeTol: tol maxIters: maxIt step: [ :x \| ... ]` | Runs `step:` (`x -> { xNext. relRes }`) until dimensionless relative residual `relRes <= tol`; faults (`FAULT_NOCONVERGE`) if `maxIt` is exhausted (**G6**). `1e-8` is the recommended default `tol` in `f64`/`df64`, with actual gradient accuracy enforced by `lam check -grad` (**G4**). |
| `s0 evolveSteps: nSteps checkpoints: nSnaps step: [ :s \| ... ]` | Runs `nSteps` (runtime `i32`) of `step:` (`s -> sNext`) in persistent ping-pong buffers, using a fixed `nSnaps` checkpoint ring in reverse mode (**C7**, memory independent of `nSteps`). |
| `cond ifTrue: [ ... ] ifFalse: [ ... ]` | Host-dispatched structured conditional (only dispatches the chosen block). |

### 4.3 Compile-Time Partial Evaluation & Constant-Table Hoisting

Because `.lam` is pure, total, acyclic, and directly normalized to Value Smalltalk ANF temporaries, v2 runs a 64-bit partial-evaluation pass **ahead of `W_dyn` (`lam stats`), `lam grad`, and C99/Metal codegen**:

1. **Scalar constant folding (`Known op Known -> Known` in 64-bit) with value-carried `KnownFault`:**
   - Any primitive (`+ - * / % negated sin cos exp sqrt = ~= < > <= >= not & | f32 f64`) whose inputs are all compile-time `Known` evaluates at compile time in 64-bit float, charging **`0` `W_dyn`** and emitting exact 2-limb `(hi, lo)` `df64` literals on Metal (which LLVM will not fold under `precise` math).
   - Compile-time domain, divide-by-zero, or OOB `at:` operations produce a poisoned `KnownFault(bit)` value rather than aborting eagerly: a `Known(bool)` `select:else:` or unused temporary that discards the poisoned arm succeeds cleanly, and compilation fails **only** if a `KnownFault` reaches an output or remains live behind a dynamic condition (matching runtime `select:else:` fault semantics in §6.1).
2. **Constant `select:else:` and `ifTrue:ifFalse:` specialization (IEEE-safe dead-math elimination):**
   - When a `select:else:` or `ifTrue:ifFalse:` condition is `Known(bool)`, only the chosen arm is kept. Unlike `0.0 * x -> 0.0` (illegal under strict IEEE / **G6** when `x` is `NaN`), `(cx = 0) select: 0.0 else: expr` with a `Known` stencil or lattice weight legally drops the unused expression.
3. **Constant-array hoisting to Metal `constant` memory (`static const` in C99):**
   - When a top-level constant or literal-sized `.lam` array (e.g. `Gauss9 := 9 iota collect: [ :i | Geometry gaussPoint: i ].` or a 64-entry lookup table computed via a compile-time Newton root-finder in `stdlib`) evaluates to all-`Known` elements:
     - `Known` index lookups (`Gauss9 at: 0`) substitute the scalar/`Shape` constants directly into registers (`0` loads).
     - Dynamic runtime index lookups (`OppTable at: q`, e.g. D3Q19 bounce-back) hoist to a file-scope `constant` array in Metal's hardware `constant` cache (`static const` in C99)—**zero per-thread stack RAM and zero dummy table arguments in the Swift ABI (`C8`)**.
4. **Budgeted literal-fold unrolling & structural-zero AD pruning:**
   - Unrolling small `.lam` `inject:into:` folds (`9 iota` quadrature, `19` D3Q19 velocities, `12 iota` Pegasus) binds the loop index to `Known(0) .. Known(N-1)` per step, specializing quadrature weights and zero lattice components (`{-1, 0, +1}`) into straight-line register SSA. To prevent nested loops (e.g. `9 × 9` `df64` quadrature) from blowing out shader instruction cache and register pressure, unrolling is gated on a **cumulative product & AST op budget** (cumulative trip product `<= 32` and expanded op count `<= 512`), keeping outer loops as compact register `for` loops when exceeded.
   - `lam grad` distinguishes **structural zero cotangents** (`0_adj` from inactive inputs and `GradZero` comparisons) from runtime floats, eliding `dx + 0_adj -> dx` and `0_adj * y -> 0_adj` directly on ANF temporaries where strict IEEE compilers cannot.

---

## 5. Coupled Two-Level Reverse-Mode AD (`lam grad` on `.lay` + `.lam`)

Running `lam grad` on a `.lay` file differentiates the stage graph (`.lay -> .lay`, synthesizing `Kernel >> ... vjp: dOut`) and automatically invokes `.lam -> .lam` ANF reverse-mode AD on every referenced ply. Every `.lay` primitive has an exact source-to-source VJP:

| `.lay` Message | Reverse-Mode Lowering (`lam grad`) | Memory & Determinism |
|---|---|---|
| `collect:` / `collect2dWith:do:` | `collect:` $\rightarrow$ `collect:` of ply VJP; `collect2dWith:do:` $\rightarrow$ two `reduce2dWith:init:into:` dispatches summing row and column cotangents | Zero atomics; bit-identical (**G5**) |
| `shift3d:by:halo:` | `shift3d: dims by: delta halo: mode` $\rightarrow$ `shift3d: dims by: delta negated halo: mode` (for both `#periodic` and `#zero` modes). For a $K$-point nonlinear stencil (`K` views feeding one `collect:`), reverse mode runs `collect:` of the ply VJP into **1 intermediate `[N]T^K` partial-cotangent buffer** followed by a shifted-sum `collect:` (2 dispatches; linear constant stencils fuse to 1 zero-buffer dispatch). | Zero atomics and zero CSR tables; `.lay`'s `lam stats` ledger accounts the `[N]T^K` adjoint buffer explicitly |
| `inject:into:` / `reduce2dWith:init:into:` | `inject:into:` $\rightarrow$ `collect:` broadcasting $\overline{\text{acc}}$ into ply VJP; `reduce2dWith:init:into:` `(M, P) -> [M]` $\rightarrow$ transposed `reduce2dWith:init:into:` `(P, M) -> [P]` | Generates **zero-atomic GPU parallel reverse Kochin adjoint** automatically |
| `scatterAddFrom:using:` $\leftrightarrow$ `at:` | `(scatterAddFrom:using:)†` gathers $\bar{y}$ via `at:` into ply VJP; `.lam` `at:` gathers on captured `.lay` buffers differentiate to `.lay` `scatterAddFrom:using:` | Drops irregular gather VJP cost from $O(N \times M)$ to **$O(N + M)$**; zero atomics via CSR / sort-and-segment-reduce (**G5**) |
| `luSolve:` | Solves $A^T \lambda = \bar{x}$ reusing saved forward $LU$ factors in $O(N^2)$; sets $\bar{b} = \lambda$; fuses $-\lambda_i x_j$ straight into `reduce2dWith:init:into:` over the pair ply VJP | **$O(1)$ extra matrices** ($\bar{A}$ is never materialized when fused with `collect2dWith:do:`) |
| `pcgFrom:...` / `bicgstabFrom:...` | Solves $A^T \lambda = \bar{x}$ (`pcgFrom:...` reuses SPD `precond:`; `bicgstabFrom:...` synthesizes the zero-tape linear vector transpose `precondT:` $v \mapsto M^{-T}v$, with zero parameter gradient `GradZero` through `precond:`), then runs `operator:`'s VJP **once** at $(x^*, -\lambda)$. Raises `FAULT_NOCONVERGE` if adjoint solve misses `tol`. | **Zero Krylov steps taped**; nonsymmetric preconditioners transpose cleanly without differentiating wrt design params |
| `convergeTol:maxIters:step:` | **Implicit Function Theorem** at $x^*$: saves only $x^*$, solves $(I - J_x^T)\lambda = \bar{x}^*$ via `bicgstabFrom:...` on `step:`'s $x$-VJP at relative tolerance `tol_adj <= tol` (raising `FAULT_NOCONVERGE` on failure), then evaluates `step:`'s parameter VJP once at $x^*$. Because gradient error scales with $\kappa(I - J_x)\cdot\text{tol}$ (problem-dependent), `1e-8` is the default `tol` and **`lam check -grad` (`G4`) is the enforcement gate**. | **$O(1)$ memory**; gradient follows converged solution (**C4**) with FD-verified accuracy & failure reporting |
| `evolveSteps:checkpoints:step:` | **Offline Revolve binomial checkpointing** over `step:` forward/backward using a **fixed `nSnaps` buffer ring** (`O(1)` memory independent of `nSteps`, **C7**) | Fixed snapshot RAM: at $T = 4{,}096$ steps, `12` snapshots $\rightarrow$ `4.4×` extra forward steps ($5\cdot 4096 - \binom{17}{4} = 18{,}100$); `32` snapshots $\rightarrow$ `2.9×` ($3\cdot 4096 - \binom{35}{2} = 11{,}693$ steps) |

---

## 6. Unified Fault ABI (`G6`), Typed Swift Codegen (`C8`), and Grids (`C9`)

1. **Unified non-fatal fault word, value-carried `select:else:` tainting, & fixture-scoped parity (`G6`):**
   - Replaces C99 `_Exit(3)` and Metal silent clamping with a shared 32-bit atomic fault bitmask (`atomic_uint*` on Metal, `uint32_t*` on C99, VM fault mask):
     - `FAULT_DIV_ZERO` (int `/` or `%` by 0, float `/` by `0.0`)
     - `FAULT_DOMAIN` (`sqrt` on `x < -1e-6`)
     - `FAULT_NONFINITE` (`NaN` or `Inf` written to output—catches zero-area panels and `f32` overflow)
     - `FAULT_OOB` (`at:` or `scatterAddFrom:using:` index outside `[0, N)`)
     - `FAULT_NOCONVERGE` (`convergeTol:...`, `pcgFrom:...`, or `bicgstabFrom:...`—in either primal or adjoint pass—hit `maxIters`, or `luSolve:` hit a singular pivot)
   - **Fault semantics across eager `select:else:` and unused temporaries:** Because `cond select: t else: f` evaluates both operands eagerly, `/`, `%`, `sqrt`, and `at:` do **not** write `fault_bits` mid-expression. Instead, they execute safely in hardware (e.g. clamped read address for `at:`, dummy divisor `1` for integer `/`) and attach a per-value `uint` fault taint mask in `SymVal` (`0` on untainted SSA paths, OR'd across arithmetic). `select:else:` selects **both** the value and the taint mask (`cond ? t.fault : f.fault`), and unreferenced expressions discard both—so branchless guards like `(d = 0.0) select: 0.0 else: n / d` never set false faults, while any tainted or non-finite value reaching a buffer store, reduction, or scatter atomically ORs its bits into `fault_bits`.
   - **What G6 guarantees (plus optional `-backend c-emu` for CI & debugging):**
     - **No silent clamping:** Metal never turns OOB indices, `sqrt(x < -1e-6)`, division by zero, `NaN`, or unconverged solves into finite numbers; optimizers (IPOPT) always receive a `LaminateFault` and cut their step size.
     - **Fixture-set fault parity:** Every **valid** fixture (including G2's extreme thin-panel, waterline, and transom-corner geometries) must succeed without faulting on all backends—if Metal overflows `f32` or cancels a denominator to `0.0f` while 64-bit C succeeds on valid geometry, `lam check -backend all` flags it as a missing `f64` widening. Every **invalid-input** fixture (`NaN`, OOB index, exact zero-area degenerate panel, singular/unsolvable system) must raise the same `LaminateFault` code on all backends.
     - **Explicit non-goal & `-backend c-emu`:** Inputs engineered within `f32` roundoff of a trap boundary (`x ≈ -1e-6 ± 1e-7` in `sqrt`, dynamic magnitudes `> 3.4e38`, or a solve sitting right on `iter == maxIters`) may fault on split-precision Metal where 64-bit C succeeds. Alongside the primary 64-bit `c` oracle, an optional **`-backend c-emu`** compiles `f32` as C `float` and `f64` through the shared `df64` C/MSL helpers—enabling GPU-less Linux CI checks and isolating `f32`/`df64` precision issues from Metal compiler/SFU differences (note that Metal's hardware `sin`/`cos`/`exp` ULP still differs slightly from CPU `libm`).
   - Generated C99 and Metal libraries disable fast-math and FMA contraction by default: `clang -O3 -ffp-contract=off` (without `-ffast-math`) on C99, and `MTLCompileOptions.mathMode = .safe` + `mathFloatingPointFunctions = .precise` on Metal (replacing `fastMathEnabled`, deprecated in macOS 15), paired with `#pragma METAL fp math_mode(safe)` and `metal::precise::fma` inside `df64` helpers.
2. **Typed multi-buffer ABI, Swift bindings, and command-buffer batching (`lam compile -target swift`, `C8` + `G1` + `G7`):**
   - Emits deterministic headers containing `lam` compiler version + source tree SHA-256 (**G1**).
   - Generates `@frozen public struct` Swift types directly from `Shape named: #Panel slots: #(p0 p1 p2 p3)` declarations (with exact field names), binds `[N]f64` to `[Double]`/`MTLBuffer` on both backends, binds `[N]i32` to `[Int32]`/`MTLBuffer` (full 32-bit `Int32`, lifting v1's $\pm 2^{24}$ `float32` cap), and binds `[N]f32` to `[Float]`/`MTLBuffer` on Metal and `[Double]` on the 64-bit C99 oracle (with a generated `[Float]` convenience overload that widens `Float -> Double` when invoking the C99 oracle from `Float` host buffers). Exposes `Kernel >>` `.lay` entrypoints (plus `vjp:` adjoints) as labeled `throws` Swift methods raising `LaminateFault`.
   - Exposes an `encode(into: MTLCommandBuffer)` path alongside synchronous `run()` so Chine's Stage 1 can batch `froude_blended`, `Kochin`, and their `vjp:` dispatches into a single command buffer per IPOPT evaluation—amortizing macOS commit/wait latency (**G7**).
3. **Exhaustive step-scanned gradient verification & `vjp:` Metal parity (`lam check -grad`, `G4` + `G2`):**
   - Every synthesized `Kernel >> ... vjp: dOut` entrypoint is treated as a first-class fixture in `lam check -backend all`, enforcing `1e-6` Metal `vjp:` vs. 64-bit C99 `vjp:` parity (**G2**), bit-identical repeat runs (**G5**), and fixture fault parity (**G6**).
   - `lam check -grad` runs central finite differences on the **64-bit C99 primal** across **every active input coordinate** (all $3{,}072+$ vertex coordinates, zero sampling), scanning step sizes $h \in \{10^{-4}, 10^{-5}, 10^{-6}, 10^{-7}\} \cdot \max(1, |x_i|)$ and enforcing `<= 1e-5` relative median, `<= 1e-4` worst-case, and `<= 1e-6` agreement against **frozen reference `float64` AD fixtures exported from Chine before any Swift duplicate is deleted** (**G4**).
4. **Body-fitted, block-refined, and cut-cell meshes (`C9`):**
   - **Host vs. `.lay` division of labor (frozen conservative spatial lists):** `.lay` does not construct data-dependent buffer lengths. Discrete octree / block-AMR topology generation (cell boxes `[C]CellBox`, face connectivity `[F]FacePair`, structured block halos, and **conservative dilated panel-to-cell spatial candidate lists** padded beyond Stage 3's max shape displacement) lives **on the host in Swift**—built **once at the start of a Stage 3 solve** and held completely fixed across IPOPT iterations (rebuilding only on outer trust-region restarts) so discrete list/AMR changes never introduce objective jumps into IPOPT.
   - **Differentiable hull-to-grid embedding inside `.lay`:** Parametric hull and foil panels `[P]Panel` pass *into* `.lay`, where a differentiable geometry stage computes smoothed level-set / subcell-quadrature cut-cell volume fractions, face apertures, and wall normals (`panels embedSmoothCutCells: amrMesh` $\rightarrow$ `[C]CutGeom`, vanishing smoothly outside the $\sim \Delta x$ band for **V1**'s 5% FD gate). Bulk interior block stencils use `shift3d: dims by: delta halo: #zero`, while irregular cut-cell and coarse-fine AMR faces use `[N]i32` index tables + `at:`/`scatterAddFrom:using:`—allowing `lam grad` to propagate VOF fluid forces all the way back to `[P]dPanel` and design variables.

---

## 7. End-to-End Sketch Across Chine Modules

### M1: Kochin Wave Drag & Zero-Atomic GPU Adjoint (`kochin.lam` + `kochin.lay`)

```smalltalk
"kochin.lam — per-(mode, panel) df64 quadrature ply"
Shape named: #Complex slots: #(re im).

Complex >> normSq [
    self re sq + self im sq
]

KochinMode >> pairWithPanel: panel [
    "9-pt Gauss quadrature over `9 iota` in registers (f64 / Metal df64)"
    ...
]
```

```smalltalk
"kochin.lay — parallel 2D tree reduction across all M * P threads"
Corpus import: 'kochin.lam'.

Kernel >> kochinRwWeights: weights modes: modes panels: panels [
    | amps |
    amps := modes reduce2dWith: panels
                          init: (Complex re: 0.0 im: 0.0) f64
                          into: [ :mode :panel | mode pairWithPanel: panel ].
    (weights with: amps collect: [ :w :z | w * z normSq ])
        inject: 0.0 f64 into: [ :sum :rw | sum + rw ]
]
```

Running `lam grad -corpus kochin.lay -word Kernel>>kochinRwWeights:modes:panels:` synthesizes `Kernel >> kochinRwWeights:modes:panels:vjp:`, automatically transposing `reduce2dWith:init:into:` from `(M, P) -> [M]` to `(P, M) -> [P]` for a zero-atomic GPU adjoint.

**Kochin precision & G7 speed budget (estimates to verify before Stage 1 cutover):** Rather than paying `28×` `df64` SFU cost on redundant per-pair geometry, `kochin` precomputes panel quadrature geometry (`x1 - x0`, normals, areas) once in an `O(P)` `df64` `collect:` stage before `reduce2dWith:init:into:`. Inside the $O(M \times P)$ pair ply (~$128 \times 3{,}000 \times 4 \approx 1.5 \times 10^6$ quadrature evaluations), back-of-the-envelope op counts put full `df64` phase reduction + hybrid Horner `sincos`/`exp` (where tail polynomial terms $< 2^{-22}$ run as `f32` `lo`-limb FMAs) around ~0.15 GFLOPs FP32 (estimated `< 0.2 ms` of GPU ALU time on M-series silicon) while targeting M1's `1e-6` $R_W$ parity at wave hollows. Consequently, end-to-end **G7** (`>= 1.5×` at Chine's Search stage on Balanced grids) is expected to be gated primarily by **Amdahl's Law** (Kochin's baseline share of Stage 1 CPU time) and **Metal command-buffer latency** (estimated ~`0.15–0.25 ms` per synchronous commit/wait).

### M2: Free-Surface Rankine BEM (`rankine.lay`)

```smalltalk
Corpus import: 'rankine.lam'.

Rankine >> solvePhiPanels: panels bc: bc [
    | aMat rhs |
    aMat := panels collect2dWith: panels do: [ :pi :pj | pi influenceOn: pj ].
    rhs  := panels with: bc collect: [ :p :b | p rhsForBc: b ].
    aMat luSolve: rhs
]

Kernel >> rankineEquilibriumPanels: panels initAttitude: att0 [
    | eqAtt |
    eqAtt := att0 convergeTol: 1e-8
                     maxIters: 40
                         step: [ :att | Rankine eqStepAttitude: att panels: panels ].
    Rankine forcesForPanels: panels attitude: eqAtt
]
```

### V1: Mixed-Precision Defect-Correction VOF Time Polish (`vof.lay`)

```smalltalk
Corpus import: 'vof.lam'.

Buffer >> mgVcycleF32: mesh [
    "4-level f32 V-cycle across block buffers using #zero halo shift3d:by:halo:"
    ...
]

Buffer >> pressurePoissonOn: mesh from: p0 [
    "2-3 outer df64 defect corrections wrapping f32 MG-PCG sweeps"
    self pcgFrom: p0
             tol: 1e-7
        maxIters: 50
        operator: [ :p | p applyDivGrad: mesh ]
         precond: [ :r | r mgVcycleF32: mesh ]
]

Kernel >> vofStage3Panels: panels mesh: amrMesh init: state0 steps: nSteps [
    | cutMesh finalState |
    cutMesh := panels embedSmoothCutCells: amrMesh.
    finalState := state0 evolveSteps: nSteps
                         checkpoints: 32
                                step: [ :s | s vofStep: cutMesh ].
    finalState hullForceReduce: cutMesh
]
```

**V1 10-minute polish budget:** One optimizer polish iteration requires primal + Revolve `advance` recomputations (~`2.9×` at 32 snapshots) + the forward-tape and adjoint Poisson/flux sweep (~`3–4×`), totaling **~`7×` the cost of a single forward VOF run**—so the primal VOF run on `hb` must finish in **under ~60–80 seconds** to clear V1's 10-minute gate.

---

## 8. Phased Implementation Order

### Phase 1 — Value Smalltalk Frontend, Split Precision, `check -grad`, Core `.lay`, and Swift Codegen
*Replaces the concatenative v1 frontend first, then unlocks `Chine#178` **Part 1 Step 4** (`Kochin` + `vjp:`, collapsing Kochin to one Laminate Metal + C99 `double` source) and **closed-form M1** (panel influence primal/`vjp:` and fixed-waterline `lam_hydro` `Volume, CB, BM_L`). Generic Swift `DualScalar` panel influence stays until Phase 2 (`M2`), and `lam_hydro`'s sinkage–trim root-finder waits for Phase 2 `convergeTol:maxIters:step:` (`C4`).*

1. **Value Smalltalk frontend, static `Shape`s, ANF `lam grad`, & clean `examples/` cutover ([`docs/value-smalltalk.md`](value-smalltalk.md)):** Replace the concatenative tokenizer/parser (`pkg/ast/`) with Value Smalltalk (`Corpus import:`, `Shape named:slots:`, `Type >> selector [ ... ]`, `Kernel >> selector [ ... ]`, `[ :x | ... ]` blocks, `{ ... }` tuples, math-safe binary precedence, and identifier-length-invariant `L_static`); lower through `SymVal` SROA (`pkg/lam/compile.go`), `vm.go` (`W_dyn`), and ANF source-to-source `lam grad` (`pkg/lam/grad.go`); port all compiler tests, `examples/geometry`, `examples/stencil3d`, and interactive docs (`scripts/build_docs.py`).
2. **Split precision (`C1`, `G2–G4`):** `f32`/`f64` `Shape`- and `Tuple`-recursive unary casts, 64-bit `double` VM & C99 oracle, optional `-backend c-emu` (`float` + `df64` in C for headless CI and divergence localization), Metal `df64` arithmetic/transcendentals + IEEE `double` (`ulong`) buffer unpack/pack, live-GPU `df64` non-contraction tests under `MTLMathModeSafe`, `[1e-28, 1e35]` literal range guard, `W_dyn` `df64` weights, and per-problem `tol` (requiring a linked G3 budget whenever `tol > 1e-6`).
3. **Compile-time partial evaluation & AD zero-pruning:** 64-bit ANF constant folding with value-carried `KnownFault` ahead of `W_dyn`/`grad`/codegen, `Known(bool)` `select:else:`/`ifTrue:ifFalse:` specialization, hoisting `Known` tables to Metal `constant` / C99 `static const` memory, op-budgeted literal-fold unrolling (cumulative trip product `<= 32`, `<= 512` ops), and structural-zero (`0_adj`) cotangent elision in `lam grad`.
4. **Fault, IEEE, and exhaustive gradient gates (`G4`, `G5`, `G6`):** Value-carried `select:else:`-safe `fault_bits` ABI across VM, C99 (`-ffp-contract=off`), `c-emu`, and Metal (`MTLMathModeSafe` + `MTLMathFloatingPointFunctionsPrecise`); `lam check -grad` full-coordinate step-scanned central-FD harness against 64-bit C99; and `vjp:` entrypoints checked as first-class Metal parity fixtures in `lam check -backend all`.
5. **Core `.lay` compiler + AD (`C2`) & physics corpus migration:** Runtime-sized `[N]T` buffers, native `[N]i32` ABI, host-scalar `.lam` ply sends, `collect:`, `with:collect:`, `collectIota:`, `inject:into:`, `reduce2dWith:init:into:`, and coupled `.lay`/`.lam` `lam grad` + `lam stats`. Migrate `examples/` and `laminate-physics` (`froude`, `kochin`) to `.lam` + `.lay`.
6. **Chine Stage 1 profiling, frozen reference fixtures, & Swift bindings (`C8`, `G1`, `G7`):** Export frozen `float64` + AD fixtures from Chine and check Stage 1's Kochin Amdahl/G7 share (**stop rule:** a `>= 1.5×` end-to-end Stage 1 speedup from Kochin alone requires Kochin + adjoint to be `> 33%`, practically `>= 40%`, of Stage 1 wall time; otherwise scope **G7** to `>= 3×` Kochin primal+adjoint speedup with non-regressing Stage 1 time or batch a wider Stage 1 set). Ship `lam compile -target swift` generating `@frozen public struct` `Shape`s, labeled Swift methods (`encode(into: MTLCommandBuffer)` + `run()`), `LaminateFault` error handling, and SHA-256 provenance headers.

### Phase 2 — Dense & Krylov Linear Solves and Implicit-Adjoint Convergence Loops
*Unlocks the remaining M1 row (`lam_hydro` sinkage–trim equilibrium + implicit gradients), `Chine#178` **M2** (`rankine_fs` replacement, **C3**, **C4**), and collapses Chine's generic Swift `DualScalar` panel influence.*

1. **Profile `rankine_fs` & verify `#82` cause on Studio Balanced grids:** Measure exact CPU wall-time split between $O(N^2)$ assembly and $O(N^3)$ `dgesv_`, and test whether `BLASSetThreading(BLAS_THREADING_SINGLE_THREADED)` eliminates `#82` load sensitivity. If deterministic CPU `luSolve:` exceeds ~25% of equilibrium time—bounding end-to-end speedup below **M2**'s 3× gate by Amdahl's Law—target GPU mixed-precision blocked LU (`f32` `simdgroup_matrix` LU + 2–3 `df64` iterative-refinement steps) or near-field preconditioned GPU GMRES.
2. `collect2dWith:do:` + deterministic `luSolve:` + cached-$LU^T$ matrix-free VJP.
3. `pcgFrom:...` (SPD) and `bicgstabFrom:...` (nonsymmetric, with synthesized linear vector transpose `precondT:` and `FAULT_NOCONVERGE` on primal/adjoint miss).
4. `convergeTol:maxIters:step:` with relative residual `tol` (default `1e-8`, enforced via `lam check -grad`) and Implicit-Function-Theorem VJP via `bicgstabFrom:...` on $(I - J_x^T)\lambda = \bar{x}^*$.

### Phase 3 — Structured/Cut-Cell Stencils, Deterministic `scatterAddFrom:using:`, and Fixed-Budget `evolveSteps:checkpoints:step:`
*Unlocks `Chine#178` **V1, S1, U1** (VOF Stage 3, Seakeeping, URANS, **C5**, **C6**, **C7**, **C9**).*

1. `.lay` `shift3d:by:halo:` (`#periodic` and `#zero` halo modes, `{ ... }` zip-tuple multi-view forward fusion, and 2-dispatch `[N]T^K` adjoint accounting) + multi-target `[K]{ idx. delta }` `scatterAddFrom:using:` lowered via deterministic sort-and-segment-reduce in `f32`/`df64` (with hoisted CSR transpose gather for loop-invariant mesh tables, **G5**), plus `at:` $\leftrightarrow$ `scatterAddFrom:using:` $O(N + M)$ AD duality.
2. Mixed-precision defect-correction MG-PCG (`df64` outer defect + `df64` CG inner products wrapping `f32` Multigrid V-cycle sweeps, **C5**), plus host-built conservative frozen Stage 3 AMR/spatial lists paired with differentiable `.lay` cut-cell volume/aperture embedding (`panels embedSmoothCutCells: amrMesh` $\rightarrow$ `[C]CutGeom`, **C9**).
3. `evolveSteps:checkpoints:step:` with a fixed `nSnaps` offline Revolve checkpoint ring (`O(1)` memory independent of step count, targeting `<= 60–80 s` primal VOF runtime so the ~7× full-gradient polish step clears **V1**'s 10-minute gate, **C7**).

---

## 9. Companion Changes Required in `Chine#178`

To keep `Chine#178` (`docs/laminate-roadmap.md`) aligned with this v2 design:

1. **Part 1 physics table:** Change Search hardware from `float32` to `f32/df64`.
2. **Part 1 duplicates table:**
   - **Kochin:** Target becomes **1 Laminate Value Smalltalk source** (compiled to Metal `f32`/`df64` + C99 `float64`), dropping the separate generic Swift `float64` version.
   - **Panel influence:** Keep generic Swift (`float64` + forward-mode `DualScalar` tangents for `rankine_fs`) through Phase 1; collapse to Laminate in Phase 2 (**M2**) once `rankine_fs` moves to Laminate (unless forward-mode JVP is added earlier).
3. **Part 1 order of work:**
   - **Step 1 (Provenance):** Freeze reference `float64` + AD fixtures before removing any Swift duplicates.
   - **Step 3 (Remove duplicates):** Skip consolidating Kochin into a generic Swift implementation since Phase 1 replaces it directly.
   - **Step 4 (Move Kochin to Laminate):** Gate on **Laminate v2 Phase 1** (including the Stage 1 Amdahl/G7 check) rather than v1 passing G1–G6.
4. **G2 and G4:** Replace comparisons against live `"Chine's float64 implementation"` and `"Chine's AD path"` with **Laminate's 64-bit C99 oracle + frozen reference fixtures exported from Chine**.
5. **G6:** Adopt the fixture-scoped fault parity definition (no silent clamping; identical success on valid/extreme fixtures and identical `LaminateFault` codes on invalid fixtures) and state near-threshold `f32` vs `f64` boundary inputs as an explicit non-goal.
6. **M1 capabilities:** Replace `"needs no new capabilities beyond G1–G7"` with **C1, C2, and C8** for Phase 1 closed-form rows, and mark `lam_hydro`'s sinkage–trim root-finder row as requiring **C4** (Phase 2).
