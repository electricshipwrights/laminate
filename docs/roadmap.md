# Laminate v2 Roadmap: Scala-Lite `.lam`, Typed `.lay`, Split Precision, and Solver AD

Status: proposal, 2026-12-15. Language and compiler roadmap paired with [`electricshipwrights/Chine#178`](https://github.com/electricshipwrights/Chine/pull/178) (`docs/laminate-roadmap.md`). **Where this document differs from `Chine#178`, this roadmap takes precedence** (see §9 for the companion edits to `Chine#178`). Complete surface-language grammar, type rules, and AD contract: **[`docs/language.md`](language.md)**.

`Chine#178` motivates the numerical gates (**G1–G7**), language capabilities (**C1–C9**), and physics benchmarks (**M1, M2, V1, S1, U1**) required before Chine relies on Laminate beyond Stage 1 `froude_blended` kernels. This document maps those requirements onto a concrete v2 design for Laminate that preserves its two core invariants:

1. **Zero-allocation, register-unboxed GPU/SIMD kernels** with transparent hardware cost ledgers (`lam stats`).
2. **Every valid program is source-to-source differentiable** (`lam grad`) without escaping to hand-written host adjoints.

---

## 1. Where Laminate v1 Hits Walls Against `Chine#178`

Evaluating Laminate v1 against **G1–G7** and **C1–C9** exposes eight structural limits in the original concatenative compiler (`pkg/ast/`, `pkg/lam/`):

1. **Concatenative stack plumbing hits an authoring, AD-bloat, and AST-optimization wall on multi-field solvers:**
   - On multi-variable physics and root-finding (`examples/geometry/geometry.lam`), **61% of tokens (`495 / 813`)** were pure stack-routing sigils (`^ _ ~ \ , . '`) and corpus-local `[plumb]` helpers (`~1`, `\^\`, `~\~\`), forcing humans and LLM agents to simulate deep tuple stacks token by token.
   - Because source-to-source `lam grad` threaded its primal tape via stack-depth-indexed `bubbleDown`/`bubbleUp`/`dipN` chains, `bessel_j1_ratio` blew up from 65 primal tokens to **1,087 VJP tokens** (`@g4_clip_level_root` to **8,055 tokens**), and AST-level passes like structural-zero cotangent pruning (`0_adj`) shifted stack heights and invalidated downstream tape offsets.
   - Anonymous binary pairs `(f64, (f64, f64))` and unlabeled stack inputs carried no struct, field, or parameter names for typed Swift codegen (**C8**).
2. **`float32`-only execution hides cancellation in `lam check` (blocks G2, G3, G4, C1):**
   - On a $10\text{ m}$ craft, $\text{ulp}_{\text{f32}}(5.0\text{ m}) \approx 4.8 \times 10^{-7}\text{ m}$. Subtracting two global `float32` vertex coordinates on a $1\text{ mm}$ foil leading-edge panel (`x1 - x0`) starts with **$4.8 \times 10^{-4}$ relative error**—48× above G2's `1e-5` gate and 480× above G4's `1e-6` AD gate.
   - In Kochin wave drag at $Fn = 0.20$ ($k_0 L = 25$), oblique wave phases reach $100\text{–}400\text{ rad}$ ($\text{ulp}_{\text{f32}}(200) \approx 1.5 \times 10^{-5}\text{ rad}$) before destructive bow/stern cancellation.
   - When VM, C99, and Metal all run in `float32`, all three lose the exact same digits and agree on the wrong answer in `lam check -backend all`, while central finite differences (**G4**) hit a `float32` noise floor around $3 \times 10^{-5}\text{–}3 \times 10^{-4}$.
3. **Top-level `reduce` runs on a single GPU thread (blocks G7 and G2 on M1):**
   - When an entrypoint returns a scalar or tuple (such as Kochin $R_W$ or `lam_hydro` `(Vol, CB, BM_L)`), v1 emitted `gridThreads = 1` (or `64` for 64 Kochin modes), executing a sequential `float32` `for` loop per thread while >98% of an M-series GPU sat idle.
4. **Divergent failure semantics and fast-math flags (blocks G5, G6):**
   - v1 C99 trapped via `_Exit(3)` (fatal if linked into Chine) while Metal silently clamped out-of-bounds indexing, `sqrt(x < 0)`, and integer divide-by-zero, and `lam pipeline` enabled `-ffast-math` / `fastMathEnabled = YES`.
5. **Compile-time baked array sizes and flat `float32*` ABI (blocks C2, C8, C9):**
   - Array lengths were baked as integer literals into generated C/MSL, and all inputs—including `i32` and `bool`—crossed a single `float32*` buffer (capping exact integers at $\pm 2^{24} = 16{,}777{,}216$ and requiring hand-written offset math in Swift).
6. **Gather-only model with $O(N \times M)$ index adjoints (blocks C6, C9):**
   - Random-access indexing differentiated to a one-hot array of length $N$, making reverse mode through an $M$-element neighbor gather cost $O(N \times M)$ work, with no `scatterAdd` for unstructured or cut-cell flux assembly.
7. **No convergence loops, linear solves, or checkpointed time adjoints (blocks C3, C4, C5, C7):**
   - `lam pipeline -schedule "..."` was an untyped CLI string outside the language that `lam grad` could not differentiate, while unrolling iterative solvers onto a `scan` tape both exhausted memory and differentiated the $N$-step approximation rather than the converged root.
8. **No float/table partial evaluation or structural-zero AD pruning (bloats ABIs, `W_dyn`, and `df64` shaders):**
   - Folding only `i32` `+ - *` forced pure constant expressions (`-1.0 / 15120.0`) and quadrature/lattice tables (`Gauss9`) to execute dynamically or cross host input buffers (**C8** bloat), while strict IEEE (`MTLMathModeSafe`) and `precise` `df64` prevent LLVM/Metal from eliminating `dx + 0.0` emitted on zero-gradient branches (`-0.0 + 0.0 = +0.0`).

---

## 2. Braced Scala-Lite `.lam` & Typed `.lay` Frontend

Laminate replaces its concatenative frontend with a **braced Scala-inspired language** stratified cleanly across untyped `.lam` math files and fully typed `.lay` layout/schedule/AD files (complete grammar, dispatch rules, and `L_static` ledger in **[`docs/language.md`](language.md)**):

- **Hard `.lam` / `.lay` separation with one shared expression grammar:**
  - **`.lam` (untyped Scala-lite value math):** Contains `package`, Scala package `import`s (`import stdlib.complex.*`), untyped `case class` shapes (`case class Complex(re, im) { ... }`), nominal-only `extension` blocks (`extension (x: Float) { ... }`, `extension (x: Num) { ... }`), top-level `val` constant tables, and untyped `def` functions. **`.lam` never depends on `.lay`: no storage or dimension types (`F32`, `F64`, `I32`, `Buf`, `View`, `[M, N]`), no `kernel def`, and no `@grad` ever appear in `.lam`.**
  - **`.lay` (typed Scala layout, schedule, solvers & AD):** Every `case class`, `def`, `kernel def`, and `extension` carries explicit symbolic dimension parameters (`[M, N]`, usable directly as runtime `I32` witnesses in `.lay` expressions) or bounded value-type parameters (`[T: Float]`, `[T: Val]` on non-kernel declarations) and concrete types (`F32`, `F64`, `I32`, `Bool`, `Arr[T, K]`, `View[T, N]`, `Buf[T, N]`, `Buf2D[T, M, N]`). Same-directory `foo.lam` and `foo.lay` merge into one package scope automatically (`foo.lay` sees all of `foo.lam` with zero self-imports).
- **`Shape[T]` auto-lifting & companion heterogeneous layout refinement:** Every `.lam` `case class Name(f1, ..., fk)` lifts into `.lay` as a 1-parameter uniform type constructor `Name[T]` (`Complex[F64]`, `Vec3[F32]`, `Panel[Vec3[F64]]`, `Dual2[PanelGeom]`), while companion `foo.lay` may refine heterogeneous `.lam` structs (`PanelGeom`, `FacePair`) with concrete field types (inheriting all `.lam` value methods) or declare buffer-bundle containers (`AMRMesh[C, F]`, `VOFState[C]`).
- **Single-receiver static acyclic dispatch & compile-time-only `{ params => ... }` lambdas:** Method and operator calls resolve solely on the static receiver (`Float`/`Int` $\rightarrow$ `Num`, or exact `case class`/`Arr`/`View`/`Buf` tag) over an acyclic call DAG, with `{ (a, b) => ... }` automatic tuple untupling, targeted diagnostics for unsupported Scala constructs (`var`, `while`, `match`, `_ + _`, `.scanLeft`), and `0` runtime closure allocation.
- **Eager hardware MUX vs. lazy structured branch:** `select(cond, onTrue, onFalse)` evaluates eagerly into a branchless MUX (with per-thread `a && b` and `a || b` lowering to fault-masking `select(a, b, false)` and `select(a, true, b)`), whereas `if (cond) { ... } else { ... }` lowers to lazy structured control flow (`View` results disallowed on `if/else`; host stage branches accounted explicitly in `lam stats`).
- **Pure SSA `val`s & in-memory `@grad` synthesis (zero mangled names, zero checked-in sidecar files):** Every block is a brace-delimited sequence of `val` bindings (supporting `val (a, b) = pair` destructuring) ending in a result expression. Marking `@grad` on a `.lay` `def` or `kernel def` synthesizes immutable multi-call-reusable `fn.Tape`, float-only `fn.Grad`, `fn.fwd`, `fn.bwd`, and `fn.vjp` in memory at compile time (`lam grad foo.lay` dumps readable `.lay` `grad <fn> { ... }` code for inspection, and hand-written `grad <fn> { ... }` blocks in `.lay` override automatic generation).

---

## 3. Precision Model: 64-Bit C/VM Oracle + Split `f32`/`df64` Metal (`C1`, `G2–G4`)

Apple Silicon CPUs execute native 64-bit IEEE `double` at full NEON/AMX speed, whereas Apple Metal Shading Language (`MSL`) has **no native `double` type**—only 1-cycle hardware `float` (`fma`), `precise` IEEE rounding control, and native 64-bit integers (`ulong`).

Rather than adding `-prec` compiler mode flags, Laminate v2 gives each target one canonical numerical semantics and provides recursive `.toF64` and `.toF32` conversion methods:

| Aspect | VM & Compiled C99 (`TargetC`) | Apple Metal GPU (`TargetMetal`) & `c-emu` |
|---|---|---|
| **`F32` values** | Evaluated in 64-bit IEEE `double` (VM tracks `F32` tag for type checking & `W_dyn`) | Native 32-bit `float` (4-byte buffers, 1× ALU cost) |
| **`F64` values** | Native 64-bit IEEE `double` (`.toF64` and `.toF32` are zero-op type transitions) | Unboxed **double-float `df64` `(float hi, float lo)`** (~48–49 bits of mantissa, ~`3.5e-15`, via `metal::precise::fma` `TwoProd`/`TwoSum` under `MTLMathModeSafe` and Cody–Waite transcendentals) |
| **`F64` buffer ABI** | `double*` (8 bytes/slot) | 8-byte IEEE-754 `double` (`device ulong*` on Metal, `double*` on `c-emu`), unpacked to `(hi, lo)` on load and packed on store in ~10 bit-ops so Swift passes `[Double]` to C99 and Metal with identical layout |
| **`F32` buffer ABI** | `double*` (8 bytes/slot—prevents `Float` input quantization in the 64-bit oracle) | `device float*` / `float*` (4 bytes/slot, preserving VRAM bandwidth on 3D CFD grids) |

### Precision & Independent Physics Validation Rules

1. **Oracle parity (`G2`/`G3`) + physics validation in `laminate-physics` (no Chine bit-parity gate):**
   - Because VM and C99 always evaluate in 64-bit `double`, `TargetC` is simultaneously the **ground-truth 64-bit numerical oracle** for `lam check` (`VM vs C` checked at `1e-13`; `Metal vs C` checked against each entrypoint's `tol`) and **Chine's production CPU `float64` kernel library** where reverse-mode `.vjp` suffices.
   - **Tolerance gate (`G2` vs `G3`):** `tol` defaults to `1e-6` relative (**G2**). Setting `tol > 1e-6` in `problems.json` requires a linked written **G3** system error budget showing `< 1e-5` relative error on optimizer forces, derivatives, and assembled residuals, and `lam check` flags any loosened `tol > 1e-6` explicitly in its output.
   - **Validation data rather than frozen Chine solver outputs:** The goal is to match or beat physical validation benchmarks—not to reproduce Chine's existing floating-point rounding bit for bit:
     - **Moves to `laminate-physics`** *(after verifying matching repository visibility for third-party reference tables and `hb` design geometries)*: the validation reference data behind Chine's `docs/VALIDATION.md` (Michell, Kajitani, EFD tables, Lamb–Havelock, etc.), exported fixed-grid panel mesh inputs for each case, tight **analytic closed-form checks** (such as single-panel integrals to catch `< 0.6%` formula bugs below full-hull benchmark tolerances), and the recorded `"current solver"` numbers from `Chine#178` as static constants.
     - **Stays in Chine:** Pipeline-level **G7** and `"final design's drag within 0.1%"`, V1's `hb` optimizer-direction gate, and the **M6** optimization benchmarks (which undergo a one-time re-baseline + speed no-regression check when kernels regenerate within validation tolerance).
   - **Implication for Chine Part 1 (`Kochin`, `froude_blended`, & `Panel influence`):**
     - **Kochin** is not used in Chine's `rankine_fs` Final Check, so Phase 1 collapses Kochin from 6 implementations down to **one** Laminate `.lam` + `.lay` source (Metal `f32`/`df64` + C99 `double`), gated on `laminate-physics` Michell / interference validation + closed-form checks + **G2/G4/G5/G6/G7**.
     - **Stage 1 `froude_blended`** expresses shared-tape 2-tangent `Dual2` body/wake assembly directly in `froude.lay` via `@grad def quad1Img` (`quad1Img.fwd` + two `quad1Img.bwd` calls + synthesized `Grad.dot(...)` unboxed in per-thread GPU registers), retiring `gen_chine_froude_shaders.py` MSL string-scraping (**C8**).
     - **Stage 2 `rankine_fs` panel influence** keeps its generic Swift `DualScalar` (`float64` + forward-mode `Dual3` tangent) implementation during Phase 1 and collapses in **Phase 2 (`M2`)** when `rankine_fs` itself moves to Laminate `.lay`.
2. **Agent cost/accuracy feedback loop:**
   - `W_dyn` charges Metal-aligned weights according to static `F32` vs `F64` tags (`F32` ALU = `1.0`, SFU = `4.0`; `F64` ALU = `6.0`, SFU = `28.0`). Missing `.toF64` conversions on thin panels or sums fail `lam check -backend all` against 64-bit C; blanket `.toF64` conversions everywhere inflate `W_dyn` 6×.
3. **Polymorphic `.lam` stdlib + expected-type `.lay` literals (no `0.0f` tax):**
   - In `.lay`, bare float literals (`0.0`, `-6.0`, `(1.0, 0.0)`) adopt expected `F32` or `F64` context directly; in `.lam`, float literals remain polymorphic 64-bit constants across `val` bindings, tuple/`case class` slots, and top-level tables (`Gauss9`), specializing per call site so `.lam` libraries work unmodified at both `F32` and `F64`.
   - Runtime `F32` + runtime `F64` requires an explicit `.toF64` or `.toF32` conversion—preventing accidental viral `df64` promotion across a shader.
   - On a direct scalar `F32`/`F64` or `I32` receiver (`i.toF64 / N.toF64`), `.toF64` and `.toF32` convert directly to `F64`/`F32`; on composite tuples, `Arr`s, and value `case class`es, they convert float leaves recursively while leaving `I32` and `Bool` fields unchanged (`0` GPU instructions to widen `x: F32 -> df64(x, 0.0f)` on Metal). On float leaves, `(toF64)† = toF32` and `(toF32)† = toF64`.
4. **Precision-scoped compile-time literal exponent range guard:**
   - Because `df64` retains `float32`'s 8-bit exponent range (its `lo` limb underflows below $2^{-102} \approx 2 \times 10^{-31}$), nonzero float literals specialized to `F64` must lie in **`[1e-28, 1e35]`** so literal guard epsilons never silently lose their `lo` limb on Metal `df64` (literals specialized to `F32` enforce IEEE normal `float32` range `[1.18e-38, 3.40e38]`).

---

## 4. Stratified `.lam` (Plies) and `.lay` (Layups) With Explicit `View` / `Buf` Cost Types

To support runtime buffer sizes (**C2**), linear solves (**C3, C5**), convergence loops (**C4**), scatters (**C6**), and checkpointed time loops (**C7**) without escaping to Swift—and without hidden multi-dispatch DRAM temporaries or mysterious fusion cliffs—Laminate stratifies per-thread math from buffer orchestration:

- **`.lam` (Ply — Untyped Per-Thread Register Math):** Pure, bounded per-thread math over scalars, `(a, b)` tuples, `case class` shapes, and **compile-time literal-sized** `Arr` register arrays (`0 until 9` quadrature, `0 until 12` Pegasus root-finding, `19` LBM velocities). **Zero types, zero kernels, zero `@grad`, zero runtime-sized loops, zero atomics, zero global barriers.**
- **`.lay` (Layup — Typed Runtime `[N]` Views, Buffers & Solvers):** Fully typed orchestration over `View[T, N]` (guaranteed `0` DRAM bytes, `0` dispatches), `Buf[T, N]` / `Buf2D[T, M, N]` (materialized DRAM buffers accounted in `lam stats`), `Solver.*` primitives, `kernel def` entrypoints, and `@grad` declarations.

### 4.1 `.lam` Vocabulary Summary

- **Precision conversions:** `x.toF64` and `x.toF32` (scalar `Float`/`I32` conversion; recursive over float leaves of tuples, `Arr`s, and value `case class`es).
- **Literal-sized register `Arr` combinators & implicit equation AD (`x.solves`):** `Arr(e0, e1, ...)`, `0 until K`, `arr(idx)`, `arr.size`, `arr.rotate(k)`, `arr.slice(from, dropLast)`, `arr.map { x => ... }`, `a.zip(b)`, `arr.foldLeft(init) { (acc, x) => ... }`, `arr.scan(init) { (acc, x) => ... }` (`K`-element post-step scan), and `x.solves(resTol) { s => ... }` (declares the residual equation $r(x) = 0$ satisfied by a $1 \le K \le 4$ float value `x` computed by ordinary `.lam` solver code such as `stdlib` `pegasusRoot`, checking $\max_i |r_i(x)| \le \text{resTol}$ via `FAULT_NOCONVERGE` and propagating $O(1)$-register Implicit-Function-Theorem adjoints into closure captures with `0` solver steps taped). Keeping local literal-sized `foldLeft` and `x.solves` in `.lam` preserves single-pass register fusion for intra-cell work (e.g. PLIC polygon-clipping roots, 2D local Newton systems, 19-velocity D3Q19 moments + collision, or 9-point Gauss quadrature on one panel without DRAM round-trips).

### 4.2 `.lay` Explicit Fusion (`View` vs. `Buf`) & `Solver.*` Vocabulary

#### Zero-DRAM Pull Views & Fused Data-Parallel Materializers

| Operation | Signature & Lowering |
|---|---|
| `N` · `buf.size` · `view.size` · `mat.rows` · `mat.cols` | Host/register `I32` witnesses bound to symbolic (or literal) dimension `N` (`M`, `N`) with `0` DRAM bytes and `0` dispatches. |
| `buf.view` · `0 until N` · `a.zip(b)` · `v.map { ... }` · `u.shift3d(dims, delta, halo)` | Produce **`View[..., N]` (`0` DRAM bytes, `0` dispatches)**. `halo` is `Halo.Periodic` or `Halo.Zero`; multi-neighbor stencil chains (`addShifted` over `View[F32, N]`) fuse arbitrarily deep in registers until materialized. |
| `v.toBuf` · `buf.map { x => ... }` | **1 fused `N`-thread GPU dispatch** materializing `Buf[B, N]` (`buf.map(f)` is shorthand for `buf.view.map(f).toBuf`). |
| `v.unzipToBuf` | **1 fused `N`-thread SoA GPU dispatch** materializing `View[(A, B, ...), N]` into `(Buf[A, N], Buf[B, N], ...)` without AoS intermediate buffers or mixed-precision struct padding. |
| `rows.tabulate2d(cols) { (r, c) => ... }` | **1 fused `M * N` 2D dispatch** materializing `Buf2D[Out, M, N]` (e.g. dense BEM matrix or `Dual2` influence assembly). |
| `xs.fold(zero) { (a, b) => ... }` · `xs.sum` | Fuses recognized associative folds (identity-additive `+`, boolean `&&`/`\|\|`, or lower-index tie-broken `max`/`min` selection on `View` or `Buf`) into a deterministic 2-pass SIMD-group + threadgroup tree reduction (`0` intermediate DRAM when called on a `View`). |
| `rows.reduce2d(cols, zero) { (r, c) => ... }` | Tiled / split-K additive 2D GPU reduction (`zero + sum_p f(rows[m], cols[p])` on float-leaf `Acc`) across all `M * P` threads producing `Buf[Acc, M]` with `0` `M * P` DRAM spill. |
| `buf(i)` · `mat(i, j)` · `dest.scatterAdd(src) { x => ... }` | Bounds-tainted random-access gathers inside `.lay` closures and deterministic multi-target scatter-add (`x => (idx, delta)` or `Arr((i0, d0), (i1, d1), ...)`), lowered on Metal via radix-sort by `(target_idx, source_rank)` + segmented tree reduction in `f32`/`df64` (hoisting a static CSR transpose gather whenever indices are loop-invariant, **G5**). |

#### `Solver.*` & Multi-Dispatch Control Flow

| Operation | Semantics |
|---|---|
| `Solver.luSolve(aMat, rhs)` | Solves dense $A x = b$ (`Buf2D[F64, N, N]`, `Buf[F64, N] -> Buf[F64, N]`). Enforces **G5** bit-identity (`BLAS_THREADING_SINGLE_THREADED`, fixed-block tiled LU, or GPU mixed-precision `simdgroup_matrix` LU + `df64` iterative refinement if CPU solve time bounds **M2**'s 3× gate). Raises `FAULT_NOCONVERGE` on singular pivot (**G6**). |
| `Solver.pcg(rhs, x0, tol, maxIters)(operator = ..., precond = ...)`<br>`Solver.bicgstab(rhs, x0, tol, maxIters)(operator = ..., precond = ...)` | Matrix-free Krylov solvers for SPD (`pcg`) and nonsymmetric (`bicgstab`) operators (`Buf[T, N] => Buf[T, N]`). Supports mixed-precision defect correction (`df64` outer defect + `df64` inner products wrapping `f32` Multigrid V-cycle sweeps, **C5**). Raises `FAULT_NOCONVERGE` if relative residual `> tol` at `maxIters` (**G6**). |
| `Solver.converge(x0, tol, maxIters) { x => ... }` | Iterates `x => (xNext, relRes)` until dimensionless relative residual `relRes <= tol` (recommended `1e-8` in `F64`, enforced by `lam check -grad` **G4**); raises `FAULT_NOCONVERGE` on `maxIters`. |
| `Solver.evolve(state0, steps, checkpoints) { s => ... }` | Runs `steps: I32` in ping-pong buffers (`0` snapshots in primal calls; `checkpoints` read-only anchor snapshots in `.fwd` `Tape` + transient replay scratch in `.bwd`, **C7**). |
| `if (cond) { ... } else { ... }` | Host-dispatched conditional over scalar `cond: Bool` (non-`View` return; dispatches only the taken branch, accounted as `min..max` dispatches in `lam stats`). |

### 4.3 Compile-Time Partial Evaluation & Constant-Table Hoisting

Ahead of `W_dyn` (`lam stats`), `lam grad`, and C99/Metal codegen, `lam` runs a 64-bit partial-evaluation pass:

1. **Scalar constant folding (`Known op Known -> Known` in 64-bit) with value-carried `KnownFault`:** Evaluates all-`Known` operations at compile time (`0` `W_dyn`), emitting exact 2-limb `(hi, lo)` `df64` literals on Metal and failing compilation only if a `KnownFault` reaches a live output.
2. **Constant `select` and `if/else` specialization (IEEE-safe dead-math elimination):** Keeps only the chosen arm when a condition is `Known(Bool)`.
3. **Constant-array hoisting to Metal `constant` memory (`static const` in C99):** Top-level `Known` tables (`val Gauss9 = (0 until 9).map { i => gaussPoint(i) }`) inline scalar lookups at `Known` indices (`0` loads) and hoist dynamic lookups (`OppTable(q)`) to Metal's hardware `constant` cache (`0` stack RAM, `0` dummy Swift ABI parameters).
4. **Budgeted literal-fold unrolling & structural-zero AD pruning (`0_adj`):** Unrolls `.lam` `(0 until K).foldLeft` loops within `tripProduct <= 32` and `expandedOps <= 512`, and prunes structural-zero cotangents (`dx + 0_adj -> dx`, `0_adj * y -> 0_adj`) while gating unselected `select` arm adjoints so guarded `select(d == 0.0, 0.0, n / d)` never evaluates `0.0 * Inf = NaN` or raises `FAULT_DIV_ZERO` in reverse mode.

---

## 5. Structured Two-Level Reverse-Mode AD (`@grad`, In-Memory Synthesis, & `grad f` Overrides)

Laminate has **one** AD annotation—`@grad`, placed on `.lay` `def`s and `kernel def`s—with **zero mangled top-level names** and **zero checked-in sidecar files**:

- **Structured companion members & uniform float-only `Cot(T)`:** `@grad def f` (allowing symbolic dimensions `[M, N]` and at most one `[T: Float]` parameter) exposes **`f.Tape`** (opaque, immutable, multi-call reusable), **`f.Grad`** (float-only cotangent `case class` stripping `I32`/`Bool` fields uniformly via nested **`StructName.Cot`** projections and requiring float-only boundary tuples, with synthesized `+`, `*`, and `F64`-widening `.dot(...)` on scalar `Grad` structs), **`f.fwd`**, **`f.bwd`**, and **`f.vjp`** (`{ val (_, t) = fwd(...); bwd(t, dOut) }`).
- **In-memory synthesis, `@synthesized` inspection dumps, & same-file `.lay` `grad f` overrides:** Because `f.Tape` (opaque), `f.Grad`, `StructName.Cot`, `f.fwd`, `f.bwd`, and `f.vjp` signatures are determined from `@grad def f`'s `.lay` header in Pass 0, `lam check` / `lam compile` / `lam stats` synthesize `@grad` implementations in memory in one bottom-up pass (deduplicating internal `.lam` helper adjoints under reserved `__`-prefixed symbols and optionally caching by `(compiler_version, normalized_ast_sha256)` over the full transitive `.lam`/`.lay` dependency and custom-`grad` closure). `lam grad foo.lay` dumps `@synthesized grad <fn> { ... }` blocks (rejected if pasted into `.lay` source, usable for CI golden diffs). While per-thread algebraic equations ($1 \le K \le 4$ floats) inside `.lam` obtain $O(1)$-register IFT adjoints via `x.solves(resTol) { ... }` (leaving non-equation `.lam` loops to differentiate through their steps, and requiring closed-form custom adjoints to live on `.lay` `@grad def`s), an explicit `grad f { ... }` block in `foo.lay` may override any `@grad` declaration in the **same `foo.lay` file** (matching `f`'s Pass-0 header 1-for-1 with zero silent fallback, and finite-difference checked at both `F32` and `F64` for `[T: Float]` overrides by `lam check -grad` **G4**). On exported `@grad kernel def`s, Metal compiles the `fwd` and `bwd` shaders once, exposing both one-shot `f.vjp` and tape-caching `f.fwd` + `f.bwd` for IPOPT.

| `.lay` Construct | Reverse-Mode Lowering (`grad f`) | Memory & Determinism |
|---|---|---|
| `View` / `Buf` `map`, `toBuf`, `unzipToBuf`, `tabulate2d` | 1D `toBuf` / `unzipToBuf` $\rightarrow$ fused `View` / `Buf` pullback (`0` atomics); `tabulate2d` $\rightarrow$ two `reduce2d` passes summing row and column cotangents | Zero atomics; bit-identical (**G5**) |
| `shift3d(dims, delta, halo)` | Adjoint is `shift3d(dims, -delta, halo)`. A $K$-point nonlinear stencil runs 1 `Buf[Arr[T, K], N]` partial-cotangent pass + 1 shifted-sum pass (linear constant stencils fuse to 1 zero-buffer pass) | Zero atomics, zero CSR tables; accounted explicitly in `lam stats` |
| `fold` / `sum` / `reduce2d` | `fold`/`sum` broadcasts $\overline{\text{acc}}$ into element VJP; `reduce2d` `(M, P) -> Buf[Acc, M]` transposes to `reduce2d` `(P, M) -> Buf[dCol, P]` | **Zero-atomic GPU parallel reverse Kochin adjoint** |
| `scatterAdd` $\leftrightarrow$ `buf(i)` | `(scatterAdd)†` gathers $\bar{y}(i)$ into closure VJP; `buf(i)` gathers inside `.lay` closures differentiate to `scatterAdd` | Drops irregular gather VJP from $O(N \times M)$ to **$O(N + M)$**; zero atomics (**G5**) |
| `Solver.luSolve(aMat, rhs)` | `Tape` saves $LU$ factors + $x$; `bwd` solves $A^T\lambda = \bar{x}$ in $O(N^2)$, sets $\bar{b} = \lambda$, and fuses $-\lambda_i x_j$ directly into `tabulate2d`'s `reduce2d` VJP | **$O(1)$ extra matrices** ($\bar{A}$ never materialized when fused with `tabulate2d`) |
| `Solver.pcg` / `Solver.bicgstab` | `Tape` saves $x^*$ (`0` Krylov steps taped); `bwd` solves $A^T\lambda = \bar{x}$ (`bicgstab` synthesizes zero-tape linear transpose `precondT` with `GradZero` wrt params) and runs `operator`'s VJP once at $(x^*, -\lambda)$ | **Zero Krylov steps taped**; `FAULT_NOCONVERGE` on primal or adjoint miss |
| `Solver.converge` | **Implicit Function Theorem** at $x^*$: `Tape` saves only $x^*$; `bwd` solves $(I - J_x^T)\lambda = \bar{x}^*$ via `bicgstab` at `tol_adj <= tol`, then runs `step`'s param VJP once at $x^*$ | **$O(1)$ memory**; gradient follows converged root (**C4**), verified by `lam check -grad` (**G4**) |
| `Solver.evolve` | `fwd` records **`checkpoints` read-only anchor snapshots** in `Tape`; `bwd` replays short spans in transient internal scratch without mutating `Tape` | **$O(\text{checkpoints})$ memory** independent of `steps` (**C7**); immutable `Tape` reusable across `bwd` calls |

---

## 6. Unified Fault ABI (`G6`), Typed Swift Codegen (`C8`), and Grids (`C9`)

1. **Unified non-fatal `fault_bits`, `select` / `&&` / `||` taint masking, & fixture-scoped parity (`G6`):**
   - Shared 32-bit atomic fault bitmask (`FAULT_DIV_ZERO`, `FAULT_DOMAIN`, `FAULT_NONFINITE`, `FAULT_OOB`, `FAULT_NOCONVERGE`) across `vm`, `c`, `c-emu`, and `metal`.
   - `select(cond, t, f)` propagates `cond.fault | (cond ? t.fault : f.fault)` (`0` `W_dyn` cost), and `a && b` / `a || b` lower to `select(a, b, false)` / `select(a, true, b)` so guarded expressions like `select(d == 0.0, 0.0, n / d)` and `select(i >= 0 && i < n, buf(i), 0.0)` discard unselected faults cleanly in forward and reverse mode.
   - Generated C99 / `c-emu` compile with `clang -O3 -ffp-contract=off`; Metal compiles with `MTLCompileOptions.mathMode = .safe` + `mathFloatingPointFunctions = .precise` and `metal::precise::fma` inside `df64`.
2. **Typed multi-buffer ABI, Swift `callAsFunction` bindings, & command-buffer batching (`lam compile -target swift`, `C8` + `G1` + `G7`):**
   - Emits deterministic provenance headers recording both the `lam` compiler version/commit and the transitive `.lam`/`.lay` source SHA-256 (**G1**), `@frozen public struct` Swift types for value shapes, nested `StructName.Cot` shapes, and `<Kernel>.Grad` structs, native `[Double]` / `[Float]` / `[Int32]` / `MTLBuffer` bindings (`N >= 0`, rejecting `N < 0` with `LaminateFault.oob`), and `encode(into: MTLCommandBuffer)` batching (**G7**).
   - Mirrors `.lay`'s structured `@grad` syntax directly in Swift via callable kernel structs (`try kernels.kochinRw(...)`, `try kernels.kochinRw.vjp(..., dOut: 1.0)`, and `try kernels.kochinRw.fwd(...)` / `.bwd(tape, dOut: 1.0)`).
3. **Exhaustive step-scanned gradient verification & `.vjp` Metal parity (`lam check -grad`, `G4` + `G2`):**
   - Checks every `@grad` kernel's `.vjp` as a first-class fixture in `lam check -backend all` (`1e-6` Metal vs. 64-bit C99 parity **G2**, repeat bit-identity **G5**, fault parity **G6**) and runs full-coordinate step-scanned central FD ($h \in \{10^{-4}..10^{-7}\}\cdot\max(1, |x_i|)$) against the 64-bit C99 primal (`<= 1e-5` median, `<= 1e-4` worst-case, **G4**; primal iterations feeding `x.solves` or `Solver.converge` must converge well below the FD step $h$, e.g. `<= 1e-8` in `F64`, so FD estimates are not dominated by solver truncation noise).
4. **Body-fitted, block-refined, and cut-cell meshes (`C9`):**
   - Host Swift builds frozen conservative AMR topology & dilated spatial candidate lists (`AMRMesh[C, F]`) once per Stage 3 solve (rebuilding only on outer trust-region restarts); `.lay` runs differentiable subcell cut-cell embedding (`embedSmoothCutCells(panels, mesh) -> CutMesh[C, F]`), `shift3d(..., Halo.Zero)` interior stencils, and `buf(i)` / `scatterAdd` irregular face fluxes so `lam grad` propagates fluid forces back to `Buf[Panel[Vec3[F64]], P]`.

---

## 7. End-to-End Sketch Across Chine Modules

### M1: Kochin Wave Drag & Zero-Atomic GPU Adjoint (`kochin.lam` + `kochin.lay`)

```scala
// kochin.lam — untyped per-(mode, panel) quadrature math (companions with kochin.lay)
package hydro.kochin

import stdlib.complex.*
import stdlib.vec3.*

case class KochinMode(kx, ky, weight)
case class Panel(p0, p1, p2, p3)

extension (mode: KochinMode) {
  def pairWith(panel) = {
    // 9-pt Gauss quadrature over `Gauss9` in registers (specialized at F64 / Metal df64)
    ...
  }
}
```

```scala
// kochin.lay — typed .lay half of hydro.kochin; 2D GPU tree reduction + 0-DRAM View map-reduce
package hydro.kochin

import stdlib.complex.*
import stdlib.vec3.*

@grad
kernel def kochinRw[M, P](
  weights: Buf[F64, M],
  modes:   Buf[KochinMode[F64], M],
  panels:  Buf[Panel[Vec3[F64]], P],
): F64 = {
  val amps = modes.reduce2d(panels, Complex(0.0, 0.0)) { (mode, panel) =>
    mode.pairWith(panel)
  }
  weights.zip(amps).map { (w, z) => w * z.normSq }.sum
}
```

At compile time, `kochinRw` synthesizes `kochinRw.Tape`, `kochinRw.Grad[M, P]`, `kochinRw.fwd`, `kochinRw.bwd`, and `kochinRw.vjp` in memory (inspectable via `lam grad kochin.lay`), transposing `reduce2d` from `(M, P) -> Buf[Complex[F64], M]` to `(P, M) -> Buf[Panel[Vec3[F64]], P]` with zero atomics.

**Kochin precision & G7 speed budget (estimates to verify before Stage 1 cutover):** Rather than paying `28×` `df64` SFU cost on redundant per-pair geometry, `kochin.lay` precomputes panel quadrature geometry (`x1 - x0`, normals, areas) once in an explicit `O(P)` `val panelGeoms: Buf[..., P] = panels.map { ... }` stage before `reduce2d`. Inside the $O(M \times P)$ pair closure (~$1.5 \times 10^6$ quadrature evaluations), full `df64` phase reduction + hybrid Horner `sincos`/`exp` runs ~0.15 GFLOPs FP32 (`< 0.2 ms` GPU ALU time on M-series silicon), so end-to-end **G7** (`>= 1.5×` Stage 1 Search speedup on Balanced grids) is gated primarily by Amdahl's Law and Metal command-buffer batching (`encode(into:)`).

### Stage 1 `froude_blended`: Shared-Tape `Dual2` Matrix Assembly (`froude.lam` + `froude.lay`)

```scala
// froude.lam — standalone untyped value shapes & panel quadrature
package hydro.froude

import stdlib.vec3.*

case class Dual2(v, d0, d1)
case class PanelGeom(p0, p1, p2, p3, center, normal, area, diag)

def quadSd(pt, geom, active) = { ... }
```

```scala
// froude.lay — refines PanelGeom layout and assembles Dual2 influence matrix from shared quad1Img.Tape
package hydro.froude

import stdlib.vec3.*

case class PanelGeom(
  p0: Vec3[F32], p1: Vec3[F32], p2: Vec3[F32], p3: Vec3[F32],
  center: Vec3[F32], normal: Vec3[F32], area: F32, diag: F32,
)

@grad
def quad1Img(pt: Vec3[F32], geom: PanelGeom, active: Bool): (F32, F32) = {
  quadSd(pt, geom, active)
}

kernel def bodyDual3[M, N](
  pts:    Buf[Dual2[Vec3[F32]], M],
  panels: Buf[Dual2[PanelGeom], N],
): Buf2D[(Dual2[F32], Dual2[F32]), M, N] = {
  pts.tabulate2d(panels) { (pt, pan) =>
    val ((b, c), tape) = quad1Img.fwd(pt.v, pan.v, active = true)
    val gb = quad1Img.bwd(tape, (1.0, 0.0))
    val gc = quad1Img.bwd(tape, (0.0, 1.0))
    (
      Dual2(b, gb.dot(pt.d0, pan.d0), gb.dot(pt.d1, pan.d1)),
      Dual2(c, gc.dot(pt.d0, pan.d0), gc.dot(pt.d1, pan.d1)),
    )
  }
}
```

### M2: Free-Surface Rankine BEM (`rankine.lay`)

```scala
package hydro.rankine

import stdlib.vec3.*

def solvePhi[N](panels: Buf[Panel[Vec3[F64]], N], bc: Buf[F64, N]): Buf[F64, N] = {
  val aMat = panels.tabulate2d(panels) { (pi, pj) => pi.influenceOn(pj) }
  val rhs  = panels.zip(bc).map { (p, b) => p.rhsForBc(b) }.toBuf
  Solver.luSolve(aMat, rhs)
}

@grad
kernel def rankineEquilibrium[N](
  panels: Buf[Panel[Vec3[F64]], N],
  att0:   Attitude[F64],
): Forces[F64] = {
  val eqAtt = Solver.converge(att0, tol = 1e-8, maxIters = 40) { att =>
    eqStep(att, panels)
  }
  forcesForPanels(panels, eqAtt)
}
```

### V1: Mixed-Precision Defect-Correction VOF Time Polish (`vof.lay`)

```scala
package cfd.vof

import stdlib.vec3.*

case class AMRMesh[C, F](cells: Buf[CellBox, C], faces: Buf[FacePair, F])
case class VOFState[C](
  u: Buf[F32, C], v: Buf[F32, C], w: Buf[F32, C],
  p: Buf[F64, C], alpha: Buf[F32, C],
)

def pressurePoisson[C, F](rhs: Buf[F64, C], p0: Buf[F64, C], mesh: AMRMesh[C, F]): Buf[F64, C] = {
  Solver.pcg(rhs, x0 = p0, tol = 1e-7, maxIters = 50)(
    operator = p => applyDivGrad(p, mesh),
    precond  = r => mgVcycleF32(r, mesh),
  )
}

@grad
kernel def vofStage3[P, C, F](
  panels: Buf[Panel[Vec3[F64]], P],
  mesh:   AMRMesh[C, F],
  state0: VOFState[C],
  nSteps: I32,
): Forces[F64] = {
  val cutMesh = embedSmoothCutCells(panels, mesh)
  val finalState = Solver.evolve(state0, steps = nSteps, checkpoints = 32) { s =>
    vofStep(s, cutMesh)
  }
  hullForceReduce(finalState, cutMesh)
}
```

**V1 10-minute polish & 32-snapshot RAM budget:**
- **Wall-time budget:** Caching `vofStage3.Tape` from `vofStage3.fwd(...)` in IPOPT's `eval_f` callback avoids re-running the initial `0..nSteps` forward sweep during `eval_grad_f` (`vofStage3.bwd`), putting one accepted optimizer polish iteration at primal (`1×`) + Revolve `advance` recomputations (~`1.9×` extra at 32 snapshots) + backward Poisson/flux sweeps (~`3–4×`) $\approx$ **~`6×` a single forward VOF run** (or ~`7×` via one-shot `vofStage3.vjp`)—so a `<= 60–80 s` primal VOF run on `hb` clears V1's 10-minute gate.
- **Snapshot RAM budget:** On a $5 \times 10^5\text{–}2 \times 10^6$ cell Stage 3 block-AMR grid (~24–32 B/cell = `12–64 MB`/snapshot), a 32-snapshot Revolve `Tape` ring occupies **~`0.4–2.0 GB`** of unified memory.

---

## 8. Phased Implementation Order, Prototype Reuse, & Adoption Tiers

### Incremental 6-Step Landing Order & Prototype Reuse (`#2`–`#7`)

To keep every PR small, independently reviewable, and validated against an active test oracle at each step, Phase 1 lands onto `main` in six sequential steps:

1. **Step 1 — Merge PR #8 (spec), review PR #7 (`feat/core-lay-compiler`), & land the backend stack (`#2` $\rightarrow$ `#3` $\rightarrow$ `#4` $\rightarrow$ `#5` $\rightarrow$ `#7`) onto `main`:** PRs `#2`–`#5` have completed multi-round reviews and CPU/Metal verification (`df64` / Cody–Waite runtime, 64-bit partial evaluation & constant-table hoisting, and `fault_bits` & `lam check -grad`); PR `#7` (~17k LOC `.lay` multi-buffer C99/Metal codegen, associativity checker, and 2-pass SIMD/threadgroup `fold` / split-K `reduce2d` kernels) undergoes full review and fixes before merging `#2`–`#7` in stack order onto `main` (PR `#6` closed).
2. **Step 2 — Typed IR opcode & diagnostic refactoring PR (validated by the existing test suite):** Replace Smalltalk selector-string dispatch (`collect:`, `scan:into:`, `at:`, `ifTrue:ifFalse:`) across `peval.go`, `vm.go`, `compile.go`, and `grad.go` with typed IR opcodes and frontend-agnostic diagnostics *while the Value Smalltalk parser remains attached*, using the full existing CPU + Metal test suite as an exact regression oracle.
3. **Step 3a — Braced Scala `.lam` parser, package loader, & `x.solves` PR:** Add the Scala `.lam` lexer/parser (with targeted Scala-subset diagnostics), package loader, and `x.solves(resTol)` ($1 \le K \le 4$ register IFT), exercised immediately on translated `.lam` unit tests against the existing backend.
4. **Step 3b — Typed `.lay` parser & Pass-0/Pass-1 static typechecker PR:** Add the `.lay` parser and static typechecker (`[M, N]` `I32` witnesses vs. `[T: Float]`/`[T: Val]` kinding and monomorphization, `View` vs. `Buf`, `unzipToBuf`, companion heterogeneous layout refinement, expected-type float literals), exercised on primal `.lay` kernels across all 4 backends.
5. **Step 3c — In-memory `@grad` synthesis & `@synthesized` `lam grad` printer PR:** Add Pass-0 `@grad` member registration (nested `StructName.Cot`, float-only boundary tuples, scalar `Grad.dot`), single-pass in-memory AD synthesis, same-file `.lay` `grad f` overrides, and paste-safe `@synthesized` `lam grad` dumps, verified under `lam check -grad`.
6. **Step 4 — 1-for-1 corpus translation, parity gate, legacy frontend removal, & `solves` upgrade:** First translate `stdlib`, `examples/{geometry,stencil3d}`, and regression test fixtures **1-for-1** from Value Smalltalk to Scala `.lam`/`.lay`—verifying unchanged `W_dyn` and full 4-backend + `lam check -grad` Metal parity across every existing kernel, then removing the legacy Value Smalltalk frontend from `pkg/ast/`. Finally, upgrade `clipLevelRoot` in `examples/geometry` to `x.solves(resTol)` in a separate follow-up commit/PR verified by `lam check -grad`.

Each module completed in Phases 1–3 progresses through `Chine#178`'s three adoption tiers (**Experimental $\rightarrow$ Optional $\rightarrow$ Default**):

### Phase 1 — Braced Scala-Lite `.lam` + Typed `.lay` Frontend, Split Precision, Structured `@grad`, and Swift Codegen
*Ports the stratified Scala `.lam` + `.lay` frontend onto the `feat/core-lay-compiler` split-precision `SymVal`/ANF backend, then brings `Kochin` + `.vjp` and closed-form **M1** (`panel_influence` primal/`.vjp` and fixed-waterline `lam_hydro` `Volume, CB, BM_L`) through **Experimental $\rightarrow$ Optional $\rightarrow$ Default** and re-baselines Chine's `froude_blended` onto v2.*

1. **Unified `.lam` / `.lay` Scala-family parser, static types, & `View`/`Buf` lowering ([`docs/language.md`](language.md)):**
   - Implement the shared braced lexer/parser (`pkg/ast/`) with targeted Scala-subset diagnostics (`var`, `while`, `match`, `_ + _`, `.scanLeft`), enforcing strict one-way `.lam` untyped purity (no `.lay` dependencies, `: Type`, `kernel def`, or `@grad`) and `.lay` full typing (`[M, N]` `I32` witnesses vs. `[T: Float]`/`[T: Val]`, `F32`/`F64`/`I32`/`Bool`, `Arr[T, K]`, `View[T, N]`, `Buf[T, N]`, `Buf2D[T, M, N]`, auto-lifted `Shape[T]` + companion heterogeneous layout refinement, `unzipToBuf`, companion `foo.lam` + `foo.lay` merging, and `stdlib.*` / workspace Scala package imports).
   - Port `stdlib`, `examples/geometry`, and `examples/stencil3d` to `.lam` + `.lay`, retiring `lam pipeline -schedule` and re-baselining `L_static` while preserving `W_dyn`.
2. **Split precision (`C1`, `G2–G4`), 64-bit partial evaluation, & `fault_bits` (`G4–G6`):**
   - Scalar & recursive `.toF64` / `.toF32`, expected-type `.lay` float literals, precision-scoped literal range guards (`[1e-28, 1e35]` on `F64`, `[1.18e-38, 3.40e38]` on `F32`), 64-bit C/VM oracle (`-ffp-contract=off`), `c-emu`, and Metal `df64` under `MTLMathModeSafe`.
   - 64-bit `Known` / `KnownFault` constant folding, `constant`-memory `Arr` table hoisting (`Gauss9`), budgeted `foldLeft` unrolling, `select` / `&&` / `||` `fault_bits` taint masking, and `lam check -grad` full-coordinate central-FD verification.
3. **In-memory `@grad` synthesis, `.lam` `x.solves` IFT, same-file `grad f` overrides, & `lam grad` inspection:**
   - Pass-0 header registration of immutable `f.Tape`, uniform float-only `f.Grad` (nested `StructName.Cot` stripping non-float slots, float-only boundary tuples, + synthesizing `F64`-widening scalar `.dot(...)`), `f.fwd`, `f.bwd`, and `f.vjp`, with single-pass in-memory AD synthesis, `x.solves(resTol)` $O(1)$-register IFT ($1 \le K \le 4$ float unknowns) over closure captures, paste-safe `@synthesized` `lam grad` pretty-printing, and same-file `.lay` `grad f { ... }` overrides (FD-checked at both `F32` and `F64` for `[T: Float]` overrides by `lam check -grad`).
   - Recognized-associative 2-pass GPU tree reductions (`fold`, `sum`) and 2D split-K `reduce2d` + transposed reverse adjoints.
4. **Swift `callAsFunction` bindings (`C8`, `G1`, `G7`) & `laminate-physics` / Chine Stage 1 migration:**
   - Ship `lam compile -target swift` generating `@frozen public struct` shapes (including nested `StructName.Cot`), callable kernel structs (`kochinRw(...)`, `.fwd`, `.bwd`, `.vjp`, `encode(into: MTLCommandBuffer)`), `LaminateFault` errors, and compiler-version + SHA-256 provenance headers (**G1**).
   - Migrate `laminate-physics` (`froude`, `kochin`, closed-form `M1`), profile Chine Stage 1 (`Kochin` Amdahl stop rule in §9.6), and regenerate `LaminateFroude*.swift` directly from `froude.lam` + `froude.lay` (retiring `gen_chine_froude_shaders.py`).

### Phase 2 — `Buf2D`, Dense & Krylov `Solver.*` Primitives, and Implicit-Adjoint `Solver.converge`
*Brings `lam_hydro` sinkage–trim equilibrium and `Chine#178` **M2** (`rankine_fs` replacement, **C3**, **C4**) through **Experimental $\rightarrow$ Optional $\rightarrow$ Default**, collapsing Chine's generic Swift `DualScalar` panel influence.*

1. Profile `rankine_fs` & verify `#82` threading determinism on Studio Balanced grids (targeting GPU mixed-precision `simdgroup_matrix` LU + `df64` iterative refinement if single-threaded CPU `luSolve` exceeds ~25% of equilibrium time).
2. `tabulate2d` $\rightarrow$ `Buf2D[T, M, N]` + deterministic `Solver.luSolve` + cached-$LU^T$ matrix-free `bwd` fused into `reduce2d`.
3. `Solver.pcg` (SPD) and `Solver.bicgstab` (nonsymmetric, with synthesized zero-tape linear transpose `precondT` and `FAULT_NOCONVERGE` on primal/adjoint miss).
4. `Solver.converge` with relative residual `tol` (default `1e-8`, enforced via `lam check -grad`) and Implicit-Function-Theorem `bwd` solving $(I - J_x^T)\lambda = \bar{x}^*$.

### Phase 3 — Cut-Cell Stencils, Deterministic `scatterAdd`, and Revolve `Solver.evolve`
*Brings `Chine#178` **V1, S1, U1** (VOF Stage 3, Seakeeping, URANS, **C5**, **C6**, **C7**, **C9**) through **Experimental $\rightarrow$ Optional $\rightarrow$ Default**.*

1. Multi-view `shift3d(..., Halo.Periodic | Halo.Zero)` nonlinear $K$-point stencil adjoints + multi-target `Arr((idx, delta), ...)` `scatterAdd` lowered via deterministic sort-and-segment-reduce in `f32`/`df64` (with hoisted CSR transpose gather for loop-invariant mesh tables, **G5**), plus `buf(i)` $\leftrightarrow$ `scatterAdd` $O(N + M)$ AD duality.
2. Mixed-precision defect-correction MG-PCG (`df64` outer defect + `df64` CG inner products wrapping `f32` Multigrid V-cycle sweeps, **C5**), plus host-built conservative frozen Stage 3 `AMRMesh[C, F]` lists paired with differentiable `.lay` cut-cell embedding (**C9**).
3. `Solver.evolve` with a fixed `checkpoints`-slot offline Revolve ring in `Tape` (`O(checkpoints)` RAM independent of `steps`, ~`0.4–2.0 GB` at 32 snapshots, **C7**).

---

## 9. Companion Changes Required in `Chine#178`

To align `Chine#178` (`docs/laminate-roadmap.md`) with this roadmap:

1. **Part 1 physics table:** Change Search hardware from `float32` to `f32/df64`.
2. **Part 1 duplicates table:**
   - **Kochin:** Target becomes **1 Laminate `.lam` + `.lay` source** (compiled to Metal `f32`/`df64` + C99 `float64`), dropping the separate generic Swift `float64` version.
   - **Panel influence:** Keep generic Swift (`float64` + forward-mode `DualScalar` tangents for `rankine_fs`) through Phase 1; collapse to Laminate in Phase 2 (**M2**) once `rankine_fs` moves to Laminate.
3. **Part 1 order of work:**
   - **Step 1 (Provenance & validation export):** Export validation reference data + fixed-grid panel mesh inputs to `laminate-physics` (checking repo visibility); establish the reproducible **G1** baseline on the v2 regeneration of `froude_blended` gated by validation parity, one-time **M6** re-baseline, and Stage 1 speed no-regression.
   - **Step 3 (Remove duplicates):** Skip consolidating Kochin into a generic Swift implementation since Phase 1 replaces it directly.
   - **Step 4 (Move Kochin to Laminate):** Gate on **Laminate v2 Phase 1** rather than v1 passing G1–G6.
4. **G2, G4, and M1 row 1 (drop Chine bit-parity clauses):** Delete comparisons against `"Chine's float64 implementation"` and `"Chine's AD path"` from **G2** and **G4** outright (precision is covered by Metal vs. Laminate's 64-bit C99 oracle, gradients by central FD on that oracle, and physics accuracy by `laminate-physics` validation & closed-form analytic checks), and drop M1's `"R_W within 1e-6 of Chine's float64 value"` row in favor of the Michell and wave-interference rows already present.
5. **G6:** Adopt the fixture-scoped fault parity definition (no silent clamping; identical success on valid/extreme fixtures and identical `LaminateFault` codes on invalid fixtures) and state near-threshold `f32` vs `f64` boundary inputs as an explicit non-goal.
6. **G7 contingent Stage 1 rule:** Note that if Stage 1 profiling shows Kochin + adjoint is `< 33–40%` of Stage 1 wall time (making `>= 1.5×` end-to-end Stage 1 speedup impossible from Kochin alone by Amdahl's Law), M1's **G7** gate becomes `>= 3×` Kochin primal+adjoint speedup with non-regressing Stage 1 time (or evaluates **G7** across a wider batched Stage 1 GPU set).
7. **M1 capabilities:** Replace `"needs no new capabilities beyond G1–G7"` with **C1, C2, and C8** for Phase 1 closed-form rows, and mark `lam_hydro`'s sinkage–trim root-finder row as requiring **C4** (Phase 2).
