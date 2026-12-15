# Laminate — Agent-Native Value Smalltalk Ply (`.lam`) & Layup (`.lay`) GPU Compiler

**Laminate** (`.lam` + `.lay`, CLI `lam`) is a stratified **Value Smalltalk** array & multi-stage GPU pipeline language targeting **64-bit IEEE C99 (`clang -O3 -ffp-contract=off`)**, **CPU split-precision emulation (`c-emu`)**, and **Apple Metal GPU compute shaders (`MTLMathModeSafe`, `f32` + 2-limb `df64`)**, designed so engineers and LLM coding agents can author, verify, differentiate, and fuse numerical kernels with readable Smalltalk message sends, typed value and container `shape`s, runtime-sized `T[N]` multi-buffers, and zero runtime object or closure overhead.

**Laminate** stratifies per-thread combinator **plies** (`.lam`, 0-SSA-op `SymVal` SROA unboxing) from multi-stage runtime-`[N]` GPU **layups** (`.lay`, `collect:`, `with:collect:`, verified-associative 2-pass tree-reduced `inject:into:`, 2D tiled/split-K `reduce2dWith:init:into:`, zero-copy `#periodic`/`#zero` `shift3d:by:halo:`, and host-dispatched `ifTrue:ifFalse:`)—treating `foo.lam` and `foo.lay` as the two halves of a single module `Foo`.

- **Interactive Language & Compiler Guide:** **[`docs/index.html`](docs/index.html)** *(rebuild via `python3 scripts/build_docs.py`)*
- **Language Specification & v2 Roadmap:** **[`docs/value-smalltalk.md`](docs/value-smalltalk.md)** · **[`docs/roadmap.md`](docs/roadmap.md)**
- **Companion Physics & 3D CFD Simulations Corpus:** **[`electricshipwrights/laminate-physics`](https://github.com/electricshipwrights/laminate-physics)** — 3D hydrostatics, Kochin/Kelvin wave spectra, reverse-mode AD shape optimization, 3D D3Q19-SA URANS, 3D CICSAM-MULES VOF, two-phase `interFoam`, and 4-image Katz–Plotkin / Froude panel solvers.

---

## Core Language & Compiler Architecture

### 1. Value Smalltalk Frontend & Zero-Allocation `SymVal` SROA Unboxing
- **Pure value semantics with Smalltalk clarity:** Nominal `shape` declarations (`shape Complex { Float re. Float im }`) synthesize keyword constructors (`Complex re: r im: i`), unary slot readers (`z re`, `z im`), and tuple conversion (`z asTuple`) with **zero mutable state, zero reference aliasing, and zero heap allocation**.
- **0-SSA-op `SymVal` lowering:** `shape` packing and slot reads, unboxed `{ a. b. c }` tuples, lexical temporaries (`| t | t := ...`), compile-time blocks (`[ :x | ... ]`), single-receiver traits (`Float`/`Int` $\rightarrow$ `Number` $\rightarrow$ `Value`, `Shape` $\rightarrow$ `Value`), and helper plies execute **100% at compile time** on an abstract symbolic interpreter (`SymVal`), lowering arbitrarily nested domain structs into flat scalar C99/Metal registers.

| Value Smalltalk Construct | Syntax Example | Lowered Runtime Cost |
|---|---|---|
| Nominal value `shape` | `shape Complex { Float re. Float im }` · `Complex re: c im: s` · `z re` | `0` SSA ops (compile-time `SymVal` struct tree) |
| Unboxed tuples & destructuring | `{ a. b }` · `{ x. y } := pair.` | `0` SSA ops (unboxed compile-time `SymPair`) |
| Lexical bindings & temps | `\| rot \| rot := phi cis.` | `0` SSA ops (SSA register alias) |
| Lexical blocks & closures | `[ :p \| rot * p ]` | `0` SSA ops (inlined at SOAC / combinator site) |
| Instance & module plies | `Complex >> * other [ ... ]` · `Geometry besselJ1Ratio: x order: n` | `0` call overhead (acyclic DAG inlining) |

- **Math-safe operator precedence & single-receiver static dispatch:** Unlike Smalltalk-80's strict left-to-right binary cascade, Value Smalltalk enforces standard algebraic precedence (`unary > * / % > + - > comparisons > & > | > keyword`), rejecting unparenthesized chained comparisons (`a < b < c`) at parse time. Binary operators dispatch statically on the **left receiver's type** (with a targeted diagnostic guiding `0.5 * v` to `v scaleBy: 0.5`).
- **Typed `kernel` entrypoints & multi-file modules:** Exported kernels declare explicit C/Java-style array dimensions (`kernel rotatePoints: Complex[N] pts by: f32 phi -> Complex[N] [ ... ]`), enabling standalone `lam compile -dims N=1024` and `lam grad` with **zero `problems.json` dependency**. Top-level `module` and `import '...' [as Alias]` directives resolve multi-file DAGs with diamond deduplication, cycle detection, same-directory `foo.lam`+`foo.lay` pairing, and dead-definition tree-shaking.

### 2. Split-Precision Model (`f32` / `df64`), Pull-Array SOAC Fusion & Kernel Buffer ABI
- **36 `.lam` primitives:**
  - *Arithmetic & transcendentals (10):* `+`, `-`, `*`, `/`, `%`, `negated`, `sin`, `cos`, `exp`, `sqrt`
  - *Shape-/tuple-recursive precision casts (2):* `f32`, `f64`
  - *Comparisons, logic & branchless MUX (10):* `=`, `~=`, `<`, `>`, `<=`, `>=`, `not`, `&`, `|`, `select:else:`
  - *Structured control & block combinators (4):* `ifTrue:ifFalse:`, `value`, `value:`, `value:value:`
  - *Zero-copy array views & index ranges (6):* `iota`, `length`, `at:`, `rotate:`, `sliceFrom:dropLast:`, `shift3d:by:`
  - *Parallel Second-Order Array Combinators (4):* `collect:`, `with:collect:`, `inject:into:`, `scan:into:`
- **Split-precision semantics without `-prec` flags (`C1`, `G2`/`G3`):**
  - **64-bit IEEE `double` VM & C99 oracle (`TargetC`):** Evaluates both `f32` and `f64` in 64-bit `double` across `double*` buffers (`8` bytes/slot, preventing input quantization on the oracle) under `clang -O3 -ffp-contract=off`. `VM vs C` is verified at `1e-13`.
  - **Apple Metal GPU (`TargetMetal`) & `-backend c-emu` (`TargetCEmu`):** Evaluates `f32` as native 32-bit `float` (`4` bytes/slot) and `f64` as unboxed 2-limb double-float **`df64` `(float hi, float lo)`** (~48–49 mantissa bits, ~`3.5e-15`) via `metal::precise::fma` `TwoProd`/`TwoSum` under `MTLMathModeSafe` + `MTLMathFloatingPointFunctionsPrecise` (and `#pragma STDC FP_CONTRACT OFF` on `c-emu`). `f64` values cross kernel buffers as standard **8-byte IEEE-754 `double`** unpacked/packed in integer bit-ops (preserving subnormal `lo` limbs on load/store across `c-emu` and Metal down to `|x| >= 1e-36`, while GPU FP32 arithmetic requires normal limbs `|x| >= 2^-102 ≈ 2e-31`, within the `[1e-28, 1e35]` literal range guard).
  - **Polymorphic 64-bit float literals & `[1e-28, 1e35]` range guard:** Float literals retain precision polymorphism across `:=` bindings, `shape`/tuple slots, and top-level constants, specializing at each use site so stdlib plies (`Float >> cis`, `Vec3 >> +`) work unmodified at both `f32` and `f64`. Nonzero float literals outside `[1e-28, 1e35]` and implicit runtime `f32 + f64` mixing without an explicit `f64`/`f32` cast are rejected at compile time.
- **Unified non-fatal `fault_bits` ABI & `select:else:` tainting (`G6`):** Neither CPU (`TargetC`, `TargetCEmu`, VM) nor Apple Metal (`TargetMetal`) aborts mid-dispatch or silently swallows numerical faults. Every runtime edge case returns a deterministic fallback value tagged with a value-carried 32-bit `FaultMask` (`0` `W_dyn` cost) and merges live output taints into `uint32_t* restrict fault_bits` (C99/`c-emu`) or `device atomic_uint* fault_bits [[buffer(2)]]` (Apple Metal):

| Fault Flag (`FaultMask`) | Bit | Trigger Across VM, C99, `c-emu` & Apple Metal | Total Fallback & Taint Semantics |
|---|---|---|---|
| `FAULT_DIV_ZERO` | `1 << 0` | Integer `/` or `%` by `0`, or float `/` by `0.0` | Integer returns `0`; float returns dividend `a` tagged with `FAULT_DIV_ZERO` |
| `FAULT_DOMAIN` | `1 << 1` | `x sqrt` for `x < -1e-6` (`[-1e-6, 0]` clamps cleanly to `0.0`); finite `x sin` / `x cos` outside `[-2^33, 2^33]` (near `±2^33`, `df64` input quantization yields up to `~8e-6` error on `c-emu`/Metal) | Clamps result to `0.0` tagged with `FAULT_DOMAIN` |
| `FAULT_NONFINITE` | `1 << 2` | `NaN` or `±Inf` input, intermediate, comparison operand, or output (`exp` overflow) | Propagates through value flow; checked on non-finite comparisons and outputs |
| `FAULT_OOB` | `1 << 3` | `arr at: idx` with `idx < 0` or `idx >= arr length` (or invalid `shift3d:by:` `dims`) | Clamps index to `[0, len - 1]` and merges `idx.fault \| FAULT_OOB` |
| `FAULT_NOCONVERGE` | `1 << 4` | Iterative `.lay` solver non-convergence (reserved for Phase 2 `C4`) | Propagates non-convergence bit across stage outputs |

  Eager `cond select: t else: f` propagates `cond.fault | (cond ? t.fault : f.fault)`—discarding faults from the unselected arm so branchless idioms like `(d = 0.0) select: 0.0 else: (n / d)` and `(x > 0.0) select: x sqrt else: 0.0` evaluate cleanly with `fault_bits == 0` across all four backends—while `arr at: idx` always merges `idx.fault` into the loaded value. When `TargetMetal` or `c-emu` faults on a valid fixture where 64-bit C succeeds, `lam check` emits a targeted hint to check for missing `f64` widening on cancellation or `f32` overflow.

- **CPU L1 hoisting, Metal `constant` tables & GPU zero-spill streaming:** Ahead of `W_dyn`, `lam grad`, and codegen, a 64-bit partial-evaluation pass (`peval.go`) folds `Known` scalar/`shape`/tuple/table expressions with value-carried `KnownFault` tainting (`0` `W_dyn` cost; unselected `Known(bool)` `select:else:` and `ifTrue:ifFalse:` arms discard compile-time faults cleanly), hoists `Known` constant arrays into **file-scope Apple Metal `constant` address space** (`static const` in C99/`c-emu`, zero per-thread stack RAM or init loops), and unrolls literal-sized `inject:into:` folds within a cumulative trip-product (`<= 32`) and AST-op (`<= 512`) budget. For runtime captured arrays, `TargetC` materializes shared tables in CPU L1 cache while `TargetMetal` streams arrays `> 64` floats in registers with **0 bytes of per-thread DRAM spill**.
- **Runtime-`[N]` `.lay` stage language & native multi-buffer ABI (`C2`):**
  - **Compiled once per kernel without `-dims` specialization:** `.lay` `kernel`s pass one `int32_t` dimension argument per distinct symbolic dimension (`N`, `M`, `P`, `C`) alongside native typed multi-buffer pointers (`int32_t*` / `device int*` for `i32[N]` lifting v1's `±2^24` `float32` cap; `uint8_t*` / `device uchar*` for `bool[N]`; `double*` / `device ulong*` for `f64[N]`; `@frozen`-compatible C99/MSL `typedef struct`s verified via `_Static_assert` / `static_assert`). `.lam` single-kernel entrypoints marshal `TargetC` buffers as 64-bit `double*` (`8` B/slot) and `TargetCEmu`/`TargetMetal` buffers as 32-bit words (`4` B/slot, bit-exact `uint32` encoding for all 32-bit `i32` values) and `f64` as 8-byte IEEE-754 `double`.
  - **Parameterized container `shape`s:** `shape AMRMesh[C, F] { ... }` and `shape VOFState[C] { ... }` bundle heterogeneous runtime buffers; in `lam grad`, zero-float containers map to `ZeroCot` and mixed float+integer containers synthesize `shape <ShapeName>Cot[...]` replacing non-float buffer slots with `ZeroCot`.
  - **Deterministic tree reductions & 2D contractions:** `.lay` `inject:into:` symbolically verifies associativity (`+`/`-`, `bool` `&`/`|`, and lower-index tie-broken `max`/`min` selection, rejecting non-associative folds at compile time) and lowers to a 2-pass `256`-thread tree reduction (`0` atomics, **G5** repeat bit-identity); `reduce2dWith:init:into:` runs a 2-pass split-K 2D tree reduction with `0` `M*P` DRAM spill and transposes automatically to `(P, M)` in `lam grad`.
  - **Multi-stage GPU layups & stencil fusion:** `.lay` replaces `lam pipeline -schedule` directly in language syntax—chaining `shift3d:by:halo:` (`#periodic` or `#zero` halo), `{ ... }` zero-copy buffer zip-tuples, `collect:`, `inject:into:`, `reduce2dWith:init:into:`, and host-dispatched `ifTrue:ifFalse:` inside a single batched Metal command buffer, with `lam stats` reporting exact stage dispatches, DRAM read/write bytes, and peak scratch RAM.

### 3. ANF Source-to-Source Reverse-Mode AD (`lam grad`)
- **Monomorphized ANF reverse-mode AD & structural-zero (`0_adj`) pruning:** `lam grad` runs 64-bit partial evaluation and lowers the target `kernel` or helper ply into Administrative Normal Form (ANF), intersecting forward activity with backward `0_adj` cotangent reachability so dead composite fields and inactive subexpressions occupy **0 tape slots and emit 0 backward ops**. During the reverse sweep, `lam grad` elides `dx + 0_adj -> dx` and `0_adj * y -> 0_adj`, halves `x * x` (`sq`) tape storage, and **gates `select:else:` arm adjoints behind the primal condition**—so guarded expressions like `(d = 0.0) select: 0.0 else: (n sin / d)` skip the unselected arm's divisions and SFUs in reverse mode without `0.0 * Inf = NaN` or divide-by-zero traps. Emits nominal cotangent shapes (`<Tag>_<words>_<k>Grad` with `ZeroCot` 0-byte slots) and, under `-split`, explicit forward/tape shapes (`<Tag>_<words>_<k>Tape`, `...Fwd...`, `Tape >> bwd:`, or `kernel ..._bwd:dOut:`).
- **Zero-overhead compilation & idempotent `-write`:** Because `lam grad` outputs valid Value Smalltalk `shape`s, plies, and `kernel`s (parameterized by `[N]` when differentiating symbolic-dimension array kernels), generated adjoints feed directly back into `SymVal` SROA and lower to zero-atomic Metal GPU shaders. Passing `-write` idempotently appends or replaces the owned AD declarations in place without reformatting handwritten code or comments.
- **Every `.lam` program is differentiable.** `lam grad` rejects no primitives (`./lam primitives` prints the `GRAD` column, `./lam grad -h` prints the summary, and `TestGradSupportTableMatchesBehavior` verifies the table against the compiler):

  | Status | Primitives | What happens |
  |---|---|---|
  | **Differentiated** | `+ - * / negated` · `sin cos exp sqrt` · `f32 f64` · `select:else:` `ifTrue:ifFalse:` · `value` `value:` `value:value:` · `collect:` `with:collect:` `inject:into:` `scan:into:` · `at:` `rotate:` `sliceFrom:dropLast:` `shift3d:by:` | Cotangents flow through (`(f64)† = f32` and `(f32)† = f64` recursively across `shape`s and tuples). `select:else:` and `ifTrue:ifFalse:` route the cotangent to the chosen arm only. `sqrt` uses gradient `0` where `x sqrt` is `0`. `sliceFrom:dropLast:` zero-pads; `at:` scatters a one-hot cotangent; `shift3d:by:` shifts by `delta negated`. |
  | **Zero gradient (`ZeroCot`)** | `%` · `= ~= < > <= >=` · `not & \|` · `length` `iota` (and `i32 / i32`) | Integer and boolean results carry `ZeroCot` (`0` registers, `0` buffer bytes). Use them freely for masks, indices, and conditions. |

  How `inject:into:` is differentiated depends on the fold body, and every fold is accepted:

  | Fold Regime | Example | Backward Pass |
  |---|---|---|
  | **Sum-like:** `acc' = acc + f(elem)` | `arr inject: 0.0 into: [ :s :x \| s + x sq ]` | Parallel `collect:`; zero per-step state saved. |
  | **Selection (`max`/`min`-like):** keeps `acc` or replaces with `cand(elem)` | `arr inject: -1e30 into: [ :m :x \| (x > m) select: x else: m ]` | Parallel; routes the cotangent to the winning element (breaking ties toward the first/last winner matching the primal comparator). |
  | **General sequential fold** | `arr inject: 1.0 into: [ :p :x \| p * x ]` | Saves step accumulators via `scan:into:` and replays reverse cotangents via a second `scan:into:`. |

  **Loops are folds.** Bounded iterative loops write `N iota inject: initState into: [ :st :_ | ... ]` with early convergence expressed via `ifTrue:ifFalse:`. The 12-step Pegasus clipped-polygon root finder in [`examples/geometry/geometry.lam`](examples/geometry/geometry.lam) differentiates directly through `lam grad` and matches central finite differences on generic brackets in `TestGradThroughPegasusRootSolver` (while symmetric exact-midpoint brackets declare an explicit `grad_skip_reason` in `problems.json` pending Phase 2's implicit-function-theorem `convergeTol:maxIters:step:` AD).

### 4. Multi-Backend Parity, Fault/IEEE & Exhaustive Gradient Gates (`G2`–`G6`) & `L_static` + `W_dyn` Ledger
- **Multi-backend parity, repeat determinism & fault gate (`lam check -backend vm|c|c-emu|metal|both|all`, `G2`/`G3`/`G5`/`G6`):** Validates lexical scopes, definite assignment, acyclic shape/call DAGs, and static tensor layouts, then cross-checks valid and expected-`"fault"` fixtures (**G6**, including `"NaN"`/`"Inf"` JSON inputs) across the 64-bit VM, 64-bit IEEE `clang -O3 -ffp-contract=off` C99 oracle (`VM vs C` at `1e-13`), CPU split-precision `c-emu`, and live Apple Metal GPU compute shaders (`MTLMathModeSafe`, `-backend all`). Every compiled C99, `c-emu`, and Metal invocation runs repeat dispatches and enforces bit-for-bit identical output bytes and `fault_bits` (**G5**). Problem tolerance `tol` defaults to **`1e-6` (`G2`)**; loosening `tol > 1e-6` requires a non-empty `"g3_budget"` justification (**G3**).
- **Exhaustive step-scanned gradient & Metal `vjp:` gate (`lam check -grad`, `G4` + `G2`):** Sweeps central finite differences on the 64-bit C99 primal across **100% of active input float coordinates** (zero random subsampling, scaling cleanly to 3,072+ vertex coordinates in `Panel[256]`) over $h \in \{10^{-4}, 10^{-5}, 10^{-6}, 10^{-7}\} \cdot \max(1, |x_i|)$, enforcing **`<= 1e-5` median** and **`<= 1e-4` max** relative error (**G4**, requiring a non-empty `"grad_skip_reason"` whenever `"grad_skip": true`), and verifies corpus-resident or auto-synthesized `vjp:` entrypoints as first-class parity fixtures across `vm`, `c`, `c-emu`, and live Apple Metal GPU (**G2**, **G5**, **G6**).
- **Identifier-length-invariant static cost + dynamic op profiler (`lam stats -problems`):** Static ledger `L_static = L_compute + L_plumbing` prices every identifier, slot read, and keyword argument by syntactic role (`0.05` plumbing weight) rather than character count—so clear Smalltalk names pay zero verbosity penalty—while VM-instrumented `W_dyn` (`f32`: `ALU = 1.0`, `SFU = 4.0`; `f64`/`df64`: `ALU = 6.0`, `SFU = 28.0`; `at: = 1.5`; `f32`/`f64` casts = `0.0`) gives instant, deterministic feedback on loop-invariant hoisting, pass fusion, and selective `df64` widening.

---

## Quickstart & CLI (`lam`)

```bash
# Install directly via Go, or build locally from source
go install github.com/electricshipwrights/laminate/cmd/lam@latest

# Run the parser, VM, reverse-mode AD, and multi-backend compiler test suite
go test ./...
go build -buildvcs=false -o lam ./cmd/lam

# 1. List all 36 Value Smalltalk .lam primitives + .lay stage primitives and their GRAD behavior
./lam primitives

# 2. Verify multi-backend parity, G5 repeat determinism, G6 fault_bits, and exhaustive G4 gradients (-grad)
./lam check -corpus examples/geometry/geometry.lay -problems examples/geometry/problems.json -all -backend both
./lam check -corpus examples/geometry/geometry.lay -problems examples/geometry/problems.json -all -grad -backend all
./lam check -corpus examples/stencil3d/heat3d.lay -problems examples/stencil3d/problems.json -all -grad -backend all

# 3. Profile static cost (L_static), .lay stage dispatches / DRAM / peak RAM, and dynamic hardware ops (W_dyn)
./lam stats -corpus examples/geometry/geometry.lay -problems examples/geometry/problems.json

# 4. Synthesize coupled .lay + .lam reverse-mode AD (VJP + Tape/Grad/Cot shapes) for a ply or runtime-[N] kernel
./lam grad -corpus examples/geometry/geometry.lay -word Float.cis -in "f32" -split
./lam grad -corpus examples/geometry/geometry.lay -word kernel.waveSpectrumWeights:modes:sources: -split

# 5. Compile a runtime-[N] .lay kernel or multi-stage layup to standalone C99 (-O3) and Apple Metal (no -dims required!)
./lam compile -corpus examples/geometry/geometry.lay -entry "waveSpectrumWeights:modes:sources:" -out /tmp/wave_metal
./lam compile -corpus examples/stencil3d/heat3d.lay -entry "heatStep:dims:dtAlpha:" -out /tmp/heat3d

# 6. Rebuild the interactive language & compiler guide (docs/index.html)
python3 scripts/build_docs.py
```

---

## Repository Layout

- [`pkg/ast/`](pkg/ast/) — Value Smalltalk `.lam`/`.lay` lexer, recursive-descent parser, multi-file module loader (`import '...' [as Alias]`, sibling `foo.lam`+`foo.lay` pairing, `.lam`/`.lay` stratification), lexical scope & definite-assignment checker, acyclic DAG sorter, and identifier-length-invariant static cost ledger (`ast_test.go`).
- [`pkg/lam/`](pkg/lam/) — Nominal `shape` & symbolic dimension resolver (`types.go`), value-carried `FaultMask` & `RuntimeFaultError` diagnostics (`fault.go`), 64-bit partial evaluator with `KnownFault` & budgeted fold unrolling (`peval.go`), 64-bit Value Smalltalk VM & `W_dyn` profiler (`vm.go`), `.lay` stage IR, associativity analyzer, native struct/multi-buffer VM, runtime-`[N]` C99/`c-emu`/Metal compilers & coupled `.lay`+`.lam` AD (`lay.go`, `lay_assoc.go`, `lay_vm.go`, `lay_compile.go`, `lay_compile_reduce_metal.go`, `lay_grad.go`, `lay_grad_check.go`), shared C99/Metal `df64` double-float runtime (`df64_runtime.go`), `SymVal` SROA C99/`c-emu`/Apple Metal codegen (`compile.go`), G2/G3/G5/G6 verifier (`bench.go`), `0_adj`-pruned ANF reverse-mode AD (`grad.go`, `grad_selfold.go`, `gradsupport.go`), and exhaustive 4-step central-FD G4 verifier (`grad_check.go`).
- [`cmd/lam/`](cmd/lam/) — Unified `lam` CLI (`primitives`, `check`, `stats`, `compile`, `grad`).
- [`examples/`](examples/) — Self-contained domain-agnostic paired `.lam` + `.lay` corpora and test fixtures ([`examples/geometry/`](examples/geometry/) for 2D/3D quadrature, complex phasors, 2D `df64` `reduce2dWith:init:into:` wave spectra & 12-step Pegasus root-finding; [`examples/stencil3d/`](examples/stencil3d/) for 3D periodic `shift3d:by:halo:` multi-stage heat diffusion).
- [`docs/`](docs/) — Value Smalltalk language specification ([`docs/value-smalltalk.md`](docs/value-smalltalk.md)), v2 compiler roadmap ([`docs/roadmap.md`](docs/roadmap.md)), and interactive compiler guide ([`docs/index.html`](docs/index.html), generated by [`scripts/build_docs.py`](scripts/build_docs.py)).
