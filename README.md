# Laminate — Agent-Native Concatenative Array Language & Symbolic GPU Compiler

**Laminate** (`.lam`, CLI `lam`) is a 35-primitive point-free concatenative array language and symbolic pull-array compiler targeting **vectorized C99** and **Apple Metal GPU compute shaders**, designed so engineers and LLM coding agents can author, verify, differentiate, and fuse numerical kernels in compact, dense point-free corpora.

**Laminate** treats each acyclic dictionary word (`: name body... ;`) as a zero-cost combinator **ply** and each multi-stage iterative schedule (`lam pipeline -schedule ...`) as a **layup schedule**—curing the entire stack at compile time into monolithic Metal compute shaders and vectorized C99 loops.

- **Interactive Language & Compiler Guide:** **[`docs/index.html`](docs/index.html)** *(rebuild via `python3 scripts/build_docs.py`)*
- **Companion Physics & 3D CFD Simulations Corpus:** **[`electricshipwrights/laminate-physics`](https://github.com/electricshipwrights/laminate-physics)** — 3D hydrostatics, Kochin/Kelvin wave spectra, reverse-mode AD shape optimization, 3D D3Q19-SA URANS, 3D CICSAM-MULES VOF, two-phase `interFoam`, and 4-image Katz–Plotkin / Froude panel solvers written in Laminate.

---

## Core Language & Compiler Architecture

### 1. Zero-Allocation Compile-Time Symbolic Stack (`SymVal` SROA) & Routing Sigils
- **Zero-cost tuples, closures, and helper plies:** Unboxed register pairs (`,` / `.`), stack routing (`^`, `_`, `~`, `\`), curried quotations (`'`), and cyclic stencil views (`rotate`, `shift3d`, `slice`) execute **100% at compile time** on an abstract symbolic stack (`SymVal`).
- **Flat SSA scalar lowering:** Nested structures (such as complex pairs, 3D vectors, or 10–20 field simulation cells) unbox completely to flat scalar C99/Metal registers — **zero heap allocation, zero struct/closure boxing, and zero runtime call overhead** across arbitrarily deep dictionary DAGs.

| Sigil | Stack Effect | Meaning | Lowered Runtime Cost |
|:---:|---|---|---|
| `^` | `a -- a a` | Duplicate top item | `0` SSA ops (`SymVal` reference alias) |
| `_` | `a --` | Discard top item | `0` SSA ops |
| `~` | `a b -- b a` | Swap top two items | `0` SSA ops |
| `\` | `a [Q] -- (Q) a` | Dip: run `Q` below top item `a` | `0` SSA ops (compile-time stack shelter) |
| `,` | `a b -- (a, b)` | Pack two values into an unboxed pair | `0` SSA ops (unboxed compile-time `SymPair`) |
| `.` | `(a, b) -- a b` | Unpack a pair onto the stack | `0` SSA ops |
| `'` | `a [Q] -- [a Q]` | Curry: capture value `a` onto quotation `Q` | `0` SSA ops (compile-time quotation capture) |

- **Compiler-enforced two-tier naming (`[plumb]` vs. `[comp]`):** Words built solely from routing sigils (`[plumb]`) **must** use sigils + digits only (`~^`, `._`, `..`, `~1`), visually separating zero-SSA register wiring from compute-bearing words (`[comp]`, e.g. `lerp`, `cis`, `c_mul`), which **must** contain at least one ASCII letter. Numbered `[plumb]` helpers (such as `~1` or `~2`) are corpus-local wiring definitions rather than global stdlib names, so token count (`lam stats` / `wc -w`) rather than line count is the primary measure of corpus size.
- **Zero-overhead module imports (`import "../stdlib/vec3.lam" ;`):** Top-level `import "<path>" ;` directives resolve relative `.lam` library files with diamond deduplication, import-cycle rejection, full module validation, and dead-word tree-shaking so unreferenced stdlib words never inflate a corpus's compiled kernels or `L_static` ledger.

### 2. Target-Aware Pull-Array SOAC Fusion (`C99` + `Apple Metal`) & Kernel Buffer ABI
- **28 Compute & SOAC primitives:** Arithmetic (`+ - * / %`), transcendentals (`sin cos exp sqrt`), comparisons/logic/branchless MUX (`= < > not and or select`), structured control (`i branch`), Second-Order Array Combinators (`map zip reduce scan`), and zero-copy views and index generation (`rotate shift3d slice at length iota`).
- **VM & C99 traps vs. non-trapping Apple Metal GPU semantics:** Because GPU compute shaders cannot abort mid-dispatch, `TargetMetal` uses total/clamped operations on runtime error cases where the VM and compiled C99 (`TargetC`) trap with a non-zero error:

| Runtime Edge Case | VM & Compiled C99 (`TargetC`) | Apple Metal GPU (`TargetMetal`) |
|---|---|---|
| Integer `/` or `%` by `0` | Runtime error / trap | Returns `0` (`euclid_div` / `euclid_mod`) |
| Float `/` by `0.0` | Runtime error / trap | IEEE-754 float division (`±Inf` / `NaN`) |
| `sqrt(x)` for negative `x` | Clamps `[-1e-6, 0]` to `0.0`; traps for `x < -1e-6` | Clamps all `x < 0` to `0.0` (`sqrt(max(0.0f, x))`) |
| `at` index out of bounds | Runtime error / trap | Clamps index to `[0, len - 1]` (`lam_clamp_at`) |

- **CPU L1 hoisting vs. GPU zero-spill streaming:** When lowering curried intermediate arrays, `TargetC` materializes shared lookup tables once in CPU L1 cache outside outer loops, whereas `TargetMetal` keeps arrays `> 64` floats lazy so GPU threads stream reductions directly in registers with **0 bytes of per-thread DRAM spill**.
- **Multi-kernel GPU layup schedules (`lam pipeline`):** Compiles multi-stage iterative schedules (`"stageA:1,stageB:20,stageC:1"`) into persistent device-resident `MTLBuffer` ping-pong pipelines with zero host round-trips.
- **`float32` kernel buffer ABI (`±2^24` integer boundary precision):** Compiled C99 and Apple Metal entrypoints marshal all flattened input and output buffers (`in_buf`, `out_buf`) as IEEE-754 `float32`. Inside a kernel, `i32` arithmetic and loop/index expressions use full 32-bit signed integers, but integers crossing kernel input/output buffer boundaries are exact only up to **`±2^24` (`±16,777,216`)** and lose low-bit precision above that threshold.

### 3. Algebraic Source-to-Source Reverse-Mode AD (`lam grad`)
- **Differentiation by stack duality:** With no mutable variable aliasing or lexical environments, reverse-mode automatic differentiation acts as a word-by-word involution across linear and static-stencil compositions:

  ```math
  (f\;g)^\dagger = g^\dagger\;f^\dagger,\quad \hat{\vphantom{a}\;}^\dagger = +,\quad {+}^\dagger = \hat{\vphantom{a}\;},\quad {\_}^\dagger = 0,\quad {\sim}^\dagger = {\sim},\quad {,}^\dagger = {.},\quad ([Q]\;\backslash)^\dagger = [Q^\dagger]\;\backslash,\quad \mathrm{shift3d}(d)^\dagger = \mathrm{shift3d}(-d)
  ```
- **Pure `.lam -> .lam` synthesis:** `lam grad` defunctionalizes higher-order quotations (`'`, `\`, `i`) and emits pure `.lam` VJP words using unboxed register-tuple tapes, which lower straight through `SymVal` SROA to zero-atomic Metal GPU adjoint shaders. Passing `-write` appends generated words to the end of the `.lam` file without reformatting existing definitions or stripping comments.
- **Every program is differentiable.** `lam grad` has no rejected primitives: the language contains no construct that reverse-mode AD cannot handle (`lam primitives` shows the `GRAD` column, `lam grad -h` the summary, and `TestGradSupportTableMatchesBehavior` checks the table against the implementation).

  | Status | Primitives | What happens |
  |---|---|---|
  | **Differentiated** | `^ _ ~ \ , . '` and `i` · `+ - * /` · `sin cos exp sqrt` · `select` `branch` · `map` `zip` `reduce` `scan` · `rotate` `shift3d` `slice` `at` | Cotangents flow through. `select` and `branch` send the gradient to the chosen arm only. `sqrt` uses gradient `0` where `sqrt(x)` is `0`. The adjoint of `slice` is zero-padding and the adjoint of `at` is a one-hot array. |
  | **Zero gradient** | `%` · `= < >` · `not and or` · `length` · `iota` (and `i32 / i32`) | The result is an integer or a bool, so it carries no gradient. Use these freely for masks, indices and conditions. |

  How `reduce` is differentiated depends on the fold, but every fold is accepted:

  | Fold | Example | Backward pass |
  |---|---|---|
  | Sum-like: `acc' = acc + f(elem)` | `0.0 [ ^ * + ] reduce` | Parallel; nothing is saved per step. |
  | Max/min-like: each step keeps `acc` or replaces it with a value computed from `elem` | `-1e30 [ , ^ . > ~ . select ] reduce` | Parallel; the gradient goes to the one element that was selected (on a tie, the one the fold itself picked). |
  | Anything else | `1.0 [ * ] reduce`, `0.0 [ ~ 0.9 * + ] reduce` | The accumulator after every step is saved with `scan`, and the steps are replayed in reverse by a second `scan`. Sequential, and stores `N` accumulators. |

  **Loops are folds.** There is no `while`: a loop of `N` steps is a `reduce` over `N iota`, for example `state 12 iota ~ [ _ step ] reduce`, with early exit expressed as a done-flag in the state and a `branch` that skips the body. Because the step count is a literal, the saved state has a fixed size and the loop differentiates like any other fold. The clipped-polygon area root solver (`examples/geometry/geometry.lam`, a 12-step Pegasus root finder) is differentiated this way, and its gradient is checked against finite differences in `TestGradThroughPegasusRootSolver`.

  What "every program" does not mean: functions with kinks (`max`, `select`, comparisons) get a one-sided gradient at the kink, and the gradient of an iterative solver is the gradient of its `N`-step approximation. Shapes stay static as everywhere else in Laminate, so `slice` bounds and the `iota` length must be integer literals.

### 4. Agent-Native Multi-Backend Verification & Hardware-Aligned `W_dyn` Feedback
- **Multi-backend parity gate (`lam check -backend vm|c|metal|both|all`):** Rejects cycles, enforces `[plumb]`/`[comp]` naming, verifies static C99 and Metal GPU tensor shapes, and checks float test fixtures. `-backend both` runs both the VM and IEEE-compliant compiled C99 (`clang -O3`, without `-ffast-math`) and compares their outputs directly (`1e-5`); on macOS hosts with a Metal GPU, `-backend metal` executes compiled Metal compute shaders directly and `-backend all` runs VM, C99, and Apple Metal (`fastMathEnabled = NO`) and cross-checks all three.
- **Portable static + dynamic cost ledger (`lam stats -problems`):** Separates near-free routing sigils (`0.05` plumbing weight) from VM-instrumented dynamic hardware op counts per primary item (`W_dyn`: `ALU = 1.0`, `at = 1.5`, `SFU [/ % sqrt exp sin cos] = 4.0`), giving LLM agents immediate algorithmic feedback to hoist loop-invariant work and eliminate divisions/transcendentals without noisy GPU timers.

---

## Quickstart & CLI (`lam`)

```bash
# Install directly via Go, or build locally from source
go install github.com/electricshipwrights/laminate/cmd/lam@latest

# Run the compiler, VM, reverse-mode AD, and cost-model test suite
go test ./...
go build -buildvcs=false -o lam ./cmd/lam

# 1. List the 35 primitives (7 routing sigils + 28 compute/SOAC primitives)
./lam primitives

# 2. Verify acyclic DAG, sigil naming, static GPU shapes, and multi-backend parity (-backend both, or -backend all with Metal GPU)
./lam check -corpus examples/geometry/geometry.lam -problems examples/geometry/problems.json -all -backend both

# 3. Profile static ledger (L_compute + L_plumbing) and dynamic op cost (W_dyn)
./lam stats -corpus examples/geometry/geometry.lam -problems examples/geometry/problems.json

# 4. Differentiate a word or @entrypoint source-to-source (.lam -> .lam VJP)
./lam grad -corpus examples/geometry/geometry.lam -word cis -in "f32" -split

# 5. Compile an entrypoint or multi-stage layup schedule to standalone C99 & Apple Metal
./lam compile -corpus examples/geometry/geometry.lam -problems examples/geometry/problems.json -entry g3_quad_gauss9 -out /tmp/quad_metal
./lam pipeline -corpus examples/stencil3d/heat3d.lam -problems examples/stencil3d/problems.json \
  -schedule "s1_laplacian:1,s2_euler_step:4" -resize-arrays 32768 -out /tmp/heat3d

# 6. Rebuild the interactive language & compiler guide (docs/index.html)
python3 scripts/build_docs.py
```

---

## Repository Layout

- [`pkg/ast/`](pkg/ast/) — Tokenizer, acyclic DAG AST, bidirectional `[plumb]`/`[comp]` sigil naming validation, and two-tier static cost ledger (`ast_test.go`).
- [`pkg/lam/`](pkg/lam/) — `SymVal` symbolic evaluator, target-aware pull-array C99 & Apple Metal codegen (`compile.go`), multi-stage GPU layup pipeline generator & dynamic toolchain resolver (`bench.go`), VM dynamic cost profiler (`vm.go`), and source-to-source reverse-mode AD (`grad.go`, `grad_selfold.go`, `gradsupport.go`).
- [`cmd/lam/`](cmd/lam/) — Unified `lam` CLI (`primitives`, `check`, `stats`, `compile`, `pipeline`, `grad`).
- [`examples/`](examples/) — Self-contained domain-agnostic `.lam` examples and test fixtures ([`examples/geometry/`](examples/geometry/) for 2D/3D quadrature, phasors & 12-step Pegasus root-finding; [`examples/stencil3d/`](examples/stencil3d/) for 3D periodic `shift3d` heat diffusion pipelines).
- [`docs/index.html`](docs/index.html) — Self-contained interactive guide to the Laminate language, `SymVal` compiler, reverse-mode AD, and `W_dyn` co-design workflow (built by [`scripts/build_docs.py`](scripts/build_docs.py)).
