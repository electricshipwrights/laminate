# Laminate Value Smalltalk Specification (`.lam` & `.lay`)

Status: v2 frontend specification, 2026-12-13. Companion to [`docs/roadmap.md`](roadmap.md).

Laminate replaces its v1 concatenative stack surface with **Value Smalltalk**: a Tonel-inspired Smalltalk message and block syntax over **pure, statically-unboxed `SymVal` values**. Every construct lowers at compile time to flat scalar SSA registers, lazy pull-arrays (`.lam`), or fused GPU/SIMD buffer stages (`.lay`), with **zero heap objects, zero runtime dynamic dispatch, and 100% source-to-source reverse-mode differentiability (`lam grad`)**.

---

## 1. Lexical & Top-Level File Structure

- **Comments:** Smalltalk double-quoted comments `"..."` (may span lines; no nested quotes).
- **Literals:**
  - `Int` (`i32`): decimal integers (`0`, `42`, `-1`).
  - `Float` (polymorphic `f32`/`f64`, defaulting to `f32` when unconstrained): `0.0`, `-0.1`, `1.0e-8` (must begin with an optional `-`/`+` and a digit so `.` is never ambiguous with statement terminators; nonzero magnitudes restricted to `[1e-28, 1e35]` in v2 `df64`).
  - `Bool`: `true`, `false`.
  - Compile-time metadata literals (valid only in top-level declarations and enum flags like `halo: #periodic`): single-quoted strings `'../stdlib/vec3.lam'`, symbols `#Complex`, `#periodic`, `#zero`, and symbol arrays `#(re im)`.
- **Top-Level Declarations:** A `.lam` or `.lay` corpus contains only four top-level forms:
  1. **Module imports:**
     ```smalltalk
     Corpus import: '../stdlib/vec3.lam'.
     ```
     Resolved relative to the importing file with diamond deduplication, import-cycle rejection, and dead-method tree-shaking.
  2. **Zero-cost nominal value shapes (`Shape`):**
     ```smalltalk
     Shape named: #Complex slots: #(re im).
     Shape named: #PegasusBracket slots: #(a fa b fb steps).
     ```
     Declares an unboxed compile-time product type (`0` SSA ops to pack or project) and synthesizes:
     - Keyword constructor on the shape class: `Complex re: rExpr im: iExpr`
     - Unary slot readers on instances: `z re`, `z im`
     - Zero-cost structural conversions: `Complex fromTuple: aTuple` and `z asTuple`
  3. **Compile-time constant definitions (capitalized globals):**
     ```smalltalk
     Gauss9 := 9 iota collect: [ :i | Geometry gaussPoint: i ].
     ```
     Evaluated at compile time; in v2, `Known` constant arrays hoist to Metal `constant` / C99 `static const` memory.
  4. **Ply and Entrypoint definitions (Tonel `Receiver >> selector [ ... ]`):**
     ```smalltalk
     Float >> cis [
         Complex re: self cos im: self sin
     ]

     Kernel >> rotatePoints: pts by: phi [
         | rot |
         rot := phi cis.
         pts collect: [ :p | rot * p ]
     ]
     ```
     - **`Kernel >> selector [ ... ]`** defines an exported GPU / C99 / Swift entrypoint. Its external problem/C symbol ID defaults to its canonicalized selector name (`polyArea:` $\rightarrow$ `polyArea`, `rotatePoints:by:` $\rightarrow$ `rotatePoints_by`) and can be pinned explicitly with an optional Smalltalk pragma `<id: 'g2_rotate_pts'>` at the top of the body. Optional parameter shape annotations `(pts : [Complex])` tag incoming buffer shapes at `0` runtime cost.
     - **`<Receiver> >> selector [ ... ]`** on any built-in type (`Number`, `Float`, `Int`, `Bool`, `Tuple`, `Array`), declared `Shape` (`Complex`, `Vec3`), or stateless capitalized helper namespace (`Geometry >> besselJ1K: k dz: dz`) defines an inlined zero-cost helper ply. Inside value methods, `self` binds the receiver.

---

## 2. Expression Grammar & Precedence

Everything inside `[ ... ]` is an expression sequence:

```text
Body       := Pragma? Temps? Stmt ('.' Stmt)* '.'?
Pragma     := '<' KeywordMsg '>'
Temps      := '|' Ident+ '|'
Stmt       := Assign | Expr
Assign     := (Ident | TuplePat) ':=' Expr
TuplePat   := '{' Ident ('.' Ident)+ '}'
```

The value of any method or `[ :args | ... ]` block is its **final `Expr`**.

### Message Precedence (Tightest $\rightarrow$ Loosest)

Value Smalltalk preserves Smalltalk's **Unary > Binary > Keyword** spine, refining only the Binary tier into four familiar mathematical sub-tiers so numerical physics formulas evaluate without surprises:

| Tier | Form | Associativity | Examples |
|---|---|---|---|
| **1. Primary** | Literals, `self`, identifiers, `( Expr )`, `{ e1. e2 }`, `[ :x \| ... ]` | — | `theta`, `{ c. s }`, `(a + b)` |
| **2. Unary** | `Expr unarySelector` | Left-to-right | `theta cos`, `u sq`, `panel f64`, `9 iota`, `self fb` |
| **3. Binary — Mul** | `*` `/` `%` | Left-to-right | `0.5 * k * dz`, `i % nx` |
| **4. Binary — Add** | `+` `-` | Left-to-right | `ar * br - ai * bi`, `u cos * r + x0` |
| **5. Binary — Cmp** | `=` `~=` `<` `>` `<=` `>=` | Non-associative | `self fb * fNew > 0.0` |
| **6. Binary — Logic** | `&` (eager AND), `\|` (eager OR) | Left-to-right | `(i >= 0) & (i < n)` |
| **7. Keyword** | `Expr kw1: arg1 kw2: arg2 ...` | Requires `( ... )` to nest | `small select: maclaurin else: exact` |

- **Unboxed Anonymous Tuples (`{ e1. e2. ... }`):** Packs $k \ge 2$ expressions into a right-nested compile-time `SymPair` (`{ a. b. c }` $\equiv$ `(a, (b, c))`), matching `{"pair": ...}` and `{"tuple": ...}` in `problems.json`.

---

## 3. The Five Semantic Invariants (Zero-Overhead GPU & Total AD)

1. **Static Acyclic Dispatch Only:** Every message send resolves statically at compile time from `(ReceiverShape, Selector)` over a strictly acyclic call DAG (`ValidateAndSortDAG`). User shapes may overload binary/unary/keyword selectors (e.g., `Complex >> *`, `Vec3 >> +`) with **zero vtables and zero runtime call overhead**. Recursion is rejected at compile time.
2. **Scope-Local `| temps |` & Read-Only Block Capture:** `:=` may only bind identifiers declared in the *immediately enclosing* method or block's `| ... |` bar. Straight-line rebinding in the same scope (`x := x + 1.0`) desugars to a fresh SSA binding (`x_1`), whereas assigning to an outer scope's variable inside `[ :elem | ... ]` is a compile-time error directing the author to `inject:into:`. Outer variables referenced inside `[ :elem | ... ]` are captured by immutable value (`SymVal.Bound`).
3. **No Non-Local `^` Returns:** `^` is omitted (or rejected inside blocks). Neither methods nor `[ ... ]` blocks can perform early or stack-unwinding non-local returns, keeping control flow 100% reducible to SIMD MUXes / structured SSA `phi` joins.
4. **Native Eager MUX vs. Lazy Branch:**
   - `cond select: tVal else: fVal` evaluates `tVal` and `fVal` eagerly (standard Smalltalk argument evaluation) and lowers to a branchless hardware ternary MUX across scalars, `Tuple`s, or matching `Shape`s (propagating per-value `fault_bits` tainting in v2).
   - `cond ifTrue: [ ... ] ifFalse: [ ... ]` defers evaluation via `[ ... ]` blocks and lowers to structured `branch` control flow (requiring identical static return `Shape`s from both blocks).
5. **No In-Place Array Mutation or Unbounded `whileTrue:`:** Arrays have `at:` (0-based), views, and SOACs—never `at:put:`. Loops in `.lam` are bounded folds (`12 iota inject: init into: [ :s :i | ... ]`); unbounded convergence and checkpointed time stepping live exclusively in `.lay` (`convergeTol:maxIters:step:`, `evolveSteps:checkpoints:step:`).

---

## 4. Primitive Vocabulary

### 4.1 `.lam` Per-Thread Register & Pull-Array Primitives

| Category | Message Signature | Semantics & AD Status (`GRAD`) |
|---|---|---|
| **Arithmetic** | `a + b` · `a - b` · `a * b` · `a / b` · `a % b` · `x negated` | `i32 op i32 -> i32` (Euclidean `/` and `%`); promotes to float if either is float. `+ - *` float `/` `negated`: **yes**; `i32 /` and `%`: **zero**. |
| **Transcendentals** | `x sin` · `x cos` · `x exp` · `x sqrt` | Float SFU intrinsics (`4.0` `W_dyn` in `f32`, `28.0` in v2 `f64`). **yes**. |
| **Precision *(v2)*** | `x f64` · `x f32` | Tuple/Shape-recursive precision casts (`0` ops on C99; `df64` `(hi, lo)` on Metal). Adjoints: `(f64)† = f32`, `(f32)† = f64`. **yes**. |
| **Comparisons & Logic** | `a = b` · `a ~= b` · `a < b` · `a > b` · `a <= b` · `a >= b` · `b not` · `a & b` · `a \| b` | Produce `Bool`. **zero**. |
| **Conditionals** | `b select: t else: f` · `b ifTrue: [ T ] ifFalse: [ F ]` | Eager branchless MUX vs. structured conditional; gradient flows strictly to chosen arm. **yes**. |
| **Block Unquoting** | `q value` · `q value: x` · `q value: x value: y` | Inlines compile-time block closure `q` (`i` in v1). **yes**. |
| **Views & Indexing** | `n iota` · `arr length` · `arr at: idx` · `arr rotate: k` · `arr sliceFrom: s dropLast: d` · `arr shift3d: dims by: delta` | `0`-copy pull-array index rewrites (`n`, `s`, `d` integer literals; 0-based `at:`). `iota`, `length`: **zero**; `at:`, `rotate:`, `sliceFrom:dropLast:`, `shift3d:by:`: **yes**. *(In v2, `shift3d:` moves to `.lay`.)* |
| **Array SOACs** | `arr collect: [ :x \| ... ]`<br>`a with: b collect: [ :x :y \| ... ]`<br>`arr inject: init into: [ :acc :x \| ... ]`<br>`arr scan: init into: [ :acc :x \| ... ]` | `map`, `zip`, `reduce` (parallel sum-like, parallel selection/max/min-like, or `scan`-replayed general fold), and `scan`. **yes**. |

### 4.2 `.lay` Runtime `[N]` Buffer & Solver Primitives *(v2)*

`.lay` shares the exact same Value Smalltalk grammar, `Shape`s, `{ ... }` zip-tuple routing, and host-scalar `.lam` ply sends, adding 12 device/host buffer stage messages:

- **Fused Data-Parallel Dispatchers & Views:**
  - `buf collect: [ :x | ... ]` · `a with: b collect: [ :x :y | ... ]` · `n collectIota: [ :i | ... ]`
  - `bufA collect2dWith: bufB do: [ :a :b | ... ]`
  - `buf shift3d: dims by: delta halo: mode` (`#periodic` or `#zero`)
  - `buf inject: init into: [ :acc :x | ... ]`
  - `modes reduce2dWith: panels init: zero into: [ :m :p | ... ]`
  - `dest scatterAddFrom: src using: [ :a | ... ]`
- **Solvers & Multi-Dispatch Control:**
  - `mat luSolve: rhs`
  - `b pcgFrom: x0 tol: tol maxIters: maxIt operator: [ :x | ... ] precond: [ :r | ... ]`
  - `b bicgstabFrom: x0 tol: tol maxIters: maxIt operator: [ :x | ... ] precond: [ :r | ... ]`
  - `x0 convergeTol: tol maxIters: maxIt step: [ :x | ... ]`
  - `s0 evolveSteps: nSteps checkpoints: nSnaps step: [ :s | ... ]`
  - `cond ifTrue: [ ... ] ifFalse: [ ... ]`

---

## 5. ANF Reverse-Mode AD (`lam grad`) & Selector Conventions

Because Value Smalltalk methods normalize trivially to flat A-Normal Form temporaries (`| v1 v2 ... | v1 := ... .`), `lam grad` differentiates without stack-depth-indexed `bubbleUp`/`bubbleDown` chains and emits clean, human-readable Value Smalltalk directly:

- **Combined VJP selector rule:**
  - Unary `Recv >> msg` $\rightarrow$ `Recv >> msgVjp: dOut`
  - Keyword `Recv >> kw1: a1 kw2: a2` $\rightarrow$ `Recv >> kw1: a1 kw2: a2 vjp: dOut` *(including `Kernel >> ... vjp: dOut`)*
  - Binary `Recv >> * b` $\rightarrow$ `Recv >> mul: b vjp: dOut` (`+`/`add:`, `-`/`sub:`, `*`/`mul:`, `/`/`div:`)
  - **Return value:** Returns `dIn` directly when 1 input (among `[self, a1, a2, ...]`) is active, or `{ dIn1. dIn2. ... }` in parameter order when $\ge 2$ inputs are active (wrapped as `{ primalOut. cotangents }` under `-keep-primal`).
- **Split Forward/Backward (`-split`) selector rule:**
  - Forward: `Recv >> msgFwd` (unary) or `Recv >> kw1: a1 kw2Fwd: a2` / `msgFwd:...` returning `{ primalOut. tape }`.
  - Backward: `OutType >> msgBwd: tape` (or `<customName>Bwd: tape` via `-name`), where `self` is `dOut`, returning the active input cotangent(s).

---

## 6. Identifier-Length-Invariant Static Cost Ledger (`L_static`)

`lam stats` prices structural AST complexity rather than identifier string length, so descriptive names (`sameSign`, `PegasusBracket`) cost the exact same as 1-letter names:

- **Zero-SSA wiring (`0.05` plumbing units):** local/parameter/`self` reads, `:=` bindings, `{ ... }` tuple pack/unpack slots, `Shape` slot reads (`self re`) and `Shape` constructor slots, block argument headers (`:x`). `Shape` declarations cost `0.15` framing.
- **Compute nodes (`L_compute`):**
  - `1.00`: literals, user ply sends, arithmetic (`+ - * negated`), precision casts (`f32 f64`), comparisons/logic, `select:else:`, array views/indexing (`iota`, `length`, `at:`, `rotate:`, `sliceFrom:dropLast:`, `shift3d:`), `value...`.
  - `1.50`: SOACs & control blocks (`collect:`, `with:collect:`, `inject:into:`, `scan:into:`, `ifTrue:ifFalse:`, `.lay` stage messages).
  - `3.00`: SFU & division primitives (`/`, `%`, `sqrt`, `exp`, `sin`, `cos`).
  - Definition framing: `+2.00` per helper ply, `+1.00` per `Kernel >>` entrypoint.
- **Dynamic Cost (`W_dyn`):** Unchanged—counts exact VM-executed hardware ALU (`1.0`), `at:` (`1.5`), and SFU (`4.0`, plus v2 `f64` weights `6.0`/`28.0`) operations per primary item.
