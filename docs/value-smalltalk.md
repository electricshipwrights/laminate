# Laminate Value Smalltalk Specification (`.lam` & `.lay`)

Status: v2 frontend specification, 2026-12-13. Companion to [`docs/roadmap.md`](roadmap.md).

Laminate replaces its v1 concatenative stack surface with **Value Smalltalk**: a Tonel-inspired Smalltalk message and block syntax over **pure, statically-unboxed `SymVal` values**. Every construct lowers at compile time to flat scalar SSA registers, lazy pull-arrays (`.lam`), or fused GPU/SIMD buffer stages (`.lay`), with **zero heap objects, zero runtime dynamic dispatch, and 100% source-to-source reverse-mode differentiability (`lam grad`)**.

---

## 0. Rollout Boundary: Phase 1 Step 1 vs. Steps 2–6

So that Phase 1 Step 1 has an exact, self-contained implementation target, Value Smalltalk lands across Phase 1 as follows:

- **Phase 1 Step 1 (Frontend & ANF `lam grad` cutover over `f32`/`i32`/`bool` semantics):**
  - Full Value Smalltalk lexer, parser, pretty-printer, `Corpus import:`, typed `Shape` declarations (`Shape named:slots:` / `Shape named:slots:types:`), `Namespace named:`, top-level constants, `Type >> selector` / `Shape class >> selector` plies, and typed `Kernel >>` entrypoints.
  - All `.lam` primitives in §4.1 (except `f64`/`f32` precision casts), including `.lam` `shift3d:by:` and `lam pipeline -schedule` over `Kernel >>` entrypoints so `examples/stencil3d` runs unmodified between Step 1 and Step 5.
  - ANF `lam grad` with generated nominal cotangent and tape `Shape`s, `ZeroCot` zero-byte inactive markers (§5), shell-safe `-word` CLI targets, idempotent `-write` regeneration, and identifier-length-invariant `L_static` (§6, re-baselined from v1).
  - Explicit detection of v1 concatenative source (`: name ... ;`, `@entry`, `#` line comments), emitting a clear `"v1 concatenative syntax detected; Laminate v2 expects Value Smalltalk"` diagnostic rather than a generic parse failure.
- **Phase 1 Steps 2–6 & Phases 2–3:**
  - **Step 2:** `f64` / `f32` unary casts, `[1e-28, 1e35]` float literal exponent guard, 64-bit C/VM oracle, `c-emu`, and Metal `df64`.
  - **Step 3:** 64-bit partial evaluation (`Known` / `KnownFault`), constant-table hoisting to Metal `constant` / C99 `static const`, budgeted fold unrolling, and `0_adj` pruning.
  - **Step 4:** Value-carried `fault_bits` ABI and `lam check -grad`.
  - **Step 5 & Phases 2–3:** `.lay` runtime `[N]T` `Buffer` language (§4.2), moving `shift3d:by:halo:` to `.lay`, retiring `lam pipeline -schedule`, and migrating `laminate-physics`.
  - **Step 6:** `lam compile -target swift` generating `@frozen public struct` `Shape`s, labeled Swift methods, and command-buffer batching.

---

## 1. Lexical & Top-Level File Structure

### 1.1 Identifiers, Comments & Literals

- **Identifiers:** `[A-Za-z][A-Za-z0-9_]*`. Lowercase-initial identifiers name temporaries, parameters, and selectors; uppercase-initial identifiers name global types, `Shape`s, `Namespace`s, and constants.
- **Comments:** Smalltalk double-quoted comments `"..."` (may span lines; no nested quotes). A `#` not followed by a valid symbol/symbol-list start is rejected with a hint pointing to `"..."` comments.
- **Number literals & signed-literal lexing:**
  - `Int` (`i32`): decimal integers (`0`, `42`, `-1`) with no decimal point and no exponent.
  - `Float`: decimal numbers containing a fractional `.` immediately followed by $\ge 1$ digit (`0.0`, `-0.1`), an exponent `e`/`E` *with or without* a fractional point (`1.0e-8`, `1e-8`, `1e8`—unlike Pharo, `1e8` is always a `Float`), or both. Leading-dot `.5` is invalid, and `1.` is never a `Float` literal—it lexes as the `Int` literal `1` followed by the `.` statement/tuple separator (so `x := 1.` and `{ 1. 2 }` lex cleanly as `Int`s). In Step 2+, nonzero `Float` literals outside `[1e-28, 1e35]` are rejected at compile time to protect Metal `df64`'s `lo` limb.
  - **Binary `-` vs. negative literal:** `-` (or `+`) starts a signed number literal *only* when immediately followed by a digit **and** the preceding token cannot end an expression (start of body, or immediately after `(`, `[`, `{`, `.`, `|`, `:=`, a binary operator, or a keyword `kw:`). After an identifier, literal, `self`, `)`, `]`, or `}`, `-1` lexes as binary `-` followed by `1`, so `i -1` and `x -0.1` always parse as `i - 1` and `x - 0.1`. Because a negative literal is a single primary token, `-2 sq` parses as `(-2) sq` (`4`).
  - **Polymorphic float literal lifetime (Step 2+):** A `Float` literal starts as an untyped 64-bit constant and **retains its precision polymorphism across `:=` local bindings, tuple/`Shape` slots, and top-level capitalized constants (`Gauss9`)**. Each leaf arithmetic use specializes the constant to its peer operand's precision (`c := 0.1. (x * c) + (y f64 * c)` uses `f32` `0.1` on the left and 2-limb `df64` `0.1` on the right). An unconstrained constant reaching an unannotated output defaults to `f32`.
- **`Bool` & `ZeroCot` literals:** `true`, `false`, and `ZeroCot` (the 0-byte unit cotangent value; see §5).
- **Compile-time metadata literals** (valid only in top-level declarations, pragmas, and literal enum flags such as `halo: #periodic`): single-quoted strings `'../stdlib/vec3.lam'`, symbols `#Complex`, `#periodic`, `#zero`, and symbol lists `#(re im)`.

### 1.2 Global Capitalized Namespace & Top-Level Declarations

All built-in class/module names (`Corpus`, `Shape`, `Namespace`, `Kernel`, `Value`, `Number`, `Float`, `Int`, `Bool`, `ZeroCot`, `Tuple`, `Array`, and `.lay`'s `Buffer`), user `Shape`s, user `Namespace`s, and top-level constants share **one flat capitalized identifier table**. Redefining or shadowing any capitalized name in a corpus is a compile error.

A `.lam` or `.lay` file contains five top-level forms:

1. **Module imports:**
   ```smalltalk
   Corpus import: '../stdlib/vec3.lam'.
   ```
   Resolved relative to the importing file with diamond deduplication, cycle rejection, and dead-method tree-shaking.
2. **Typed zero-cost nominal value shapes (`Shape`):**
   ```smalltalk
   "Omitting `types:` is shorthand for all-`Float` (precision-polymorphic float) slots:"
   Shape named: #Complex slots: #(re im).
   Shape named: #Vec3 slots: #(x y z).

   "Explicit slot types fix nested Shapes, i32/bool fields, and .lay Buffer bundles:"
   Shape named: #Panel slots: #(p0 p1 p2 p3) types: { Vec3. Vec3. Vec3. Vec3 }.
   Shape named: #PegasusBracket slots: #(a fa b fb steps) types: { Float. Float. Float. Float. i32 }.
   Shape named: #VOFState slots: #(u v w p alpha) types: { [C]f32. [C]f32. [C]f32. [C]f64. [C]f32 }.
   ```
   - Every slot has a statically declared `SlotTypeExpr` (§1.3); omitting `types:` is exact shorthand for `types: { Float. ... . Float }` of matching arity, so buffer and struct layouts are **100% fixed at the `Shape` declaration** without body inference.
   - **`.lam` value `Shape`s vs. `.lay` container `Shape`s:** A `.lam` `Shape` may hold scalars (`Float`, `f32`, `f64`, `i32`, `bool`, `ZeroCot`), `Tuple`s, literal-sized arrays `[9]f32`, and earlier `.lam` `Shape`s (`0` SSA ops to construct or project; valid as buffer elements `[P]Panel`). A `.lay` container `Shape` (such as `AMRMesh` or `VOFState`) may also hold runtime-sized `[C]T` `Buffer` slots; it represents a compile-time bundle of device/host buffer handles (valid as a `Kernel >>` parameter/result or `.lay` state, never nested inside `[N]...` array elements).
   - Slot names must be unique lowercase identifiers and **cannot** shadow `self`, `true`, `false`, or built-in unary selectors (`f32`, `f64`, `asTuple`, `length`, `value`, `not`, `negated`, `sin`, `cos`, `exp`, `sqrt`, `iota`).
   - Synthesizes: keyword constructor (`Complex re: r im: i`), unary slot readers (`z re`, `z im`), and—for `.lam` value `Shape`s with $k \ge 2$ slots—`Complex fromTuple: aTuple` and `z asTuple`.
3. **Explicit stateless helper namespaces (`Namespace`):**
   ```smalltalk
   Namespace named: #Geometry.
   ```
   Declares a stateless receiver for multi-argument helper plies (`Geometry >> besselJ1K: k dz: dz`), ensuring receiver typos like `Geomtry >> ...` fail immediately.
4. **Compile-time constant definitions:**
   ```smalltalk
   Gauss9 := 9 iota collect: [ :i | Geometry gaussPoint: i ].
   ```
   Must be pure compile-time expressions; hoisted to Metal `constant` / C99 `static const` memory in Step 3+.
5. **Ply and Entrypoint definitions (Tonel `Receiver >> selector [ ... ]`):**
   - **Instance plies (`<ValueTypeOrShape> >> selector [ ... ]`):** Receiver is a built-in value type (`Value`, `Number`, `Float`, `Int`, `Bool`, `ZeroCot`, `Tuple`, `Array`, or `.lay` `Buffer`) or a declared `Shape`. Inside the body, `self` binds the receiver value; parameters are unannotated and instantiate polymorphically per call site.
   - **Class-side `Shape` & `Namespace` plies (`<Shape> class >> selector [ ... ]` or `<Namespace> >> selector [ ... ]`):** Zero-runtime-slot static methods invoked on the global name (`Complex zero`, `Geometry gaussPoint: i`). Referencing `self` is a compile error.
   - **Exported entrypoints (`Kernel >> selector [ ... ]`):**
     ```smalltalk
     Kernel >> rotatePoints: (pts : []Complex) by: (phi : f32) [
         <id: 'g2_rotate_pts'>
         | rot |
         rot := phi cis.
         pts collect: [ :p | rot * p ]
     ]
     ```
     - Every `Kernel >>` parameter **must** carry an explicit `(param : TypeExpr)` annotation; referencing `self` is a compile error.
     - **External entrypoint ID:** Defaults to the selector with trailing `:` stripped and internal `:` replaced by `_` (`polyArea:` $\rightarrow$ `polyArea`, `rotatePoints:by:` $\rightarrow$ `rotatePoints_by`), overridable via `<id: 'g2_rotate_pts'>`. Duplicate resolved external IDs across `Kernel >>` methods are a compile error.

### 1.3 `Shape` Slot & `Kernel >>` Type Grammar (`TypeExpr` & `DimSpec`)

```text
SlotTypeExpr := 'Float' | TypeExpr                  "`Float` leaves stay f32/f64-polymorphic inside Shapes"
TypeExpr     := 'f32' | 'f64' | 'i32' | 'bool' | 'ZeroCot'
              | ShapeIdent ('f32' | 'f64')?         "bare Shape specializes `Float` leaves to f32; `Panel f64` to f64"
              | '{' TypeExpr ('.' TypeExpr)+ '}'    "anonymous right-nested Tuple"
              | '[' DimSpec ']' TypeExpr            "array/buffer: [9]f32, []Complex, [N]f64, [N*N]f64"
DimSpec      := /* empty */ | DimAtom ('*' DimAtom)*
DimAtom      := IntLit | Ident
```

- **Polymorphic `Float` specialization at `Kernel >>` boundaries:** Inside a `Kernel >>` `TypeExpr`, writing bare `Complex` or `Panel` specializes any polymorphic `Float` leaves of that `Shape` to `f32` (`8` bytes for `Complex`, `48` bytes for `Panel`), while writing `Complex f64` or `Panel f64` (Step 2+) specializes all `Float` leaves to `f64` (`16` bytes / `96` bytes), leaving `i32`, `bool`, and concrete `f32`/`f64` slots unchanged.
- **Symbolic dimension binding (`DimSpec`):**
  - In `.lam` (Steps 1–4): `[9]f32` fixes length `9`; `[]T` or `[N]T` / `[N*M]T` binds concrete lengths from the active `problems.json` test case (or `-in` / `-resize-arrays N`), checking dimension products (`len == N * N`) and tagging `Shape` elements at `0` runtime cost.
  - In `.lay` (Step 5+): every symbolic `Ident` (`N`, `M`, `C`) appearing in a product dimension (`[N*N]f64`, `[N*M]Complex`) must also bind linearly in at least one parameter (e.g. `[N]f64` alongside `[N*N]f64`, or exact integer square root when `[N*N]f64` is the sole occurrence of `N`), and generated host/Swift wrappers verify all dimension equations before dispatch.

---

## 2. Expression Grammar, Precedence & Differences From Smalltalk

### 2.1 Body Grammar & Statement Rules

```text
Body     := Pragma? Temps? (Assign '.')* Expr '.'?
Pragma   := '<' Keyword Literal '>'
Temps    := '|' Ident+ '|'
Assign   := (Ident | TuplePat) ':=' Expr
TuplePat := '{' Ident ('.' Ident)+ '}'
```

- **No dead non-final expressions:** Every statement before the final `Expr` **must** be an `Assign` (`:=`). A bare expression followed by `.` before another statement has no effect in a pure language (and catches stray `.` splits), so it is a compile error.
- **Final expression required:** A `Body` **must** end with an `Expr` (never a trailing `:=` assignment) and evaluates to that `Expr`.
- **Definite assignment & scope-local `| temps |`:** Every variable bound by `:=` (including every identifier inside a `TuplePat`) must appear in the *immediately enclosing* method or block's `| ... |` bar. Reading a `| temp |` before it is definitely assigned is a compile error (never `nil`).
- **No `^` and no `;` cascades:** `^` and `;` are rejected everywhere.

### 2.2 Precedence Table (Tightest $\rightarrow$ Loosest)

| Tier | Form | Associativity | Examples |
|---|---|---|---|
| **1. Primary** | Literals, `self`, identifiers, `( Expr )`, `{ e1. e2 }`, `[ :x \| ... ]` | — | `-2`, `{ c. s }`, `(a + b)` |
| **2. Unary** | `Expr unarySelector` | Left-to-right | `theta cos`, `-2 sq` (`4`), `panel f64`, `9 iota` |
| **3. Binary — Mul** | `*` `/` `%` | Left-to-right | `0.5 * k * dz`, `i % nx` |
| **4. Binary — Add** | `+` `-` | Left-to-right | `ar * br - ai * bi`, `u cos * r + x0` |
| **5. Binary — Cmp** | `=` `~=` `<` `>` `<=` `>=` | Non-associative | `self fb * fNew > 0.0` |
| **6. Binary — Logic** | `&` (eager AND), `\|` (eager OR) | Left-to-right | `i >= 0 & i < n` (`(i >= 0) & (i < n)`) |
| **7. Keyword** | `Expr kw1: arg1 kw2: arg2 ...` | Requires `( ... )` to nest | `small select: maclaurin else: exact` |

User methods **cannot** invent new binary operator tokens; binary overloads on user `Shape`s are restricted to the fixed 13 operators in Tiers 3–6 (`+ - * / % = ~= < > <= >= & |`).

### 2.3 Right-Nested Tuples (`{ e1. e2. ... }`)

`{ a. b. c }` is syntactic sugar for right-nested binary pairs `{ a. { b. c } }` (`KindPair`), matching `{"pair": ...}` and `{"tuple": ...}` in `problems.json`:

- Tuple arity beyond 2 is structural convention rather than a separate flat type: `{ first. rest } := { 1. 2. 3 }` is valid and binds `rest` to `{ 2. 3 }`.
- `{ x. y } := expr` destructures anonymous `Tuple`s **only**; destructuring a nominal `Shape` with `{ ... } :=` is a compile error (use named slot readers `z re` or explicit `z asTuple`).
- For a $k$-slot `.lam` value `Shape` ($k \ge 2$), `ShapeName fromTuple: t` unpacks `k - 1` right-nested `KindPair` spine nodes `{ s1. { s2. ... sk } }` and checks each against the declared `SlotTypeExpr`.

### 2.4 Differences From Smalltalk-80

| Construct | Smalltalk-80 / Pharo | Laminate Value Smalltalk |
|---|---|---|
| `a + b * c` | `(a + b) * c` (strict left-to-right binary) | `a + (b * c)` (`* / %` bind tighter than `+ -`) |
| `arr at: 1` | 1-based (first element) | **0-based** (second element, matching `N iota` = `0..N-1` & C99/Metal) |
| `7 / 2` | `Fraction` `(7/2)` | Euclidean `i32` integer quotient `3` (`7.0 / 2.0` is `3.5`) |
| `1e8` | `Integer` `100000000` | `Float` `1.0e8` |
| `{ a. b }` | Dynamically allocated `Array` | Unboxed compile-time right-nested `Tuple` (`SymPair`) |
| `#(re im)` | Literal `Array` usable anywhere | Declaration metadata only (`Shape named:slots:`) |
| `^ expr` / `;` / `nil` temps | Non-local block returns, cascades, `nil`-initialized temps | All three rejected at compile time |
| `inject:into:` *(in `.lay`)* | Arbitrary sequential left fold | Compiler-verified associative GPU tree reduction (§4.2) |

---

## 3. Dispatch & Semantic Invariants (Zero-Overhead GPU & Total AD)

1. **Single-Receiver Static Acyclic Dispatch (`0.5 * v` Rule):**
   - Dispatch resolves **solely on the static receiver type** over a strictly acyclic call DAG (`ValidateAndSortDAG`); recursion is a compile error.
   - User methods **cannot** redefine built-in primitives on built-in types (`Float >> +`, `Array >> collect:` are rejected).
   - **Trait lookup order:** For scalar receivers (`Float` or `Int`), lookup checks concrete type (`Float` or `Int`) $\rightarrow$ `Number` $\rightarrow$ `Value`. For `Tuple`, `Array`, `.lay` `Buffer`, `ZeroCot`, or a `Shape`, lookup checks that type $\rightarrow$ `Value` (arrays dispatch on `Array`/`Buffer` generically, never element-specialized `[Complex] >> ...`).
   - **Mixed scalar–`Shape` binary ops:** Because dispatch is receiver-only, `0.5 * v` dispatches to primitive `Float >> *`, which rejects a `Shape` argument with a targeted diagnostic: *"`Float >> *` expects `Float` or `Int`, got `Vec3`; write scalar-shape scaling on the shape (e.g. `v scale: 0.5`)"*.
2. **Scope-Local `:=` & Immutable Block Capture:** Assigning to an outer scope's variable inside `[ :x | ... ]` is a compile error directing the author to `inject:into:`. Straight-line rebinding in the same scope (`x := x + 1.0`) lowers to fresh SSA `x_1`.
3. **Compile-Time-Only Blocks (`[ :x | ... ]`):** Blocks (`KindQuot`) may be passed directly to SOACs and `ifTrue:ifFalse:`, bound to local `| temps |`, passed to helper plies, and invoked via `value` / `value:` / `value:value:` (both SOACs and `ifTrue:ifFalse:` accept block variables as well as literal `[ ... ]` blocks). Blocks **cannot** be placed in `Tuple`s, `Shape`s, or `Array`s/`Buffer`s, returned from `select:else:` or `ifTrue:ifFalse:`, or appear in `Kernel >>` signatures.
4. **Native Eager MUX vs. Lazy Branch:** `cond select: tVal else: fVal` evaluates value arguments eagerly into a branchless hardware MUX; `cond ifTrue: [ ... ] ifFalse: [ ... ]` defers block arguments into structured `branch` control flow (requiring identical static return `Shape`s).
5. **No In-Place Mutation or Unbounded `.lam` Loops:** No `at:put:` and no `whileTrue:`. Loops in `.lam` are folds over `N iota`; runtime convergence and time loops live in `.lay`.

---

## 4. Primitive Vocabulary

### 4.1 `.lam` Per-Thread Register & Pull-Array Primitives

| Category | Message Signature | Semantics & AD Status (`GRAD`) |
|---|---|---|
| **Arithmetic** | `a + b` · `a - b` · `a * b` · `a / b` · `a % b` · `x negated` | `i32 op i32 -> i32` (Euclidean `/` and `%`); promotes to float if either is float. `+ - *` float `/` `negated`: **yes**; `i32 /` and `%`: **zero**. |
| **Transcendentals** | `x sin` · `x cos` · `x exp` · `x sqrt` | Float SFU intrinsics (`4.0` `W_dyn` in `f32`, `28.0` in Step 2+ `f64`). **yes**. |
| **Precision *(Step 2+)*** | `x f64` · `x f32` | `Shape`-/`Tuple`-recursive precision casts (`0` ops on C99; `df64` `(hi, lo)` on Metal). Adjoints: `(f64)† = f32`, `(f32)† = f64`. **yes**. |
| **Comparisons & Logic** | `a = b` · `a ~= b` · `a < b` · `a > b` · `a <= b` · `a >= b` · `b not` · `a & b` · `a \| b` | Produce `Bool`. **zero**. |
| **Conditionals** | `b select: t else: f` · `b ifTrue: [ T ] ifFalse: [ F ]` | Eager branchless MUX vs. structured conditional; gradient flows strictly to chosen arm (`0_adj` skips unselected arm). **yes**. |
| **Block Unquoting** | `q value` · `q value: x` · `q value: x value: y` | Inlines compile-time block closure `q`. **yes**. |
| **Views & Indexing** | `n iota` · `arr length` · `arr at: idx` · `arr rotate: k` · `arr sliceFrom: s dropLast: d` · `arr shift3d: dims by: delta` | `0`-copy pull-array index rewrites (`n`, `s`, `d` integer literals; 0-based `at:`). `iota`, `length`: **zero**; `at:`, `rotate:`, `sliceFrom:dropLast:`, `shift3d:by:`: **yes**. *(`shift3d:` moves to `.lay` in Step 5.)* |
| **Array SOACs** | `arr collect: [ :x \| ... ]`<br>`a with: b collect: [ :x :y \| ... ]`<br>`arr inject: init into: [ :acc :x \| ... ]`<br>`arr scan: init into: [ :acc :x \| ... ]` | `map`, `zip`, `reduce` (parallel sum-like, parallel selection/max/min-like, or sequential `scan`-replayed general fold), and `scan`. **yes**. |

### 4.2 `.lay` Runtime `[N]` Buffer & Solver Stage Primitives *(Step 5 & Phases 2–3 — 13 Messages)*

`.lay` shares Value Smalltalk's grammar, `Shape`s, `{ ... }` zero-copy buffer zip-tuples, and host-scalar `.lam` ply sends, adding 13 stage primitives (all **yes** under `lam grad`; runtime `n iota` in `.lay` produces a lazy index range `[N]i32` with `0` DRAM allocation for `n iota collect: [ :i | ... ]`):

| Message Signature | Types & Block Contract | Semantics & Reverse-Mode AD (`GRAD`: **yes**) |
|---|---|---|
| `buf collect: [ :a \| ... ]` | `[N]A` (or `n iota` / `{ buf1. view2 }`), `[:a \| A -> B] -> [N]B` | 1 fused `N`-thread dispatch; VJP runs `collect:` of ply VJP (`0` atomics). |
| `bufA with: bufB collect: [ :a :b \| ... ]` | `[N]A`, `[N]B`, `[:a :b \| A, B -> C] -> [N]C` | 1 fused `N`-thread zip dispatch; VJP runs `collect:` splitting `{ dA. dB }`. |
| `bufA with: bufB collect2d: [ :a :b \| ... ]` | `[N]A`, `[M]B`, `[:a :b \| A, B -> C] -> [N*M]C` | 1 fused `N * M` 2D dispatch; VJP runs two `reduce2dWith:init:into:` passes. |
| `buf shift3d: dims by: delta halo: mode` | `[N]A`, `{i32. i32. i32}`, `{i32. i32. i32}`, `#periodic\|#zero -> [N]A` | `0`-copy 3D view; adjoint is `shift3d: dims by: delta negated halo: mode`. |
| `buf inject: init into: [ :acc :a \| ... ]` | `[N]A`, `Acc`, `[:acc :a \| Acc, A -> Acc] -> Acc` | **Verified associative 2-pass GPU tree reduction** (see rule below); VJP broadcasts `dAcc` (sum) or one-hot scatters to winning index (selection). |
| `modes reduce2dWith: panels init: z into: [ :m :p \| ... ]` | `[M]A`, `[P]B`, `Acc` (float-only leaves), `[:m :p \| A, B -> Acc] -> [M]Acc` | **Additive 2D tree reduction** (`z + sum_p block(m, p)` via leafwise float `+` on `Acc`); VJP transposes `(M, P) -> (P, M)`. |
| `dest scatterAddFrom: src using: [ :a \| ... ]` | `[N]C`, `[M]A`, `[:a \| A -> {i32. C} \| [K]{i32. C}] -> [N]C` | Deterministic sort + segmented leafwise `+` reduction (CSR hoist when static); dual to `.lam` `at:`. |
| `mat luSolve: rhs` | `[N*N]f64`, `[N]f64 -> [N]f64` | Deterministic dense $Ax = b$; VJP solves $A^T\lambda = \bar{x}$ reusing $LU$ factors. |
| `b pcgFrom: x0 tol: t maxIters: m operator: [ :x \| ... ] precond: [ :r \| ... ]` | `[N]T`, `[N]T`, `f64`, `i32`, `[:x \| [N]T->[N]T]`, `[:r \| [N]T->[N]T] -> [N]T` | Matrix-free SPD PCG (`FAULT_NOCONVERGE` on miss); VJP solves $A\lambda = \bar{x}$ (`0` steps taped). |
| `b bicgstabFrom: x0 tol: t maxIters: m operator: [ :x \| ... ] precond: [ :r \| ... ]` | Same signature as `pcgFrom:...` for nonsymmetric $A$ | Nonsymmetric BiCGSTAB; VJP synthesizes linear transpose `precondT:` and solves $A^T\lambda = \bar{x}$. |
| `x0 convergeTol: t maxIters: m step: [ :x \| ... ]` | `X`, `f64`, `i32`, `[:x \| X -> { X. f64 }] -> X` | Runs until `relRes <= t`; VJP uses Implicit Function Theorem $(I - J_x^T)\lambda = \bar{x}^*$. |
| `s0 evolveSteps: n checkpoints: k step: [ :s \| ... ]` | `S`, `i32`, `i32`, `[:s \| S -> S] -> S` | Ping-pong evolution; VJP uses fixed `k`-snapshot Revolve ring (`O(1)` memory). |
| `cond ifTrue: [ ... ] ifFalse: [ ... ]` | `bool`, `[-> R]`, `[-> R] -> R` | Host-dispatched conditional; VJP executes only the taken arm's backward stages. |

- **Associativity enforcement on `.lay` reductions (`inject:into:` & `reduce2dWith:init:into:`):**
  - `.lay` `inject:into:` **rejects non-associative folds at compile time** (such as `acc * 0.9 + x`) rather than silently computing wrong parallel answers or falling back to 1 GPU thread. After inlining helper plies (including user `Shape >> +`), every `.lay` `inject:into:` body must pass one of the compiler's two static associativity analyzers:
    1. **Identity-additive (`sum`-like):** `acc'` is leafwise `acc + delta(a)` (or `(cond) select: acc + delta(a) else: acc`), reduced across SIMD groups and threadgroups via leafwise float `+` (`0.0` identity) and added to `init` once at the root.
    2. **Selection (`max`/`min`-like):** `A` and `Acc` share the same type (or each leaf of `acc'` selects between `acc` and a candidate `cand(a)` independent of `acc` except through comparisons), combined across threadgroups by re-applying the selection comparator with deterministic tie-breaking toward the lower source index (**G5**).
  - `.lay` `reduce2dWith:init:into:` is strictly an **additive 2D sum** (`out[m] = init + sum_{p=0}^{P-1} block(m, p)`), requiring `Acc` to be a float scalar or a `.lam` `Shape`/`Tuple` whose leaves are all `f32`/`f64`, combined via leafwise float `+` (matching standard `Complex >> +` / `Vec3 >> +` without calling arbitrary user methods during tree merges).

---

## 5. ANF Reverse-Mode AD (`lam grad`) & Selector Conventions

- **Shell-safe `-word` CLI target syntax (zero spaces, `>>`, or shell globs):**
  - Instance/namespace/kernel methods: `<Receiver>.<selector>` (`Kernel.kochinRwWeights:modes:panels:`, `Float.cis`).
  - Class-side `Shape` methods: `<Shape>.class.<selector>` (`Complex.class.zero`).
  - Binary operator methods: `<Shape>.<opAlias>` using the alphanumeric operator aliases (`+`$\rightarrow$`add:`, `-`$\rightarrow$`sub:`, `*`$\rightarrow$`mul:`, `/`$\rightarrow$`div:`, `%`$\rightarrow$`mod:`, `=`$\rightarrow$`eq:`, `~=`$\rightarrow$`ne:`, `<`$\rightarrow$`lt:`, `>`$\rightarrow$`gt:`, `<=`$\rightarrow$`le:`, `>=`$\rightarrow$`ge:`, `&`$\rightarrow$`and:`, `|`$\rightarrow$`or:`), e.g. `lam grad -word Complex.mul:` (never `Complex.*`, which shells expand as a filename glob).
  - **Higher-order plies:** Helper plies that take block parameters (invoking a parameter via `value...` or passing it to a SOAC / `ifTrue:ifFalse:`) are compile-time combinators differentiated after inlining at first-order call sites and **cannot** be standalone `-word` targets.
- **Collision-Free Nominal Cotangent `Shape` & `ZeroCot` Slots:**
  For any first-order method `Recv >> selector` of parameter count `k` (`Recv` written `<Shape>Class` for `class >>` methods), `lam grad` synthesizes:
  ```smalltalk
  Shape named: #<Recv>_<selectorWords>_<k>Grad slots: #(<slots...>) types: { <slotTypes...> }.
  ```
  - **Collision-free stem `<Recv>_<selectorWords>_<k>`:** Joins `Recv`, each keyword/unary/alias word separated by `_`, and the explicit parameter arity `<k>` (so unary `Float >> scale` $\rightarrow$ `Float_scale_0Grad`, keyword `Float >> scale:` $\rightarrow$ `Float_scale_1Grad`, and `Complex >> normSq` $\rightarrow$ `Complex_normSq_0Grad` vs. `ComplexNorm >> sq` $\rightarrow$ `ComplexNorm_sq_0Grad`; overridable via `-name`).
  - **Fixed slot list & `ZeroCot` for non-differentiable / opted-out buffers:**
    - Slots always list `dSelf` first (for instance methods; omitted for `Kernel >>`, `Namespace >>`, and `class >>`), followed by `d<PascalParam>` for every parameter in declaration order.
    - By default (no `-active` flag), every float-bearing parameter is active (regardless of whether the body happens to reference it, so editing a method body never alters its `Grad` `Shape`!), while non-differentiable parameters (`i32`, `bool`, `[N]i32`, `[N]bool`, or `Shape`s like `AMRMesh` with no float leaves)—plus any parameter explicitly masked out via `-active 1,0,...`—receive slot type **`ZeroCot`** (`0` registers, `0` buffer bytes allocated, empty `@frozen public struct ZeroCot {}` in Swift).
  - Under `-keep-primal`, the combined VJP returns `{ primalOut. gradShape }`.
- **Combined VJP Selectors:**
  - Unary `Recv >> msg` $\rightarrow$ `Recv >> msgVjp: dOut`
  - Keyword `Recv >> kw1: a1 kw2: a2` $\rightarrow$ `Recv >> kw1: a1 kw2: a2 vjp: dOut` *(on `Kernel >>`, `dOut` carries `(dOut : OutType)`)*
  - Binary `Recv >> * other` $\rightarrow$ `Recv >> mul: other vjp: dOut`
- **Split Forward/Backward (`-split`) Selectors & Nominal Tape `Shape`:**
  Synthesizes `Shape named: #<Recv>_<selectorWords>_<k>Tape slots: #(...) types: { ... }.` (using `slots: #(empty) types: { ZeroCot }` when no primal values need saving):
  - **Forward** (appends `Fwd` to the first selector word while keeping all remaining keywords, returning `{ primalOut. tape }`):
    - Unary `Float >> cis` $\rightarrow$ `Float >> cisFwd`
    - Keyword `Kernel >> solve: (a : [N*N]f64) rhs: (b : [N]f64)` $\rightarrow$ `Kernel >> solveFwd: (a : [N*N]f64) rhs: (b : [N]f64)`
    - Binary `Complex >> * other` $\rightarrow$ `Complex >> mulFwd: other`
  - **Backward** (returns `<Recv>_<selectorWords>_<k>Grad`):
    - For **helper plies** (`Recv != Kernel`): `<Recv>_<selectorWords>_<k>Tape >> bwd: dOut`.
    - For **`Kernel >>` entrypoints**: `Kernel >> <entryID>_bwd: (tape : <TapeShape>) dOut: (dOut : <OutType>)`—derived from the entrypoint's unique external ID (`solve_rhs_bwd:dOut:` vs. `solve_tol_bwd:dOut:`), preventing prefix collisions while keeping both halves exported `Kernel >>` entrypoints.
- **Idempotent `lam grad -write`:** Re-running `lam grad -write` on a corpus that already contains the target's generated `...Grad` / `...Tape` `Shape`s and VJP/Fwd/Bwd methods **replaces those generated declarations in place** rather than appending duplicate definitions.

---

## 6. Identifier-Length-Invariant Static Cost Ledger (`L_static`)

`lam stats` prices structural AST nodes rather than identifier length, and is **re-baselined in Phase 1 Step 1** (values are not directly comparable to v1's sigil-based `L_static`, whereas `W_dyn` remains directly comparable):

- **`0.00` (declarations & type metadata):** comments, `Corpus import:`, `<id: ...>` pragmas, `Namespace named:`, `| temps |` declaration bars, `Shape` `types: { ... }` clauses, and `Kernel >>` parameter `TypeExpr` annotations.
- **`0.05` (`L_plumbing` — zero-SSA wiring):** local/parameter/`self` reads, `ZeroCot` literals, `:=` bindings (`0.05` per bound identifier), `{ ... }` tuple pack/destructure elements (`0.05` per element), `Shape` slot reads (`self re`), `Shape` constructor argument slots (`0.05` per slot), and block `:param` declarations (`0.05` per param). `Shape` declarations pay `0.15` framing, and top-level `Const := expr.` definitions pay `0.15` framing plus `expr`'s AST cost.
- **`L_compute`:**
  - `1.00`: `Int`, `Float`, and `Bool` literals; **reads of top-level capitalized constants (`Gauss9`)** *(priced identically to a literal so hoisting single scalar literals into globals cannot game `L_static`, while multi-op constant expressions/tables still amortize their internal AST cost)*; user ply sends (instance, `Namespace >>`, and `class >>`); `+ - * negated`, `f32 f64`, `= ~= < > <= >= not & |`, `select:else:`, `iota length at: rotate: sliceFrom:dropLast: shift3d:...`, `value...`.
  - `1.50`: SOACs & control combinators (`collect:`, `with:collect:`, `with:collect2d:`, `inject:into:`, `scan:into:`, `ifTrue:ifFalse:`, and `.lay` stage messages).
  - `3.00`: `/`, `%`, `sqrt`, `exp`, `sin`, `cos`.
  - Method framing: `+2.00` per helper ply, `+1.00` per `Kernel >>` entrypoint.
- **Dynamic Cost (`W_dyn`):** Counts exact VM-executed hardware ALU (`1.0`), `at:` (`1.5`), and SFU (`4.0`; Step 2+ `f64` ALU `6.0`, SFU `28.0`) ops per primary item. Compiler-synthesized `fault_bits` tainting carries `0` `W_dyn` cost.
