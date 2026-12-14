# Laminate Value Smalltalk Specification (`.lam` & `.lay`)

Status: v2 frontend specification, 2026-12-13. Companion to [`docs/roadmap.md`](roadmap.md).

Laminate replaces its v1 concatenative stack surface with **Value Smalltalk**: a Tonel-inspired Smalltalk message and block syntax over **pure, statically-unboxed `SymVal` values**. Every construct lowers at compile time to flat scalar SSA registers, lazy pull-arrays (`.lam`), or fused GPU/SIMD buffer stages (`.lay`), with **zero heap objects, zero runtime dynamic dispatch, and 100% source-to-source reverse-mode differentiability (`lam grad`)**.

---

## 0. Rollout Boundary: Phase 1 Step 1 vs. Steps 2–5

So that Phase 1 Step 1 has an exact, self-contained implementation target, Value Smalltalk lands in two stages:

- **Phase 1 Step 1 (Frontend & ANF `lam grad` cutover over `f32`/`i32`/`bool` semantics):**
  - Full Value Smalltalk lexer, parser, pretty-printer, `Corpus import:`, `Shape named:slots:`, `Namespace named:`, top-level constants, `Type >> selector` / `Shape class >> selector` plies, and typed `Kernel >>` entrypoints.
  - All `.lam` primitives in §4.1 (except `f64`/`f32` precision casts), including `.lam` `shift3d:by:` and `lam pipeline -schedule` over `Kernel >>` entrypoints so `examples/stencil3d` runs unmodified between Step 1 and Step 5.
  - ANF `lam grad` with generated nominal cotangent and tape `Shape`s (§5), `-word Receiver.selector` CLI syntax, and identifier-length-invariant `L_static` (§6, re-baselined from v1).
  - Explicit detection of v1 concatenative source (`: name ... ;`, `@entry`, `#` line comments), emitting a clear `"v1 concatenative syntax detected; Laminate v2 expects Value Smalltalk"` diagnostic rather than a generic parse failure.
- **Phase 1 Steps 2–5 & Phases 2–3 (Precision, Partial Eval, Faults, & `.lay`):**
  - **Step 2:** `f64` / `f32` unary casts, `[1e-28, 1e35]` float literal exponent guard, 64-bit C/VM oracle, `c-emu`, and Metal `df64`.
  - **Step 3:** 64-bit partial evaluation (`Known` / `KnownFault`), constant-table hoisting to Metal `constant` / C99 `static const`, budgeted fold unrolling, and `0_adj` pruning.
  - **Step 4:** Value-carried `fault_bits` ABI and `lam check -grad`.
  - **Step 5 & Phases 2–3:** `.lay` runtime `[N]T` `Buffer` language (§4.2), moving `shift3d:by:halo:` to `.lay`, retiring `lam pipeline -schedule`, migrating `laminate-physics`, and adding `-target swift`.

---

## 1. Lexical & Top-Level File Structure

### 1.1 Comments & Literals

- **Comments:** Smalltalk double-quoted comments `"..."` (may span lines; no nested quotes). A leading `#` outside `#symbol` / `#(...)` is rejected with a hint pointing to `"..."` comments (catching v1 files and shell-style comments).
- **Number literals & signed-literal lexing:**
  - `Int` (`i32`): decimal integers (`0`, `42`, `-1`) with no decimal point and no exponent.
  - `Float`: decimal numbers containing a fractional `.` followed by $\ge 1$ digit (`0.0`, `-0.1`), an exponent `e`/`E` *with or without* a fractional point (`1.0e-8`, `1e-8`, `1e8`—unlike Pharo, `1e8` is always a `Float`), or both. Leading-dot `.5` and trailing-dot `1.` are invalid so `.` is never ambiguous with statement terminators. In Step 2+, nonzero `Float` literals outside `[1e-28, 1e35]` are rejected at compile time to protect Metal `df64`'s `lo` limb.
  - **Binary `-` vs. negative literal:** `-` (or `+`) starts a signed number literal *only* when immediately followed by a digit **and** the preceding token cannot end an expression (start of body, or immediately after `(`, `[`, `{`, `.`, `|`, `:=`, a binary operator, or a keyword `kw:`). After an identifier, literal, `self`, `)`, `]`, or `}`, `-1` lexes as binary `-` followed by `1`, so `i -1` and `x -0.1` always parse as `i - 1` and `x - 0.1`. Because a negative literal is a single primary token, `-2 sq` parses as `(-2) sq` (`4`).
  - **Polymorphic float literal lifetime (Step 2+):** A `Float` literal starts as an untyped 64-bit constant and **retains its precision polymorphism across `:=` local bindings, tuple/`Shape` slots, and top-level capitalized constants (`Gauss9`)**. Each leaf arithmetic use specializes the constant to its peer operand's precision (`c := 0.1. (x * c) + (y f64 * c)` uses `f32` `0.1` on the left and 2-limb `df64` `0.1` on the right). An unconstrained constant reaching an unannotated output defaults to `f32`.
- **`Bool` literals:** `true`, `false`.
- **Compile-time metadata literals** (valid only in top-level declarations, pragmas, and literal enum flags such as `halo: #periodic`): single-quoted strings `'../stdlib/vec3.lam'`, symbols `#Complex`, `#periodic`, `#zero`, and symbol lists `#(re im)`.

### 1.2 Global Capitalized Namespace & Top-Level Declarations

All built-in class/module names (`Corpus`, `Shape`, `Namespace`, `Kernel`, `Value`, `Number`, `Float`, `Int`, `Bool`, `Tuple`, `Array`, and `.lay`'s `Buffer`), user `Shape`s, user `Namespace`s, and top-level constants share **one flat capitalized identifier table**. Redefining or shadowing any capitalized name is a compile error.

A `.lam` or `.lay` file contains five top-level forms:

1. **Module imports:**
   ```smalltalk
   Corpus import: '../stdlib/vec3.lam'.
   ```
   Resolved relative to the importing file with diamond deduplication, cycle rejection, and dead-method tree-shaking.
2. **Zero-cost nominal value shapes (`Shape`):**
   ```smalltalk
   Shape named: #Complex slots: #(re im).
   Shape named: #PegasusBracket slots: #(a fa b fb steps).
   ```
   Declares an unboxed compile-time product type ($\ge 1$ slots; `0` SSA ops to construct or project). Slot names must be unique lowercase identifiers and **cannot** shadow `self`, `true`, `false`, or built-in unary selectors (`f32`, `f64`, `asTuple`, `length`, `value`, `not`, `negated`, `sin`, `cos`, `exp`, `sqrt`, `iota`). Synthesizes:
   - Class-side keyword constructor: `Complex re: rExpr im: iExpr`
   - Instance-side unary slot readers: `z re`, `z im`
   - Zero-cost tuple conversions: `Complex fromTuple: aTuple` and `z asTuple`
3. **Explicit stateless helper namespaces (`Namespace`):**
   ```smalltalk
   Namespace named: #Geometry.
   ```
   Declares a stateless receiver for multi-argument helper plies that have no natural value receiver (`Geometry >> besselJ1K: k dz: dz`). Requiring an explicit declaration ensures typos like `Geomtry >> ...` fail immediately at parse/validation time.
4. **Compile-time constant definitions:**
   ```smalltalk
   Gauss9 := 9 iota collect: [ :i | Geometry gaussPoint: i ].
   ```
   Must be pure compile-time expressions; hoisted to Metal `constant` / C99 `static const` memory in Step 3+.
5. **Ply and Entrypoint definitions (Tonel `Receiver >> selector [ ... ]`):**
   - **Instance plies (`<ValueTypeOrShape> >> selector [ ... ]`):** Receiver must be a built-in value type (`Value`, `Number`, `Float`, `Int`, `Bool`, `Tuple`, `Array`, or `.lay` `Buffer`) or a declared `Shape`. Inside the body, `self` binds the receiver value. Parameters are unannotated and instantiate polymorphically per call site.
   - **Class-side `Shape` & `Namespace` plies (`<Shape> class >> selector [ ... ]` or `<Namespace> >> selector [ ... ]`):** Zero-runtime-slot static methods invoked on the global name (`Complex zero`, `Geometry gaussPoint: i`). Referencing `self` inside a `Namespace >>` or `class >>` method is a compile error.
   - **Exported entrypoints (`Kernel >> selector [ ... ]`):**
     ```smalltalk
     Kernel >> rotatePoints: (pts : []Complex) by: (phi : f32) [
         <id: 'g2_rotate_pts'>
         | rot |
         rot := phi cis.
         pts collect: [ :p | rot * p ]
     ]
     ```
     - **Required parameter type annotations:** Every `Kernel >>` parameter **must** carry an explicit `(param : TypeExpr)` annotation (fixing dispatch types at the boundary and driving `-target swift` struct/buffer marshaling without guessing from `problems.json`). Referencing `self` in `Kernel >>` is a compile error.
     - **External entrypoint ID:** Defaults to the selector with trailing `:` stripped and internal `:` replaced by `_` (`polyArea:` $\rightarrow$ `polyArea`, `rotatePoints:by:` $\rightarrow$ `rotatePoints_by`), overridable via `<id: 'g2_rotate_pts'>`. If two `Kernel >>` methods resolve to the same external ID (e.g., unary `foo` and keyword `foo:`), compilation fails.

### 1.3 `Kernel >>` Type Annotation Grammar

```text
KernelHeader := 'Kernel' '>>' (Ident | (Keyword '(' Ident ':' TypeExpr ')')+)
TypeExpr     := 'f32' | 'f64' | 'i32' | 'bool'
              | ShapeIdent ('f32' | 'f64')?       "Shape (default f32 float leaves; `Panel f64` in Step 2+)"
              | '{' TypeExpr ('.' TypeExpr)+ '}'  "anonymous right-nested Tuple"
              | '[' DimSpec ']' TypeExpr          "array/buffer: [9]f32, []Complex, [N]Panel"
DimSpec      := IntLit | Ident | /* empty */
```

- In `.lam` (Steps 1–4): `[9]f32` fixes length `9`; `[]Complex` or `[N]Complex` binds its concrete length from the active `problems.json` test case (or `-in` / `-resize-arrays N`) while checking and tagging element values as `Complex` (`0` runtime cost when marshaling JSON `{"pair": ...}` / `{"tuple": ...}` inputs).
- In `.lay` (Step 5+): `[N]Panel` binds symbolic runtime dimension `N` across matching parameters (e.g., `[N]Panel` and `[N]f64` enforce equal runtime lengths at entry).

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

- **No dead non-final expressions:** Every statement before the final `Expr` **must** be an `Assign` (`:=`). A bare expression followed by `.` before another statement has no effect in a pure language (and usually indicates a stray `.`), so it is a compile error.
- **Final expression required:** A `Body` **must** end with an `Expr` (never a trailing `:=` assignment) and evaluates to that `Expr`.
- **Definite assignment & scope-local `| temps |`:** Every variable bound by `:=` (including every identifier inside a `TuplePat`) must appear in the *immediately enclosing* method or block's `| ... |` bar. Reading a `| temp |` before it is definitely assigned is a compile error (never `nil`).
- **No `^` and no `;` cascades:** `^` is rejected everywhere (both in methods and in blocks) so there is a single return mechanism and zero non-local return ambiguity. Smalltalk message cascades (`;`) are useless without side effects and are rejected.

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
- For a $k$-slot `Shape` ($k \ge 2$), `ShapeName fromTuple: t` unpacks `k - 1` right-nested `KindPair` spine nodes `{ s1. { s2. ... sk } }` (so the final slot `sk` may itself hold a `Tuple`); for a 1-slot `Shape`, `fromTuple:` is not generated.

### 2.4 Differences From Smalltalk-80

Because Value Smalltalk targets GPU/SIMD numerical kernels, authors and LLM agents should note eight deliberate departures from Smalltalk-80 / Pharo:

| Construct | Smalltalk-80 / Pharo | Laminate Value Smalltalk |
|---|---|---|
| `a + b * c` | `(a + b) * c` (strict left-to-right binary) | `a + (b * c)` (`* / %` bind tighter than `+ -`) |
| `arr at: 1` | 1-based (first element) | **0-based** (second element, matching `N iota` = `0..N-1` & C99/Metal) |
| `7 / 2` | `Fraction` `(7/2)` | Euclidean `i32` integer quotient `3` (`7.0 / 2.0` is `3.5`) |
| `1e8` | `Integer` `100000000` | `Float` `1.0e8` |
| `{ a. b }` | Dynamically allocated `Array` | Unboxed compile-time right-nested `Tuple` (`SymPair`) |
| `#(re im)` | Literal `Array` usable anywhere | Declaration metadata only (`Shape named:slots:`) |
| `^ expr` / `;` / `nil` temps | Non-local block returns, cascades, `nil`-initialized temps | All three rejected at compile time |
| `inject:into:` *(in `.lay`)* | Strict sequential left fold | Parallel associative GPU tree reduction |

---

## 3. Dispatch & Semantic Invariants (Zero-Overhead GPU & Total AD)

1. **Single-Receiver Static Acyclic Dispatch (`0.5 * v` Rule):**
   - Dispatch resolves **solely on the static receiver type** over a strictly acyclic call DAG (`ValidateAndSortDAG`); recursion is a compile error.
   - User methods **cannot** redefine built-in primitives on built-in types (`Float >> +`, `Array >> collect:` are rejected).
   - **Trait lookup order:** For scalar receivers (`Float` or `Int`), lookup checks the concrete type (`Float` or `Int`) $\rightarrow$ `Number` $\rightarrow$ `Value`. For `Tuple`, `Array`, `.lay` `Buffer`, or a `Shape`, lookup checks that type $\rightarrow$ `Value` (arrays dispatch on `Array`/`Buffer` generically, never element-specialized `[Complex] >> ...`).
   - **Mixed scalar–`Shape` binary ops:** Because dispatch is receiver-only, `0.5 * v` dispatches to primitive `Float >> *`, which rejects a `Shape` argument with a targeted diagnostic: *"`Float >> *` expects `Float` or `Int`, got `Vec3`; write scalar-shape scaling on the shape (e.g. `v scale: 0.5`)"*. Likewise, `Complex >> * other` takes a `Complex`, while scalar scaling uses a keyword selector (`z scale: s`).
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
| **Array SOACs** | `arr collect: [ :x \| ... ]`<br>`a with: b collect: [ :x :y \| ... ]`<br>`arr inject: init into: [ :acc :x \| ... ]`<br>`arr scan: init into: [ :acc :x \| ... ]` | `map`, `zip`, `reduce` (parallel sum-like, parallel selection/max/min-like, or `scan`-replayed general fold), and `scan`. **yes**. |

### 4.2 `.lay` Runtime `[N]` Buffer & Solver Stage Primitives *(Step 5 & Phases 2–3 — 13 Messages)*

`.lay` shares Value Smalltalk's grammar, `Shape`s, `{ ... }` zero-copy buffer zip-tuples, and host-scalar `.lam` ply sends, adding 13 stage primitives (all **yes** under `lam grad`; runtime `n iota` in `.lay` produces a lazy index range `[N]i32` with `0` DRAM allocation for `n iota collect: [ :i | ... ]`):

| Message Signature | Types & Block Contract | Semantics & Reverse-Mode AD (`GRAD`: **yes**) |
|---|---|---|
| `buf collect: [ :a \| ... ]` | `[N]A` (or `n iota` / `{ buf1. view2 }`), `[:a \| A -> B] -> [N]B` | 1 fused `N`-thread dispatch; VJP runs `collect:` of ply VJP (`0` atomics). |
| `bufA with: bufB collect: [ :a :b \| ... ]` | `[N]A`, `[N]B`, `[:a :b \| A, B -> C] -> [N]C` | 1 fused `N`-thread zip dispatch; VJP runs `collect:` splitting `{ dA. dB }`. |
| `bufA with: bufB collect2d: [ :a :b \| ... ]` | `[N]A`, `[M]B`, `[:a :b \| A, B -> C] -> [N*M]C` | 1 fused `N * M` 2D dispatch; VJP runs two `reduce2dWith:init:into:` passes. |
| `buf shift3d: dims by: delta halo: mode` | `[N]A`, `{i32. i32. i32}`, `{i32. i32. i32}`, `#periodic\|#zero -> [N]A` | `0`-copy 3D view; adjoint is `shift3d: dims by: delta negated halo: mode`. |
| `buf inject: init into: [ :acc :a \| ... ]` | `[N]A`, `Acc`, `[:acc :a \| Acc, A -> Acc] -> Acc` | 2-pass associative GPU tree reduction; VJP broadcasts `dAcc` via `collect:`. |
| `modes reduce2dWith: panels init: z into: [ :m :p \| ... ]` | `[M]A`, `[P]B`, `Acc`, `[:m :p \| A, B -> Acc] -> [M]Acc` | Tiled/split-K `M * P` 2D tree reduction; VJP transposes `(M, P) -> (P, M)`. |
| `dest scatterAddFrom: src using: [ :a \| ... ]` | `[N]C`, `[M]A`, `[:a \| A -> {i32. C} \| [K]{i32. C}] -> [N]C` | Deterministic sort + segmented reduction (CSR hoist when static); dual to `.lam` `at:`. |
| `mat luSolve: rhs` | `[N*N]f64`, `[N]f64 -> [N]f64` | Deterministic dense $Ax = b$; VJP solves $A^T\lambda = \bar{x}$ reusing $LU$ factors. |
| `b pcgFrom: x0 tol: t maxIters: m operator: [ :x \| ... ] precond: [ :r \| ... ]` | `[N]T`, `[N]T`, `f64`, `i32`, `[:x \| [N]T->[N]T]`, `[:r \| [N]T->[N]T] -> [N]T` | Matrix-free SPD PCG (`FAULT_NOCONVERGE` on miss); VJP solves $A\lambda = \bar{x}$ (`0` steps taped). |
| `b bicgstabFrom: x0 tol: t maxIters: m operator: [ :x \| ... ] precond: [ :r \| ... ]` | Same signature as `pcgFrom:...` for nonsymmetric $A$ | Nonsymmetric BiCGSTAB; VJP synthesizes linear transpose `precondT:` and solves $A^T\lambda = \bar{x}$. |
| `x0 convergeTol: t maxIters: m step: [ :x \| ... ]` | `X`, `f64`, `i32`, `[:x \| X -> { X. f64 }] -> X` | Runs until `relRes <= t`; VJP uses Implicit Function Theorem $(I - J_x^T)\lambda = \bar{x}^*$. |
| `s0 evolveSteps: n checkpoints: k step: [ :s \| ... ]` | `S`, `i32`, `i32`, `[:s \| S -> S] -> S` | Ping-pong evolution; VJP uses fixed `k`-snapshot Revolve ring (`O(1)` memory). |
| `cond ifTrue: [ ... ] ifFalse: [ ... ]` | `bool`, `[-> R]`, `[-> R] -> R` | Host-dispatched conditional; VJP executes only the taken arm's backward stages. |

---

## 5. ANF Reverse-Mode AD (`lam grad`) & Selector Conventions

- **Shell-safe CLI target syntax:** `lam grad` identifies methods with `.` rather than `>>` so unquoted shell commands never trigger redirection:
  ```bash
  ./lam grad -corpus kochin.lay -word Kernel.kochinRwWeights:modes:panels:
  ./lam grad -corpus geometry.lam -word Float.cis -in "f32" -split
  ```
  *(For `Kernel >>` entrypoints, `-in` is inferred from the required parameter annotations unless overriding `[]T` array lengths without `-problems`.)*
- **Fixed Nominal Cotangent `Shape` (Activity-Invariant Return Type):**
  For any differentiated method `Recv >> selector` (with binary operators mapped `+`$\rightarrow$`add:`, `-`$\rightarrow$`sub:`, `*`$\rightarrow$`mul:`, `/`$\rightarrow$`div:`), `lam grad` emits a deterministic nominal cotangent `Shape`:
  ```smalltalk
  Shape named: #<Recv><PascalSelector>Grad slots: #(<slots...>).
  ```
  - Slots list **`dSelf` first** (for instance methods on value types/`Shape`s; omitted for `Kernel >>`, `Namespace >>`, and `class >>`), followed by **`d<PascalParam>` for every method parameter in declaration order** (e.g., `Float >> cis` $\rightarrow$ `FloatCisGrad` with `#(dSelf)`; `Kernel >> rotatePoints: pts by: phi` $\rightarrow$ `KernelRotatePointsByGrad` with `#(dPts dPhi)`).
  - **All parameters are always present:** Inactive floats, `Int`, and `Bool` parameters still occupy their slot with structural zero (`0.0`, `0`, `false`), so changing `-active` or adding float dependencies never breaks caller code or Swift bindings, and a single `Complex` cotangent (`dPt`) is never confused with two scalar cotangents.
  - Under `-keep-primal`, the combined VJP returns `{ primalOut. gradShape }`.
- **Combined VJP Selectors:**
  - Unary `Recv >> msg` $\rightarrow$ `Recv >> msgVjp: dOut`
  - Keyword `Recv >> kw1: a1 kw2: a2` $\rightarrow$ `Recv >> kw1: a1 kw2: a2 vjp: dOut` *(on `Kernel >>`, `dOut` carries `(dOut : OutType)`)*
  - Binary `Recv >> * other` $\rightarrow$ `Recv >> mul: other vjp: dOut`
- **Split Forward/Backward (`-split`) Selectors & Nominal Tape `Shape`:**
  Synthesizes `Shape named: #<Recv><PascalSelector>Tape slots: #(...).` (using `#(empty)` with `0` if no primal values need saving):
  - **Forward** (always appends `Fwd` to the **first** selector word, returning `{ primalOut. tape }`):
    - Unary `Float >> cis` $\rightarrow$ `Float >> cisFwd`
    - Keyword `Kernel >> rotatePoints: (pts : []Complex) by: (phi : f32)` $\rightarrow$ `Kernel >> rotatePointsFwd: (pts : []Complex) by: (phi : f32)`
    - Binary `Complex >> * other` $\rightarrow$ `Complex >> mulFwd: other`
  - **Backward** (returns `<Recv><PascalSelector>Grad`):
    - For **helper plies** (`Recv != Kernel`): `<Recv><PascalSelector>Tape >> bwd: dOut` *(hanging backward on the unique tape `Shape` eliminates collisions when `Complex >> norm` and `Vec3 >> norm` both return `Float`)*.
    - For **`Kernel >>` entrypoints**: `Kernel >> <firstWord>Bwd: (tape : <TapeShape>) dOut: (dOut : <OutType>)` *(keeping both forward and backward halves exported `Kernel >>` entrypoints)*.

---

## 6. Identifier-Length-Invariant Static Cost Ledger (`L_static`)

`lam stats` prices structural AST nodes rather than identifier length, and is **re-baselined in Phase 1 Step 1** (values are not directly comparable to v1's sigil-based `L_static`, whereas `W_dyn` remains directly comparable):

- **`0.00` (declarations & metadata):** comments, `Corpus import:`, `<id: ...>` pragmas, `Namespace named:`, `| temps |` declaration bars, and `Kernel >>` parameter `TypeExpr` annotations.
- **`0.05` (`L_plumbing` — zero-SSA wiring):** local/parameter/`self` reads, `:=` bindings (`0.05` per bound identifier), `{ ... }` tuple pack/destructure elements (`0.05` per element), `Shape` slot reads (`self re`), `Shape` constructor argument slots (`0.05` per slot), and block `:param` declarations (`0.05` per param). `Shape named:slots:` declarations pay `0.15` framing, and top-level `Const := expr.` definitions pay `0.15` framing plus `expr`'s AST cost.
- **`L_compute`:**
  - `1.00`: `Int`, `Float`, and `Bool` literals; **reads of top-level capitalized constants (`Gauss9`)** *(priced identically to a literal so hoisting single scalar literals into globals cannot game `L_static`, while multi-op constant expressions/tables still amortize their internal AST cost)*; user ply sends (instance, `Namespace >>`, and `class >>`); `+ - * negated`, `f32 f64`, `= ~= < > <= >= not & |`, `select:else:`, `iota length at: rotate: sliceFrom:dropLast: shift3d:...`, `value...`.
  - `1.50`: SOACs & control combinators (`collect:`, `with:collect:`, `with:collect2d:`, `inject:into:`, `scan:into:`, `ifTrue:ifFalse:`, and `.lay` stage messages).
  - `3.00`: `/`, `%`, `sqrt`, `exp`, `sin`, `cos`.
  - Method framing: `+2.00` per helper ply, `+1.00` per `Kernel >>` entrypoint.
- **Dynamic Cost (`W_dyn`):** Counts exact VM-executed hardware ALU (`1.0`), `at:` (`1.5`), and SFU (`4.0`; Step 2+ `f64` ALU `6.0`, SFU `28.0`) ops per primary item. Compiler-synthesized `fault_bits` tainting carries `0` `W_dyn` cost.
