# Laminate Language Specification: Scala-Lite `.lam` & Typed `.lay`

Status: v2 language specification, 2026-12-15. Companion to [`docs/roadmap.md`](roadmap.md) (supersedes [`docs/value-smalltalk.md`](value-smalltalk.md)).

Laminate splits numerical GPU/CPU programs across two stratified file layers that share **one braced Scala-family lexer and expression grammar**, compiled together by `lam`:

- **`.lam` (Ply — Untyped Scala-Lite Value Math):** Pure, precision-polymorphic per-thread math over scalars, `(a, b)` tuples, `case class` value shapes, nominal `extension` blocks, and compile-time fixed-size `Arr` pull-arrays. **No storage or dimension type annotations (`F32`, `F64`, `I32`, `Buf`, `View`, `[M, N]`), no `kernel def`, and no `@grad` appear in `.lam`.**
- **`.lay` (Layup — Typed Scala Buffer, View, Solver & AD Language):** Fully typed layout, data-parallel GPU/SIMD scheduling, linear/nonlinear solvers (`Solver.*`), exported `kernel def` entrypoints, and `@grad` differentiation declarations over explicit hardware cost types (`Arr[T, K]`, `View[T, N]`, `Buf[T, N]`, `Buf2D[T, M, N]`). Running `lam grad` on `foo.lay` emits a structured companion sidecar `foo.grad.lay` containing `grad <fn> { ... }` blocks—introducing **zero mangled top-level names**.

Every construct lowers at compile time to flat scalar SSA registers, zero-copy pull views, or deterministic GPU/SIMD dispatches, with **zero heap objects, zero runtime virtual dispatch, and 100% source-to-source reverse-mode differentiability**.

---

## 1. Architectural Stratification: `.lam` vs. `.lay`

| Aspect | `.lam` (Untyped Scala-Lite) | `.lay` (Typed Scala) |
|---|---|---|
| **Type annotations (`: T`, `[M, N]`)** | **Forbidden** (except nominal receiver tags on `extension (x: Tag)`) | **Required** on all `case class`, `def`, `kernel def`, and `extension` headers |
| **`kernel def` & `@grad`** | **Forbidden** (no `.grad.lam` files exist) | **Allowed** (`lam grad foo.lay` generates `foo.grad.lay`) |
| **Values & collections** | Scalars, `(a, b)` tuples, `case class`es, fixed-size `Arr` & `(0 until K)` (`K` integer literal) | Value types + `Arr[T, K]`, `View[T, N]`, `Buf[T, N]`, `Buf2D[T, M, N]`, container `case class`es (`VOFState[C]`) |
| **Looping & solvers** | Bounded register folds: `(0 until K).foldLeft(init) { ... }`, `scanLeft` | Associative GPU tree reductions (`fold`, `sum`, `reduce2d`), `scatterAdd`, and `Solver.{luSolve, pcg, bicgstab, converge, evolve}` |
| **Precision** | Polymorphic per specialized `.lay` call site; explicit `.toF64` / `.toF32` value conversions | Concrete `F32`, `F64`, `I32`, `Bool` (with expected-type float literal inference) |
| **Synchronization & DRAM** | `0` DRAM allocations, `0` barriers (`O(1)` per-thread registers) | Explicit in types: `View` = `0` DRAM / `0` dispatches; `Buf` / `Buf2D` = materialized DRAM buffer |
| **`lam stats` ledger** | `L_static` + `W_dyn` (per-thread ALU / SFU / `df64` ops) | Dispatches, DRAM bytes read/written, peak scratch & checkpoint RAM |

---

## 2. Lexical Structure, Packages, Companion Files & Imports

### 2.1 Comments, Identifiers, & Reserved Words

- **Comments:** `//` line comments and non-nesting `/* ... */` block comments.
- **Identifiers:** Match `[A-Za-z_][A-Za-z0-9_]*`, with one ABI invariant: **double underscore `__` is forbidden in user identifiers** (reserved for collision-free C99/Metal symbol mangling in §8.1). Single `_` is the wildcard pattern in bindings (`val (x, _) = pair`, `{ (br, _) => ... }`).
  - Convention: `UpperCamelCase` names types, `case class`es, and built-in modules (`Solver`, `Halo`); `lowerCamelCase` names packages, variables, fields, functions, and kernels.
- **Keywords:**
  - Shared: `package`, `import`, `as`, `case`, `class`, `extension`, `def`, `val`, `if`, `else`, `until`, `true`, `false`.
  - `.lay` / `.grad.lay` only: `kernel`, `type`, `grad`, `opaque`.
- **Built-in nominal identifiers:**
  - `.lam` nominal `extension` receiver tags (valid *only* after `:` in `.lam` `extension (x: Tag)`): `Float`, `Int`, `Num`, `Bool`, `Arr` (plus any `case class` name in scope).
  - `.lay` built-in types & modules: `F32`, `F64`, `I32`, `Bool`, `Arr`, `View`, `Buf`, `Buf2D`, `Halo` (`Halo.Periodic`, `Halo.Zero`), and `Solver`.
  - Built-in eager MUX function (both layers): `select(cond, onTrue, onFalse)`.

### 2.2 Literals & Precision Inference

- **Integers (`I32`):** Decimal integer literals (`0`, `12`, `256`).
- **Floats:** Decimal numbers containing `.` followed by $\ge 1$ digit (`0.0`, `1.5`), an exponent `e`/`E` (`1e-8`, `1.0e-20`, `1e8`), or both.
  - **Metal `df64` literal range guard:** Nonzero float literals with magnitude outside `[1e-28, 1e35]` are rejected at compile time so `df64` `(hi, lo)` representations never silently underflow their `lo` limb below $2^{-102} \approx 2 \times 10^{-31}$ or overflow `float32`.
  - **Expected-type inference in `.lay` (no `0.0f` suffix tax):** Bare float literals (`0.0`, `-6.0`, `(1.0, 0.0)`) adopt `F32` or `F64` from their expected parameter, return, field, or binary-operand type. Optional `f` / `d` suffixes (`0.5f`, `0.5d`) or `val c: F32 = 0.5` disambiguate unconstrained local bindings.
  - **Polymorphic constant propagation in `.lam`:** Float literals in `.lam` remain untyped 64-bit constants across `val` bindings, tuple/`case class` slots, and top-level `val` tables (`val Gauss9 = ...`). When a `.lam` function is specialized for concrete `.lay` argument types, each literal specializes to its peer operand's precision (or, if unconstrained by a peer operand, to the call's ambient float precision if all float inputs agree; mixed-precision `.lam` functions without a peer operand must use `.toF32` / `.toF64`).
- **Booleans:** `true` and `false`.

### 2.3 Packages, Companion Triple Merging, & Scala Package Imports

- **Package header:** Files begin with an optional `package a.b.c` declaration (defaulting to the directory/file path relative to the workspace root, or the file stem for standalone single-directory files).
- **Same-directory companion triple (`foo.lam` + `foo.lay` + `foo.grad.lay`):**
  When `foo.lam`, `foo.lay`, and generated `foo.grad.lay` reside in the same directory with the same stem `foo`, `lam` merges them into **one stratified module scope**:
  1. `foo.lam` is pure value math: it **cannot** import `.lay` files, reference `.lay` `def`/`kernel def`s, or mention `Buf`, `View`, or `@grad` members. (Exception for nominal extensions: `foo.lam` *may* write `extension (g: StructName) { ... }` on a value-only heterogeneous `case class StructName` declared in sibling `foo.lay`, provided `StructName` contains no `Buf` or `View` fields.)
  2. `foo.lay` sees every `case class`, `val`, `def`, and `extension` in `foo.lam`, plus every `grad <fn>` companion block from `foo.grad.lay`, with **zero self-imports**.
  3. Top-level value, function, and `case class` names must be unique across `foo.lam` and `foo.lay`.
- **Scala package imports:**
  ```scala
  import stdlib.complex.*
  import stdlib.geometry.{Gauss9, besselJ1Ratio}
  import stdlib.geometry.{clippedArea as clipArea}
  import hydro.kochin as kochin
  ```
  - **Resolution roots:** `stdlib.*` resolves against Laminate's bundled standard library; other package paths resolve relative to the workspace root (nearest `laminate.toml` or `-I` search path, falling back to the entry file's directory).
  - **Stratification across imports:** A `.lam` file can only import `.lam`-only packages (or the `.lam` half of a package). A `.lay` file importing a package sees both its `.lam` and `.lay` declarations (and any `@grad` projections on imported `.lay` functions).
  - **Transitive `extension` coherence:** Importing a package brings its `case class` methods and `extension` blocks into scope. Across the transitive import closure, `(ReceiverType, methodName)` must be globally unique (duplicate extensions on the same receiver and method name are a compile error).

---

## 3. Formal Grammar & Expression Semantics

### 3.1 Top-Level & Block Grammar (EBNF)

`.lam`, `.lay`, and `.grad.lay` share the exact same `Block`, `Stmt`, and `Expr` productions, enforced with explicit `{ ... }` braces (zero indentation sensitivity):

```ebnf
// --- Shared file framing ---
PackageDecl   := 'package' QualIdent
QualIdent     := Ident ('.' Ident)*
ImportDecl    := 'import' QualIdent ( '.*'
                                    | 'as' Ident
                                    | '.' '{' ImportSel (',' ImportSel)* ','? '}' )?
ImportSel     := Ident ('as' Ident)?

// --- .lam top-level declarations (untyped) ---
LamFile       := PackageDecl? ImportDecl* LamTopDecl*
LamTopDecl    := 'case' 'class' UpperIdent '(' IdentList? ')' ClassBody?
               | 'extension' '(' Ident ':' UpperIdent ')' '{' LamDefDecl* '}'
               | 'val' UpperIdent '=' Expr
               | LamDefDecl
LamDefDecl    := 'def' DefName ('(' IdentList? ')')? '=' Expr
ClassBody     := '{' LamDefDecl* '}'
IdentList     := Ident (',' Ident)* ','?
DefName       := LowerIdent | OpSym | 'unary_-'

// --- .lay top-level declarations (typed) ---
LayFile       := PackageDecl? ImportDecl* LayTopDecl*
LayTopDecl    := 'case' 'class' UpperIdent TypeParams? '(' TypedParams? ')' LayClassBody?
               | 'type' UpperIdent TypeParams? '=' TypeExpr
               | 'extension' TypeParams? '(' Ident ':' TypeExpr ')' '{' LayDefDecl* '}'
               | 'val' UpperIdent (':' TypeExpr)? '=' Expr
               | '@grad'? 'kernel'? LayDefDecl
LayClassBody  := '{' LayDefDecl* '}'
LayDefDecl    := 'def' DefName TypeParams? ParamClause+ ':' TypeExpr '=' Expr
TypeParams    := '[' UpperIdent (',' UpperIdent)* ']'
ParamClause   := '(' TypedParams? ')'
TypedParams   := TypedParam (',' TypedParam)* ','?
TypedParam    := Ident ':' TypeExpr

// --- .grad.lay top-level declarations (compiler-generated sidecar) ---
GradLayFile   := PackageDecl? ImportDecl* GradBlock*
GradBlock     := 'grad' LowerIdent '{' GradMember* '}'
GradMember    := 'opaque' 'type' 'Tape' TypeParams? '=' TypeExpr
               | 'case' 'class' 'Grad' TypeParams? '(' TypedParams? ')' LayClassBody?
               | 'case' 'class' UpperIdent TypeParams? '(' TypedParams? ')'
               | 'kernel'? LayDefDecl

// --- .lay Type expressions ---
TypeExpr      := 'F32' | 'F64' | 'I32' | 'Bool'
               | 'Arr'   '[' TypeExpr ',' IntLit ']'
               | 'View'  '[' TypeExpr ',' DimArg ']'
               | 'Buf'   '[' TypeExpr ',' DimArg ']'
               | 'Buf2D' '[' TypeExpr ',' DimArg ',' DimArg ']'
               | QualType ('[' TypeArg (',' TypeArg)* ']')?
               | '(' TypeExpr (',' TypeExpr)+ ')'
QualType      := Ident ('.' UpperIdent)*     // e.g. Complex, quad1Img.Tape, kochinRw.Grad
TypeArg       := TypeExpr | IntLit           // UpperIdent covers both type & symbolic dim params
DimArg        := UpperIdent

// --- Shared braced blocks, patterns & expressions ---
Block         := '{' (Stmt Term)* Expr Term? '}'
Term          := '\n'+ | ';'
Stmt          := 'val' Pattern (':' TypeExpr)? '=' Expr
Pattern       := Ident | '_' | '(' Pattern (',' Pattern)+ ')'

Expr          := 'if' '(' Expr ')' Expr 'else' Expr
               | Lambda
               | InfixExpr
Lambda        := ('(' ParamPatList ')' | Ident) '=>' Expr
ParamPatList  := (Ident | '_') (',' (Ident | '_'))*

// Block-lambda argument `{ params => stmts; expr }` is parsed inside Primary / CallSuffix:
BlockLambda   := '{' (LambdaParams '=>')? (Stmt Term)* Expr Term? '}'
LambdaParams  := Ident | '(' ParamPatList ')'
```

### 3.2 Statement Separators, Tuples, & Lambda Untupling

- **Braced blocks & newline rules:** Inside `{ ... }`, statements are separated by `;` or newlines. A newline is **not** treated as a statement terminator inside `(...)` or `[...]`, after a trailing binary operator or `,` or `=`, or before a leading `.` method-chain continuation (`.addShifted(...)`, `.map { ... }`, `.toBuf`).
- **Pure expression bodies:** Every `{ ... }` block contains zero or more `val` bindings followed by a final result `Expr`. Bare non-final expressions and trailing `val` statements without a final result `Expr` are compile errors. `var`, `while`, and `return` do not exist (`val` shadowing in the same block lowers to a fresh SSA variable).
- **Flat-syntax tuples & destructuring:**
  - `(e1, e2)` and `(e1, e2, e3, ...)` construct unboxed compile-time tuples (`0` SSA ops), projected via `._1`, `._2`, `._3`, ... or destructured via `val (a, b) = pair` (with `_` discarding unused slots).
  - Destructuring a nominal `case class` with `val (a, b) = z` is a compile error (use field access `z.re`, `z.im`).
- **Scala 3 automatic lambda untupling:** When a combinator passes a $k$-tuple element (such as `a.zip(b).map { (x, y) => ... }`), `{ (x, y) => ... }` destructures the tuple directly without requiring `case`. Placeholder lambdas (`_ + _`) are intentionally omitted to keep lambda scoping unambiguous; always name parameters (`{ (a, b) => a + b }`).

### 3.3 Operator Precedence & Short-Circuit MUX Semantics

From tightest to loosest:

| Tier | Forms | Associativity | Notes |
|---|---|---|---|
| **1. Postfix** | `e.f`, `e.m(args)`, `e.m { ... }`, `e(i)`, `e(i, j)` | Left-to-right | Field access, method calls, curried trailing blocks, 0-based `Arr`/`Buf`/`Buf2D` indexing |
| **2. Prefix** | `-x`, `!b` | Right-to-left | `unary_-` overloads `-v` on `case class`es; `!` is boolean negation |
| **3. Mul** | `*`, `/`, `%` | Left-to-right | `I32 / I32` and `%` use Euclidean division |
| **4. Add** | `+`, `-` | Left-to-right | Binary `+` and `-` |
| **5. Range** | `0 until n` | Non-associative | Lower bound must be `0`; `n` is an `IntLit` in `.lam` or `I32` expr in `.lay` |
| **6. Rel** | `<`, `<=`, `>`, `>=` | Non-associative | Chained `a < b < c` is a parse error |
| **7. Eq** | `==`, `!=` | Non-associative | Structural leafwise equality on scalars, tuples, and value `case class`es |
| **8. AND** | `&&` | Left-to-right | Lowered to `select(a, b, false)` (fault-safe branchless MUX; see §6.2) |
| **9. OR** | `\|\|` | Left-to-right | Lowered to `select(a, true, b)` (fault-safe branchless MUX; see §6.2) |
| **10. Control** | `if (c) t else f`, `x => body` | Right-to-left | `if` always requires `else`; both arms must unify to the same type |

- **`select(cond, onTrue, onFalse)` vs. `if (cond) onTrue else onFalse`:**
  - `select(cond, t, f)` evaluates `t` and `f` eagerly into a branchless hardware MUX while discarding fault taints (`FAULT_DIV_ZERO`, `FAULT_DOMAIN`, `FAULT_OOB`) from the unselected arm (§6.2).
  - `if (cond) t else f` lowers to structured control flow (`branch` in per-thread code; host-dispatched conditional when branching between `.lay` buffer stages), evaluating only the taken branch.

---

## 4. Shapes (`case class`), Auto-Lifted `Shape[T]`, & Nominal Dispatch

### 4.1 `.lam` Value Shapes & Auto-Lifting Into `.lay`

In `.lam`, a `case class` declares untyped field names and optional value methods:

```scala
package stdlib.complex

case class Complex(re, im) {
  def +(o) = Complex(re + o.re, im + o.im)
  def *(o) = Complex(re * o.re - im * o.im, re * o.im + im * o.re)
  def unary_- = Complex(-re, -im)
  def normSq = re.sq + im.sq
}
```

- **Synthesized members (`0` SSA ops in `SymVal`):** Positional and named construction (`Complex(r, i)`, `Complex(re = r, im = i)`), field readers (`z.re`, `z.im`), structural `==` / `!=`, and `.copy(re = newRe)` (updating any subset of fields by name).
- **Automatic 1-parameter `Name[T]` lifting in `.lay`:** Every `.lam` `case class Name(f1, ..., fk)` is automatically usable in `.lay` as a 1-parameter type constructor `Name[T]` that types all $k$ fields as `T`—eliminating companion `.lay` boilerplate for homogeneous shapes:
  - `Complex[F64]` $\implies$ `(re: F64, im: F64)`
  - `Vec3[F32]` $\implies$ `(x: F32, y: F32, z: F32)`
  - `Panel[Vec3[F64]]` $\implies$ `(p0: Vec3[F64], p1: Vec3[F64], p2: Vec3[F64], p3: Vec3[F64])`
  - `Dual2[Vec3[F32]]` $\implies$ `(v: Vec3[F32], d0: Vec3[F32], d1: Vec3[F32])`
- **Internal `.lam`-only shapes:** Shapes used solely inside `.lam` (such as `case class PegasusBracket(a, fa, b, fb, steps)` mixing floats and `I32`) never appear in `.lay` signatures; `SymVal` specializes their concrete field types per call site.

### 4.2 `.lay` Typed `case class`es: Heterogeneous Records & Buffer Containers

`.lay` declares `case class`es for two purposes:

1. **Heterogeneous value structs** (valid as `Buf` / `Arr` elements and Swift `@frozen public struct`s):
   ```scala
   case class PanelGeom(
     p0: Vec3[F32], p1: Vec3[F32], p2: Vec3[F32], p3: Vec3[F32],
     center: Vec3[F32], normal: Vec3[F32], area: F32, diag: F32,
   )
   case class FacePair(left: I32, right: I32, area: F32, normal: Vec3[F32])
   ```
   All fields must be value types (`F32`, `F64`, `I32`, `Bool`, tuples, `Arr[T, K]`, or value `case class`es). Sibling/downstream `.lam` code may read fields, call `.copy(...)`, construct instances, and attach `extension (g: PanelGeom) { ... }` methods.
2. **Parameterized buffer-bundle containers** (declare all symbolic dimensions in `[C, F]`):
   ```scala
   case class AMRMesh[C, F](cells: Buf[CellBox, C], faces: Buf[FacePair, F])
   case class VOFState[C](
     u: Buf[F32, C], v: Buf[F32, C], w: Buf[F32, C],
     p: Buf[F64, C], alpha: Buf[F32, C],
   )
   ```
   Every symbolic dimension used in a field **must** be listed in the `case class`'s `[...]` header. Container `case class`es hold `Buf` / `Buf2D` fields (plus optional host scalars) and **cannot** be nested inside `Arr`, `View`, `Buf`, or `Buf2D` elements.

### 4.3 Nominal-Only `extension` Blocks & Static Acyclic Dispatch

1. **Nominal receiver requirement:**
   - In `.lam`, `extension (x: Receiver) { ... }` **must** name a built-in `.lam` value tag (`Float`, `Int`, `Num`, `Bool`, `Arr`) or an in-scope value `case class`. Untyped `extension (x)` is rejected.
   - In `.lay`, `extension [Params...](x: TypeExpr) { ... }` names a concrete or generic `.lay` `TypeExpr` (such as `View[F32, N]`, `Buf[F64, C]`, or `VOFState[C]`).
2. **Single-receiver lookup & `0.5 * v` diagnostic:**
   - Method and operator calls resolve **solely on the static receiver**:
     - `.lam` scalar lookup: `Float` $\rightarrow$ `Num`; `Int` $\rightarrow$ `Num`; `Bool`, `Arr`, and `case class`es check only their exact receiver tag.
     - User methods cannot redefine built-in primitives on built-in types (`Float.+`, `Arr.map`) and can only overload the fixed operator set `+`, `-`, `*`, `/`, `%`, `==`, `!=`, `<`, `<=`, `>`, `>=`, and `unary_-`.
   - Because binary operators dispatch on the left operand, `v * 0.5` resolves to `Vec3.*`, whereas `0.5 * v` hits primitive `Float.*` and emits a targeted diagnostic: *"`Float.*` expects a scalar, got `Vec3`; write scalar scaling with the shape on the left (e.g. `v * 0.5`)"*.
3. **Acyclic DAG & compile-time-only lambdas:**
   - All `def`s and `extension` methods form a strictly acyclic call DAG; recursion is a compile error.
   - Lambdas (`{ x => ... }`, `p => ...`) are compile-time-only combinator arguments (`KindQuot`) inlined at specialization time. Lambdas cannot be stored in tuples, `case class`es, `Arr`s, or `Buf`s, returned from `if`/`select`, or appear in `kernel def` parameter/return types.

---

## 5. Hardware Cost Types & Primitive Vocabulary

### 5.1 `.lam` Per-Thread Register & `Arr` Primitives

| Category | Syntax | Semantics & Reverse-Mode AD (`GRAD`) |
|---|---|---|
| **Arithmetic** | `a + b` · `a - b` · `a * b` · `a / b` · `a % b` · `-x` | `I32 op I32 -> I32` (Euclidean `/`, `%`); mixed `I32`/`Float` promotes `I32` to the float's precision; mixed `F32`/`F64` is a compile error requiring `.toF64`/`.toF32`. Float `+ - * /` unary `-`: **yes**; `I32 /` and `%`: **zero**. |
| **Transcendentals** | `x.sin` · `x.cos` · `x.exp` · `x.sqrt` | Float SFU intrinsics (`4.0` `W_dyn` in `F32`, `28.0` in `F64`). **yes**. |
| **Precision** | `x.toF64` · `x.toF32` | Recursive across tuples, `Arr`s, and value `case class`es (`I32`/`Bool` leaves unchanged; `0` ops on C99; `df64` `(hi, lo)` on Metal). Adjoints: `(toF64)† = toF32`, `(toF32)† = toF64`. **yes**. |
| **Comparisons & Logic** | `a == b` · `a != b` · `a < b` · `a <= b` · `a > b` · `a >= b` · `!b` · `a && b` · `a \|\| b` | Produce `Bool` (`&&` and `\|\|` lower to fault-masking `select`). **zero**. |
| **Conditionals** | `select(c, t, f)` · `if (c) t else f` | Eager branchless MUX vs. structured lazy `branch`; reverse mode gates unselected arm with structural `0_adj`. **yes**. |
| **`Arr` Construction & Views** | `Arr(e0, e1, ...)` · `0 until K` · `arr(idx)` · `arr.size` · `arr.rotate(k)` · `arr.slice(from, dropLast)` | `K`, `from`, `dropLast` must be compile-time integer literals in `.lam`; `0`-based `arr(idx)` checks bounds via `FAULT_OOB` tainting. `0 until K`, `.size`: **zero**; `Arr(...)`, `arr(idx)`, `rotate`, `slice`: **yes**. |
| **`Arr` Combinators** | `arr.map { x => ... }`<br>`a.zip(b)`<br>`arr.foldLeft(init) { (acc, x) => ... }`<br>`arr.scanLeft(init) { (acc, x) => ... }` | Per-thread register pull-array combinators (`a.zip(b)` returns pull `Arr` of 2-tuples; `scanLeft` returns `Arr` of length `arr.size`, omitting `init` or keeping step states matching `K` elements). `foldLeft` uses parallel sum/selection AD when applicable, falling back to `scanLeft` state replay for general sequential folds (e.g. Pegasus). **yes**. |

### 5.2 `.lay` Explicit Fusion Model: `View[T, N]` vs. `Buf[T, N]` & `Buf2D[T, M, N]`

To prevent both hidden multi-dispatch DRAM blowups on stencils and accidental recomputation of precomputed $O(P)$ geometry stages, `.lay` separates **zero-DRAM views** from **materialized DRAM buffers** directly in the type system:

- **`View[T, N]` (`0` DRAM bytes, `0` dispatches):** Lazy pull view over symbolic length `N`. Transforming or zipping views (`view.map`, `a.zip(b)`, `buf.shift3d(...)`, `(0 until n)`) performs zero work until consumed by `.toBuf`, `.unzipToBuf`, `.fold`, or `.sum`.
- **`Buf[T, N]` (`N * sizeof(T)` DRAM bytes, 1 stage boundary):** Materialized 1D device/host buffer accounted in `lam stats`. Supports random-access gather `buf(idx)` inside downstream closures.
- **`Buf2D[T, M, N]` (`M * N * sizeof(T)` DRAM bytes, 1 stage boundary):** Materialized row-major 2D buffer supporting `mat(i, j)` gather and `Solver.luSolve`.

| `.lay` Operation | Signature | Semantics & Reverse-Mode AD (`GRAD`) |
|---|---|---|
| **Pull Views (`0` DRAM)** | `buf.view: View[T, N]`<br>`0 until n: View[I32, N]` *(for `n: I32` bound to dim `N`)*<br>`a.zip(b): View[(A, B), N]` *(`a, b`: `Buf` or `View`)*<br>`v.map { x => ... }: View[B, N]`<br>`u.shift3d(dims, delta, halo): View[T, N]` | Zero-copy index/element compositions (`dims, delta: (I32, I32, I32)`, `halo: Halo.Periodic \| Halo.Zero`; `shift3d` works on `Buf` or `View`). Adjoint of `shift3d(dims, delta, halo)` is `shift3d(dims, -delta, halo)`. **yes** (`0 until n`: **zero**). |
| **1D Materialization** | `v.toBuf: Buf[T, N]`<br>`v.unzipToBuf: (Buf[A, N], Buf[B, N], ...)`<br>`buf.map { x => ... }: Buf[B, N]` | Launches **1 fused `N`-thread GPU dispatch** writing 1 DRAM buffer (`toBuf`, `buf.map` $\equiv$ `buf.view.map(...).toBuf`) or $k \in [2, 8]$ separate SoA DRAM buffers (`unzipToBuf` on `View[(A, B, ...), N]`). `0` atomics in primal & VJP. **yes**. |
| **2D Materialization** | `rows.tabulate2d(cols) { (r, c) => ... }: Buf2D[Out, M, N]` | Launches **1 fused `M * N` 2D dispatch** (`rows` / `cols`: `Buf` or `View`). VJP runs two `reduce2d` passes (or fuses directly into `luSolve`'s adjoint without materializing $\bar{A}$). **yes**. |
| **Associative Tree Fold** | `xs.fold(zero) { (a, b) => ... }: Acc`<br>`xs.sum: Acc` | **Compiler-verified associative 2-pass GPU tree reduction** on `xs: View[Acc, N] \| Buf[Acc, N]` (`.sum` is sugar for `.fold(0) { (a, b) => a + b }` on float/int/additive-shape leaves). Float leaves: **yes**; `I32`/`Bool` leaves: **zero**. |
| **2D Additive Contraction** | `rows.reduce2d(cols, zero) { (r, c) => ... }: Buf[Acc, M]` | Tiled / split-K 2D GPU reduction computing `out[m] = zero + sum_p f(rows[m], cols[p])` across all `M * P` threads with `0` `M * P` DRAM spill (`Acc` must have float-only leaves). VJP transposes `(M, P) -> (P, M)`. **yes**. |
| **Random Gather & Scatter-Add** | `buf(i): T` · `mat(i, j): T`<br>`dest.scatterAdd(src) { x => ... }: Buf[C, N]` | `scatterAdd` closure maps each `x` in `src: Buf[A, M] \| View[A, M]` to `(I32, C)` or `Arr[(I32, C), K]` (`C` float-only leaves), returning `dest` plus scattered contributions via deterministic radix-sort by `(target_idx, source_rank)` + segmented tree reduction (hoisting a static CSR transpose gather when indices are loop-invariant, **G5**). Dual to `buf(i)` gather in AD ($O(N + M)$ work, `0` atomics). **yes**. |
| **Dense Linear Solve** | `Solver.luSolve(aMat, rhs): Buf[F64, N]` | Solves $A x = b$ (`aMat: Buf2D[F64, N, N]`, `rhs: Buf[F64, N]`) deterministically (**G5**); raises `FAULT_NOCONVERGE` on singular pivot. `Tape` caches $LU$ factors + $x$; `bwd` solves $A^T\lambda = \bar{x}$ in $O(N^2)$. **yes**. |
| **Krylov Linear Solves** | `Solver.pcg(rhs, x0, tol, maxIters)(operator = ..., precond = ...): Buf[T, N]`<br>`Solver.bicgstab(rhs, x0, tol, maxIters)(operator = ..., precond = ...): Buf[T, N]` | Matrix-free SPD (`pcg`) and nonsymmetric (`bicgstab`) solvers (`T` $\in \{F32, F64\}$; `tol: F64`, `maxIters: I32`; `operator, precond: Buf[T, N] => Buf[T, N]`). `0` Krylov iterations taped; `bwd` solves $A^T\lambda = \bar{x}$ (`bicgstab` synthesizes linear vector transpose `precondT` with `GradZero` wrt parameters) and evaluates `operator`'s parameter VJP once at $(x^*, -\lambda)$. Raises `FAULT_NOCONVERGE` on primal or adjoint miss. **yes**. |
| **Implicit Fixed Point** | `Solver.converge(x0, tol, maxIters) { x => ... }: X` | Iterates `step: X => (X, F64)` until `relRes <= tol` (`FAULT_NOCONVERGE` on `maxIters`). `Tape` saves only $x^*$; `bwd` solves $(I - J_x^T)\lambda = \bar{x}^*$ via `bicgstab` at `tol_adj <= tol` (Implicit Function Theorem, $O(1)$ memory). **yes**. |
| **Checkpointed Time Loop** | `Solver.evolve(state0, steps, checkpoints) { s => ... }: S` | Runs `steps: I32` of `step: S => S` (`checkpoints: IntLit`). Primal `f(...)` uses $O(1)$ 2-buffer ping-pong (`0` snapshots); `f.fwd(...)` populates a fixed `checkpoints`-slot offline Revolve ring in `f.Tape` ($O(\text{checkpoints})$ RAM independent of `steps`), consumed by `f.bwd`. **yes**. |
| **Stage Conditional** | `if (cond) branchA else branchB` | Host-dispatched conditional over scalar `cond: Bool`; `Tape` records `cond` bit + taken branch's tape, and `bwd` runs only the taken branch's adjoint. **yes**. |

- **Static associativity verification on `.lay` `fold`:** `.lay` `xs.fold(zero) { (a, b) => ... }` rejects non-associative combiners at compile time. After inlining helper methods (such as `Complex.+`), each leaf of the combiner must verify as identity-additive (`a + b` with `zero == 0`), boolean (`a && b` with `true`, or `a || b` with `false`), or deterministic lower-index-tie-broken `max`/`min` selection (**G5**).

---

## 6. Split Precision, Fault Semantics (`G6`), & Partial Evaluation

### 6.1 Target Precision Semantics (`C1`, `G2–G4`)

| Target | `F32` Execution & Buffer ABI | `F64` Execution & Buffer ABI |
|---|---|---|
| **VM & C99 Oracle (`TargetC`)** | 64-bit IEEE `double` (`double*`, `8` B/slot—prevents oracle input quantization; compiled with `clang -O3 -ffp-contract=off`) | 64-bit IEEE `double` (`double*`, `8` B/slot) |
| **Apple Metal (`TargetMetal`) & `c-emu`** | Native 32-bit IEEE `float` (`device float*` / `float*`, `4` B/slot) | Unboxed 2-limb **`df64` `(float hi, float lo)`** (~48–49 mantissa bits) via `metal::precise::fma` `TwoProd`/`TwoSum` under `MTLMathModeSafe`; crosses buffers as 8-byte IEEE `double` (`device ulong*` / `double*`) |

### 6.2 Value-Carried `fault_bits` & `select` / `&&` / `||` Taint Masking (`G6`)

All four backends (`vm`, `c`, `c-emu`, `metal`) replace traps and silent clamping with a shared non-fatal 32-bit atomic fault mask (`FAULT_DIV_ZERO`, `FAULT_DOMAIN`, `FAULT_NONFINITE`, `FAULT_OOB`, `FAULT_NOCONVERGE`):

- **Safe hardware execution + SSA taint propagation (`0` `W_dyn` cost):** Potentially faulting primitives (`/`, `%`, `sqrt`, `sin`/`cos` range, `arr(i)` / `buf(i)`) execute safely in hardware (e.g. clamped read address for OOB index, dummy divisor `1` for integer divide-by-zero) and attach a `uint32` fault taint to the resulting `SymVal`.
- **Guard-aware MUX masking:**
  - `select(cond, t, f)` propagates **`cond.fault | (cond ? t.fault : f.fault)`**—preserving faults in `cond` while discarding faults from the unselected arm so `select(d == 0.0, 0.0, n / d)` produces `fault_bits == 0`.
  - Because `a && b` lowers to `select(a, b, false)` and `a || b` lowers to `select(a, true, b)`, guard expressions like `select(i >= 0 && i < n, buf(i), 0.0)` and `i >= 0 && arr(i) > 0.0` discard `arr(i)`'s OOB taint whenever `i < 0`, matching short-circuit boolean safety in branchless SIMD registers.
  - Indexing `arr(idx)` / `buf(idx)` always merges `idx.fault` into the loaded value's taint. Any tainted or non-finite (`NaN`/`Inf`) value reaching a buffer store, reduction, or scatter atomically ORs its mask into `fault_bits`.
- **Reverse-mode arm gating (`0_adj`):** `lam grad` gates unselected `select(cond, t, f)` arms with structural zero `0_adj` (`0` value, `0` fault taint), skipping divisions and SFUs in the untaken arm during `bwd` so `0.0 * (-n / d^2) = NaN` and spurious `FAULT_DIV_ZERO` never occur.

### 6.3 64-Bit Partial Evaluation & Constant-Table Hoisting

Ahead of `W_dyn`, `lam grad`, and codegen, `lam` runs 64-bit partial evaluation:
- Folds all-`Known` scalar/tuple/`case class` operations in 64-bit float (`0` `W_dyn`, emitting exact 2-limb `(hi, lo)` `df64` constants on Metal) with `KnownFault` tracking (failing compilation only if a `KnownFault` remains live).
- Specializes `Known(Bool)` `select` and `if/else` expressions (IEEE-safe dead-arm elimination).
- Hoists top-level `Known` `Arr` constants (`val Gauss9 = (0 until 9).map { i => gaussPoint(i) }`) into Metal `constant` address space / C99 `static const` arrays (`0` per-thread stack RAM, `0` Swift ABI dummy arguments).
- Unrolls `.lam` `(0 until K).foldLeft` loops within a cumulative trip-product (`<= 32`) and expanded AST-op (`<= 512`) budget, keeping larger/nested loops as compact register `for` loops.

---

## 7. Structured Reverse-Mode AD (`@grad` & `<stem>.grad.lay`)

### 7.1 Single `@grad` Annotation & Structured Companion Projections

Laminate has **one** AD annotation—`@grad`, valid on any `.lay` `def` or `kernel def`—and **never invents mangled top-level function or type names**. Annotating `@grad def f[Dims...](p1: T1, ..., pk: Tk): Out` exposes five structured members under `f`:

| Member | Kind & Signature | Semantics |
|---|---|---|
| `f.Tape` *(or `f.Tape[Dims...]`)* | `opaque type` | Minimal primal residuals needed by `f.bwd` (unboxed into GPU registers for scalar `def`s; holds stage `Buf`s / $LU$ factors / $x^*$ / 32-slot Revolve ring for stage `def`s). |
| `f.Grad` *(or `f.Grad[Dims...]`)* | `case class` | Named cotangents for every differentiable parameter of `f` in declaration order (**non-differentiable parameters such as `I32`, `Bool`, `Buf[I32, N]`, or integer-only `AMRMesh[C, F]` are omitted**). |
| `f.fwd` | `def fwd[Dims...](p1: T1, ..., pk: Tk): (Out, f.Tape[Dims...])` | Runs the forward pass once, returning `(primalOut, tape)`. |
| `f.bwd` | `def bwd[Dims...](tape: f.Tape[Dims...], dOut: Out): f.Grad[Dims...]` | Runs the reverse sweep from `tape` and seed cotangent `dOut` (flat 2-arg signature avoids double-parens on tuple `dOut`). |
| `f.vjp` | `def vjp[Dims...](p1: T1, ..., pk: Tk)(dOut: Out): f.Grad[Dims...]` | Curried one-shot VJP (preserving all named primal parameters without colliding with `dOut`), always defined as `{ val (_, t) = fwd(p1, ..., pk); bwd(t, dOut) }`. |

- **Cotangent type `Cot(T)` of each parameter:**
  - `F32` $\rightarrow$ `F32`; `F64` $\rightarrow$ `F64`; `I32`, `Bool` $\rightarrow$ omitted from `Grad`.
  - Tuple `(T1, T2, ...)` $\rightarrow$ tuple keeping `Cot(Ti)` (using `0` / `false` for non-float leaves inside mixed tuples/value structs so ABI layouts stay simple, or omitting the parameter from `Grad` if the entire parameter has zero float leaves).
  - Value `case class` with $\ge 1$ float leaf $\rightarrow$ the `case class` type itself (putting `0` / `false` in any non-float fields); zero float leaves $\rightarrow$ omitted from `Grad`.
  - `Arr[T, K]` / `Buf[T, N]` / `Buf2D[T, M, N]` $\rightarrow$ `Arr[Cot(T), K]` / `Buf[Cot(T), N]` / `Buf2D[Cot(T), M, N]` (omitted from `Grad` if `T` has zero float leaves, e.g. `Buf[FacePair, F]` keeps float `area`/`normal` cotangents while `Buf[I32, N]` is omitted).
  - Container `case class` (`VOFState[C]`): if all buffers are float buffers, `VOFState[C]` itself; if it mixes float buffers with integer-only buffers, `lam grad` emits `case class VOFStateCot[C](...)` inside `.grad.lay` retaining only float-bearing buffer fields so zero-gradient integer buffers are never allocated.
- **Synthesized cotangent algebra on scalar `f.Grad`:** When `f` is a scalar/register `.lay` `def` (no `Buf` / `Buf2D` fields in `f.Grad`), `lam grad` synthesizes `+`, `* (scale)`, and `def dot(dP1: T1, ...): ScalarFloat` (accepting tangent values matching the differentiable parameters of `f`) directly on `f.Grad`—eliminating multi-field hand-written dot-product boilerplate when pushing forward tangents through shared-tape `f.fwd` + `f.bwd` calls.
- **`kernel` inheritance:** When `@grad` annotates a `kernel def`, `fwd`, `bwd`, and `vjp` inside `grad f { ... }` are all emitted as `kernel def`s—exposing one-shot `f.vjp` **and** split `f.fwd` / `f.bwd` (for zero-redundant-forward IPOPT `eval_f` / `eval_grad_f` caching) while compiling the `fwd` and `bwd` Metal compute pipelines only once.

### 7.2 Companion `<stem>.grad.lay` Format & Single-Pass Bootstrap

Running `lam grad path/to/foo.lay` writes `path/to/foo.grad.lay`:

```scala
// froude.lay
package froude

import stdlib.vec3.*

case class PanelGeom(
  p0: Vec3[F32], p1: Vec3[F32], p2: Vec3[F32], p3: Vec3[F32],
  center: Vec3[F32], normal: Vec3[F32], area: F32, diag: F32,
)

@grad
def quad1Img(pt: Vec3[F32], geom: PanelGeom, active: Bool): (F32, F32) = {
  quadSd(pt, geom, active) // calls untyped froude.lam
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

```scala
// froude.grad.lay — generated by `lam grad froude.lay`
package froude

import stdlib.vec3.*

grad quad1Img {
  opaque type Tape = (F32, F32, Vec3[F32], Bool)

  case class Grad(pt: Vec3[F32], geom: PanelGeom) {
    def +(o: Grad): Grad = { ... }
    def *(s: F32): Grad = { ... }
    def dot(dPt: Vec3[F32], dGeom: PanelGeom): F32 = { ... }
  }

  def fwd(pt: Vec3[F32], geom: PanelGeom, active: Bool): ((F32, F32), Tape) = { ... }
  def bwd(tape: Tape, dOut: (F32, F32)): Grad = { ... }

  def vjp(pt: Vec3[F32], geom: PanelGeom, active: Bool)(dOut: (F32, F32)): Grad = {
    val (_, t) = fwd(pt, geom, active)
    bwd(t, dOut)
  }

  // Any specialized F32/F64 .lam sub-ply helpers live privately inside `grad quad1Img`.
}
```

- **Zero chicken-and-egg sidecar bootstrap:** Because `f.Tape` (as an opaque type), `f.Grad` (from `f`'s typed parameter list), and the exact types of `f.fwd`, `f.bwd`, and `f.vjp` are **100% determined from `@grad def f`'s header in `foo.lay` alone**, Pass 0 registers all `@grad` member signatures before inspecting bodies:
  - **`lam grad foo.lay` never reads `foo.grad.lay`.** It typechecks `foo.lay` (+ imported `.lam`/`.lay` sources) in one pass, differentiates functions in bottom-up call-DAG order in memory (so a 2nd-order `@grad` kernel calling an inner `g.vjp` or `g.fwd`/`g.bwd` sees `grad g`'s freshly synthesized AST immediately), and writes `foo.grad.lay` atomically with a source-hash provenance header.
  - **`lam check` / `lam compile` / `lam stats`** load `foo.grad.lay` alongside `foo.lay` whenever any `@grad` annotation is present in the import closure, failing fast with `"foo.grad.lay is missing or stale; run 'lam grad foo.lay'"` if the provenance hash mismatches.
- **Transitive `.lay` helpers & private `.lam` specializations:** Unannotated `.lay` helper `def`s called inside an `@grad` function receive auto-generated `grad <helper> { ... }` blocks in `<stem>.grad.lay` (adding zero top-level names, so collisions are impossible). Specialized `.lam` helper adjoints are emitted as private `def`s scoped *inside* the enclosing `grad <fn> { ... }` block.

---

## 8. Host ABI, Typed Swift Codegen (`C8`), CLI & Cost Ledgers

### 8.1 C99, Metal, & Swift (`-target swift`) Entrypoint Mapping

- **CLI entrypoint names:** Flags (`-entry`, `lam check`, `lam stats`) identify kernels directly as `<fn>` (`kochinRw`) or `<fn>.fwd` / `<fn>.bwd` / `<fn>.vjp` (`kochinRw.vjp`).
- **C99 & Metal symbols (collision-free via reserved `__`):**
  - Primal: `lam_<pkg>__<fn>`
  - `@grad` kernels: `lam_<pkg>__<fn>__fwd`, `lam_<pkg>__<fn>__bwd`, `lam_<pkg>__<fn>__vjp` (with C struct `lam_<pkg>__<fn>__Tape` + `lam_<pkg>__<fn>__tape_free` and `lam_<pkg>__<fn>__Grad`).
  - Runtime symbolic dimensions `[M, P]` pass one `int32_t` parameter per symbol in declaration order alongside typed buffer pointers (`float*` / `double*` / `int32_t*` / `uint8_t*` / `@frozen`-layout `struct*`) and `uint32_t* fault_bits` (`device atomic_uint*` on Metal).
- **Swift bindings (`lam compile -target swift`, capability `C8`):**
  - Emits `@frozen public struct` definitions for value shapes and `Grad` structs, SHA-256 provenance headers (**G1**), and `LaminateFault` error handling.
  - Exposes each `kernel def` as a callable Swift struct property (`callAsFunction`) on the module runner so Swift mirrors `.lay` syntax 1-for-1 without string-mangled method names:
    - Primal: `try kernels.kochinRw(weights: w, modes: m, panels: p)` (plus `encode(into: commandBuffer, ...)` for multi-kernel GPU batching, **G7**).
    - One-shot VJP: `try kernels.kochinRw.vjp(weights: w, modes: m, panels: p, dOut: 1.0)` $\rightarrow$ `KochinKernels.KochinRw.Grad`.
    - Split IPOPT tape caching: `let (rw, tape) = try kernels.kochinRw.fwd(...)` and `let grad = try kernels.kochinRw.bwd(tape, dOut: 1.0)`.

### 8.2 Static (`L_static`), Dynamic (`W_dyn`), & `.lay` Stage Cost Ledgers

`lam stats` reports identifier-length-invariant AST complexity alongside dynamic per-thread and buffer-stage hardware ledgers:

- **`L_static`:**
  - `0.00`: comments, `package`, `import`, type annotations (`: TypeExpr`, `[M, N]`, `type` aliases), `@grad`.
  - `0.05` (`L_plumbing`): variable/parameter reads, `val` bindings (`0.05` per bound identifier), tuple pack/destructure/index (`._1`), `case class` field reads, constructor/copy argument slots (`0.05` per slot), and lambda parameters (`0.05` per parameter). `case class` and top-level `val` declarations pay `0.15` framing (+ initializer AST cost).
  - `1.00`: literals, top-level constant reads (`Gauss9`), user function/method calls, `+ - *` unary `-`, `.toF32 .toF64`, comparisons, `! && ||`, `select`, `0 until n`, `.size`, indexing `a(i)`, `rotate`, `slice`, `.view`, `.toBuf`, `.unzipToBuf`, `zip`, `shift3d`.
  - `1.50`: higher-order combinators & control (`map`, `foldLeft`, `scanLeft`, `if/else`, `tabulate2d`, `fold`, `sum`, `reduce2d`, `scatterAdd`, `Solver.*`).
  - `3.00`: `/`, `%`, `sqrt`, `exp`, `sin`, `cos`.
  - Framing: `+2.00` per `def` (function or `extension` method), `+1.00` per `kernel def`.
- **`W_dyn` (`.lam` / per-thread closure body):** Counts exact executed `F32` ALU (`1.0`), random-access gather (`1.5`), `F32` SFU (`4.0`), `F64` ALU (`6.0`), and `F64` SFU (`28.0`) ops (`0` for compiler-synthesized `fault_bits` tainting and `Known`-folded constants).
- **`.lay` Stage Ledger:** Reports GPU dispatch count, exact DRAM bytes read and written across all materialized `Buf` / `Buf2D` allocations (`View` chains guaranteed `0` DRAM bytes), and peak intermediate + `Tape` / Revolve-ring buffer RAM.
