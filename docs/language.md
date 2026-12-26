# Laminate Language Specification: Scala-Lite `.lam` & Typed `.lay`

Status: v2 language specification.

Laminate splits numerical GPU/CPU programs across two stratified file layers that share **one braced Scala-family lexer and expression grammar**, compiled together by `lam`:

- **`.lam` (Ply — Untyped Scala-Lite Value Math):** Pure, precision-polymorphic per-thread math over scalars, `(a, b)` tuples, `case class` value shapes, nominal `extension` blocks, and compile-time fixed-size `Arr` pull-arrays. **No storage or dimension type annotations (`F32`, `F64`, `I32`, `Buf`, `View`, `[M, N]`), no `kernel def`, and no `@grad` appear in `.lam`.**
- **`.lay` (Layup — Typed Scala Buffer, View, Solver & AD Language):** Fully typed layout, data-parallel GPU/SIMD scheduling, linear/nonlinear solvers (`Solver.*`), exported `kernel def` entrypoints, and `@grad` differentiation declarations over explicit hardware cost types (`Arr[T, K]`, `View[T, N]`, `Buf[T, N]`, `Buf2D[T, M, N]`). `@grad` functions synthesize structured `f.Tape`, `f.Grad`, `f.fwd`, `f.bwd`, and `f.vjp` companion members in memory at compile time (inspected via `lam grad` or overridden via hand-written `grad f { ... }` blocks in `.lay`)—introducing **no mangled top-level names** and requiring **no checked-in sidecar files**.

Constructs lower at compile time to flat scalar SSA registers, zero-copy pull views, or deterministic GPU/SIMD dispatches, with **zero per-thread or device heap allocation, zero garbage-collected objects, zero runtime virtual dispatch** (only deterministic host-owned stage `Buf` and kernel `Tape` buffers), and source-to-source reverse-mode differentiation across `.lam` and `.lay`.

---

## 1. Architectural Stratification: `.lam` vs. `.lay`

| Aspect | `.lam` (Untyped Scala-Lite) | `.lay` (Typed Scala) |
|---|---|---|
| **Type annotations (`: T`, `[M, N]`)** | **Forbidden** (except nominal receiver tags on `extension (x: Tag)`) | **Required** on all `case class`, `def`, `kernel def`, and `extension` headers |
| **`kernel def`, `@grad`, & `grad f`** | **Forbidden** (`.lam` never depends on `.lay`) | **Allowed** (adjoints synthesized in memory; `lam grad foo.lay` dumps `.lay` AD code; hand-written `grad f { ... }` overrides generation) |
| **Values & collections** | Scalars, `(a, b)` tuples, `case class`es, fixed-size `Arr` & `(0 until K)` (`K` integer literal) | Value types + `Arr[T, K]`, `View[T, N]`, `Buf[T, N]`, `Buf2D[T, M, N]`, container `case class`es (`VOFState[C]`) |
| **Looping & solvers** | Bounded register folds & implicit equation AD: `(0 until K).foldLeft(init) { ... }`, `scan(init)`, `x.solves(resTol) { s => ... }` | Recognized associative GPU tree reductions (`fold`, `sum`, `reduce2d`), `scatterAdd`, and `Solver.{luSolve, pcg, bicgstab, converge, solves, loop, evolve}` |
| **Precision** | Polymorphic per specialized `.lay` call site; explicit `.toF64` / `.toF32` conversions | Concrete `F32`, `F64`, `I32`, `Bool` (or bounded `[T: Float]`), with expected-type float literal inference |
| **Synchronization & DRAM** | `0` DRAM allocations, `0` barriers (`O(1)` per-thread registers) | Explicit in types: `View` = `0` DRAM / `0` dispatches; `Buf` / `Buf2D` = materialized DRAM buffer |
| **`lam stats` ledger** | `L_static` + `W_dyn` (per-thread ALU / SFU / `df64` ops) | Dispatches (`min..max` across stage `if/else`), DRAM bytes read/written, peak scratch & checkpoint RAM |

---

## 2. Lexical Structure, Packages, Companion Files & Imports

### 2.1 Comments, Identifiers, & Reserved Words

- **Comments:** `//` line comments and non-nesting `/* ... */` block comments.
- **Identifiers:** Match `[A-Za-z_][A-Za-z0-9_]*`, with one ABI invariant: **double underscore `__` is forbidden in user identifiers** (reserved for injective C99/Metal symbol mangling in §8.1). Single `_` is the wildcard pattern in bindings (`val (x, _) = pair`, `{ (br, _) => ... }`).
  - **Casing rules:** `UpperCamelCase` names types, symbolic dimensions (`[M, N]`), `case class`es, top-level compile-time `val` constants (`val Gauss9 = ...`), and built-in modules (`Solver`, `Halo`); `lowerCamelCase` names packages, local variables, parameters, fields, functions, and kernels. On `@grad kernel def` headers, parameter name `dOut` is reserved so Swift's flat `.vjp(..., dOut:)` binding (§8.1) cannot collide with a primal parameter label.
- **Keywords:**
  - Shared: `package`, `import`, `as`, `case`, `class`, `extension`, `def`, `val`, `if`, `else`, `until`, `true`, `false`.
  - `.lay` only: `kernel`, `type`, `grad`, `opaque`.
- **Built-in nominal identifiers:**
  - `.lam` nominal `extension` receiver tags (valid *only* after `:` in `.lam` `extension (x: Tag)`): `Float`, `Int`, `Num`, `Bool`, `Arr` (plus any `case class` name in `.lam` scope).
  - `.lay` built-in types, bounds & modules: `F32`, `F64`, `I32`, `Bool`, `Float` / `Val` (valid *only* as `.lay` type-parameter bounds `[T: Float]`, `[T: Val]`), `Arr`, `View` (type constructor `View[T, N]` and built-in module `View.{zip, map, toBufs}`), `Buf`, `Buf2D`, `Stencil6` (7-point 3D neighborhood value shape `Stencil6[T](c, xm, xp, ym, yp, zm, zp)`), `Halo` (`Halo.Periodic`, `Halo.Zero`), and `Solver`.
  - Built-in eager MUX & precision-dispatch functions (both layers): `select(cond, onTrue, onFalse)`, `selectPrec(onF32, onF64)`.
- **Targeted Scala-subset diagnostics:** Because Laminate intentionally omits mutable state, unbounded loops, heap closures, and general pattern matching, the parser and typechecker emit dedicated diagnostics for unsupported Scala constructs: `var`, `while`, `return`, `match` / `case` patterns, `_ + _` placeholder lambdas, `.scanLeft` (directing to `K`-element `.scan`), lowercase top-level `val`s, `: Type` annotations inside `.lam`, and `@synthesized grad` blocks pasted from `lam grad` inspection dumps.

### 2.2 Literals & Precision Inference

- **Integers (`I32`):** Decimal integer literals (`0`, `12`, `256`).
- **Floats:** Decimal numbers containing `.` followed by $\ge 1$ digit (`0.0`, `1.5`), an exponent `e`/`E` (`1e-8`, `1.0e-20`, `1e8`), or both.
  - **Precision-scoped literal range guard & `selectPrec(onF32, onF64)`:** When a nonzero float literal specializes to `F64`, magnitudes outside **`[1e-28, 1e35]`** are rejected at compile time so Metal `df64` `(hi, lo)` representations never silently underflow their `lo` limb below $2^{-102} \approx 2 \times 10^{-31}$ or overflow `float32` (preventing silent `c` vs. `metal` divergence). When specialized to `F32`, nonzero literals must lie within IEEE `float32` normal range **`[1.18e-38, 3.40e38]`**. `selectPrec(onF32, onF64)` resolves at specialization time (`0` `W_dyn` branch cost) to `onF32` at `F32` and `onF64` at `F64`, checking each arm's literals only against its target precision range.
  - **Expected-type inference in `.lay` (no `0.0f` suffix tax):** Bare float literals (`0.0`, `-6.0`, `(1.0, 0.0)`) adopt `F32`, `F64`, or bounded `T: Float` from their expected parameter, return, field, or binary-operand type. Optional `f` / `d` suffixes (`0.5f`, `0.5d`) or `val c: F32 = 0.5` disambiguate unconstrained local bindings.
  - **Polymorphic constant propagation in `.lam`:** Float literals in `.lam` remain untyped 64-bit polymorphic constants (`FloatLit`) across `val` bindings, tuple/`case class` slots, function returns, and top-level `val` tables (including zero-float-input helpers like `val Gauss9 = (0 until 9).map { i => gaussPoint(i) }`). When a `.lam` function or constant table is specialized at a `.lay` call/use site, each `FloatLit` leaf unifies with its peer float operand or enclosing `.lay` expected/return type (falling back to the call's ambient float precision if all float inputs agree; mixed-precision `.lam` expressions without a peer operand or expected type must disambiguate with `.toF32` / `.toF64`) and is checked against the target precision's literal range guard (`[1e-28, 1e35]` for `F64`, `[1.18e-38, 3.40e38]` for `F32`), reporting **both** the `.lam` literal span and the `.lay` specialization site if out of range.
- **Booleans:** `true` and `false`.

### 2.3 Packages, One-Way Companion Merging, & Scala Package Imports

- **Package header:** Files begin with an optional `package a.b.c` declaration (defaulting to the directory/file path relative to the workspace root, or the file stem for standalone single-directory files).
- **Same-directory companion pair (`foo.lam` + `foo.lay`) with strict one-way stratification:**
  When `foo.lam` and `foo.lay` reside in the same directory with the same stem `foo`, `lam` merges them into **one stratified module scope**:
  1. **`.lam` never depends on `.lay`:** `foo.lam` can always be parsed and resolved standalone without `foo.lay`. It cannot import `.lay` files, reference `.lay`-only `case class`es or `def`/`kernel def`s, or mention `Buf`, `View`, or `@grad` members.
  2. **`foo.lay` sees all of `foo.lam` with zero self-imports:** Every `case class`, `val`, `def`, and `extension` in `foo.lam` is in scope in `foo.lay`.
  3. **Uniqueness & heterogeneous layout refinement:** Top-level `val` and `def` names must be unique across `foo.lam` and `foo.lay`. A `case class` declared in `foo.lam` (`case class PanelGeom(p0, p1, p2, p3, center, normal, area, diag)`) may optionally have a **matching typed layout refinement** in sibling `foo.lay` (§4.2) with identical field names and order (`case class PanelGeom(p0: Vec3[F32], ..., area: F32, diag: F32)`), fixing its heterogeneous ABI layout in `.lay` while keeping all `.lam` value methods intact.
- **Scala package imports:**
  ```scala
  import stdlib.complex.*
  import stdlib.pegasus.{PegasusBracket}
  import stdlib.vec3.{Vec3 as V3}
  import hydro.kochin as kochin
  ```
  - **Resolution roots:** `stdlib.*` resolves against Laminate's bundled standard library (§9); other package paths resolve relative to the workspace root (the nearest parent directory containing `laminate.toml`, falling back to the entry file's directory).
  - **Stratification across imports:** A `.lam` file can only import `.lam` packages (or the `.lam` half of a companion package). A `.lay` file importing a package sees both its `.lam` and `.lay` declarations (including `@grad` companion projections on imported `@grad` `.lay` functions).
  - **Transitive `extension` coherence:** Importing a package brings its `case class` methods and `extension` blocks into scope. Across the transitive import closure, `(ReceiverType, methodName)` must be unique (duplicate extensions on the same receiver and method name are a compile error).

---

## 3. Formal Grammar & Expression Semantics

### 3.1 Top-Level & Block Grammar (EBNF)

`.lam` and `.lay` share the exact same `Block`, `Stmt`, and `Expr` productions, enforced with explicit `{ ... }` braces (zero indentation sensitivity):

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
LamDefDecl    := 'def' DefName ('(' IdentList? ')')* '=' Expr
ClassBody     := '{' LamDefDecl* '}'
IdentList     := Ident (',' Ident)* ','?
DefName       := LowerIdent | OpSym | 'unary_-'

// --- .lay top-level declarations (typed; includes `lam grad` output & custom `grad` overrides) ---
LayFile       := PackageDecl? ImportDecl* LayTopDecl*
LayTopDecl    := 'case' 'class' UpperIdent TypeParams? '(' TypedParams? ')' LayClassBody?
               | 'type' UpperIdent TypeParams? '=' TypeExpr
               | 'extension' TypeParams? '(' Ident ':' TypeExpr ')' '{' LayDefDecl* '}'
               | 'val' UpperIdent (':' TypeExpr)? '=' Expr
               | (GradAnnot | RenderAnnot)* 'kernel'? LayDefDecl
               | GradBlock
GradAnnot      := '@grad' ('(' 'remat' ')')?
RenderAnnot    := '@render' '(' RenderArg (',' RenderArg)* ','? ')'
RenderArg      := 'width' '=' FieldPath
                | 'height' '=' FieldPath
                | 'format' '=' ('RGB32F' | 'RGBA32F')
                | 'jitter' '=' '(' FieldPath ',' FieldPath ')'
                | 'outputLinear' '=' FieldPath
                | 'toneMap' '=' ('None' | 'AcesNarkowicz' ('(' 'exposure' '=' FloatLit ','? ')')?)
FieldPath      := Ident ('.' Ident)*
LayClassBody  := '{' LayDefDecl* '}'
LayDefDecl    := 'def' DefName TypeParams? ParamClause* ':' TypeExpr '=' Expr   // `kernel def` requires at least one ParamClause
TypeParams    := '[' TypeParam (',' TypeParam)* ']'
TypeParam     := UpperIdent (':' ('Float' | 'Val'))?   // bare UpperIdent = symbolic runtime dimension
ParamClause   := '(' TypedParams? ')'
TypedParams   := TypedParam (',' TypedParam)* ','?
TypedParam    := Ident ':' TypeExpr

// --- Custom `grad` override block for a same-file `@grad` declaration (`lam grad` dumps prefix `@synthesized`, rejected in source) ---
GradBlock     := 'grad' LowerIdent TypeParams? '{' GradMember* '}'
GradMember    := 'opaque' 'type' 'Tape' TypeParams? '=' TypeExpr
               | 'case' 'class' 'Grad' TypeParams? '(' TypedParams? ')' LayClassBody?
               | 'kernel'? LayDefDecl

// --- .lay Type expressions ---
TypeExpr      := 'F32' | 'F64' | 'I32' | 'Bool'
               | 'Arr'   '[' TypeExpr ',' IntLit ']'
               | 'View'  '[' TypeExpr ',' DimArg ']'
               | 'Buf'   '[' TypeExpr ',' DimArg ']'
               | 'Buf2D' '[' TypeExpr ',' DimArg ',' DimArg ']'
               | QualType ('[' TypeArg (',' TypeArg)* ']')?
               | '(' TypeExpr (',' TypeExpr)+ ')'
QualType      := (Ident '.')* UpperIdent     // e.g. Complex, FacePair.Cot, quad1Img.Tape, kochin.kochinRw.Grad
TypeArg       := TypeExpr | IntLit           // UpperIdent covers type params & symbolic dim params
DimArg        := UpperIdent | IntLit

// --- Shared braced blocks, patterns, calls & expressions ---
Block         := '{' (Stmt Term)* Expr Term? '}'
Term          := '\n'+ | ';'
Stmt          := 'val' Pattern (':' TypeExpr)? '=' Expr
Pattern       := Ident | '_' | '(' Pattern (',' Pattern)+ ')'

Expr          := 'if' '(' Expr ')' Expr 'else' Expr
               | Lambda
               | InfixExpr
Lambda        := LambdaParams '=>' Expr

InfixExpr     := OrExpr                      // tiers match §3.3, loosest first
OrExpr        := AndExpr ('||' AndExpr)*
AndExpr       := EqExpr ('&&' EqExpr)*
EqExpr        := RelExpr (('==' | '!=') RelExpr)?
RelExpr       := RangeExpr (('<' | '<=' | '>' | '>=') RangeExpr)?
RangeExpr     := AddExpr ('until' AddExpr)?  // left operand must be the literal `0`
AddExpr       := MulExpr (('+' | '-') MulExpr)*
MulExpr       := PrefixExpr (('*' | '/' | '%') PrefixExpr)*
PrefixExpr    := ('-' | '!') PrefixExpr | PostfixExpr

PostfixExpr   := Primary PostfixSuffix*
PostfixSuffix := '.' (Ident | TupleProj)
               | '(' CallArgs? ')'
               | BlockLambda
Primary       := Literal | Ident | '(' Expr ')' | '(' Expr (',' Expr)+ ','? ')' | Block
                                             // `this` names the receiver inside a `case class` method
CallArgs      := CallArg (',' CallArg)* ','?
CallArg       := (LowerIdent '=')? Expr
BlockLambda   := '{' (LambdaParams '=>')? (Stmt Term)* Expr Term? '}'
LambdaParams  := Ident | '_' | '(' (Pattern (',' Pattern)*)? ')'   // patterns may nest: ((x, y), z) => ...

// --- Tokens ---
Ident         := [A-Za-z_][A-Za-z0-9_]*      // no `__`, and not a lone `_`
UpperIdent    := an Ident starting with an uppercase letter
LowerIdent    := an Ident starting with a lowercase letter
TupleProj     := '_1' | '_2' | '_3' | ...
OpSym         := '+' | '-' | '*' | '/' | '%' | '==' | '!=' | '<' | '<=' | '>' | '>='
Literal       := IntLit | FloatLit | 'true' | 'false'
IntLit        := Digit+
FloatLit      := (Digit+ '.' Digit+ Exponent? | Digit+ Exponent) FloatSuffix?
               | Digit+ FloatSuffix
Exponent      := ('e' | 'E') ('+' | '-')? Digit+
FloatSuffix   := 'f' | 'F' | 'd' | 'D'       // .lay only
Digit         := '0' ... '9'
```

### 3.2 Statement Separators, Named Arguments, Tuples, & Lambda Untupling

- **Braced blocks & newline rules:** Inside `{ ... }`, statements are separated by `;` or newlines. A newline is **not** treated as a statement terminator inside `(...)` or `[...]`, after a trailing binary operator or `,` or `=`, or before a leading `.` method-chain continuation (`.addShifted(...)`, `.map { ... }`, `.toBuf`).
- **Pure expression bodies & top-level `val` purity:** Every `{ ... }` block contains zero or more `val` bindings followed by a final result `Expr`. Bare non-final expressions and trailing `val` statements without a final result `Expr` are compile errors. `var`, `while`, and `return` do not exist (`val` shadowing in the same block lowers to a fresh SSA variable). Top-level `val UpperIdent = Expr` declarations in both `.lam` and `.lay` must evaluate at compile time to `Known` constant values (`0` runtime GPU dispatches).
- **Named call arguments:** Function, method, `case class` constructor, `.copy(...)`, and `Solver.*` calls accept positional arguments followed by optional `paramName = expr` named arguments matched against remaining declared parameter names (`.copy(...)` accepts any subset of field names; pure SSA evaluation permits deterministic parameter-order binding).
- **Flat-syntax tuples & destructuring:**
  - `(e1, e2)` and `(e1, e2, e3, ...)` construct unboxed compile-time tuples (`0` SSA ops), projected via `._1`, `._2`, `._3`, ... or destructured via `val (a, b) = pair` (with `_` discarding unused slots).
  - Destructuring a nominal `case class` with `val (a, b) = z` is a compile error (use field access `z.re`, `z.im`).
- **Scala 3 automatic lambda untupling:** When a combinator passes a $k$-tuple element (such as `a.zip(b).map { (x, y) => ... }`), `{ (x, y) => ... }` destructures the tuple directly without requiring `case`. Placeholder lambdas (`_ + _`) are omitted to keep lambda scoping unambiguous; always name parameters (`{ (a, b) => a + b }`).

### 3.3 Operator Precedence, Conditional Cost Visibility, & MUX Semantics

From tightest to loosest:

| Tier | Forms | Associativity | Notes |
|---|---|---|---|
| **1. Postfix** | `e.f`, `e.m(args)`, `e.m { ... }`, `e(args1)(args2)`, `e(i)`, `e(i, j)` | Left-to-right | Field access, method/curried calls, trailing block lambdas, 0-based `Arr`/`Buf`/`Buf2D` indexing |
| **2. Prefix** | `-x`, `!b` | Right-to-left | `unary_-` overloads `-v` on `case class`es; `!` is boolean negation |
| **3. Mul** | `*`, `/`, `%` | Left-to-right | `I32 / I32` and `%` use Euclidean division |
| **4. Add** | `+`, `-` | Left-to-right | Binary `+` and `-` |
| **5. Range** | `0 until n` | Non-associative | Lower bound must be `0`; `n` is an `IntLit` in `.lam` or dimension-witnessed `I32` in `.lay` (§5.2) |
| **6. Rel** | `<`, `<=`, `>`, `>=` | Non-associative | Chained `a < b < c` is a parse error |
| **7. Eq** | `==`, `!=` | Non-associative | Structural leafwise equality on scalars, tuples, and value `case class`es |
| **8. AND** | `&&` | Left-to-right | Per-thread: lowered to `select(a, b, false)` (§6.2); host stage: short-circuits if `b` launches a stage |
| **9. OR** | `\|\|` | Left-to-right | Per-thread: lowered to `select(a, true, b)` (§6.2); host stage: short-circuits if `b` launches a stage |
| **10. Control** | `if (c) t else f`, `x => body` | Right-to-left | `if` always requires `else`; both arms must unify to the same non-`View` type |

- **`select(cond, onTrue, onFalse)` vs. `if (cond) onTrue else onFalse`:**
  - `select(cond, t, f)` (valid on register value types) evaluates `t` and `f` eagerly into a branchless hardware MUX while discarding fault taints (`FAULT_DIV_ZERO`, `FAULT_DOMAIN`, `FAULT_OOB`) from the unselected arm (§6.2).
    - In `.lay` host code, if either arm launches a stage (such as `.sum` or a call to a `def` that does), `select` is evaluated like `if`: only the chosen arm runs, so the other arm's stage neither costs a dispatch nor reports faults.
  - `if (cond) t else f` evaluates only the taken branch:
    - On per-thread value expressions (inside `.lam` or `.lay` closures), it lowers to a structured per-thread `branch` (`lam stats` charges `max(W_dyn(t), W_dyn(f))`).
    - On `.lay` buffer stages (returning `Buf` / `Buf2D` / containers or launching stage reductions), it lowers to a host-dispatched conditional over scalar `cond: Bool`, reported explicitly in the `lam stats` Stage Ledger (`host branches`, `min..max` dispatches, and `max` peak DRAM across arms).
    - **`View` result type forbidden on `if/else`:** `if (c) viewA else viewB` returning an unmaterialized `View[T, N]` is a compile error—use `select` inside `.map` for zero-dispatch elementwise MUXing, or materialize `.toBuf` in each arm to make the host stage boundary explicit.

---

## 4. Shapes (`case class`), Parameter Kinding, & Nominal Dispatch

### 4.1 `.lam` Value Shapes & Auto-Lifting Into `.lay`

In `.lam`, a `case class` declares untyped field names and optional value methods:

```scala
package stdlib.complex

import stdlib.math.*

case class Complex(re, im) {
  def +(o) = Complex(re + o.re, im + o.im)
  def *(o) = Complex(re * o.re - im * o.im, re * o.im + im * o.re)
  def unary_- = Complex(-re, -im)
  def normSq = re.sq + im.sq
}
```

- **Synthesized members (`0` SSA ops in `SymVal`):** Positional and named construction (`Complex(r, i)`, `Complex(re = r, im = i)`), field readers (`z.re`, `z.im`), structural `==` / `!=`, and `.copy(re = newRe)` (updating any subset of fields by name).
- **Automatic 1-parameter `Name[T]` lifting in `.lay`:** Unless refined with heterogeneous field types in companion `foo.lay` (§4.2), every `.lam` `case class Name(f1, ..., fk)` is usable in `.lay` as a 1-parameter uniform type constructor `Name[T]` typing all $k$ fields as value type `T`:
  - `Complex[F64]` $\implies$ `(re: F64, im: F64)`
  - `Vec3[F32]` $\implies$ `(x: F32, y: F32, z: F32)`
  - `Panel[Vec3[F64]]` $\implies$ `(p0: Vec3[F64], p1: Vec3[F64], p2: Vec3[F64], p3: Vec3[F64])`
  - `Dual2[PanelGeom]` $\implies$ `(v: PanelGeom, d0: PanelGeom, d1: PanelGeom)`
- **Internal `.lam`-only shapes:** Shapes used solely inside `.lam` (such as `case class PegasusBracket(a, fa, b, fb, steps)` mixing floats and `I32`) need no `.lay` declaration; `SymVal` specializes their concrete field types per call site.

### 4.2 `.lay` Parameter Kinding (`[M, N]` vs. `[T: Float]`) & Typed `case class`es

`.lay` distinguishes **symbolic runtime dimensions** from **value type parameters** syntactically in `[...]` headers:

- **Bare `[M, N]` = symbolic runtime dimensions (`M, N >= 0`):** Unbounded identifiers in `.lay` `[...]` parameter lists **always** declare non-negative runtime `I32` dimensions (`M, N >= 0`; compile-time `IntLit` dimensions in `Arr[T, K]` and `Buf[T, K]` require `K >= 1` so C99/Metal struct arrays are never zero-sized).
  - **Uniform empty runtime buffers (`N == 0`) & `N < 0` ABI guard:** Passing `N < 0` at the C99/Metal ABI (or mismatched buffer counts in Swift) sets `FAULT_OOB` (`LaminateFault.oob`) and skips execution. When `N == 0`, every `.lay` primitive behaves uniformly without special-case caller guards: elementwise stages (`toBuf`, `toBufs`, `unzipToBuf`, `buf.map`, `tabulate2d`, and `scatterAdd` from empty `src`) launch `0` threads and return empty buffers (`dest` unchanged for `scatterAdd`); `fold(zero)`, `sum`, and `reduce2d(..., zero)` (at `P == 0`) return `zero` (`0` for `sum`, empty `Buf[Acc, 0]` at `M == 0`); `u.shift3d(dims, delta, halo)` and `u.stencil6(dims, halo)` return an empty `View[..., 0]` (`0` faults) whenever `nx, ny, nz >= 0` and `nx * ny * nz == 0` (raising `FAULT_OOB` across all `N >= 0` if and only if any axis `< 0` or `nx * ny * nz != N`); and `Solver.{luSolve, pcg, bicgstab}` return the trivial empty solution `Buf[T, 0]` (`0` iterations, `0` faults).
  - **First-class `I32` dimension witnesses:** Any in-scope symbolic dimension `N` may be referenced directly in `.lay` value expressions as an `I32` value statically bound to dimension `N` (e.g. `0 until N: View[I32, N]`, `1.0 / N.toF64`), eliminating redundant `(n: I32)` parameters.
  - **`kernel def` ABI invariant:** Exported `kernel def` headers may declare **only** bare symbolic dimensions `[M, P]`; all scalar and buffer element types in a `kernel def` signature must be concrete so C99, Metal, and Swift buffer layouts are fixed.
- **Bounded `[T: Float]` / `[T: Val]` = monomorphized value type parameters:** Non-kernel `.lay` `def`, `case class`, `type`, and `extension` headers may abstract over precision (`T: Float`, instantiated at `F32` or `F64`) or concrete value types (`T: Val`, excluding `Buf`/`View`/containers). **`@grad` declarations and custom `grad` blocks allow symbolic dimensions `[M, N]` and at most one `[T: Float]` parameter** (`[T: Val]` and multi-type `[A: Float, B: Float]` are restricted to non-`@grad` declarations so cotangent signatures are fixed in Pass 0 before monomorphization). Passing a type where a `DimArg` is expected (or a dimension where a `TypeExpr` is expected) produces a targeted kind-mismatch compile error.

`.lay` declares typed `case class`es for two purposes:

1. **Heterogeneous value structs & companion layout refinements** (valid as `Buf` / `Arr` elements and Swift `@frozen public struct`s):
   ```scala
   // Refines untyped `case class PanelGeom(p0, p1, p2, p3, center, normal, area, diag)` from `froude.lam`,
   // fixing its heterogeneous buffer/Swift ABI layout while inheriting all `froude.lam` value methods:
   case class PanelGeom(
     p0: Vec3[F32], p1: Vec3[F32], p2: Vec3[F32], p3: Vec3[F32],
     center: Vec3[F32], normal: Vec3[F32], area: F32, diag: F32,
   )
   case class FacePair(left: I32, right: I32, area: F32, normal: Vec3[F32])
   ```
   All fields must be value types (`F32`, `F64`, `I32`, `Bool`, tuples, `Arr[T, K]`, or value `case class`es). When a `.lay` `case class` shares its name with a companion `.lam` `case class`, its field names and order must match 1-for-1 (replacing the default uniform `Name[T]` auto-lift with the heterogeneous layout).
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
   - In `.lam`, `extension (x: Receiver) { ... }` **must** name a built-in `.lam` value tag (`Float`, `Int`, `Num`, `Bool`, `Arr`) or a `case class` in `.lam` scope. Untyped `extension (x)` is rejected.
   - In `.lay`, `extension [Params...](x: TypeExpr) { ... }` names a `.lay` `TypeExpr` (such as `View[F32, N]`, `Buf[T, C]`, or `VOFState[C]`).
2. **Single-receiver lookup & `0.5 * v` diagnostic:**
   - Method and operator calls resolve **solely on the static receiver**:
     - `.lam` scalar lookup: `Float` $\rightarrow$ `Num`; `Int` $\rightarrow$ `Num`; `Bool`, `Arr`, and `case class`es check only their exact receiver tag.
     - User methods cannot redefine built-in primitives on built-in or value types (`Float.+`, `Arr.map`, `.toF32`, `.toF64`, `.solves`) and can only overload the fixed operator set `+`, `-`, `*`, `/`, `%`, `==`, `!=`, `<`, `<=`, `>`, `>=`, and `unary_-`.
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
| **Transcendentals** | `x.sin` · `x.cos` · `x.exp` · `x.sqrt` · `x.ln` · `x.rsqrt` · `y.atan2(x)` | Float SFU intrinsics (`4.0` `W_dyn` in `F32`, `28.0` in `F64`), with the input domains in §6.2. **yes**. |
| **Precision & Int Casts** | `x.toF64` · `x.toF32` · `x.floorI32` · `x.toI32` · `selectPrec(onF32, onF64)` | `.toF64`/`.toF32` convert scalar `F32`/`F64`/`I32` (or float leaves of composite shapes recursively; `(toF64)† = toF32`, `(toF32)† = toF64`, `I32` cast: **zero**). `.floorI32` (largest `I32 <= x`) and `.toI32` (truncate toward zero to `I32`) check `[-2^31, 2^31 - 1]` (§6.2; **zero**). `selectPrec(onF32, onF64)` selects `onF32` at `F32` and `onF64` at `F64` at specialization time (`0` `W_dyn` branch; **yes**). |
| **Comparisons & Logic** | `a == b` · `a != b` · `a < b` · `a <= b` · `a > b` · `a >= b` · `!b` · `a && b` · `a \|\| b` | Produce `Bool` (per-thread `&&` and `\|\|` lower to fault-masking `select`). **zero**. |
| **Conditionals** | `select(c, t, f)` · `if (c) t else f` | Eager branchless MUX vs. structured lazy `branch`; reverse mode gates unselected arm with structural `0_adj`. **yes**. |
| **`Arr` Construction & Views** | `Arr(e0, e1, ...)` · `0 until K` · `arr(idx)` · `arr.updated(idx, newVal)` · `arr.size` · `arr.rotate(k)` · `arr.slice(from, dropLast)` | `K`, `from`, `dropLast` must be compile-time integer literals in `.lam`; `0`-based `arr(idx)` and functional update `arr.updated(idx, newVal)` check bounds via `FAULT_OOB` tainting (`arr.updated` compiles to `O(1)` register rebinding with `0` scratch copies when `idx` is `Known(i)`). `0 until K`, `.size`: **zero**; `Arr(...)`, `arr(idx)`, `arr.updated`, `rotate`, `slice`: **yes**. |
| **`Arr` Combinators** | `arr.map { x => ... }`<br>`a.zip(b)`<br>`arr.foldLeft(init) { (acc, x) => ... }`<br>`arr.scan(init) { (acc, x) => ... }` | Per-thread register pull-array combinators (`a.zip(b)` returns pull `Arr` of 2-tuples). **`arr.scan(init)(f)` returns the `K`-element post-step `Arr` `[s_1, ..., s_K]`** where `s_0 = init` and `s_{k+1} = f(s_k, arr(k))` (named `.scan` rather than `.scanLeft` so its `K`-element length is never confused with Scala stdlib's `(K + 1)`-element `scanLeft`). `foldLeft` uses parallel sum/selection AD when applicable, falling back to `scan` state replay for general sequential folds. **yes**. |
| **Implicit Equation AD** | `x.solves(resTol) { s => ... }` | Checks that `x` is a root of the closure and differentiates it with the Implicit Function Theorem (§5.3). **yes**. |

### 5.2 `.lay` Explicit Fusion Model: `View[T, N]` vs. `Buf[T, N]` & `Buf2D[T, M, N]`

To prevent both hidden multi-dispatch DRAM blowups on stencils and accidental recomputation of precomputed $O(P)$ geometry stages, `.lay` separates **zero-DRAM views** from **materialized DRAM buffers** directly in the type system (`DimArg` `N, M` may be symbolic dimension parameters or positive `IntLit` constants like `Buf[F64, 64]`):

- **`View[T, N]` (`0` DRAM bytes, `0` dispatches):** Lazy pull view over dimension `N`. Transforming or zipping views (`view.map`, `View.map(...)`, `a.zip(b)`, `View.zip(...)`, `buf.shift3d(...)`, `buf.stencil6(...)`, `0 until N`) performs zero work until consumed by `.toBuf`, `.toBufs` / `View.toBufs(...)`, `.unzipToBuf`, `.fold`, or `.sum`.
- **`Buf[T, N]` (`N * sizeof(T)` DRAM bytes, 1 stage boundary):** Materialized 1D device/host buffer accounted in `lam stats`. Supports random-access gather `buf(idx)` inside downstream closures.
- **`Buf2D[T, M, N]` (`M * N * sizeof(T)` DRAM bytes, 1 stage boundary):** Materialized row-major 2D buffer supporting `mat(i, j)` gather and `Solver.luSolve`.

| `.lay` Operation | Signature | Semantics & Reverse-Mode AD (`GRAD`) |
|---|---|---|
| **Dimension Queries (`0` DRAM)** | `N: I32` *(from `[N]`)*<br>`buf.size: I32` · `view.size: I32`<br>`mat.rows: I32` · `mat.cols: I32` | Host/register `I32` lengths statically witnessing symbolic (or literal) dimension `N` (or `M`, `N`). **zero**. |
| **Pull Views (`0` DRAM)** | `buf.view: View[T, N]`<br>`0 until n: View[I32, N]` *(`n` is dim `N`, `IntLit` `N`, or `.size`/`.rows`/`.cols`)*<br>`a.zip(b): View[(A, B), N]` *(`a, b`: `Buf` or `View`)*<br>`View.zip(v1, ..., vk): View[(T1, ..., Tk), N]` *($2 \le k \le 16$; each `vi`: `Buf` or `View`)*<br>`v.map { x => ... }: View[B, N]`<br>`View.map(v1, ..., vk) { (x1, ..., xk) => ... }: View[Out, N]` *($2 \le k \le 16$, flat $k$-tuple untupling)*<br>`u.shift3d(dims, delta, halo): View[T, N]`<br>`u.stencil6(dims, halo): View[Stencil6[T], N]` | Zero-copy index/element compositions (`dims, delta: (I32, I32, I32)`, `halo: Halo.Periodic \| Halo.Zero`; `shift3d` and `stencil6` work on `Buf` or `View`). `Stencil6[T]` exposes fields `(c, xm, xp, ym, yp, zm, zp)` for center and $\mp x, \mp y, \mp z$ face neighbors via zero-copy `shift3d` views (`0` gathers, `0` intermediates). Adjoints of `shift3d` and `stencil6` shift by `-delta` (`0` `scatterAdd`, `0` atomics). **yes** (`0 until n`: **zero**). |
| **1D Materialization** | `v.toBuf: Buf[T, N]`<br>`v.unzipToBuf: (Buf[T1, N], ..., Buf[Tk, N])`<br>`View.toBufs(v1, ..., vk): (Buf[T1, N], ..., Buf[Tk, N])`<br>`(v1, ..., vk).toBufs: (Buf[T1, N], ..., Buf[Tk, N])`<br>`arrView.toBufs: (Buf[T, N], ..., Buf[T, N])`<br>`buf.map { x => ... }: Buf[B, N]` | Launches **1 fused `N`-thread GPU dispatch** writing 1 DRAM buffer (`toBuf`, `buf.map` $\equiv$ `buf.view.map(...).toBuf`) or $k$ separate SoA DRAM buffers ($2 \le k \le 8$) directly from `View[(T1, ..., Tk), N]` (`unzipToBuf` / `.toBufs`), from $k$ separate `View`/`Buf` inputs (`View.toBufs(v1, ..., vk)` or `(v1, ..., vk).toBufs`), or from a fixed-axis register-array view `arrView: View[Arr[T, K], N]` ($2 \le K \le 8$; `arrView.toBufs` / `View.toBufs(arrView)` returns a $K$-tuple of `Buf[T, N]`s so `Arr[E, K]` preserves its per-thread value-type invariant without nesting `View` or `Buf`). `0` atomics in primal & VJP. **yes**. |
| **2D Materialization** | `rows.tabulate2d(cols) { (r, c) => ... }: Buf2D[Out, M, N]` | Launches **1 fused `M * N` 2D dispatch** (`rows` / `cols`: `Buf` or `View`). VJP runs two `reduce2d` passes (or fuses directly into `luSolve`'s adjoint without materializing $\bar{A}$). **yes**. |
| **Associative Tree Fold** | `xs.fold(zero) { (a, b) => ... }: Acc`<br>`xs.sum: Acc` | Deterministic 2-pass GPU tree reduction over recognized associative forms (§5.4), on `xs: View[Acc, N] \| Buf[Acc, N]`. Float leaves: **yes**; `I32`/`Bool` leaves: **zero**. |
| **2D Additive Contraction** | `rows.reduce2d(cols, zero) { (r, c) => ... }: Buf[Acc, M]` | Tiled / split-K 2D GPU reduction computing `out[m] = zero + sum_p f(rows[m], cols[p])` across all `M * P` threads with `0` `M * P` DRAM spill (`Acc` accepts any monoid value shape over `F32`, `F64`, wrapping `I32` `+`, and `Bool` `\|\|`). VJP transposes `(M, P) -> (P, M)` (`I32`/`Bool` leaves: **zero**). **yes**. |
| **Random Gather & Scatter-Add** | `buf(i): T` · `mat(i, j): T`<br>`dest.scatterAdd(src) { x => ... }: Buf[C, N]` | Bounds-checked reads inside closures, and their dual, a deterministic indexed sum into `dest` (§5.5). **yes**. |
| **Dense Linear Solve** | `Solver.luSolve(aMat, rhs): Buf[F64, N]` | Solves $A x = b$ for a dense `F64` matrix (§5.6). **yes**. |
| **Krylov Linear Solves** | `Solver.pcg(rhs, x0, tol, maxIters)(operator = ..., precond = ...): Buf[T, N]`<br>`Solver.bicgstab(rhs, x0, tol, maxIters)(operator = ..., precond = ...): Buf[T, N]` | Matrix-free iterative linear solves (§5.6). **yes**. |
| **Implicit Fixed Point** | `Solver.converge(x0, tol, maxIters) { x => ... }: X` | Iterates a step until it converges (§5.6). **yes**. |
| **Decoupled Root IFT** | `Solver.solves(xStar, resTol, maxIters) { x => ... }: X` | Certifies $r(x^*) = 0$ and differentiates via single-tape IFT without taping the primal solver (§5.6). **yes** (`xStar`: **zero**). |
| **Bounded Stage Loop** | `Solver.loop(state0, steps) { (st, k) => ... }: S` | Runs a runtime `for` loop (`0 <= k < steps`) with `1x` codegen and Revolve `@grad` (§5.6). **yes**. |
| **Checkpointed Time Loop** | `Solver.evolve(state0, steps, checkpoints) { s => ... }: S` | Runs a fixed number of time steps with bounded gradient memory (§5.6). **yes**. |
| **Stage Conditional** | `if (cond) branchA else branchB` | Host-dispatched conditional over scalar `cond: Bool` (non-`View` return type); `Tape` records `cond` bit + taken branch's tape, and `bwd` runs only the taken branch's adjoint. **yes**. |

### 5.3 Implicit Equations in `.lam`: `x.solves(resTol) { s => ... }`

`x.solves(resTol)(r)` declares that `x` satisfies `r(x) = 0`. The code that computed `x`, such as a Pegasus iteration, stays ordinary `.lam` code and is not differentiated.

- **Operands:** `x` has 1 to 4 float leaves, all of the same precision `T`: a scalar, or a pure-float tuple, `case class` or `Arr`. The closure returns a residual of the same shape. `resTol: T` is required.
- **Value:** the closure is evaluated once at `x`, and `x` is returned unchanged. Faults from `x`, `resTol` and the residual carry through. If any residual component exceeds `resTol` in magnitude, or `resTol` is negative, the result carries `FAULT_NOCONVERGE`.
- **Choosing `resTol`:** it is an absolute tolerance in the units of the residual, so scale it with the problem (e.g. `totalArea * 1e-4`). Otherwise `F32` rounding can cause false faults on large problems, and small problems can accept bad roots.
- **Gradient:** only the root $x^*$ is taped, never solver steps. `bwd` differentiates the closure at $x^*$, solves $J_s^T \lambda = -\bar{x}^*$, and propagates $\lambda^T J_{\text{cap}}$ into the closure's float captures. The initial `x` and `resTol` receive zero gradient. Higher-order derivatives are exact.
- **Singular systems:** with one unknown, a zero derivative raises `FAULT_DIV_ZERO`. With 2 to 4 unknowns, a zero pivot in the pivoted elimination raises `FAULT_NOCONVERGE`.
- **Gradient checks:** for `lam check -grad` (**G4**), the iteration that produces `x` must converge well below the finite-difference step (`<= 1e-8` in `F64`).

### 5.4 Associative Folds in `.lay`

`xs.fold(zero) { (a, b) => ... }` computes `zero` combined with every element, and returns `zero` when `N == 0`. `xs.sum` is a fold from zero with `+`, for float, integer and additive-struct elements.

- **Accepted combiners:** after helper methods such as `Complex.+` are inlined, each leaf must be one of `a + b`, `a && b`, `a || b`, or a `max`/`min` selection. Anything else, such as `a * b`, is a compile error.
- **`zero` need not be the identity:** it can be any value and is included exactly once, so `xs.fold(1.0) { (a, b) => a + b }` is `1.0 + xs.sum`, up to rounding.
- **Determinism:** the reduction tree has a fixed order, so repeated runs on a backend are bit-identical (**G5**).

### 5.5 Gather & `scatterAdd`

`dest.scatterAdd(src) { x => ... }` returns `dest` plus contributions from each element of `src: Buf[A, M]` or `View[A, M]`.

- **Closure result:** `(I32, C)`, a target index and a contribution, or `Arr[(I32, C), K]` for several targets. `C` has only float leaves.
- **Determinism:** contributions are sorted by target index and then source order before a segmented tree reduction, without atomics (**G5**). When the indices don't change inside a loop, the sorted structure is built once and reused.
- **Gradient:** `scatterAdd` and the gather `buf(i)` are each other's adjoints, giving $O(N + M)$ work.

### 5.6 Solvers

All solvers raise `FAULT_NOCONVERGE` when they fail, and none of the iterative ones tape their iterations.

**`Solver.luSolve(aMat, rhs)`** solves $A x = b$ for `aMat: Buf2D[F64, N, N]` and `rhs: Buf[F64, N]`, using LU with partial pivoting. It is deterministic (**G5**) and faults on a singular pivot. `Tape` keeps the $LU$ factors and $x$, so `bwd` solves $A^T\lambda = \bar{x}$ in $O(N^2)$.

**`Solver.pcg` and `Solver.bicgstab`** take `(rhs, x0, tol, maxIters)(operator = ..., precond = ...)`, where `operator` and `precond` map `Buf[T, N]` to `Buf[T, N]`, `T` is `F32` or `F64`, `tol` is `F64` and `maxIters` is `I32`.
- Use `pcg` for symmetric positive-definite operators and `bicgstab` for nonsymmetric ones.
- `bwd` solves $A^T\lambda = \bar{x}$, then evaluates the operator's parameter VJP once at $(x^*, -\lambda)$. For `bicgstab`, the compiler synthesizes the transposed preconditioner. The preconditioner's own parameters receive zero gradient.
- A failure to converge in either the primal or the adjoint solve faults.

**`Solver.converge(x0, tol, maxIters) { x => (xNext, relRes) }`** repeats the step until its `F64` relative residual satisfies `relRes <= tol`. `Tape` keeps only $x^*$. `bwd` uses the Implicit Function Theorem, solving $(I - J_x^T)\lambda = \bar{x}^*$ with `bicgstab` at a tolerance no looser than `tol`.

**`Solver.solves(xStar, resTol, maxIters) { x => residual(x) }`** decouples arbitrary primal root-finders from stage-level IFT differentiation over any pure-float state `X` (scalars, value `case class`es, `Buf`/`Buf2D`, pure-float container `case class`es, or tuples thereof).
- The primal and `fwd` evaluate `r = residual(xStar)` once, verify the Euclidean L2 norm $\|r\|_2 = \sqrt{\sum_i r_i^2} \le \text{resTol}$ in `F64` (raising `FAULT_NOCONVERGE` if $\|r\|_2 > \text{resTol}$, non-finite, `resTol < 0`, or `maxIters <= 0`), and return `xStar` unchanged.
- `Tape` stores only `xStar` and `residual`'s captured inputs (`dxStar = 0`), so any upstream helper that produced `xStar` (e.g. safeguarded multi-vector Anderson mixing with `I32` counters and history rings) is neither taped nor differentiated.
- `bwd` evaluates `residual`'s forward tape once at `xStar` (caching local intermediates such as `luSolve` factors), solves $J_x(x^*)^T \lambda = -\bar{x}^*$ matrix-free via `Solver.bicgstab` within `maxIters` iterations, and propagates $+\lambda$ into `residual`'s active outer parameters.

**`Solver.loop(state0, steps) { (st, k) => nextSt }`** (also accepting `{ st => nextSt }` and an optional 3rd compile-time `checkpoints` literal) executes a bounded runtime host `for` loop (`k: I32` in `0 .. steps - 1`) over any state `S` (including `I32`/`Bool` fields), emitting `1x` non-unrolled stage code. `steps == 0` returns `state0` (`0` dispatches, `0` faults); `steps < 0` raises `FAULT_OOB`. Under `@grad`, it uses `Solver.evolve`'s Revolve checkpoint replay while preserving exact `k` at every forward and replayed backward step.

**`Solver.evolve(state0, steps, checkpoints) { s => ... }`** applies a step `S => S` a total of `steps: I32` times. `checkpoints` is an integer literal.
- The primal alternates between two buffers and stores no snapshots.
- `fwd` stores `checkpoints` read-only snapshots in `Tape`, so memory doesn't grow with `steps`. `bwd` replays the steps between them in scratch buffers and leaves `Tape` reusable.

---

## 6. Split Precision, Fault Semantics (`G6`), & Partial Evaluation

### 6.1 Verification Gates & Target Precision Semantics

This document and the compiler's diagnostics refer to these verification gates:

| Gate | Requirement |
|---|---|
| **G1** | Generated code records the compiler version and the SHA-256 of its transitive sources (§8.1). |
| **G2** | Every backend matches the 64-bit C99 reference to within `1e-6` relative error by default. |
| **G3** | A test that sets `tol` above `1e-6` must justify it with a non-empty `g3_budget` in `problems.json`. |
| **G4** | `lam check -grad`: gradients match central finite differences of the 64-bit C99 primal, with median relative error `<= 1e-5` and worst case `<= 1e-4`. |
| **G5** | Repeated runs on the same backend give bit-identical results. |
| **G6** | Backends report the same faults on the same test inputs (§6.2). |


| Target | `F32` Execution & Buffer ABI | `F64` Execution & Buffer ABI |
|---|---|---|
| **VM & C99 Oracle (`TargetC`)** | 64-bit IEEE `double` (`double*`, `8` B/slot—prevents oracle input quantization; compiled with `clang -O3 -ffp-contract=off`) | 64-bit IEEE `double` (`double*`, `8` B/slot) |
| **Apple Metal (`TargetMetal`) & `c-emu`** | Native 32-bit IEEE `float` (`device float*` / `float*`, `4` B/slot) | Unboxed 2-limb **`df64` `(float hi, float lo)`** (~48–49 mantissa bits) via `metal::precise::fma` `TwoProd`/`TwoSum` under `MTLMathModeSafe`; crosses buffers as 8-byte IEEE `double` (`device ulong*` / `double*`) |

### 6.2 Value-Carried `fault_bits` & `select` / `&&` / `||` Taint Masking (`G6`)

All four backends (`vm`, `c`, `c-emu`, `metal`) replace traps with a shared non-fatal 32-bit atomic fault mask (`FAULT_DIV_ZERO`, `FAULT_DOMAIN`, `FAULT_NONFINITE`, `FAULT_OOB`, `FAULT_NOCONVERGE`):

- **Safe hardware execution + SSA taint propagation (`0` `W_dyn` cost):** Potentially faulting primitives (`/`, `%`, `sqrt`, `sin`/`cos` range, `arr(i)` / `buf(i)`) execute safely in hardware (e.g. clamped read address for OOB index, dummy divisor `1` for integer divide-by-zero) and attach a `uint32` fault taint to the resulting `SymVal`.
- **Guard-aware MUX masking:**
  - `select(cond, t, f)` propagates **`cond.fault | (cond ? t.fault : f.fault)`**—preserving faults in `cond` while discarding faults from the unselected arm so `select(d == 0.0, 0.0, n / d)` produces `fault_bits == 0`.
  - In per-thread code, `a && b` lowers to `select(a, b, false)` and `a || b` lowers to `select(a, true, b)`, so guard expressions like `select(i >= 0 && i < n, buf(i), 0.0)` and `i >= 0 && arr(i) > 0.0` discard `arr(i)`'s OOB taint whenever `i < 0`, matching short-circuit boolean safety in branchless SIMD registers. (In `.lay` host code, `a && b` and `a || b` short-circuit on the host whenever `b` dispatches a `.lay` GPU stage.)
  - Indexing `arr(idx)` / `buf(idx)` always merges `idx.fault` into the loaded value's taint. Any tainted or non-finite (`NaN`/`Inf`) value reaching a buffer store, reduction, or scatter atomically ORs its mask into `fault_bits`.
- **Input domains (`F32` and `F64`):**
  - `x.sqrt` treats inputs from `-1e-6` up to `0` as rounding error and returns `0`. Anything lower raises `FAULT_DOMAIN`.
  - `x.ln` and `x.rsqrt` require `x > 0`; finite `x <= 0` raises `FAULT_DOMAIN`, and `NaN` or infinite inputs raise `FAULT_NONFINITE`.
  - `y.atan2(x)` accepts all finite `(y, x)` (`(0.0, 0.0) -> 0.0` with `0` faults); `NaN` or infinite inputs raise `FAULT_NONFINITE`.
  - `x.floorI32` and `x.toI32` require the floored/truncated integer to lie in `[-2147483648, 2147483647]`; out-of-range finite inputs clamp safely without UB and raise `FAULT_DOMAIN`, while `NaN` or infinite inputs raise `FAULT_NONFINITE`.
  - `x.sin` and `x.cos` accept $|x| \le 2^{33}$ (about `8.59e9`) radians. Larger finite inputs raise `FAULT_DOMAIN`, and `NaN` or infinite inputs raise `FAULT_NONFINITE`.
- **Reverse-mode arm gating (`0_adj`):** Reverse mode gates unselected `select(cond, t, f)` arms with structural zero `0_adj` (`0` value, `0` fault taint), skipping divisions and SFUs in the untaken arm during `bwd` so `0.0 * (-n / d^2) = NaN` and spurious `FAULT_DIV_ZERO` never occur.

### 6.3 64-Bit Partial Evaluation & Constant-Table Hoisting

Ahead of `W_dyn`, reverse-mode AD, and codegen, `lam` runs 64-bit partial evaluation and `.lay` closure optimization:
- Folds all-`Known` scalar/tuple/`case class` operations in 64-bit float (`0` `W_dyn`, emitting exact 2-limb `(hi, lo)` `df64` constants on Metal) with `KnownFault` tracking (failing compilation only if a `KnownFault` remains live).
- Specializes `Known(Bool)` `select` and `if/else` expressions (IEEE-safe dead-arm elimination).
- Eliminates dead SSA assignments backward from each block's result (including unused fields/elements projected from `case class`es, tuples, `select`, `if/else`, and fused zero-DRAM `View.map` chains), preserving `G6` value-carried fault semantics because discarded values contribute zero `fault_bits`.
- Deduplicates pure lexical scalar subexpressions (`+`, `-`, `*`, `/`, `%`, unary `-`, `sin`, `cos`, `exp`, `sqrt`, `.toF32`, `.toF64`, comparisons, logic, `select`, and immutable `Arr`/`Buf` `.size` & indexing) in exact IEEE operand/sign-bit order.
- Hoists top-level `Known` `Arr` constants (`val Gauss9 = (0 until 9).map { i => gaussPoint(i) }`) into Metal `constant` address space / C99 `static const` arrays (`0` per-thread stack RAM, `0` Swift ABI dummy arguments), and automatically hoists pure stage-invariant (`HostCaps`-only) math out of `.lay` stage closures onto the host (`0` faults at `N == 0`).
- Unrolls `.lam` `(0 until K).foldLeft` loops within a cumulative trip-product (`<= 32`) and expanded AST-op (`<= 512`) budget, keeping larger/nested loops as compact register `for` loops.

---

## 7. Structured Reverse-Mode AD (`@grad`, In-Memory Synthesis, & `grad f` Overrides)

### 7.1 Single `@grad` Annotation, Uniform Float-Only `Cot(T)`, & `Tape` Reuse

Laminate has **one** AD annotation—`@grad` (with optional input-checkpointing mode `@grad(remat)` for value-type functions), valid on source `.lay` `def`s and `kernel def`s whose return type has at least one float leaf—and **never invents mangled top-level function names**. Annotating `@grad def f[Params...](p1: T1, ..., pk: Tk): Out` (or `@grad(remat) def f...`) exposes five structured members under `f`:

| Member | Kind & Signature | Semantics |
|---|---|---|
| `f.Tape` *(or `f.Tape[Params...]`)* | `opaque type` | **Immutable, multi-call reusable** primal residuals needed by `f.bwd` (unboxed into GPU registers for scalar `def`s; holds read-only stage `Buf`s / $LU$ factors / $x^*$ / Revolve anchor snapshots for stage `def`s). |
| `f.Grad` *(or `f.Grad[Params...]`)* | `case class` | Named cotangents `pi: Cot(Ti)` for every float-bearing parameter of `f` in declaration order (**parameters with zero float leaves—`I32`, `Bool`, `Buf[I32, N]`, integer-only structs—are omitted**). |
| `f.fwd` | `def fwd[Params...](p1: T1, ..., pk: Tk): (Out, f.Tape[Params...])` | Runs the forward pass once, returning `(primalOut, tape)`. |
| `f.bwd` | `def bwd[Params...](tape: f.Tape[Params...], dOut: Cot(Out)): f.Grad[Params...]` | Runs the reverse sweep from read-only `tape` and seed cotangent `dOut` (may be called multiple times on the same `tape`). |
| `f.vjp` | `def vjp[Params...](p1: T1, ..., pk: Tk)(dOut: Cot(Out)): f.Grad[Params...]` | Curried one-shot VJP, defined as `{ val (_, t) = fwd(p1, ..., pk); bwd(t, dOut) }`. |

- **One uniform float-only cotangent rule `Cot(T)` (zero placeholder slots, zero invented top-level names):**
  - `F32` $\rightarrow$ `F32`; `F64` $\rightarrow$ `F64`; `T: Float` $\rightarrow$ `T`; `I32`, `Bool` $\rightarrow$ omitted (`0` float leaves).
  - **Float-only boundary tuples:** Tuples `(T1, ..., Tk)` appearing in `@grad` or custom `grad` parameter and return types must have float-bearing elements in **every** slot, mapping to `(Cot(T1), ..., Cot(Tk))` with unchanged arity and `._1`..`._k` indices. Mixing float and zero-float (`I32`/`Bool`) elements in a boundary tuple is a compile error directing the author to declare a named `case class` (local tuples inside function bodies may mix types freely).
  - Value `case class` (`PanelGeom`, `FacePair`) or container `case class` (`VOFState[C]`, `AMRMesh[C, F]`):
    - Zero float leaves (`CellBox` of integers, `AMRMesh` if integer-only) $\rightarrow$ omitted from `Grad`.
    - Pure-float leaves where every field satisfies `Cot(Fi) == Fi` (`Vec3[F32]`, `PanelGeom`, `VOFState[C]`) $\rightarrow$ the `case class` type itself.
    - Mixed float and non-float fields (`FacePair(left: I32, right: I32, area: F32, normal: Vec3[F32])` or a mixed float/int container) $\rightarrow$ Pass 0 canonically synthesizes a nested member type **`StructName.Cot`** once per struct declaration (e.g. `FacePair.Cot` with fields `(area: F32, normal: Vec3[F32])`), stripping non-float fields without inventing top-level identifiers.
  - `Arr[T, K]` / `Buf[T, N]` / `Buf2D[T, M, N]` $\rightarrow$ `Arr[Cot(T), K]` / `Buf[Cot(T), N]` / `Buf2D[Cot(T), M, N]` (omitted if `T` has zero float leaves).
- **Synthesized cotangent algebra on scalar `f.Grad`:** When `f` is a scalar/register `.lay` `def` (no `Buf` / `Buf2D` fields in `f.Grad`), the compiler synthesizes `+`, `def *(s: ScalarFloat): Grad`, and `def dot(dP1: T1, ...): ScalarFloat` on `f.Grad`:
  - **`ScalarFloat` precision rule:** With at most one `[T: Float]` allowed on `@grad`, if all float leaves of `f.Grad` use `T`, `ScalarFloat` is `T`; for concrete signatures, `ScalarFloat` is `F64` whenever any `F64` leaf is present (widening `F32` leaf products via `.toF64` before summing) and `F32` when all float leaves are `F32` (if a generic `[T: Float]` `@grad` function mixes `T` with concrete `F32`/`F64`, `+` is synthesized and `*`/`dot` are omitted).
  - `dot` accepts primal-typed tangent values `(dP1: T1, ...)` for `f`'s differentiable parameters (ignoring any non-float fields on mixed structs like `FacePair` so `Dual2[FacePair]` tangents pass directly).
- **`kernel` inheritance & higher-order AD:** When `@grad` annotates a `kernel def`, `fwd`, `bwd`, and `vjp` are all exposed as kernel entrypoints (compiling the `fwd` and `bwd` Metal pipelines once while supporting both one-shot `f.vjp` and IPOPT tape-caching `f.fwd` + `f.bwd`). Higher-order derivatives are written by calling `g.vjp(...)` or `g.fwd`/`g.bwd` inside another `@grad def` / `@grad kernel def` (`@grad` annotates source `def` declarations, not generated projections).
- **Input-checkpointing `@grad(remat)` on value-type functions:** Annotating `@grad(remat) def f(p1: T1, ..., pk: Tk): Out` (or `@grad(remat) kernel def ...`, where all parameter and return types are value types and `f` does not launch `.lay` buffer stages or carry a manual `grad f` override block) synthesizes `f.Tape` holding **only the primal inputs** `(p1, ..., pk)` (`Unit` when `k == 0`). `f.fwd` evaluates `f` once to produce `(f(p1, ..., pk), tape)`, and `f.bwd` unpacks `(p1, ..., pk)` from `tape` and runs the synthesized local VJP of `f`'s body at `dOut`. Both direct `f.fwd`/`f.bwd` callers and transitive calls to `f(...)` inside outer `@grad` functions or stage closures (`tabulate2d`, `map`, `reduce2d`) record `f`'s compact input `Tape` instead of inlining all-branch intermediate residuals (e.g. an asymmetric `if (far) dipole else heavyNearField` panel kernel), and `lam grad` dumps the compact input `Tape` and rematerialized `bwd` under `@synthesized`.

### 7.2 In-Memory Compile-Time Synthesis, `@synthesized` Inspection Dumps, & Custom `grad` Overrides

Because `@grad` allows at most one `[T: Float]` (plus symbolic dimensions `[M, N]`), `f.Tape` (opaque), `f.Grad`, any nested `StructName.Cot`, and the signatures of `f.fwd`, `f.bwd`, and `f.vjp` are **completely determined from `@grad def f`'s `.lay` header in Pass 0**:

1. **In-memory synthesis & deterministic transitive caching (zero checked-in sidecar files):**
   - `lam check`, `lam compile`, and `lam stats` register Pass-0 `@grad` signatures, typecheck all `.lay` bodies, and synthesize `@grad` implementations in memory in bottom-up call-DAG order (deduplicating shared specialized `.lam` helper adjoints internally under reserved `__`-prefixed symbols that cannot collide with user identifiers). The compiler may cache synthesized AD artifacts keyed by `(compiler_version, normalized_ast_sha256)`, where `normalized_ast_sha256` hashes the **entire transitive dependency closure** across imported `.lam` and `.lay` packages (all transitively called functions/methods, `case class` layouts, top-level `val` constants, and every applicable custom `grad` override block). No `.grad.lay` file needs to exist on disk.
   - Calling `h.fwd`, `h.bwd`, or `h.vjp` (or referencing `h.Tape` / `h.Grad`) in user `.lay` code **requires `@grad` on `h`**. Unannotated `.lay` helpers called transitively inside an `@grad` function are differentiated privately inside the compiler's AD pass (including unannotated helpers imported from other packages), so typechecking `foo.lay` never depends on function bodies.
2. **Inspection-only `lam grad foo.lay` dumps (paste-safe):**
   - Running `lam grad path/to/foo.lay` prints the compiler-synthesized adjoints to stdout (or `-out <path>` for CI golden-diff tests on validated physics modules) headed by **`@synthesized grad <fn> { ... }`** (with `__`-prefixed internal `.lam` helper adjoints). Because the `.lay` source parser explicitly rejects `@synthesized` and `__` identifiers, pasting a `lam grad` dump into `foo.lay` cannot silently freeze a stale snapshot as an override.
3. **Hand-written custom adjoints (`grad f { ... }` on same-file `.lay` `@grad` declarations):**
   - Numerically delicate closed-form functions or custom `.lay` stages may supply a hand-written `grad f[Params...] { ... }` block in `foo.lay` for an `@grad def f` or `@grad kernel def f` declared in the **same `foo.lay` file** (overriding an imported function or targeting an untyped `.lam` function directly is disallowed):
     - **Deliberate `.lam` stratification boundary:** Because `.lam` declarations carry no custom `grad` blocks, implicit algebraic equations ($1 \le K \le 4$ float unknowns) in `.lam` obtain $O(1)$-register IFT adjoints via `x.solves(resTol) { ... }` (§5.3), other bounded `.lam` iterations (such as adaptive series) differentiate through their steps, and closed-form functions needing a hand-written adjoint must be declared as `@grad def` + `grad f` in `.lay` (which `.lam`-to-`.lam` callers do not route through).
     - **Exact signature coverage (zero silent fallback):** `grad f`'s `TypeParams`, `Tape`, `Grad`, `fwd`, and `bwd` (with `vjp` synthesized as `bwd ∘ fwd` if omitted) must match `@grad def f`'s Pass-0 `.lay` header 1-for-1, so every direct (`f.fwd`/`f.bwd`/`f.vjp`) and transitive (`f(...)` inside an outer `@grad` caller) use of `f` invokes `grad f` with no uncovered call sites.
     - **`lam check -grad` verification:** `lam check -grad` finite-difference checks custom `grad f` blocks both via any calling `@grad kernel def` fixtures and directly on `f`—checking **both `F32` and `F64`** instantiations when `f` declares `[T: Float]`, using named `problems.json` fixtures for `f` when provided and deterministic seeded value inputs otherwise (**G4**).

```scala
// froude.lam — standalone untyped value shapes & panel math (zero .lay dependency)
package hydro.froude

import stdlib.vec3.*

case class Dual2(v, d0, d1)
case class PanelGeom(p0, p1, p2, p3, center, normal, area, diag)

def quadSd(pt, geom, active) = { ... }
```

```scala
// froude.lay — refines PanelGeom layout, marks @grad on quad1Img, and uses shared-tape Dual2 assembly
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

```scala
// Inspection-only output of `lam grad froude.lay` (`@synthesized` is rejected if pasted into `.lay` source)
package hydro.froude

import stdlib.vec3.*

@synthesized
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
}
```

---

## 8. Host ABI, Typed Swift Codegen, CLI & Cost Ledgers

### 8.1 C99, Metal, Swift (`-target swift`), & Web (`-target web`) Entrypoint Mapping

- **`@render(...)` kernel metadata:** Top-level `kernel def` declarations in `.lay` may carry `@render(width = <path>, height = <path>, format = RGB32F | RGBA32F, jitter = (<path>, <path>)?, outputLinear = <path>?, toneMap = None | AcesNarkowicz(exposure = <lit>)?)` (combinable with `@grad` in either order). The compiler verifies that:
  1. The kernel returns `Buf[E, N]` where `N` is a symbolic dimension parameter of the kernel and `E` consists solely of 3 (`RGB32F`) or 4 (`RGBA32F`) `F32` leaves.
  2. Every dotted `<path>` resolves from a kernel parameter through `case class` fields to the required leaf type: `width` and `height` as `I32`, `jitter` components as `F32`, and `outputLinear` as `Bool`.
  3. `AcesNarkowicz` exposure is strictly positive.
  `@render` does not alter kernel codegen; it is emitted into `manifest.json` by `-target web` for zero-copy GPU viewport presentation.

- **CLI entrypoint names:** Flags (`-entry`, `lam check`, `lam stats`) identify kernels directly as `<fn>` (`kochinRw`) or `<fn>.fwd` / `<fn>.bwd` / `<fn>.vjp` (`kochinRw.vjp`).
- **Injective C99 & Metal symbols (via reserved `__`):**
  - Dots in multi-segment package names (`package hydro.kochin`) join with `__` (`<mangled_pkg> = hydro__kochin`) so `a.b` + `c` (`lam_a__b__c`) and `a_b` + `c` (`lam_a_b__c`) never collide:
    - Primal: `lam_<mangled_pkg>__<fn>`
    - `@grad` kernels: `lam_<mangled_pkg>__<fn>__fwd`, `lam_<mangled_pkg>__<fn>__bwd`, `lam_<mangled_pkg>__<fn>__vjp` (with host C struct `lam_<mangled_pkg>__<fn>__Tape` + `lam_<mangled_pkg>__<fn>__tape_free` and `lam_<mangled_pkg>__<fn>__Grad`).
  - Runtime symbolic dimensions `[M, P]` pass one `int32_t` parameter per symbol (`>= 0`; negative values set `FAULT_OOB` and return immediately) in declaration order alongside typed buffer pointers (`double*` for both `F32` and `F64` in C99, where `F32` runs in 64-bit (§6.1); `float*` for `F32` in Metal; plus `int32_t*` / `uint8_t*` / `@frozen`-layout `struct*`, with mixed-struct cotangents mangled as `lam_<mangled_pkg>__<Struct>__Cot`) and `uint32_t* fault_bits` (`device atomic_uint*` on Metal).
- **Provenance headers (`G1`) & Swift bindings (`lam compile -target swift`):**
  - Generated C99, Metal, and Swift outputs record **both** the `lam` compiler version/commit identifier and the SHA-256 of the transitive `.lam`/`.lay` source closure (**G1**), ensuring compiler upgrades that affect in-memory `@grad` synthesis always surface in generated provenance headers.
  - Emits a shared `LaminateRuntime.swift` support file (`LaminateFault`, `LaminateRuntimeError`, `LaminateBuf2D`, `Stencil6`, `LaminateArr1..16`, so multiple generated `*Kernels.swift` files can share one Swift target) alongside `<ModuleKernels>.swift` containing `@frozen public struct` definitions for value shapes, nested `StructName.Cot` shapes (`FacePair.Cot`), and `Grad` structs.
  - Structs declared in the compiled package are top-level Swift types. Structs imported from other packages nest inside the module struct (`GeometryKernels.Complex`), so two generated modules that import the same struct can share one Swift target.
  - Exposes each `kernel def` as a callable Swift struct property (`<PascalName>Kernel` with `callAsFunction`, plus a non-shadowing `typealias <PascalName>` when distinct from struct/Swift names) on the module runner so Swift mirrors `.lay` syntax without string-mangled method names:
    - Primal: `try kernels.kochinRw(weights: w, modes: m, panels: p)` (plus `encode(into: commandBuffer, ...)` and zero-copy `encodeBuffers(into: commandBuffer, ...)` returning `PendingResult` with `outputBuffers` for multi-kernel GPU batching).
    - One-shot VJP: `try kernels.kochinRw.vjp(weights: w, modes: m, panels: p, dOut: 1.0)` $\rightarrow$ `KochinKernels.KochinRw.Grad` (`dOut` is reserved on `@grad kernel def` parameters so flattening `.vjp`'s second parameter clause never collides).
    - Split IPOPT tape caching: `let (rw, tape) = try kernels.kochinRw.fwd(...)` and `let grad = try kernels.kochinRw.bwd(tape, dOut: 1.0)`.

### 8.2 Static (`L_static`), Dynamic (`W_dyn`), & `.lay` Stage Cost Ledgers

`lam stats` reports identifier-length-invariant AST complexity alongside dynamic per-thread and buffer-stage hardware ledgers:

- **`L_static`:**
  - `0.00`: comments, `package`, `import`, type annotations (`: TypeExpr`, `[M, N]`, `[T: Float]`, `type` aliases), `@grad`, `@grad(remat)`.
  - `0.05` (`L_plumbing`): variable/parameter/dimension-witness reads, `val` bindings (`0.05` per bound identifier), tuple pack/destructure/index (`._1`), `case class` field reads, constructor/copy/call named-argument slots (`0.05` per slot), and lambda parameters (`0.05` per parameter). `case class` and top-level `val` declarations pay `0.15` framing (+ initializer AST cost).
  - `1.00`: literals, top-level constant reads (`Gauss9`), user function/method calls, `+ - *` unary `-`, `.toF32 .toF64 .floorI32 .toI32`, comparisons, `! && ||`, `select`, `selectPrec`, `0 until n`, `.size .rows .cols`, indexing `a(i)`, `updated`, `rotate`, `slice`, `.view`, `.toBuf`, `.toBufs` / `View.toBufs`, `.unzipToBuf`, `zip` / `View.zip`, `shift3d`, `stencil6`.
  - `1.50`: higher-order combinators & control (`map` / `View.map`, `foldLeft`, `scan`, `solves`, `if/else`, `tabulate2d`, `fold`, `sum`, `reduce2d`, `scatterAdd`, `Solver.*`).
  - `3.00`: `/`, `%`, `sqrt`, `rsqrt`, `exp`, `ln`, `sin`, `cos`, `atan2`.
  - Framing: `+2.00` per `def` (function or `extension` method), `+1.00` per `kernel def`.
- **`W_dyn` (`.lam` / per-thread closure body):** Counts exact executed `F32` ALU (`1.0`), random-access gather (`1.5`), `F32` SFU (`4.0`), `F64` ALU (`6.0`), and `F64` SFU (`28.0`) ops (`max(armA, armB)` across per-thread `if/else`; for `x.solves(resTol)(r)`, `W_dyn(x)` plus `1` residual evaluation of `r(x)` and $K$ threshold comparisons; `0` for compiler-synthesized `fault_bits` tainting and `Known`-folded constants).
- **`.lay` Stage Ledger:** Reports GPU dispatch count (`min..max` plus host branch count when stage `if/else` conditionals are present), exact DRAM bytes read and written across materialized `Buf` / `Buf2D` allocations (`View` chains guaranteed `0` DRAM bytes), and peak intermediate + `Tape` / Revolve-ring buffer RAM.
- **Static Performance Hints (`PERF_*`):** `lam stats` and `lam check` run a static performance lint pass (`0` output when clean; pass `-strict-perf` to `lam check` to fail CI on any warning, or `-no-perf-hints` to silence):
  - `PERF_EAGER_SELECT`: heavy per-thread `select(cond, onTrue, onFalse)` arm (including exclusive single-use `val` bindings) with `>= 12.0` estimated `W_dyn`, `>= 1` SFU op (`sin`/`cos`/`exp`/`sqrt`), `>= 2` divisions, or a buffer gather `buf(i)`—highlighting thread-uniform `HostCaps` conditions where `if/else` skips untaken work with zero warp divergence.
  - `PERF_AFFINE_GATHER`: closure over `0 until N` (or `zip` with `0 until N`) manually gathering `buf(idx)` or `buf(idx ± offset)` from a same-dimension 1D `Buf[_, N]` instead of `buf.view` or `buf.view.shift3d(dims, delta, Halo.*)` (noting the extra `@grad` `scatterAdd` adjoint penalty).
  - `PERF_LOOP_INVARIANT_STAGE`: `.lay` stage inside `Solver.converge` or `Solver.evolve` with zero dependency on loop state slots.
  - `PERF_UNUSED_STAGE`: `.lay` stage or solver output discarded without contributing to the kernel's return value.
  - `PERF_F32_SUB_ULP_TOL`: positive residual/convergence comparison tolerance `0 < lit < 1e-7` (below `F32` machine epsilon `~1.19e-7`) specialized to `F32`.
  - `PERF_UNFUSED_SIBLING_STAGES`: two or more independent 1D `.toBuf`/`map` stages over the same dimension `N` reading overlapping physical buffers instead of fusing into `.unzipToBuf`.

### 8.3 Threads in Generated C99

Generated C99 kernels can split large `.lay` stages across CPU cores:

| Platform | How to enable threads | Default thread count |
|---|---|---|
| macOS | On by default, with no extra compiler flags | Performance cores |
| Linux and other POSIX | Compile with `-fopenmp` | OpenMP's maximum |
| Linux and other POSIX | Compile with `-pthread -DLAM_USE_PTHREADS` | Online processors |

Without those flags, code on Linux runs on a single thread. Set the `LAM_THREADS` environment variable to choose the thread count, up to 64; `LAM_THREADS=1` runs sequentially. The value is read once per process.

---

## 9. Standard Library

These packages are bundled into `lam`. Import a package to use its types and methods; even basics such as `.sq` need `import stdlib.math.*`.

| Package | Provides |
|---|---|
| `stdlib.math` | On numbers: `x.sq`. On floats: `x.max(y)`, `x.min(y)`, `x.nonZero` (replaces `0.0` with `1.0` to make a safe divisor), and `x.eps` (`1.1920929e-7` in `F32`, `2.220446049250313e-16` in `F64`). |
| `stdlib.complex` | `Complex(re, im)` with `+`, `-`, `*`, `/ s` (reciprocal scalar division), unary `-`, `normSq`, `cross(o)`, and `rotateCwBy(cs)`, which rotates clockwise by the unit phasor `cs`. On floats: `theta.cis`, which is `Complex(theta.cos, theta.sin)`. |
| `stdlib.vec3` | `Vec3(x, y, z)` with `+`, `-`, `* s`, `/ s` (reciprocal scalar division), `scale(s)`, unary `-`, `dot(o)`, `cross(o)`, and `normSq`. |
| `stdlib.pegasus` | `PegasusBracket(a, fa, b, fb, steps)`, the state of a bracketed root search, with `nextCandidate` and `updateAt(xNew, fNew)`. Certify the result with `x.solves` (§5.3). |
| `stdlib.linalg` | Fixed-size per-thread register linear solvers over `Arr`: `ldltSolve(mat, rhs, eps)` ($LDL^T$ solver for symmetric / SPD $K \times K$ `Arr[Arr[T, K], K]` systems with safe pivot floor `eps`), `luSolve(mat, rhs, eps)` (partial-pivoted Gaussian / $LU$ solver for general $K \times K$ systems), flat row-major `Arr[T, K*K]` wrappers `ldltSolveFlat(flatMat, rhs, eps)` and `luSolveFlat(flatMat, rhs, eps)`, plus `unflattenMat(flatMat, rhs)` and `matVec(mat, x)`. All operations support reverse-mode `@grad` in `F32` and `F64`. |

---

## 10. Test Fixtures (`problems.json`)

`lam check` and `lam stats` read test cases from a JSON array with one entry per kernel:

```json
[
  {
    "id": "totalEnergy",
    "tests": [
      { "in": [[{ "stretch": 1.0, "stiffness": 2.0 }]], "out": 1.0 }
    ]
  }
]
```

**Problem fields**

| Field | Meaning |
|---|---|
| `id` | Kernel name (required). |
| `tests` | List of test cases (required). |
| `tol` | Comparison tolerance, `1e-6` by default. |
| `g3_budget` | Justification, required when `tol` exceeds `1e-6` (**G3**). |
| `max_dispatches` | Optional maximum allowed dynamic dispatches per call across evaluated test cases (`> 0`); `lam check` fails if exceeded. |
| `max_w_dyn` | Optional maximum allowed dynamic `W_dyn` per primary work item (`> 0`); `lam check` fails if exceeded. |
| `grad_active` | One Boolean per input, choosing which inputs `-grad` checks. All are checked by default. |
| `grad_skip`, `grad_skip_reason` | Skip gradient checks for this kernel, and why. |
| `title`, `description` | Optional notes. |

**Test fields**

| Field | Meaning |
|---|---|
| `in` | Inputs, in parameter order. |
| `out` | Expected result. |
| `fault` | Expected fault instead of `out`, e.g. `"FAULT_OOB"`. Join several with `\|`. |
| `grad_skip`, `grad_skip_reason` | Skip gradient checks for this test, and why. |

**Values**

| Type | JSON |
|---|---|
| `F32`, `F64` | A number, or `"NaN"`, `"Inf"` or `"-Inf"` |
| `I32` | A whole number |
| `Bool` | `true` or `false` |
| `case class` | An object with every field by name, or `{"tuple": [...]}` in field order |
| Tuple | `{"tuple": [a, b, ...]}` |
| `Arr`, `Buf` | An array |
| `Buf2D` | One flat array in row-major order |

Two-element tuples and two-field structs can also be written `{"pair": [a, b]}`. Dimensions are inferred from array lengths; for a `Buf2D[T, M, N]`, another input must determine `M` or `N`. Empty arrays aren't supported, so `N == 0` can't be tested this way.
