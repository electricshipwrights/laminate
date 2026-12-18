# Laminate Value Smalltalk Specification (`.lam` & `.lay`)

> **Superseded (2026-12-15):** Replaced by the Scala-lite `.lam` and typed `.lay` specification in **[`docs/language.md`](language.md)** and updated **[`docs/roadmap.md`](roadmap.md)**.

Status: historical v2 draft, 2026-12-13. Companion to [`docs/roadmap.md`](roadmap.md).

Laminate replaces its v1 concatenative stack surface with **Value Smalltalk**: declarative top-level definitions (`module`, `import`, `shape`, module methods, `Type >>` instance methods, and typed `kernel` entrypoints) paired with Smalltalk message and block syntax inside method bodies over **pure, statically-unboxed `SymVal` values**. Every construct lowers at compile time to flat scalar SSA registers, lazy pull-arrays (`.lam`), or fused GPU/SIMD buffer stages (`.lay`), with **zero heap objects, zero runtime dynamic dispatch, and 100% source-to-source reverse-mode differentiability (`lam grad`)**.

---

## 0. Rollout Boundary: Phase 1 Step 1 vs. Steps 2–6

So that Phase 1 Step 1 is a pure frontend + ANF `lam grad` swap over v1's execution and codegen model, Value Smalltalk lands across Phase 1 as follows:

- **Phase 1 Step 1 (Frontend & ANF `lam grad` Cutover Over `f32`/`i32`/`bool`, Literal-Specialized C99/Metal Codegen):**
  - Full Value Smalltalk lexer, parser, pretty-printer, `module Name`, `import '...' [as Name]`, `shape Name { ... }`, top-level constants, module-level helper plies, `Type >> selector` instance plies, and fully typed `kernel` entrypoints (`kernel rotatePoints: Complex[N] pts by: f32 phi -> Complex[N] [ ... ]`).
  - **Compile-time dimension specialization in Steps 1–4 (no `problems.json` dependency for `compile`/`grad`, no C2 codegen churn in Step 1):**
    - Local `.lam` arrays (`9 iota`, `f32[9]`) always have compile-time integer literal lengths.
    - Top-level `.lam` `kernel` signatures may declare literal (`Complex[4]`) or symbolic (`Complex[N]`, `Complex[]`) array dimensions. `lam grad` differentiates `.lam` source polymorphically without needing concrete lengths; `lam compile` specializes symbolic dimensions at compile time via `-dims N=1024` (requiring no `problems.json`); and `lam check` specializes dimensions per test fixture—keeping C99/Metal codegen identical to v1 so the Step 1 "`W_dyn` unchanged" gate tests only the frontend cutover.
  - All `.lam` primitives in §4.1 (except `f64`/`f32` precision casts), including `.lam` `shift3d:by:` and `lam pipeline -schedule "stageA:=1,stageB:=4"` (using `=` between a selector and its repeat count so keyword colons never collide) for `examples/stencil3d` until Step 5.
  - ANF `lam grad` with `<ModuleName>`-prefixed nominal cotangent and tape `shape`s, `ZeroCot` zero-byte inactive markers (§5), shell-safe `-word` CLI targets, idempotent `-write` regeneration, and identifier-length-invariant `L_static` (§6, re-baselined from v1).
  - Explicit detection of v1 concatenative source (`: name ... ;`, `@entry`, `#` line comments), emitting a clear `"v1 concatenative syntax detected; Laminate v2 expects Value Smalltalk"` diagnostic.
- **Phase 1 Steps 2–6 & Phases 2–3:**
  - **Step 2:** `f64` / `f32` unary casts, `[1e-28, 1e35]` float literal exponent guard, 64-bit C/VM oracle, `c-emu`, and Metal `df64`.
  - **Step 3:** 64-bit partial evaluation (`Known` / `KnownFault`), constant-table hoisting to Metal `constant` / C99 `static const`, budgeted fold unrolling, and `0_adj` pruning.
  - **Step 4:** Value-carried `fault_bits` ABI and `lam check -grad`.
  - **Step 5 & Phases 2–3:** `.lay` runtime `T[N]` `Buffer` language (**C2**, §4.2), passing runtime `int32_t` symbolic dimension parameters across multi-buffer `kernel`s, moving `shift3d:by:halo:` and top-level buffer `kernel`s to `.lay`, retiring `lam pipeline -schedule`, and migrating `laminate-physics`.
  - **Step 6:** `lam compile -target swift` generating `@frozen public struct` `shape`s, labeled Swift methods, and command-buffer batching.

---

## 1. Lexical & Top-Level File Structure

### 1.1 Identifiers, Contextual Keywords, Comments & Literals

- **Identifiers & contextual vs. reserved words:**
  - Identifiers match `[A-Za-z][A-Za-z0-9_]*`. Lowercase-initial identifiers name temporaries, parameters, slots, and selectors; uppercase-initial identifiers name built-in types, `shape`s, module names/aliases, and top-level constants.
  - **Contextual top-level keywords:** `module`, `import`, `as`, `shape`, and `kernel` are contextual keywords recognized only at top-level declaration headers—identifiers such as `shape`, `kernel`, `module`, and `as` remain completely legal variable, parameter, slot, and selector names inside `shape` blocks and method bodies.
  - **Reserved words inside bodies/types:** Only `self`, `true`, `false`, `ZeroCot`, `f32`, `f64`, `i32`, and `bool` cannot be bound as variable, parameter, or slot names (`f32` and `f64` remain valid unary precision-cast selectors in expressions). User `shape` names ending in `_[0-9]+(Grad|Tape)` are reserved for `lam grad` (§5).
- **Comments:** Smalltalk double-quoted comments `"..."` (may span lines; no nested quotes). A `#` not followed by a valid symbol identifier (`#periodic`, `#zero`) is rejected with a hint pointing to `"..."` comments.
- **Number literals & signed-literal lexing:**
  - `Int` (`i32`): decimal integers (`0`, `42`, `-1`) with no decimal point and no exponent.
  - `Float`: decimal numbers containing a fractional `.` immediately followed by $\ge 1$ digit (`0.0`, `-0.1`), an exponent `e`/`E` *with or without* a fractional point (`1.0e-8`, `1e-8`, `1e8`—unlike Pharo, `1e8` is always a `Float`), or both. Leading-dot `.5` is invalid, and `1.` is never a `Float` literal—it lexes as the `Int` literal `1` followed by the `.` statement/tuple separator (so `x := 1.` and `{ 1. 2 }` lex cleanly as `Int`s). In Step 2+, nonzero `Float` literals outside `[1e-28, 1e35]` are rejected at compile time to protect Metal `df64`'s `lo` limb.
  - **Binary `-` vs. negative literal:** `-` (or `+`) starts a signed number literal *only* when immediately followed by a digit **and** the preceding token cannot end an expression (start of body, or immediately after `(`, `[`, `{`, `.`, `|`, `:=`, a binary operator, or a keyword `kw:`). After an identifier, literal, `self`, `)`, `]`, or `}`, `-1` lexes as binary `-` followed by `1`, so `i -1` and `x -0.1` always parse as `i - 1` and `x - 0.1`. Because a negative literal is a single primary token, `-2 sq` parses as `(-2) sq` (`4`).
  - **Polymorphic float literal lifetime (Step 2+):** A `Float` literal starts as an untyped 64-bit constant and **retains its precision polymorphism across `:=` local bindings, tuple/`shape` slots, and top-level capitalized constants (`Gauss9`)**. Each leaf arithmetic use specializes the constant to its peer operand's precision (`c := 0.1. (x * c) + (y f64 * c)` uses `f32` `0.1` on the left and 2-limb `df64` `0.1` on the right). An unconstrained constant reaching a `kernel` output specializes to the `kernel`'s declared `-> TypeExpr`.
- **`Bool` & `ZeroCot` literals:** `true`, `false`, and `ZeroCot` (the 0-byte unit cotangent value; see §5).
- **Strings & enum symbols:** Single-quoted strings `'../stdlib/vec3.lam'` appear only in top-level `import` declarations; symbols (`#periodic`, `#zero`) appear only as compile-time mode flags.

### 1.2 Modules, Paired `.lam`/`.lay` Halves, & Top-Level Declarations

Every `.lam` or `.lay` file belongs to a named module `<ModuleName>`:
- **Module name (`module Name`) & paired `.lam` + `.lay` halves:**
  - A file may begin with `module UpperIdent` (e.g., `module Complex`, `module Rankine`). When omitted, `<ModuleName>` defaults to the PascalCased file stem (`complex.lam` $\rightarrow$ `Complex`, `heat_3d.lam` $\rightarrow$ `Heat3d`; in-memory snippets without a path default to `Main`).
  - **Same-directory `foo.lam` + `foo.lay` = one module `Foo`:** When a `.lay` file imports a sibling `.lam` file in the **same directory** that resolves to the **same `<ModuleName>`** (such as `rankine.lay` importing `'rankine.lam'`, both resolving to `Rankine`; `as Alias` is disallowed on a same-module sibling import), the two files are treated as **two stratified halves of a single module `Foo`** rather than a name collision. Module-method/kernel selectors, `shape`s, and constants must be unique across the combined pair: `foo.lay` calls both its own `.lay` stage module plies and `foo.lam`'s host-scalar `.lam` module plies uniformly as `Foo selector` (while `foo.lam` cannot import `.lay` files or reference `.lay` stage plies, preserving strict stratification; importing `'foo.lay'` from another `.lay` file exposes the combined module `Foo`, whereas importing `'foo.lam'` from a `.lam` file exposes only the `.lam` half).
  - **Unrelated stem collisions (`a/util.lam` vs. `b/util.lam`):** Outside a same-directory `.lam` + `.lay` pair, any two files anywhere in the transitive import closure that resolve to the same `<ModuleName>` are rejected with a diagnostic naming both file paths and instructing the author to add an explicit `module DistinctName` header.
- **Global capitalized table & companion pairing:** Built-in type names (`Value`, `Number`, `Float`, `Int`, `Bool`, `ZeroCot`, `Tuple`, `Array`, and `.lay`'s `Buffer`), declared `shape`s, module names/aliases in scope, and top-level constants share **one flat capitalized identifier table** across the transitive import closure. Collisions are compile errors, **with one intentional companion rule**: a module `<ModuleName>` (or its `import ... as Alias`) may share its capitalized name with a `shape <ModuleName>` declared in *that same module* (`module Complex` + `shape Complex { ... }`), allowing `Complex` to serve as both the `shape` (`Complex[N]`, `Complex re: r im: i`, `Complex fromTuple: t`) and the qualifier for that module's module-level methods (`Complex zero`, `Complex fromPolarR: r theta: th`).
  - **One factory-bearing companion `shape` per module:** Because a module has one `<ModuleName>`, it can provide `ShapeName selector` factory methods for at most one `shape` (the companion `shape <ModuleName>`). Standard library convention places each `shape` that needs static factory helpers in its own module (`complex.lam`, `vec3.lam`, `mat3.lam`), while auxiliary data `shape`s without static factories may share any module freely.

After the optional `module UpperIdent` header, a file contains six `LL(1)`-disjoint top-level forms:

1. **Module imports (`import 'path' [as Alias]`):**
   ```smalltalk
   import '../stdlib/complex.lam'
   import '../stdlib/geometry.lam' as Geom
   ```
   Resolved relative to the importing file with diamond deduplication, cycle rejection, and dead-definition tree-shaking:
   - **Transitive types & instance methods:** Importing `'a.lam'` brings `shape`s, top-level constants, and `Type >>` instance methods from `'a.lam'` (and its transitive imports) into scope. Across the entire transitive import closure, `(Type, selector)` for `Type >>` instance methods must be globally unique (duplicate `Complex >> foo` definitions in two transitively imported files are a compile error).
   - **Direct, always-qualified module methods (one spelling everywhere):** Module-level methods are **always** invoked via their module qualifier—both **inside** their defining file and in every file that directly imports it (`Complex zero` inside `complex.lam` and `Complex zero` in importers of `'complex.lam'`; or `Geom gaussPoint: i` when aliased via `as Geom`). Module methods are never dumped unqualified into importers, and any overlap between a companion module's method selectors and its `shape`'s synthesized constructors (`re:im:`, `fromTuple:`) is a compile error.
2. **Typed zero-cost nominal value shapes (`shape`):**
   ```smalltalk
   shape Complex {
       Float re.
       Float im
   }

   shape Vec3 {
       Float x.
       Float y.
       Float z
   }

   shape Panel {
       Vec3 p0.
       Vec3 p1.
       Vec3 p2.
       Vec3 p3
   }

   shape PegasusBracket {
       Float a.
       Float fa.
       Float b.
       Float fb.
       i32 steps
   }

   "Parameterized .lay container shapes declare symbolic buffer dimensions in [C, F]:"
   shape AMRMesh[C, F] {
       CellBox[C] cells.
       FacePair[F] faces
   }

   shape VOFState[C] {
       f32[C] u.
       f32[C] v.
       f32[C] w.
       f64[C] p.
       f32[C] alpha
   }
   ```
   - Every slot specifies an explicit `SlotTypeExpr` and lowercase slot name (`SlotDecl := SlotTypeExpr LowerIdent`, separated by `.` with an optional trailing `.`), fixing buffer and struct layouts **100% statically at the `shape` declaration**. Concrete integer and boolean slot/parameter types are spelled `i32` and `bool` (writing receiver class names `Int`, `Bool`, `Number`, `Value`, `Tuple`, `Array`, or `Buffer` in a type annotation emits a targeted diagnostic pointing to `i32`, `bool`, `Float`, `T[N]`, or `{...}`).
   - **Uniform precision per value instance:** Within any single `.lam` `shape` instance, all polymorphic `Float` leaves (including through nested `shape`s like `Vec3` inside `Panel`) must share **one** concrete float precision (`f32` or `f64`); `Complex re: (x f64) im: y` with `y : f32` is a type error, ensuring every value has a valid `TypeExpr` (`Complex` or `Complex f64`). Shapes that intentionally mix precisions (`VOFState[C]`) declare concrete `f32` and `f64` slot types rather than `Float`.
   - **`.lam` value `shape`s vs. parameterized `.lay` container `shape`s:** A `.lam` `shape` has no `[DimParams]` header and holds scalars (`Float`, `f32`, `f64`, `i32`, `bool`, `ZeroCot`), `Tuple`s, literal-sized arrays (`f32[9]`, `Float[9]`), and earlier `.lam` `shape`s (`0` SSA ops to construct or project; valid as buffer elements `Panel[P]`). A `.lay` container `shape` declares all symbolic buffer dimensions it uses in `shape Name[C, F] { ... }` (catching dimension typos like `f32[D]` immediately) and supplies them at reference sites (`AMRMesh[C, F]`, `VOFState[C]`), unifying shared grid dimensions across `kernel` parameters while allowing multigrid plies to hold coarse `VOFState[Cc]` and fine `VOFState[Cf]` simultaneously. Container `shape`s cannot be nested inside `T[N]` array elements.
   - Slot names must be unique within the `shape` and **cannot** shadow reserved words or built-in unary selectors (`asTuple`, `length`, `value`, `not`, `negated`, `sin`, `cos`, `exp`, `sqrt`, `iota`).
   - Synthesizes: keyword constructor (`Complex re: r im: i`), unary slot readers (`z re`, `z im`), and—for `.lam` value `shape`s with $k \ge 2$ slots—`Complex fromTuple: aTuple` and `z asTuple`.
3. **Compile-time constant definitions:**
   ```smalltalk
   Gauss9 := 9 iota collect: [ :i | Geometry gaussPoint: i ].
   ```
   Must be pure compile-time expressions; hoisted to Metal `constant` / C99 `static const` memory in Step 3+.
4. **Instance plies (`<ValueTypeOrShape> >> selector [ ... ]`):**
   ```smalltalk
   Float >> cis [
       Complex re: self cos im: self sin
   ]

   Complex >> * other [
       Complex
           re: self re * other re - (self im * other im)
           im: self re * other im + (self im * other re)
   ]
   ```
   - **`>>` and `self` are exclusively for instance methods on values:** The receiver left of `>>` must be a built-in value type (`Value`, `Number`, `Float`, `Int`, `Bool`, `ZeroCot`, `Tuple`, `Array`, or `.lay` `Buffer`) or a declared `shape` (never a module qualifier). Inside `Type >>`, `self` binds the receiver value. Parameters are unannotated and instantiate polymorphically per call site.
5. **Module-level helper plies (no `Receiver >>`):**
   ```smalltalk
   "In complex.lam (`module Complex`) — called everywhere as `Complex zero`:"
   zero [
       Complex re: 0.0 im: 0.0
   ]

   "In rankine.lay (`module Rankine`) — called everywhere as `Rankine solvePhiPanels: p bc: b`:"
   solvePhiPanels: panels bc: bc [
       ...
   ]
   ```
   - Unary (`LowerIdent '[' Body ']'`) or keyword (`(Keyword LowerIdent)+ '[' Body ']'`; binary operators cannot be module plies).
   - **`self` is disallowed in module plies** (so moving an expression between an instance method and a module method never silently changes what `self` means; intra-module calls write `<ModuleName> selector`, e.g. `Rankine solvePhiPanels: panels bc: bc`).
6. **Exported entrypoints (`kernel selector -> ReturnType [ ... ]`):**
   ```smalltalk
   kernel rotatePoints: Complex[N] pts by: f32 phi -> Complex[N] [
       | rot |
       rot := phi cis.
       pts collect: [ :p | rot * p ]
   ]
   ```
   - Every `kernel` parameter **must** carry a prefix `TypeExpr`, and every `kernel` **must** declare an explicit `-> TypeExpr` return type (checked against the body's result type and dimension expression). `self` is disallowed inside `kernel` bodies.
   - `kernel` entrypoints share the module's selector namespace (cannot collide with a module ply selector) and are top-level entrypoints only (not callable from expressions).
   - **External naming & C / Metal / Swift symbol mapping:**
     - CLI flags (`-entry`, `-word`, `lam pipeline -schedule "sel:=count"`) and `lam check` JSON test files identify each `kernel` directly by its Smalltalk selector (`rotatePoints:by:`, `polyArea:`).
     - **C99 & Metal function symbol:** `lam_<mangledWords>_<arity>` (escaping any literal `_` in selector identifiers as `__`, joining keyword/unary words with single `_`, and appending `_<arity>` so 0-arg `run` $\rightarrow$ `lam_run_0` and 1-arg `run:` $\rightarrow$ `lam_run_1` are injective and collision-free).
     - **Swift method (`-target swift`, Step 6):** 0-arg `kernel run -> R` emits `func run() throws -> R`; $\ge 1$-arg `kernel kw1: T1 p1 kw2: T2 p2 -> R` uses `kw1` as the method base name (`func rotatePoints(_ pts: ..., by phi: ...) throws -> ...`) and `kw2...` as external Swift parameter labels.

- **Compile-time qualifiers are not runtime values:** Module names/aliases and `shape` names are valid **only as the static receiver of a message send** (`Rankine solvePhiPanels: p bc: b`, `Complex zero`, `Complex re: r im: i`), never as standalone value expressions (`x := Rankine` is a compile error).

### 1.3 Top-Level & Type Grammar (`TypeExpr` & `DimSpec`)

```text
File            := ('module' UpperIdent '.'?)? TopDecl*
TopDecl         := 'import' StringLit ('as' UpperIdent)? '.'?
                 | 'shape' UpperIdent ShapeDims? '{' SlotDecl ('.' SlotDecl)* '.'? '}'
                 | 'kernel' KernelSig '->' TypeExpr '[' Body ']'
                 | UpperIdent ':=' Expr '.'
                 | UpperIdent '>>' InstanceSig '[' Body ']'
                 | ModuleMethodSig '[' Body ']'
ShapeDims       := '[' UpperIdent (',' UpperIdent)* ']'
SlotDecl        := SlotTypeExpr LowerIdent
SlotTypeExpr    := ('Float' | BaseType) ('[' DimSpec ']')*
KernelSig       := LowerIdent | (Keyword TypeExpr LowerIdent)+
InstanceSig     := LowerIdent | BinaryOp LowerIdent | (Keyword LowerIdent)+
ModuleMethodSig := LowerIdent | (Keyword LowerIdent)+
TypeExpr        := BaseType ('[' DimSpec ']')*              "C/Java postfix arrays: f32[9], Complex[], f64[N], f64[N*N]"
BaseType        := 'f32' | 'f64' | 'i32' | 'bool' | 'ZeroCot'
                 | UpperIdent ('[' DimSpec (',' DimSpec)* ']')? ('f32' | 'f64')?
                 | '{' TypeExpr ('.' TypeExpr)+ '}'         "anonymous right-nested Tuple"
                 | '(' TypeExpr ')'                         "grouping, e.g. `(Panel f64)[P]`"
DimSpec         := /* empty */ | DimAtom ('*' DimAtom)*
DimAtom         := IntLit | UpperIdent
```

- **`LL(1)` disambiguation of postfix `T[Dim]` vs. `[ Body ]`:** Postfix array brackets in `TypeExpr` attach without preceding whitespace (`i32[9]`, `Complex[N]`, `(Panel f64)[P]`), whereas a space (or newline) precedes `[ Body ]` in `kernel answer -> i32 [ 9 ]` (additionally, in the token grammar `]` can never be followed directly by `[` inside an expression or at top level, so `[ Body ]` is always the final `[ ... ]` block of a `kernel` declaration).
- **Polymorphic `Float` specialization at `kernel` boundaries:** Inside a `kernel` `TypeExpr`, bare `Complex` or `Panel[P]` specializes polymorphic `Float` leaves to `f32` (`8` B / `48` B), while `Complex f64` or `(Panel f64)[P]` (Step 2+) specializes all `Float` leaves to `f64` (`16` B / `96` B).
- **Symbolic dimension binding & runtime dimension ABI:**
  - Every symbolic dimension `UpperIdent` (`N`, `M`, `P`, `C`, `F`) appearing in a product (`f64[N*N]`, `C[N*M]`) or in `-> TypeExpr` **must** also appear linearly (`T[N]` or `ContainerShape[N, ...]`) in at least one `kernel` input parameter. Unindexed `T[]` is shorthand for a fresh anonymous linear input dimension that is not referenced by other parameters or `-> TypeExpr`.
  - **Steps 1–4 (`.lam`):** Symbolic/unindexed `kernel` dimensions are specialized to compile-time integer literals (`lam compile -dims N=1024`, or `-dims 1024` for a single `T[]`; per-fixture lengths in `lam check`).
  - **Step 5+ (`.lay`, capability `C2`):** Generated C99 and Metal `.lay` entrypoints pass **one `int32_t` dimension argument per distinct input dimension** (each named `UpperIdent` in order of first appearance, plus one per unindexed `T[]`) alongside the typed buffer pointers; the generated host/Swift wrapper binds each symbol from its linear input buffer's `.count` and verifies all matching and product (`count == N * N`) buffer lengths before dispatch.

---

## 2. Expression Grammar, Precedence & Differences From Smalltalk

### 2.1 Body Grammar & Statement Rules

```text
Body     := Temps? (Assign '.')* Expr '.'?
Temps    := '|' LowerIdent+ '|'
Assign   := (LowerIdent | TuplePat) ':=' Expr
TuplePat := '{' LowerIdent ('.' LowerIdent)+ '}'
```

- **No dead non-final expressions:** Every statement before the final `Expr` **must** be an `Assign` (`:=`). A bare expression followed by `.` before another statement is a compile error (catching stray `.` splits).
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

User methods **cannot** invent new binary operator tokens; binary overloads on user `shape`s are restricted to the fixed 13 operators in Tiers 3–6 (`+ - * / % = ~= < > <= >= & |`).

### 2.3 Right-Nested Tuples (`{ e1. e2. ... }`)

`{ a. b. c }` is syntactic sugar for right-nested binary pairs `{ a. { b. c } }` (`KindPair`):

- Tuple arity beyond 2 is structural convention rather than a separate flat type: `{ first. rest } := { 1. 2. 3 }` is valid and binds `rest` to `{ 2. 3 }`.
- `{ x. y } := expr` destructures anonymous `Tuple`s **only**; destructuring a nominal `shape` with `{ ... } :=` is a compile error (use named slot readers `z re` or explicit `z asTuple`).
- For a $k$-slot `.lam` value `shape` ($k \ge 2$), `ShapeName fromTuple: t` unpacks `k - 1` right-nested `KindPair` spine nodes `{ s1. { s2. ... sk } }` and checks each against the declared `SlotTypeExpr`.

### 2.4 Differences From Smalltalk-80

| Construct | Smalltalk-80 / Pharo | Laminate Value Smalltalk |
|---|---|---|
| Top-level & static methods | Class-builder sends & `Class class >>` metaclasses | Declarative `module`, `import [as]`, `shape`, `kernel ... -> R`, `Type >>` instance methods, and `<ModuleName>`-qualified module methods |
| `a + b * c` | `(a + b) * c` (strict left-to-right binary) | `a + (b * c)` (`* / %` bind tighter than `+ -`) |
| `arr at: 1` | 1-based (first element) | **0-based** (second element, matching `N iota` = `0..N-1` & C99/Metal) |
| `7 / 2` | `Fraction` `(7/2)` | Euclidean `i32` integer quotient `3` (`7.0 / 2.0` is `3.5`) |
| `1e8` | `Integer` `100000000` | `Float` `1.0e8` |
| `{ a. b }` | Dynamically allocated `Array` | Unboxed compile-time right-nested `Tuple` (`SymPair`) |
| `^ expr` / `;` / `nil` temps | Non-local block returns, cascades, `nil`-initialized temps | All three rejected at compile time |
| `inject:into:` *(in `.lay`)* | Arbitrary sequential left fold | Compiler-verified associative GPU tree reduction (§4.2) |

---

## 3. Dispatch & Semantic Invariants (Zero-Overhead GPU & Total AD)

1. **Single-Receiver Static Acyclic Dispatch (`0.5 * v` Rule):**
   - Dispatch resolves **solely on the static receiver** (value type, `shape`, or static module name/alias) over a strictly acyclic call DAG (`ValidateAndSortDAG`); recursion is a compile error.
   - User methods **cannot** redefine built-in primitives on built-in types (`Float >> +`, `Array >> collect:` are rejected).
   - **Trait lookup order:** For scalar receivers (`Float` or `Int`), lookup checks concrete type (`Float` or `Int`) $\rightarrow$ `Number` $\rightarrow$ `Value`. For `Tuple`, `Array`, `.lay` `Buffer`, `ZeroCot`, or a `shape`, lookup checks that type $\rightarrow$ `Value` (arrays dispatch on `Array`/`Buffer` generically, never element-specialized `Complex[] >> ...`).
   - **Mixed scalar–`shape` binary ops:** Because dispatch is receiver-only, `0.5 * v` dispatches to primitive `Float >> *`, which rejects a `shape` argument with a targeted diagnostic: *"`Float >> *` expects `Float` or `Int`, got `Vec3`; write scalar-shape scaling on the shape (e.g. `v scale: 0.5`)"*.
2. **Scope-Local `:=` & Immutable Block Capture:** Assigning to an outer scope's variable inside `[ :x | ... ]` is a compile error directing the author to `inject:into:`. Straight-line rebinding in the same scope (`x := x + 1.0`) lowers to fresh SSA `x_1`.
3. **Compile-Time-Only Blocks (`[ :x | ... ]`):** Blocks (`KindQuot`) may be passed directly to SOACs and `ifTrue:ifFalse:`, bound to local `| temps |`, passed to helper plies, and invoked via `value` / `value:` / `value:value:` (both SOACs and `ifTrue:ifFalse:` accept block variables as well as literal `[ ... ]` blocks). Blocks **cannot** be placed in `Tuple`s, `shape`s, or `Array`s/`Buffer`s, returned from `select:else:` or `ifTrue:ifFalse:`, or appear in `kernel` signatures.
4. **Native Eager MUX vs. Lazy Branch:** `cond select: tVal else: fVal` evaluates value arguments eagerly into a branchless hardware MUX; `cond ifTrue: [ ... ] ifFalse: [ ... ]` defers block arguments into structured `branch` control flow (requiring identical static return types).
5. **No In-Place Mutation or Unbounded `.lam` Loops:** No `at:put:` and no `whileTrue:`. Loops in `.lam` are folds over `N iota` (`N` an integer literal); runtime convergence and time loops live in `.lay`.

---

## 4. Primitive Vocabulary

### 4.1 `.lam` Per-Thread Register & Pull-Array Primitives

| Category | Message Signature | Semantics & AD Status (`GRAD`) |
|---|---|---|
| **Arithmetic** | `a + b` · `a - b` · `a * b` · `a / b` · `a % b` · `x negated` | `i32 op i32 -> i32` (Euclidean `/` and `%`); promotes to float if either is float. `+ - *` float `/` `negated`: **yes**; `i32 /` and `%`: **zero**. |
| **Transcendentals** | `x sin` · `x cos` · `x exp` · `x sqrt` | Float SFU intrinsics (`4.0` `W_dyn` in `f32`, `28.0` in Step 2+ `f64`). **yes**. |
| **Precision *(Step 2+)*** | `x f64` · `x f32` | `shape`-/`Tuple`-recursive precision casts (`0` ops on C99; `df64` `(hi, lo)` on Metal). Adjoints: `(f64)† = f32`, `(f32)† = f64`. **yes**. |
| **Comparisons & Logic** | `a = b` · `a ~= b` · `a < b` · `a > b` · `a <= b` · `a >= b` · `b not` · `a & b` · `a \| b` | Produce `Bool`. **zero**. |
| **Conditionals** | `b select: t else: f` · `b ifTrue: [ T ] ifFalse: [ F ]` | Eager branchless MUX vs. structured conditional; gradient flows strictly to chosen arm (`0_adj` skips unselected arm). **yes**. |
| **Block Unquoting** | `q value` · `q value: x` · `q value: x value: y` | Inlines compile-time block closure `q`. **yes**. |
| **Views & Indexing** | `n iota` · `arr length` · `arr at: idx` · `arr rotate: k` · `arr sliceFrom: s dropLast: d` · `arr shift3d: dims by: delta` | `0`-copy pull-array index rewrites (`n`, `s`, `d` integer literals; 0-based `at:`). `iota`, `length`: **zero**; `at:`, `rotate:`, `sliceFrom:dropLast:`, `shift3d:by:`: **yes**. *(`shift3d:` moves to `.lay` in Step 5.)* |
| **Array SOACs** | `arr collect: [ :x \| ... ]`<br>`a with: b collect: [ :x :y \| ... ]`<br>`arr inject: init into: [ :acc :x \| ... ]`<br>`arr scan: init into: [ :acc :x \| ... ]` | `map`, `zip`, `reduce` (parallel sum-like, parallel selection/max/min-like, or sequential `scan`-replayed general fold over compile-time-sized `.lam` arrays), and `scan`. **yes**. |

### 4.2 `.lay` Runtime `T[N]` Buffer & Solver Stage Primitives *(Step 5 & Phases 2–3 — 13 Messages)*

`.lay` shares Value Smalltalk's grammar, `shape`s, `{ ... }` zero-copy buffer zip-tuples, module plies, and host-scalar `.lam` ply sends, adding 13 stage primitives (runtime `n iota` in `.lay` produces a lazy index range `i32[N]` with `0` DRAM allocation for `n iota collect: [ :i | ... ]`):

| Message Signature | Types & Block Contract | Semantics & Reverse-Mode AD (`GRAD`) |
|---|---|---|
| `buf collect: [ :a \| ... ]` | `A[N]` (or `n iota` / `{ buf1. view2 }`), `[:a \| A -> B] -> B[N]` | 1 fused `N`-thread dispatch; VJP runs `collect:` of ply VJP (`0` atomics). **yes**. |
| `bufA with: bufB collect: [ :a :b \| ... ]` | `A[N]`, `B[N]`, `[:a :b \| A, B -> C] -> C[N]` | 1 fused `N`-thread zip dispatch; VJP runs `collect:` splitting `{ dA. dB }`. **yes**. |
| `bufA with: bufB collect2d: [ :a :b \| ... ]` | `A[N]`, `B[M]`, `[:a :b \| A, B -> C] -> C[N*M]` | 1 fused `N * M` 2D dispatch; VJP runs two `reduce2dWith:init:into:` passes. **yes**. |
| `buf shift3d: dims by: delta halo: mode` | `A[N]`, `{i32. i32. i32}`, `{i32. i32. i32}`, `#periodic\|#zero -> A[N]` | `0`-copy 3D view; adjoint is `shift3d: dims by: delta negated halo: mode`. **yes**. |
| `buf inject: init into: [ :acc :a \| ... ]` | `A[N]`, `Acc`, `[:acc :a \| Acc, A -> Acc] -> Acc` | **Verified associative 2-pass GPU tree reduction** (see rule below). Float leaves: **yes**; `i32`/`bool` leaves: **zero**. |
| `modes reduce2dWith: panels init: z into: [ :m :p \| ... ]` | `A[M]`, `B[P]`, `Acc` (float-only leaves), `[:m :p \| A, B -> Acc] -> Acc[M]` | **Additive 2D tree reduction** (`z + sum_p block(m, p)` via leafwise float `+` on `Acc`); VJP transposes `(M, P) -> (P, M)`. **yes**. |
| `dest scatterAddFrom: src using: [ :a \| ... ]` | `C[N]`, `A[M]`, `[:a \| A -> {i32. C} \| {i32. C}[K]] -> C[N]` | Deterministic sort + segmented leafwise `+` reduction (CSR hoist when static); dual to `.lam` `at:`. **yes**. |
| `mat luSolve: rhs` | `f64[N*N]`, `f64[N] -> f64[N]` | Deterministic dense $Ax = b$; VJP solves $A^T\lambda = \bar{x}$ reusing $LU$ factors. **yes**. |
| `b pcgFrom: x0 tol: t maxIters: m operator: [ :x \| ... ] precond: [ :r \| ... ]` | `T[N]`, `T[N]`, `f64`, `i32`, `[:x \| T[N]->T[N]]`, `[:r \| T[N]->T[N]] -> T[N]` | Matrix-free SPD PCG (`FAULT_NOCONVERGE` on miss); VJP solves $A\lambda = \bar{x}$ (`0` steps taped). **yes**. |
| `b bicgstabFrom: x0 tol: t maxIters: m operator: [ :x \| ... ] precond: [ :r \| ... ]` | Same signature as `pcgFrom:...` for nonsymmetric $A$ | Nonsymmetric BiCGSTAB; VJP synthesizes linear transpose `precondT:` and solves $A^T\lambda = \bar{x}$. **yes**. |
| `x0 convergeTol: t maxIters: m step: [ :x \| ... ]` | `X`, `f64`, `i32`, `[:x \| X -> { X. f64 }] -> X` | Runs until `relRes <= t`; VJP uses Implicit Function Theorem $(I - J_x^T)\lambda = \bar{x}^*$. **yes**. |
| `s0 evolveSteps: n checkpoints: k step: [ :s \| ... ]` | `S`, `i32`, `i32`, `[:s \| S -> S] -> S` | Ping-pong evolution; VJP uses fixed `k`-snapshot Revolve ring (`O(1)` memory). **yes**. |
| `cond ifTrue: [ ... ] ifFalse: [ ... ]` | `bool`, `[-> R]`, `[-> R] -> R` | Host-dispatched conditional; VJP executes only the taken arm's backward stages. **yes**. |

- **Associativity enforcement on `.lay` reductions (`inject:into:` & `reduce2dWith:init:into:`):**
  - `.lay` `inject:into:` **rejects non-associative folds at compile time** (such as `acc * 0.9 + x`). After inlining helper plies (including user `Shape >> +`), every `.lay` `inject:into:` body must pass one of three static associativity analyzers (tuple/`shape` accumulators may combine any of these leafwise):
    1. **Identity-additive (`sum`-like on `f32`, `f64`, or `i32` leaves):** `acc'` is `acc + delta(a)` (or `(cond) select: acc + delta(a) else: acc`), reduced across SIMD groups and threadgroups via `+` (`0.0` / `0` identity) and added to `init` once at the root (`i32` sum leaves carry `GRAD`: **zero**).
    2. **Boolean logic (`all` / `any` on `bool` leaves):** `acc'` is `acc & pred(a)` (`true` identity) or `acc | pred(a)` (`false` identity), reduced across threadgroups via `&` / `|` (`GRAD`: **zero**).
    3. **Selection (`max`/`min`-like):** Each leaf of `acc'` selects between `acc` and a candidate `cand(a)` independent of `acc` except through comparisons, combined across threadgroups by re-applying the selection comparator with deterministic tie-breaking toward the lower source index (**G5**).
  - `.lay` `reduce2dWith:init:into:` is strictly an **additive 2D sum** (`out[m] = init + sum_{p=0}^{P-1} block(m, p)`), requiring `Acc` to be a float scalar or a `.lam` `shape`/`Tuple` whose leaves are all `f32`/`f64`, combined via leafwise float `+`.

---

## 5. ANF Reverse-Mode AD (`lam grad`) & Selector Conventions

- **Shell-safe `-word` CLI target syntax (zero spaces, `>>`, or shell globs):**
  - Exported `kernel` entrypoints (no `-in` flag needed): `lam grad -corpus kochin.lay -word kernel.kochinRwWeights:modes:panels:` (or bare selector `-word kochinRwWeights:modes:panels:`).
  - Module-level plies (requiring `-in` for polymorphic input shapes): `lam grad -corpus complex.lam -word Complex.fromPolarR:theta: -in "f32; f32"` (using the file's `<ModuleName>` or imported alias).
  - Instance plies (requiring `-in`, e.g. `-in "Complex[4]; f32"`): `<Receiver>.<selector>` (`Float.cis`), using alphanumeric operator aliases for binary methods (`+`$\rightarrow$`add:`, `-`$\rightarrow$`sub:`, `*`$\rightarrow$`mul:`, `/`$\rightarrow$`div:`, `%`$\rightarrow$`mod:`, `=`$\rightarrow$`eq:`, `~=`$\rightarrow$`ne:`, `<`$\rightarrow$`lt:`, `>`$\rightarrow$`gt:`, `<=`$\rightarrow$`le:`, `>=`$\rightarrow$`ge:`, `&`$\rightarrow$`and:`, `|`$\rightarrow$`or:`, e.g. `Complex.mul:`).
  - **Higher-order plies:** Helper plies that take block parameters (invoking a parameter via `value...` or passing it to a SOAC / `ifTrue:ifFalse:`) are compile-time combinators differentiated after inlining at first-order call sites and **cannot** be standalone `-word` targets.
- **Nominal Cotangent `shape`, Module-Scoped Stems & `ZeroCot` Slots:**
  For any first-order method of parameter count `k`, `lam grad` synthesizes a nominal cotangent `shape` (parameterized by any symbolic buffer dimensions `[N, ...]` referenced by its slots):
  ```smalltalk
  shape <Tag>_<selectorWords>_<k>Grad {
      <SlotType_1> <dSlot_1>.
      ...
  }
  ```
  - **Cross-file collision-free `<Tag>`:** `<Tag>` is `<Receiver>` for `Type >>` instance plies (whose `(Receiver, selector)` is already unique across the import closure), `<ModuleName>` for module-level plies (`Complex_fromPolarR_theta_2Grad`, `Rankine_solvePhiPanels_bc_2Grad`—never a generic `Module_` prefix that would collide across imported files), and `<ModuleName>_Kernel` for `kernel` entrypoints (`Kochin_Kernel_kochinRwWeights_modes_panels_3Grad`). Because identifiers may contain `_`, `_[0-9]+(Grad|Tape)` is reserved for `lam grad`, and any rare underscore stem collision between two differentiated methods in the same import closure (such as `Foo_a >> b` vs. `Foo >> a_b`) raises an explicit collision error overridable via `-name`. Any unindexed `T[]` parameter on `kernel` binds a fresh symbolic dimension `T[N_i]` shared across the generated `vjp:`, `Tape`, and `Grad` declarations.
  - **Fixed slot list & cotangent types (including mixed `shape`s & `ZeroCot`):**
    - Slots always list `dSelf` first for `Type >>` instance plies (omitted for `kernel`s and module plies), followed by `d<PascalParam>` for every parameter in declaration order.
    - By default (no `-active` flag), every float-bearing parameter is active (independent of body usage); parameters explicitly masked out via `-active 1,0,...` receive slot type `ZeroCot`.
    - **Cotangent type `Cot(T)` of an active parameter type `T`:**
      - `f32` $\rightarrow$ `f32`; `f64` $\rightarrow$ `f64`; `Float` $\rightarrow$ `Float`; `i32`, `bool`, `ZeroCot`, `i32[N]`, `bool[N]` $\rightarrow$ **`ZeroCot`** (`0` registers, `0` buffer bytes, empty `@frozen public struct ZeroCot {}` in Swift).
      - `Tuple` `{ T1. T2 }` $\rightarrow$ `{ Cot(T1). Cot(T2) }` (or `ZeroCot` if neither side has float leaves); `T[N]` $\rightarrow$ `Cot(T)[N]` (or `ZeroCot` if `Cot(T) == ZeroCot`).
      - **`.lam` value `shape`:** If the `shape` has no float leaves, `ZeroCot`. If it has $\ge 1$ float leaf (including mixed float+int value structs like `PegasusBracket` with four `Float`s and `i32 steps`), `Cot(S)` is **`S` itself** (at `S`'s float precision, placing `0` / `false` in its `i32`/`bool` slots so value structs do not proliferate shadow types).
      - **`.lay` container `shape`:** If the container `shape` has no float leaves (e.g. `AMRMesh[C, F]` holding only integer connectivity), `ZeroCot`. If it mixes float buffers with `i32[N]`/`bool[N]` buffers, `lam grad` synthesizes `shape <ShapeName>Cot[...]` replacing non-float buffer slots with `ZeroCot` so zero-gradient buffers are never allocated.
  - Under `-keep-primal`, the combined VJP returns `{ primalOut. gradShape }`.
- **Combined VJP Selectors:**
  - Instance ply: unary `Recv >> msg` $\rightarrow$ `Recv >> msgVjp: dOut`; keyword `Recv >> kw1: a1 kw2: a2` $\rightarrow$ `Recv >> kw1: a1 kw2: a2 vjp: dOut`; binary `Recv >> * other` $\rightarrow$ `Recv >> mul: other vjp: dOut`.
  - Module ply: unary `msg` $\rightarrow$ `msgVjp: dOut`; keyword `kw1: a1 kw2: a2` $\rightarrow$ `kw1: a1 kw2: a2 vjp: dOut`.
  - Exported `kernel`: unary `kernel msg -> Out` $\rightarrow$ `kernel msgVjp: Out dOut -> <GradShape>`; keyword `kernel kw1: T1 a1 kw2: T2 a2 -> Out` $\rightarrow$ `kernel kw1: T1 a1 kw2: T2 a2 vjp: Out dOut -> <GradShape>`.
- **Split Forward/Backward (`-split`) Selectors & Nominal Tape `shape`:**
  Synthesizes `shape <Tag>_<selectorWords>_<k>Tape { ... }` (using `ZeroCot empty` when no primal values need saving):
  - **Forward** (appends `Fwd` to the first selector word while keeping all remaining keywords, returning `{ primalOut. tape }`):
    - Instance ply: `Float >> cis` $\rightarrow$ `Float >> cisFwd`; `Complex >> * other` $\rightarrow$ `Complex >> mulFwd: other`
    - Module ply: `fromPolarR: r theta: th` $\rightarrow$ `fromPolarRFwd: r theta: th`
    - Exported `kernel`: `kernel solve: f64[N*N] a rhs: f64[N] b -> f64[N]` $\rightarrow$ `kernel solveFwd: f64[N*N] a rhs: f64[N] b -> { f64[N]. <TapeShape> }`
  - **Backward** (returns `<GradShape>`):
    - For **instance & module helper plies**: `<Tag>_<selectorWords>_<k>Tape >> bwd: dOut`.
    - For **`kernel` entrypoints**: `kernel <selectorWords>_<k>_bwd: <TapeShape> tape dOut: <OutType> dOut -> <GradShape>`.
- **Idempotent `lam grad -write`:** Re-running `lam grad -write` on a corpus that already contains the target's generated `...Grad` / `...Tape` / `...Cot` `shape`s and VJP/Fwd/Bwd definitions **replaces those generated declarations in place** rather than appending duplicate definitions (for a paired `foo.lay` + `foo.lam` module, generated `.lay` stage definitions land in `foo.lay` while generated `.lam` ply VJPs for plies defined in `foo.lam` land in `foo.lam`).

---

## 6. Identifier-Length-Invariant Static Cost Ledger (`L_static`)

`lam stats` prices structural AST nodes rather than identifier length, and is **re-baselined in Phase 1 Step 1** (values are not directly comparable to v1's sigil-based `L_static`, whereas `W_dyn` remains directly comparable):

- **`0.00` (declarations & type metadata):** comments, `module Name`, `import '...' [as Name]`, `| temps |` declaration bars, `shape` slot type annotations, and `kernel` parameter/return `TypeExpr` annotations.
- **`0.05` (`L_plumbing` — zero-SSA wiring):** local/parameter/`self` reads, `ZeroCot` literals, `:=` bindings (`0.05` per bound identifier), `{ ... }` tuple pack/destructure elements (`0.05` per element), `shape` slot reads (`self re`), `shape` constructor argument slots (`0.05` per slot), and block `:param` declarations (`0.05` per param). `shape` declarations pay `0.15` framing, and top-level `Const := expr.` definitions pay `0.15` framing plus `expr`'s AST cost. *(Static module qualifiers on module ply sends pay `0.00`, as the send itself pays `1.00` below.)*
- **`L_compute`:**
  - `1.00`: `Int`, `Float`, and `Bool` literals; **reads of top-level capitalized constants (`Gauss9`)** *(priced identically to a literal so hoisting single scalar literals into globals cannot game `L_static`, while multi-op constant expressions/tables still amortize their internal AST cost)*; user ply sends (both `Type >>` instance plies and module plies); `+ - * negated`, `f32 f64`, `= ~= < > <= >= not & |`, `select:else:`, `iota length at: rotate: sliceFrom:dropLast: shift3d:...`, `value...`.
  - `1.50`: SOACs & control combinators (`collect:`, `with:collect:`, `with:collect2d:`, `inject:into:`, `scan:into:`, `ifTrue:ifFalse:`, and `.lay` stage messages).
  - `3.00`: `/`, `%`, `sqrt`, `exp`, `sin`, `cos`.
  - Definition framing: `+2.00` per helper ply (instance or module), `+1.00` per `kernel` entrypoint.
- **Dynamic Cost (`W_dyn`):** Counts exact VM-executed hardware ALU (`1.0`), `at:` (`1.5`), and SFU (`4.0`; Step 2+ `f64` ALU `6.0`, SFU `28.0`) ops per primary item. Compiler-synthesized `fault_bits` tainting carries `0` `W_dyn` cost.
