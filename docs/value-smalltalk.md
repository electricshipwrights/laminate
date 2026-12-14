# Laminate Value Smalltalk Specification (`.lam` & `.lay`)

Status: v2 frontend specification, 2026-12-13. Companion to [`docs/roadmap.md`](roadmap.md).

Laminate replaces its v1 concatenative stack surface with **Value Smalltalk**: declarative top-level definitions (`import`, `shape`, module methods, `Type >>` instance methods, and `kernel` entrypoints) paired with Smalltalk message and block syntax inside method bodies over **pure, statically-unboxed `SymVal` values**. Every construct lowers at compile time to flat scalar SSA registers, lazy pull-arrays (`.lam`), or fused GPU/SIMD buffer stages (`.lay`), with **zero heap objects, zero runtime dynamic dispatch, and 100% source-to-source reverse-mode differentiability (`lam grad`)**.

---

## 0. Rollout Boundary: Phase 1 Step 1 vs. Steps 2–6

So that Phase 1 Step 1 has an exact, self-contained implementation target, Value Smalltalk lands across Phase 1 as follows:

- **Phase 1 Step 1 (Frontend, Self-Contained `kernel` ABI, & ANF `lam grad` over `f32`/`i32`/`bool`):**
  - Full Value Smalltalk lexer, parser, pretty-printer, `import '...' [as Name]`, `shape Name { ... }`, top-level constants, module-level helper plies, `Type >> selector` instance plies, and typed `kernel` entrypoints (`kernel rotatePoints: Complex[] pts by: f32 phi [ ... ]`).
  - Self-contained compilation and AD: `lam compile` and `lam grad` type-check and emit C99 / Metal / VJP code directly from `.lam` source with **no dependency on `problems.json`** (`T[]` and `T[N]` `kernel` array lengths pass as runtime `int` kernel parameters; JSON fixture files are used solely by `lam check` unit tests and `lam stats` dynamic op profiling).
  - All `.lam` primitives in §4.1 (except `f64`/`f32` precision casts), including `.lam` `shift3d:by:` and `lam pipeline -schedule` over `kernel` entrypoints so `examples/stencil3d` runs unmodified between Step 1 and Step 5.
  - ANF `lam grad` with generated nominal cotangent and tape `shape`s, `ZeroCot` zero-byte inactive markers (§5), shell-safe `-word` CLI targets, idempotent `-write` regeneration, and identifier-length-invariant `L_static` (§6, re-baselined from v1).
  - Explicit detection of v1 concatenative source (`: name ... ;`, `@entry`, `#` line comments), emitting a clear `"v1 concatenative syntax detected; Laminate v2 expects Value Smalltalk"` diagnostic rather than a generic parse failure.
- **Phase 1 Steps 2–6 & Phases 2–3:**
  - **Step 2:** `f64` / `f32` unary casts, `[1e-28, 1e35]` float literal exponent guard, 64-bit C/VM oracle, `c-emu`, and Metal `df64`.
  - **Step 3:** 64-bit partial evaluation (`Known` / `KnownFault`), constant-table hoisting to Metal `constant` / C99 `static const`, budgeted fold unrolling, and `0_adj` pruning.
  - **Step 4:** Value-carried `fault_bits` ABI and `lam check -grad`.
  - **Step 5 & Phases 2–3:** `.lay` runtime `T[N]` `Buffer` language (§4.2), moving `shift3d:by:halo:` to `.lay`, retiring `lam pipeline -schedule`, and migrating `laminate-physics`.
  - **Step 6:** `lam compile -target swift` generating `@frozen public struct` `shape`s, labeled Swift methods, and command-buffer batching.

---

## 1. Lexical & Top-Level File Structure

### 1.1 Identifiers, Comments & Literals

- **Identifiers & reserved words:** Identifiers match `[A-Za-z][A-Za-z0-9_]*`. Lowercase-initial identifiers name temporaries, parameters, slots, and selectors; uppercase-initial identifiers name built-in types, `shape`s, imported module qualifiers, `Module`, and top-level constants. Reserved words (`import`, `as`, `shape`, `kernel`, `self`, `true`, `false`, `f32`, `f64`, `i32`, `bool`, `Module`, `ZeroCot`) cannot be used as variable, parameter, slot, or unary module-method names (`f32` and `f64` remain valid unary precision-cast selectors in expressions).
- **Comments:** Smalltalk double-quoted comments `"..."` (may span lines; no nested quotes). A `#` not followed by a valid symbol identifier (`#periodic`, `#zero`) is rejected with a hint pointing to `"..."` comments.
- **Number literals & signed-literal lexing:**
  - `Int` (`i32`): decimal integers (`0`, `42`, `-1`) with no decimal point and no exponent.
  - `Float`: decimal numbers containing a fractional `.` immediately followed by $\ge 1$ digit (`0.0`, `-0.1`), an exponent `e`/`E` *with or without* a fractional point (`1.0e-8`, `1e-8`, `1e8`—unlike Pharo, `1e8` is always a `Float`), or both. Leading-dot `.5` is invalid, and `1.` is never a `Float` literal—it lexes as the `Int` literal `1` followed by the `.` statement/tuple separator (so `x := 1.` and `{ 1. 2 }` lex cleanly as `Int`s). In Step 2+, nonzero `Float` literals outside `[1e-28, 1e35]` are rejected at compile time to protect Metal `df64`'s `lo` limb.
  - **Binary `-` vs. negative literal:** `-` (or `+`) starts a signed number literal *only* when immediately followed by a digit **and** the preceding token cannot end an expression (start of body, or immediately after `(`, `[`, `{`, `.`, `|`, `:=`, a binary operator, or a keyword `kw:`). After an identifier, literal, `self`, `)`, `]`, or `}`, `-1` lexes as binary `-` followed by `1`, so `i -1` and `x -0.1` always parse as `i - 1` and `x - 0.1`. Because a negative literal is a single primary token, `-2 sq` parses as `(-2) sq` (`4`).
  - **Polymorphic float literal lifetime (Step 2+):** A `Float` literal starts as an untyped 64-bit constant and **retains its precision polymorphism across `:=` local bindings, tuple/`shape` slots, and top-level capitalized constants (`Gauss9`)**. Each leaf arithmetic use specializes the constant to its peer operand's precision (`c := 0.1. (x * c) + (y f64 * c)` uses `f32` `0.1` on the left and 2-limb `df64` `0.1` on the right). An unconstrained constant reaching an unannotated output defaults to `f32`.
- **`Bool` & `ZeroCot` literals:** `true`, `false`, and `ZeroCot` (the 0-byte unit cotangent value; see §5).
- **Strings & enum symbols:** Single-quoted strings `'../stdlib/vec3.lam'` appear only in top-level `import` declarations; symbols (`#periodic`, `#zero`) appear only as compile-time mode flags.

### 1.2 Global Capitalized Table & Top-Level Declarations

Every `.lam` or `.lay` file is a module. Built-in capitalized names (`Module`, `Value`, `Number`, `Float`, `Int`, `Bool`, `ZeroCot`, `Tuple`, `Array`, and `.lay`'s `Buffer`), declared `shape`s, `import ... as Name` module aliases, and top-level constants share **one flat capitalized identifier table**. Redefining or shadowing any capitalized name is a compile error, **except for companion module aliasing**: `import 'complex.lam' as Complex` may share the name `Complex` with `shape Complex` exported by `'complex.lam'` (see below).

A file contains six `LL(1)`-disjoint top-level forms (with **no `class >>` methods and no standalone `namespace` declarations**):

1. **Module imports (unqualified or qualified via `as`):**
   ```smalltalk
   import '../stdlib/vec3.lam'
   import '../stdlib/complex.lam' as Complex
   import '../stdlib/geometry.lam' as Geometry
   ```
   Resolved relative to the importing file with diamond deduplication, cycle rejection, and dead-definition tree-shaking:
   - **Unqualified `import 'path'`:** Brings `'path'`'s `shape`s, `Type >>` instance methods, top-level constants, and module-level methods directly into the importing file's scope (making imported module methods callable via `self` / `Module`, rejecting selector duplicates).
   - **Qualified `import 'path' as Alias`:** Brings `'path'`'s `shape`s and `Type >>` instance methods into scope (since types and instance methods dispatch on values), while qualifying `'path'`'s module-level methods and constants under `Alias` (`Geometry gaussPoint: i`, `Geometry Gauss9`). When `Alias` matches a `shape Alias` defined in `'path'` (`import 'complex.lam' as Complex`), `Complex` acts as **both** the `shape` (`Complex[]`, `Complex re: r im: i`, `Complex fromTuple: t`) **and** the module qualifier for `'complex.lam'`'s module methods (`Complex zero`, `Complex fromPolarR: r theta: th`); any selector overlap between `'path'`'s module methods and `shape Complex`'s synthesized constructors (`re:im:`, `fromTuple:`) is a compile error.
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

   shape VOFState {
       f32[C] u.
       f32[C] v.
       f32[C] w.
       f64[C] p.
       f32[C] alpha
   }
   ```
   - Every slot specifies an explicit `SlotTypeExpr` and lowercase slot name (`SlotDecl := SlotTypeExpr LowerIdent`, separated by `.` with an optional trailing `.`), fixing buffer and struct layouts **100% statically at the `shape` declaration**.
   - **`.lam` value `shape`s vs. `.lay` container `shape`s:** A `.lam` `shape` may hold scalars (`Float`, `f32`, `f64`, `i32`, `bool`, `ZeroCot`), `Tuple`s, literal-sized arrays (`f32[9]`, `Float[9]`), and earlier `.lam` `shape`s (`0` SSA ops to construct or project; valid as buffer elements `Panel[P]`). A `.lay` container `shape` (such as `AMRMesh` or `VOFState`) may also hold runtime-sized `T[C]` `Buffer` slots; it represents a compile-time bundle of device/host buffer handles (valid as a `kernel` parameter/result or `.lay` state, never nested inside `T[N]` array elements).
   - Slot names must be unique within the `shape` and **cannot** shadow reserved words or built-in unary selectors (`asTuple`, `length`, `value`, `not`, `negated`, `sin`, `cos`, `exp`, `sqrt`, `iota`).
   - Synthesizes: keyword constructor (`Complex re: r im: i`), unary slot readers (`z re`, `z im`), and—for `.lam` value `shape`s with $k \ge 2$ slots—`Complex fromTuple: aTuple` and `z asTuple`.
3. **Compile-time constant definitions:**
   ```smalltalk
   Gauss9 := 9 iota collect: [ :i | Module gaussPoint: i ].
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
   - **`>>` is exclusively for instance methods on values:** The receiver left of `>>` must be a built-in value type (`Value`, `Number`, `Float`, `Int`, `Bool`, `ZeroCot`, `Tuple`, `Array`, or `.lay` `Buffer`) or a declared `shape` (never `Module` or an imported module alias). Inside the body, `self` binds the receiver value, and `Module` refers to the enclosing file's module. Parameters are unannotated and instantiate polymorphically per call site.
5. **Module-level helper plies (no `Receiver >>`):**
   ```smalltalk
   "In complex.lam — called inside complex.lam as `self zero` / `Module zero`,
    and from importers of `import 'complex.lam' as Complex` as `Complex zero`:"
   zero [
       Complex re: 0.0 im: 0.0
   ]

   solvePhiPanels: panels bc: bc [
       ...
   ]
   ```
   - Unary (`LowerIdent '[' Body ']'`) or keyword (`(Keyword LowerIdent)+ '[' Body ']'`; binary operators cannot be module plies).
   - Inside a module ply, `self` (and `Module`) refers to the enclosing file's module (`self solvePhiPanels: panels bc: bc`), occupying `0` runtime slots.
6. **Exported entrypoints (`kernel selector [ ... ]`):**
   ```smalltalk
   kernel rotatePoints: Complex[] pts by: f32 phi [
       | rot |
       rot := phi cis.
       pts collect: [ :p | rot * p ]
   ]
   ```
   - Every `kernel` parameter **must** carry a prefix `TypeExpr` (`Keyword TypeExpr LowerIdent`). Inside a `kernel` body, `self` (and `Module`) refers to the enclosing file's module so `self helperPly: x` works directly.
   - `kernel` entrypoints share the module's selector namespace (cannot collide with a module ply selector) and are top-level entrypoints only (not callable from expressions). Each `kernel` is identified everywhere (CLI `-entry` / `-word` flags and `lam check` JSON test files) directly by its Smalltalk selector (`rotatePoints:by:`, `polyArea:`).

- **Compile-time qualifiers are not runtime values:** `Module`, `self` when referring to `Module` (inside a module ply or `kernel`), imported module aliases, and `shape` names are valid **only as the static receiver of a message send** (`self helper: x`, `Module helper: x`, `Complex zero`, `Complex re: r im: i`), never as standalone value expressions (`x := self` in a module ply or `arr at: Module` is a compile error).

### 1.3 Top-Level & Type Grammar (`TypeExpr` & `DimSpec`)

```text
TopDecl        := 'import' StringLit ('as' UpperIdent)? '.'?
                | 'shape' UpperIdent '{' SlotDecl ('.' SlotDecl)* '.'? '}'
                | 'kernel' KernelSig '[' Body ']'
                | UpperIdent ':=' Expr '.'
                | UpperIdent '>>' InstanceSig '[' Body ']'
                | ModuleMethodSig '[' Body ']'
SlotDecl       := SlotTypeExpr LowerIdent
SlotTypeExpr   := ('Float' | BaseType) ('[' DimSpec ']')*   "`Float` and `Float[9]` stay f32/f64-polymorphic inside shapes"
KernelSig      := LowerIdent | (Keyword TypeExpr LowerIdent)+
InstanceSig    := LowerIdent | BinaryOp LowerIdent | (Keyword LowerIdent)+
ModuleMethodSig:= LowerIdent | (Keyword LowerIdent)+
TypeExpr       := BaseType ('[' DimSpec ']')*               "C/Java postfix arrays: f32[9], Complex[], f64[N], f64[N*N]"
BaseType       := 'f32' | 'f64' | 'i32' | 'bool' | 'ZeroCot'
                | UpperIdent ('f32' | 'f64')?               "bare shape specializes `Float` leaves to f32; `Panel f64` to f64"
                | '{' TypeExpr ('.' TypeExpr)+ '}'          "anonymous right-nested Tuple"
                | '(' TypeExpr ')'                          "grouping, e.g. `(Panel f64)[P]`"
DimSpec        := /* empty */ | DimAtom ('*' DimAtom)*
DimAtom        := IntLit | Ident
```

- **`LL(1)` disambiguation before `[ Body ]`:** In `kernel kw: TypeExpr LowerIdent [ ... ]`, postfix `[DimSpec]` brackets attach to `TypeExpr` *before* the parameter name `LowerIdent`, whereas the `[` opening the method body always appears *after* `LowerIdent`.
- **Polymorphic `Float` specialization at `kernel` boundaries:** Inside a `kernel` `TypeExpr`, writing bare `Complex` or `Panel[P]` specializes any polymorphic `Float` leaves of that `shape` to `f32` (`8` bytes for `Complex`, `48` bytes per `Panel`), while writing `Complex f64` or `(Panel f64)[P]` (Step 2+) specializes all `Float` leaves to `f64` (`16` bytes / `96` bytes), leaving `i32`, `bool`, and concrete `f32`/`f64` slots unchanged.
- **Self-contained array dimensions (`DimSpec` — no `problems.json` dependency):**
  - Literal `f32[9]` fixes compile-time length `9`.
  - Unindexed `Complex[]` introduces a fresh anonymous runtime dimension for that parameter (`> 0`), while named `f64[N]` / `f64[N*N]` unifies dimensions across parameters: every symbolic `Ident` (`N`, `M`, `C`) appearing in a product (`f64[N*N]`, `Complex[N*M]`) binds linearly from its 1D `T[N]` parameter (or exact integer square root when `T[N*N]` is the sole occurrence of `N`), and generated C99/Metal/Swift entrypoints receive runtime `int` dimension arguments and verify all dimension equations before kernel execution.

---

## 2. Expression Grammar, Precedence & Differences From Smalltalk

### 2.1 Body Grammar & Statement Rules

```text
Body     := Temps? (Assign '.')* Expr '.'?
Temps    := '|' LowerIdent+ '|'
Assign   := (LowerIdent | TuplePat) ':=' Expr
TuplePat := '{' LowerIdent ('.' LowerIdent)+ '}'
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

User methods **cannot** invent new binary operator tokens; binary overloads on user `shape`s are restricted to the fixed 13 operators in Tiers 3–6 (`+ - * / % = ~= < > <= >= & |`).

### 2.3 Right-Nested Tuples (`{ e1. e2. ... }`)

`{ a. b. c }` is syntactic sugar for right-nested binary pairs `{ a. { b. c } }` (`KindPair`):

- Tuple arity beyond 2 is structural convention rather than a separate flat type: `{ first. rest } := { 1. 2. 3 }` is valid and binds `rest` to `{ 2. 3 }`.
- `{ x. y } := expr` destructures anonymous `Tuple`s **only**; destructuring a nominal `shape` with `{ ... } :=` is a compile error (use named slot readers `z re` or explicit `z asTuple`).
- For a $k$-slot `.lam` value `shape` ($k \ge 2$), `ShapeName fromTuple: t` unpacks `k - 1` right-nested `KindPair` spine nodes `{ s1. { s2. ... sk } }` and checks each against the declared `SlotTypeExpr`.

### 2.4 Differences From Smalltalk-80

| Construct | Smalltalk-80 / Pharo | Laminate Value Smalltalk |
|---|---|---|
| Top-level & static methods | Class-builder sends & `Class class >>` metaclasses | Declarative `import [as]`, `shape`, `kernel`, `Type >>` instance methods, and receiverless module methods |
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
   - Dispatch resolves **solely on the static receiver** (value type, `shape`, or static `Module`/import alias) over a strictly acyclic call DAG (`ValidateAndSortDAG`); recursion is a compile error.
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
| **Array SOACs** | `arr collect: [ :x \| ... ]`<br>`a with: b collect: [ :x :y \| ... ]`<br>`arr inject: init into: [ :acc :x \| ... ]`<br>`arr scan: init into: [ :acc :x \| ... ]` | `map`, `zip`, `reduce` (parallel sum-like, parallel selection/max/min-like, or sequential `scan`-replayed general fold), and `scan`. **yes**. |

### 4.2 `.lay` Runtime `T[N]` Buffer & Solver Stage Primitives *(Step 5 & Phases 2–3 — 13 Messages)*

`.lay` shares Value Smalltalk's grammar, `shape`s, `{ ... }` zero-copy buffer zip-tuples, module plies, and host-scalar `.lam` ply sends, adding 13 stage primitives (all **yes** under `lam grad`; runtime `n iota` in `.lay` produces a lazy index range `i32[N]` with `0` DRAM allocation for `n iota collect: [ :i | ... ]`):

| Message Signature | Types & Block Contract | Semantics & Reverse-Mode AD (`GRAD`: **yes**) |
|---|---|---|
| `buf collect: [ :a \| ... ]` | `A[N]` (or `n iota` / `{ buf1. view2 }`), `[:a \| A -> B] -> B[N]` | 1 fused `N`-thread dispatch; VJP runs `collect:` of ply VJP (`0` atomics). |
| `bufA with: bufB collect: [ :a :b \| ... ]` | `A[N]`, `B[N]`, `[:a :b \| A, B -> C] -> C[N]` | 1 fused `N`-thread zip dispatch; VJP runs `collect:` splitting `{ dA. dB }`. |
| `bufA with: bufB collect2d: [ :a :b \| ... ]` | `A[N]`, `B[M]`, `[:a :b \| A, B -> C] -> C[N*M]` | 1 fused `N * M` 2D dispatch; VJP runs two `reduce2dWith:init:into:` passes. |
| `buf shift3d: dims by: delta halo: mode` | `A[N]`, `{i32. i32. i32}`, `{i32. i32. i32}`, `#periodic\|#zero -> A[N]` | `0`-copy 3D view; adjoint is `shift3d: dims by: delta negated halo: mode`. |
| `buf inject: init into: [ :acc :a \| ... ]` | `A[N]`, `Acc`, `[:acc :a \| Acc, A -> Acc] -> Acc` | **Verified associative 2-pass GPU tree reduction** (see rule below); VJP broadcasts `dAcc` (sum) or one-hot scatters to winning index (selection). |
| `modes reduce2dWith: panels init: z into: [ :m :p \| ... ]` | `A[M]`, `B[P]`, `Acc` (float-only leaves), `[:m :p \| A, B -> Acc] -> Acc[M]` | **Additive 2D tree reduction** (`z + sum_p block(m, p)` via leafwise float `+` on `Acc`); VJP transposes `(M, P) -> (P, M)`. |
| `dest scatterAddFrom: src using: [ :a \| ... ]` | `C[N]`, `A[M]`, `[:a \| A -> {i32. C} \| {i32. C}[K]] -> C[N]` | Deterministic sort + segmented leafwise `+` reduction (CSR hoist when static); dual to `.lam` `at:`. |
| `mat luSolve: rhs` | `f64[N*N]`, `f64[N] -> f64[N]` | Deterministic dense $Ax = b$; VJP solves $A^T\lambda = \bar{x}$ reusing $LU$ factors. |
| `b pcgFrom: x0 tol: t maxIters: m operator: [ :x \| ... ] precond: [ :r \| ... ]` | `T[N]`, `T[N]`, `f64`, `i32`, `[:x \| T[N]->T[N]]`, `[:r \| T[N]->T[N]] -> T[N]` | Matrix-free SPD PCG (`FAULT_NOCONVERGE` on miss); VJP solves $A\lambda = \bar{x}$ (`0` steps taped). |
| `b bicgstabFrom: x0 tol: t maxIters: m operator: [ :x \| ... ] precond: [ :r \| ... ]` | Same signature as `pcgFrom:...` for nonsymmetric $A$ | Nonsymmetric BiCGSTAB; VJP synthesizes linear transpose `precondT:` and solves $A^T\lambda = \bar{x}$. |
| `x0 convergeTol: t maxIters: m step: [ :x \| ... ]` | `X`, `f64`, `i32`, `[:x \| X -> { X. f64 }] -> X` | Runs until `relRes <= t`; VJP uses Implicit Function Theorem $(I - J_x^T)\lambda = \bar{x}^*$. |
| `s0 evolveSteps: n checkpoints: k step: [ :s \| ... ]` | `S`, `i32`, `i32`, `[:s \| S -> S] -> S` | Ping-pong evolution; VJP uses fixed `k`-snapshot Revolve ring (`O(1)` memory). |
| `cond ifTrue: [ ... ] ifFalse: [ ... ]` | `bool`, `[-> R]`, `[-> R] -> R` | Host-dispatched conditional; VJP executes only the taken arm's backward stages. |

- **Associativity enforcement on `.lay` reductions (`inject:into:` & `reduce2dWith:init:into:`):**
  - `.lay` `inject:into:` **rejects non-associative folds at compile time** (such as `acc * 0.9 + x`) rather than silently computing wrong parallel answers or falling back to 1 GPU thread. After inlining helper plies (including user `Shape >> +`), every `.lay` `inject:into:` body must pass one of the compiler's two static associativity analyzers:
    1. **Identity-additive (`sum`-like):** `acc'` is leafwise `acc + delta(a)` (or `(cond) select: acc + delta(a) else: acc`), reduced across SIMD groups and threadgroups via leafwise float `+` (`0.0` identity) and added to `init` once at the root.
    2. **Selection (`max`/`min`-like):** `A` and `Acc` share the same type (or each leaf of `acc'` selects between `acc` and a candidate `cand(a)` independent of `acc` except through comparisons), combined across threadgroups by re-applying the selection comparator with deterministic tie-breaking toward the lower source index (**G5**).
  - `.lay` `reduce2dWith:init:into:` is strictly an **additive 2D sum** (`out[m] = init + sum_{p=0}^{P-1} block(m, p)`), requiring `Acc` to be a float scalar or a `.lam` `shape`/`Tuple` whose leaves are all `f32`/`f64`, combined via leafwise float `+` (matching standard `Complex >> +` / `Vec3 >> +` without calling arbitrary user methods during tree merges).

---

## 5. ANF Reverse-Mode AD (`lam grad`) & Selector Conventions

- **Shell-safe `-word` CLI target syntax (zero spaces, `>>`, or shell globs):**
  - Exported `kernel` entrypoints (no `-in` flag needed): `lam grad -corpus kochin.lay -word kernel.kochinRwWeights:modes:panels:` (or bare selector `-word kochinRwWeights:modes:panels:`).
  - Module-level plies (requiring `-in` for polymorphic input shapes): `lam grad -corpus complex.lam -word Module.fromPolarR:theta: -in "f32; f32"` (or `<Alias>.<selector>` when targeting an imported module alias).
  - Instance plies (requiring `-in`, e.g. `-in "Complex[4]; f32"`): `<Receiver>.<selector>` (`Float.cis`), using alphanumeric operator aliases for binary methods (`+`$\rightarrow$`add:`, `-`$\rightarrow$`sub:`, `*`$\rightarrow$`mul:`, `/`$\rightarrow$`div:`, `%`$\rightarrow$`mod:`, `=`$\rightarrow$`eq:`, `~=`$\rightarrow$`ne:`, `<`$\rightarrow$`lt:`, `>`$\rightarrow$`gt:`, `<=`$\rightarrow$`le:`, `>=`$\rightarrow$`ge:`, `&`$\rightarrow$`and:`, `|`$\rightarrow$`or:`, e.g. `Complex.mul:`).
  - **Higher-order plies:** Helper plies that take block parameters (invoking a parameter via `value...` or passing it to a SOAC / `ifTrue:ifFalse:`) are compile-time combinators differentiated after inlining at first-order call sites and **cannot** be standalone `-word` targets.
- **Collision-Free Nominal Cotangent `shape` & `ZeroCot` Slots:**
  For any first-order method of parameter count `k` (with prefix `<Tag>` = `<Receiver>` for instance plies, `Module` for module plies, or `Kernel` for `kernel` entrypoints), `lam grad` synthesizes:
  ```smalltalk
  shape <Tag>_<selectorWords>_<k>Grad {
      <SlotType_1> <dSlot_1>.
      ...
  }
  ```
  - **Collision-free stem `<Tag>_<selectorWords>_<k>`:** Joins `<Tag>`, each keyword/unary/alias word separated by `_`, and the explicit parameter arity `<k>` (unary `Float >> scale` $\rightarrow$ `Float_scale_0Grad`, keyword `Float >> scale:` $\rightarrow$ `Float_scale_1Grad`, `Complex >> normSq` $\rightarrow$ `Complex_normSq_0Grad` vs. `ComplexNorm >> sq` $\rightarrow$ `ComplexNorm_sq_0Grad`; overridable via `-name`). Any unindexed `T[]` parameter on `kernel` binds a fresh symbolic dimension `T[N_i]` shared across the generated `vjp:`, `Tape`, and `Grad` signatures so input and cotangent buffer lengths stay unified.
  - **Fixed slot list & `ZeroCot` for non-differentiable / opted-out buffers:**
    - Slots always list `dSelf` first for `Type >>` instance plies (omitted for `kernel`s and module plies), followed by `d<PascalParam>` for every parameter in declaration order.
    - By default (no `-active` flag), every float-bearing parameter is active (regardless of whether the body references it, so editing a method body never alters its `Grad` `shape`), while non-differentiable parameters (`i32`, `bool`, `i32[N]`, `bool[N]`, or `shape`s with no float leaves)—plus any parameter explicitly masked out via `-active 1,0,...`—receive slot type **`ZeroCot`** (`0` registers, `0` buffer bytes allocated, empty `@frozen public struct ZeroCot {}` in Swift).
  - Under `-keep-primal`, the combined VJP returns `{ primalOut. gradShape }`.
- **Combined VJP Selectors:**
  - Instance ply: unary `Recv >> msg` $\rightarrow$ `Recv >> msgVjp: dOut`; keyword `Recv >> kw1: a1 kw2: a2` $\rightarrow$ `Recv >> kw1: a1 kw2: a2 vjp: dOut`; binary `Recv >> * other` $\rightarrow$ `Recv >> mul: other vjp: dOut`.
  - Module ply: unary `msg` $\rightarrow$ `msgVjp: dOut`; keyword `kw1: a1 kw2: a2` $\rightarrow$ `kw1: a1 kw2: a2 vjp: dOut`.
  - Exported `kernel`: unary `kernel msg` $\rightarrow$ `kernel msgVjp: OutType dOut`; keyword `kernel kw1: T1 a1 kw2: T2 a2` $\rightarrow$ `kernel kw1: T1 a1 kw2: T2 a2 vjp: OutType dOut`.
- **Split Forward/Backward (`-split`) Selectors & Nominal Tape `shape`:**
  Synthesizes `shape <Tag>_<selectorWords>_<k>Tape { ... }` (using `ZeroCot empty` when no primal values need saving):
  - **Forward** (appends `Fwd` to the first selector word while keeping all remaining keywords, returning `{ primalOut. tape }`):
    - Instance ply: `Float >> cis` $\rightarrow$ `Float >> cisFwd`; `Complex >> * other` $\rightarrow$ `Complex >> mulFwd: other`
    - Module ply: `fromPolarR: r theta: th` $\rightarrow$ `fromPolarRFwd: r theta: th`
    - Exported `kernel`: `kernel solve: f64[N*N] a rhs: f64[N] b` $\rightarrow$ `kernel solveFwd: f64[N*N] a rhs: f64[N] b`
  - **Backward** (returns `<Tag>_<selectorWords>_<k>Grad`):
    - For **instance & module helper plies**: `<Tag>_<selectorWords>_<k>Tape >> bwd: dOut`.
    - For **`kernel` entrypoints**: `kernel <selectorWords>_<k>_bwd: <TapeShape> tape dOut: <OutType> dOut` (e.g. `solve:rhs:` $\rightarrow$ `kernel solve_rhs_2_bwd: Kernel_solve_rhs_2Tape tape dOut: f64[N] dOut` vs. `solve:tol:` $\rightarrow$ `kernel solve_tol_2_bwd:...`), preventing prefix collisions while keeping both halves exported `kernel` entrypoints.
- **Idempotent `lam grad -write`:** Re-running `lam grad -write` on a corpus that already contains the target's generated `...Grad` / `...Tape` `shape`s and VJP/Fwd/Bwd definitions **replaces those generated declarations in place** rather than appending duplicate definitions.

---

## 6. Identifier-Length-Invariant Static Cost Ledger (`L_static`)

`lam stats` prices structural AST nodes rather than identifier length, and is **re-baselined in Phase 1 Step 1** (values are not directly comparable to v1's sigil-based `L_static`, whereas `W_dyn` remains directly comparable):

- **`0.00` (declarations & type metadata):** comments, `import '...' [as Name]`, `| temps |` declaration bars, `shape` slot type annotations, and `kernel` parameter `TypeExpr` annotations.
- **`0.05` (`L_plumbing` — zero-SSA wiring):** local/parameter/`self` reads (when `self` is a value receiver), `ZeroCot` literals, `:=` bindings (`0.05` per bound identifier), `{ ... }` tuple pack/destructure elements (`0.05` per element), `shape` slot reads (`self re`), `shape` constructor argument slots (`0.05` per slot), and block `:param` declarations (`0.05` per param). `shape` declarations pay `0.15` framing, and top-level `Const := expr.` definitions pay `0.15` framing plus `expr`'s AST cost. *(Static `Module` / `self`-as-module / import-alias qualifiers on module ply sends pay `0.00`, as the send itself pays `1.00` below.)*
- **`L_compute`:**
  - `1.00`: `Int`, `Float`, and `Bool` literals; **reads of top-level capitalized constants (`Gauss9`)** *(priced identically to a literal so hoisting single scalar literals into globals cannot game `L_static`, while multi-op constant expressions/tables still amortize their internal AST cost)*; user ply sends (both `Type >>` instance plies and module plies); `+ - * negated`, `f32 f64`, `= ~= < > <= >= not & |`, `select:else:`, `iota length at: rotate: sliceFrom:dropLast: shift3d:...`, `value...`.
  - `1.50`: SOACs & control combinators (`collect:`, `with:collect:`, `with:collect2d:`, `inject:into:`, `scan:into:`, `ifTrue:ifFalse:`, and `.lay` stage messages).
  - `3.00`: `/`, `%`, `sqrt`, `exp`, `sin`, `cos`.
  - Definition framing: `+2.00` per helper ply (instance or module), `+1.00` per `kernel` entrypoint.
- **Dynamic Cost (`W_dyn`):** Counts exact VM-executed hardware ALU (`1.0`), `at:` (`1.5`), and SFU (`4.0`; Step 2+ `f64` ALU `6.0`, SFU `28.0`) ops per primary item. Compiler-synthesized `fault_bits` tainting carries `0` `W_dyn` cost.
