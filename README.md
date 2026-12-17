# Laminate — Agent-Native Stratified `.lam` (Ply) & `.lay` (Layup) GPU & Reverse-Mode AD Compiler

**Laminate** (`.lam` + `.lay`, CLI `lam`) is a stratified Scala-lite value, array, and multi-stage GPU pipeline language targeting **64-bit IEEE C99 (`clang -O3 -ffp-contract=off`)**, **CPU split-precision emulation (`c-emu`)**, and **Apple Metal GPU compute shaders (`MTLMathModeSafe`, `F32` + 2-limb `df64` `F64`)**, designed so engineers and LLM coding agents can author, verify, differentiate, and fuse numerical kernels with concise algebraic syntax, auto-lifted `case class` value structs, runtime-sized `Buf[T, N]` / `Buf2D[T, M, N]` multi-buffers, in-memory `@grad` reverse-mode AD, and zero runtime object or closure overhead.

**Laminate** stratifies untyped precision-polymorphic per-thread **plies** (`.lam`, 0-SSA-op `SymVal` SROA unboxing + `x.solves(resTol) { ... }` implicit-function-theorem AD) from typed multi-stage runtime-`[N]` GPU **layups** (`.lay`, zero-copy `View[T, N]`, `.toBuf`, `.unzipToBuf`, `tabulate2d`, verified-associative 2-pass tree-reduced `.fold` / `.sum`, 2D split-K `.reduce2d`, zero-copy `Halo.Periodic` / `Halo.Zero` `.shift3d`, and host-dispatched `if (...) ... else ...`)—treating `foo.lam` and `foo.lay` as the two halves of a single package.

- **Language Specification:** **[`docs/language.md`](docs/language.md)**
- **Roadmap:** **[`docs/roadmap.md`](docs/roadmap.md)**
- **Companion Physics & 3D CFD Simulations Corpus:** **[`electricshipwrights/laminate-physics`](https://github.com/electricshipwrights/laminate-physics)** — 3D hydrostatics, Kochin/Kelvin wave spectra, reverse-mode AD shape optimization, 3D D3Q19-SA URANS, 3D CICSAM-MULES VOF, two-phase `interFoam`, and 4-image Katz–Plotkin / Froude panel solvers.

---

## Quickstart & CLI (`lam`)

```bash
# Install directly via Go, or build locally from source (bundles stdlib/*.lam inside the binary)
go install github.com/electricshipwrights/laminate/cmd/lam@latest

# Run the parser, typechecker, VM, reverse-mode AD, and multi-backend compiler test suite
go test ./...
go build -buildvcs=false -o lam ./cmd/lam

# 1. List all .lam value primitives + .lay stage primitives and their @grad AD behavior
./lam primitives

# 2. Verify multi-backend parity, G5 repeat determinism, G6 fault_bits, and exhaustive G4 gradients (-grad)
./lam check -corpus examples/geometry/geometry.lay -problems examples/geometry/problems.json -all -backend both
./lam check -corpus examples/geometry/geometry.lay -problems examples/geometry/problems.json -all -grad -backend all
./lam check -corpus examples/stencil3d/heat3d.lay -problems examples/stencil3d/problems.json -all -grad -backend all

# 3. Profile static cost (L_static), .lay stage dispatches / DRAM / peak RAM, and dynamic hardware ops (W_dyn)
./lam stats -corpus examples/geometry/geometry.lay -problems examples/geometry/problems.json

# 4. Inspect paste-safe @synthesized reverse-mode AD (Tape, Grad, .fwd, .bwd, .vjp) for @grad functions/kernels
./lam grad -word waveSpectrumWeights examples/geometry/geometry.lay
./lam grad -word heatStep examples/stencil3d/heat3d.lay

# 5. Compile a runtime-[N] .lay kernel or multi-stage layup to standalone C99 (-O3) and Apple Metal (no -dims required!)
./lam compile -corpus examples/geometry/geometry.lay -entry waveSpectrumWeights -out /tmp/wave_metal
./lam compile -corpus examples/stencil3d/heat3d.lay -entry heatStep -out /tmp/heat3d
```

---

## Repository Layout

- [`stdlib/`](stdlib/) — Bundled precision-polymorphic `.lam` standard library (`stdlib.math`, `stdlib.complex`, `stdlib.vec3`, `stdlib.pegasus`), embedded directly into the `lam` binary via `embed.FS`.
- [`pkg/ast/`](pkg/ast/) — Stratified Scala-lite `.lam` and typed `.lay` lexer, recursive-descent parsers, multi-file package loader (`package`, `import`, companion `.lam`+`.lay` pairing), Pass-0/Pass-1 type & dimension checker, monomorphizer, acyclic DAG sorter, and identifier-length-invariant static cost ledger.
- [`pkg/lam/`](pkg/lam/) — Nominal `case class` & symbolic dimension resolver (`types.go`), value-carried `FaultMask` & `RuntimeFaultError` diagnostics (`fault.go`), 64-bit partial evaluator with `KnownFault` & budgeted fold unrolling (`peval.go`), 64-bit VM & `W_dyn` profiler (`vm.go`), `.lay` stage IR, associativity analyzer, native struct/multi-buffer VM, runtime-`[N]` C99/`c-emu`/Metal compilers & in-memory `@grad` synthesis (`lay.go`, `lay_assoc.go`, `lay_vm.go`, `lay_compile.go`, `lay_compile_reduce_metal.go`, `scala_grad.go`, `scala_grad_print.go`, `lay_grad.go`, `lay_grad_check.go`), shared C99/Metal `df64` double-float runtime (`df64_runtime.go`), `SymVal` SROA C99/`c-emu`/Apple Metal codegen (`compile.go`), G2/G3/G5/G6 verifier (`bench.go`), `0_adj`-pruned ANF reverse-mode AD + `x.solves` IFT AD (`grad.go`, `grad_selfold.go`, `gradsupport.go`), and exhaustive 4-step central-FD G4 verifier (`grad_check.go`).
- [`cmd/lam/`](cmd/lam/) — Unified `lam` CLI (`primitives`, `check`, `stats`, `compile`, `grad`).
- [`examples/`](examples/) — Self-contained domain-agnostic paired `.lam` + `.lay` packages and test fixtures ([`examples/geometry/`](examples/geometry/) for 2D/3D quadrature, complex phasors, 2D `df64` `.reduce2d` wave spectra & Pegasus root-finding; [`examples/stencil3d/`](examples/stencil3d/) for 3D periodic `.shift3d` multi-stage heat diffusion).
