# Laminate

A small Scala-like language for numerical kernels targeting C99, Rust, and Apple Metal, with built-in reverse-mode gradients — paired with **[Lam Studio](https://electricshipwrights.github.io/laminate/studio.html)**, a native macOS Metal viewer for `lamx view`, and **[laminate-physics](https://github.com/electricshipwrights/laminate-physics)**, a marine hydrodynamics solver suite and cross-platform Rust CLI (`lamx`).

**[Language Overview](https://electricshipwrights.github.io/laminate/)** · **[Lam Studio Guide](https://electricshipwrights.github.io/laminate/studio.html)** · **[Language Spec](docs/language.md)** · **[laminate-physics](https://github.com/electricshipwrights/laminate-physics)**

> Laminate is under active development; the language and generated APIs may still change.

---

## Two kinds of file

A Laminate package is a pair of files with the same name in the same directory: a **ply** (`.lam`) for untyped, precision-polymorphic per-thread math, and a **layup** (`.lay`) for concrete types, buffer stages, and `@grad` kernels. Both use pure expression syntax — no `var`, no `while`, and no recursion — so every program compiles to a static graph the compiler can inline, specialize, and differentiate.

| | `.lam` (ply) | `.lay` (layup) |
|---|---|---|
| **Holds** | Per-thread math: value types, methods, helpers, constant tables | Stages over buffers, exported `kernel def`s, `@grad` declarations |
| **Types** | None written; precision is decided at each call site | Required on every header (`F32`, `F64`, `I32`, `Bool`, `Arr`, `View`, `Buf`, `Buf2D`) |
| **Loops** | Fixed-size (`foldLeft`, `scan`, `map`) | Runtime-sized `[N]` (`map`, `fold`, `sum`, `reduce2d`, `tabulate2d`, `shift3d`) |
| **Memory** | Registers only | Explicit in the types (`View` = fused, `Buf` = materialized) |

### Example

Here is a 3D spring network that computes total elastic potential energy over runtime-sized buffers of nodes and springs.

`springs.lam` (untyped per-element math):

```scala
package springs

import stdlib.math.*
import stdlib.vec3.*

case class Spring(a, b, restLength, stiffness) {
  def energyBetween(pa, pb) = {
    val dist = (pb - pa).normSq.sqrt
    val stretch = dist - restLength
    0.5 * stiffness * stretch.sq
  }
}
```

`springs.lay` (typed kernel):

```scala
package springs

import stdlib.vec3.*

case class Spring(a: I32, b: I32, restLength: F32, stiffness: F32)

@grad
kernel def totalEnergy[N, M](
  nodes:   Buf[Vec3[F32], N],
  springs: Buf[Spring, M],
): F32 = {
  springs.view.map { s =>
    s.energyBetween(nodes(s.a), nodes(s.b))
  }.sum
}
```

`.view` fuses the per-spring map into `.sum` with zero intermediate allocation. `@grad` synthesizes the reverse-mode derivative (`totalEnergy.fwd`, `totalEnergy.bwd`, `totalEnergy.vjp`): node gradients scatter-add cleanly back onto shared vertices, and integer fields (`a`, `b`) are omitted from the synthesized cotangent struct.

---

## Views, buffers, gradients & faults

- **Cost is in the type:** `View[T, N]` is lazy and costs nothing (`buf.view`, `zip`, `map`, `shift3d`); `Buf[T, N]` is materialized memory written by a GPU dispatch (`.toBuf`, `buf.map`, `tabulate2d`). `lam stats` reports static and dynamic dispatch counts and memory traffic.
- **Generated gradients (`@grad`):** Mark any `.lay` function `@grad` to get `f.fwd`, `f.bwd`, `f.vjp`, `f.Tape`, and `f.Grad`, inspectable via `lam grad` and verified against central finite differences via `lam check -grad`. Custom derivatives (`grad f { ... }`) and implicit differentiation (`x.solves(tol) { ... }`) are supported too.
- **Differentiable solvers:** Dense `Solver.luSolve`, matrix-free `Solver.pcg` and `Solver.bicgstab`, implicit fixed-point `Solver.converge`, deterministic `scatterAdd`, and checkpointed time stepping via `Solver.evolve`.
- **Four execution backends & safe Rust bindings:** **VM** (interpreter), **C99** (`clang -O3`, 64-bit reference), **c-emu** (CPU emulation of Metal's `df64` 2-limb float arithmetic), and **Metal** (Apple GPUs). `lam check -backend all` cross-checks all four for agreement, bit-identical repeatability, and matching faults. `lam compile -target rust` emits typed Rust bindings backed by `lam-rt`, unifying C99 CPU (macOS and Linux) and Apple Metal GPU (macOS) behind one `Runtime` and `Buffer<T>` API.
- **No traps, no silent NaNs:** Divide-by-zero, domain errors, non-finite values, out-of-bounds indexing, and non-convergent solves set flags in a shared 32-bit `fault_bits` word (`DIV_ZERO`, `DOMAIN`, `NONFINITE`, `OOB`, `NOCONVERGE`). Guarded branches (`select`, `&&`, `||`) only record faults on the chosen arm.

---

## Lam Studio (macOS Metal Viewer)

**[Lam Studio](https://electricshipwrights.github.io/laminate/studio.html)** is a lightweight native Apple Silicon macOS Metal viewer backing **`lamx view`** from [laminate-physics](https://github.com/electricshipwrights/laminate-physics). It listens on a user-only Unix domain socket and opens interactive Metal windows for 3D meshes (`.stl`/`.obj`), live `sdf_raymarch` 3D SDF+wave raymarching, animated wave playback, Retina 2D plots, and supersampled PNG/H.264 MP4 capture.

```bash
# Install Lam Studio (macOS arm64 viewer)
curl -fsSL https://github.com/electricshipwrights/laminate/releases/download/studio-latest/install.sh | bash
open -a "Lam Studio"

# Drive interactive views from the `lamx` CLI (laminate-physics)
lamx view status
lamx view mesh hull.stl --id hull_mesh --title "Hull"
lamx view sdf hull_sdf --wave wake.wave.json --mode shaded --show-lines
lamx view plot gz.table.json --x heel_deg --y gz_m --id gz_plot
```

See the **[Lam Studio guide](https://electricshipwrights.github.io/laminate/studio.html)** for setup and keyboard/mouse controls, or [`runtime/README.md`](runtime/README.md) for building from source and headless CI mode.

---

## Quickstart (`lam` CLI)

Install `lam` (requires Go 1.23+):

```bash
go install github.com/electricshipwrights/laminate/cmd/lam@latest
```

Or build from a local checkout and run the included examples:

```bash
git clone https://github.com/electricshipwrights/laminate
cd laminate
go build -o lam ./cmd/lam
go test ./...

# List .lam and .lay primitives and their @grad support
./lam primitives

# Check examples across all backends, including finite-difference gradient checks
./lam check -corpus examples/stencil3d/heat3d.lay -problems examples/stencil3d/problems.json -all -grad -backend all
./lam check -corpus examples/geometry/geometry.lay -problems examples/geometry/problems.json -all -grad -backend all

# Inspect dispatches & memory traffic, or print the synthesized gradient
./lam stats -corpus examples/stencil3d/heat3d.lay -problems examples/stencil3d/problems.json
./lam grad -word heatStep examples/stencil3d/heat3d.lay

# Compile to Rust (C99 + Metal), C99 + Metal bench, Swift 6 bindings, or a .lamp bundle
./lam compile -target rust -corpus examples/stencil3d/heat3d.lay -out /tmp/heat3d_rust
./lam compile -corpus examples/stencil3d/heat3d.lay -entry heatStep -out /tmp/heat3d
./lam compile -target swift -corpus examples/stencil3d/heat3d.lay -out /tmp/heat3d_swift
./lam compile -target lamp -bundle heat3d -out /tmp/heat3d.lamp examples/stencil3d/heat3d.lay
```

| Command | Description |
|---|---|
| `lam check` | Type-check a package and run tests across backends and against finite-difference gradients |
| `lam compile` | Generate Rust crates (`-target rust`), C99 + Metal, `.lamp` bundles (`-target lamp`), or Swift 6 bindings (`-target swift`) |
| `lam grad` | Print synthesized reverse-mode gradient code |
| `lam stats` | Report static and dynamic dispatch counts and memory traffic |
| `lam primitives` | List built-in operations and `@grad` support |

### Platform support

| | macOS | Linux |
|---|:---:|:---:|
| Compiler and interpreter (`lam`) | ✓ | ✓ |
| C99 & Rust CPU backend (`-target rust`, requires a C compiler) | ✓ | ✓ |
| Metal GPU backend, `.lamp` bundles, Swift 6 bindings & Lam Studio | ✓ | – |

---

## Repository layout

| Directory | Contents |
|---|---|
| [`cmd/lam`](cmd/lam/) | `lam` CLI |
| [`pkg/ast`](pkg/ast/) | Parsers, package loader, and type checker |
| [`pkg/lam`](pkg/lam/) | Interpreter, `@grad` differentiation, code generation, and verification |
| [`runtime`](runtime/) | Native macOS Metal viewer runtime (`LamCore` & `lam-stage` / Lam Studio) |
| [`stdlib`](stdlib/) | Bundled standard library (`math`, `complex`, `vec3`, `pegasus`) |
| [`examples`](examples/) | Example packages (`stencil3d`, `geometry`) with test fixtures |
| [`docs`](docs/) | GitHub Pages site (`index.html`, `studio.html`) and [language specification](docs/language.md) |

## License

Laminate is available under the [MIT License](LICENSE).
