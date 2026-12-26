# Laminate

Laminate is a small Scala-flavored language for numerical kernels, and `lam` is its compiler. It compiles packages to C99 and Apple Metal compute shaders, synthesizes reverse-mode gradients for `@grad` functions, generates Swift 6 bindings, and checks backends against each other and gradients against finite differences.

It is aimed at simulation, computational geometry, and shape optimization. The language surface is kept small and verification is built into the CLI so that both people and coding agents can write and test kernels reliably.

> Laminate is under active development; the language and generated APIs may still change.

## Example

A Laminate package is a pair of files: a **ply** (`.lam`) for per-element math, and a **layup** (`.lay`) for concrete types and buffer operations. Here is a 3D spring network that computes total elastic potential energy over a mesh of nodes and springs.

`springs.lam` has no type annotations, so the same definitions specialize to `F32` or `F64`:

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

`springs.lay` fixes the field types of `Spring` and defines the kernel over runtime-sized buffers:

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

`N` and `M` are runtime dimensions, so one compiled kernel handles any number of nodes and springs. `.view` fuses the per-spring map into `.sum` without allocating an intermediate buffer. `@grad` synthesizes the reverse-mode derivative with respect to the floating-point inputs: node gradients are scatter-added back onto shared vertices (giving the negative net force on each node), and integer fields (`a`, `b`) are omitted from the synthesized `Spring.Cot` cotangent struct.

## Try it

Install `lam` (requires Go 1.23.3 or newer):

```bash
go install github.com/electricshipwrights/laminate/cmd/lam@latest
```

Save the two files above and add a test case in `problems.json`:

```json
[
  {
    "id": "totalEnergy",
    "tests": [
      {
        "in": [
          [
            { "x": 0.0, "y": 0.0, "z": 0.0 },
            { "x": 2.0, "y": 0.0, "z": 0.0 },
            { "x": 2.0, "y": 3.0, "z": 0.0 }
          ],
          [
            { "a": 0, "b": 1, "restLength": 1.0, "stiffness": 2.0 },
            { "a": 1, "b": 2, "restLength": 1.0, "stiffness": 3.0 }
          ]
        ],
        "out": 7.0
      }
    ]
  }
]
```

Run the test in the built-in interpreter (no external toolchain required):

```bash
lam check -corpus springs.lay -problems problems.json -all
```

On macOS with Xcode or Command Line Tools installed, you can also verify gradients against finite differences and compare all backends (VM, C99, `c-emu`, and Metal):

```bash
lam check -corpus springs.lay -problems problems.json -all -grad -backend all
```

### Call it from Swift

```bash
lam compile -target swift -out Generated springs.lay
```

Add the generated files to a Swift 6 target:

```swift
let kernels = try SpringsKernels()
let nodes = [
    SpringsKernels.Vec3<Float>(x: 0, y: 0, z: 0),
    SpringsKernels.Vec3<Float>(x: 2, y: 0, z: 0),
    SpringsKernels.Vec3<Float>(x: 2, y: 3, z: 0),
]
let springs = [
    Spring(a: 0, b: 1, restLength: 1, stiffness: 2),
    Spring(a: 1, b: 2, restLength: 1, stiffness: 3),
]

let energy = try kernels.totalEnergy(nodes: nodes, springs: springs)            // 7.0
let grad = try kernels.totalEnergy.vjp(nodes: nodes, springs: springs, dOut: 1)
// grad.nodes[1] == Vec3(x: 2, y: -6, z: 0)
// grad.springs[0] == Spring.Cot(restLength: -2, stiffness: 0.5)
```

### Generate C and Metal

```bash
lam compile -corpus springs.lay -entry totalEnergy -out build
```

This writes `kernel.h`, `kernel.c`, and `kernel.metal`, along with standalone benchmark harnesses (`bench_c` and `bench_metal`).

The C99 backend parallelizes across CPU cores using Grand Central Dispatch on macOS; on Linux, compile with `-fopenmp` or `-pthread -DLAM_USE_PTHREADS`. Set `LAM_THREADS` to control the thread count.

## Language overview

- **Value types:** `case class`es, tuples, and fixed-size arrays (`Arr`) that compile to flat registers with no heap allocation or runtime objects.
- **Buffers and views:** 1D (`Buf`) and 2D (`Buf2D`) runtime-sized buffers, paired with lazy `View`s to control kernel fusion vs. materialized stages.
- **Parallel operations:** `map`, `zip`, `sum`, `fold`, `reduce2d`, `tabulate2d`, deterministic `scatterAdd`, and 3D stencils (`shift3d`) with periodic or zero boundaries.
- **Differentiable solvers:** dense LU (`luSolve`), matrix-free `pcg` and `bicgstab`, implicit fixed-point iteration (`converge`), and checkpointed time stepping (`evolve`).
- **Double precision on Metal:** `F64` is emulated on the GPU using 2-limb (`df64`) 32-bit float pairs.
- **Explicit faults:** division by zero, domain errors, non-finite values, out-of-bounds reads, and non-convergent solvers are returned to the caller via a fault bitmask.

## The `lam` CLI

| Command | Description |
|---|---|
| `lam check` | Type-checks a package and runs tests, optionally across backends and with finite-difference gradient checks |
| `lam compile` | Generates C99 and Metal, or Swift 6 bindings with `-target swift` |
| `lam grad` | Prints the synthesized reverse-mode gradient code for inspection |
| `lam stats` | Reports static/dynamic op counts, GPU dispatches, and memory usage |
| `lam primitives` | Lists built-in operations and their `@grad` support |

Run `lam <command> -h` for options.

### Platform support

| | macOS | Linux |
|---|:---:|:---:|
| Compiler and interpreter | ✓ | ✓ |
| C99 backend (requires a C compiler) | ✓ | ✓ |
| Metal backend and running Swift bindings | ✓ | – |

## Documentation and examples

- **[Lam Studio Manual](https://electricshipwrights.github.io/laminate/studio.html):** native macOS Metal physics, CAD & MCP workbench (`Lam Studio.app`) with 25 bundled `laminate-physics` solvers.
- **Examples:** [`examples/stencil3d`](examples/stencil3d/) (3D periodic heat diffusion) and [`examples/geometry`](examples/geometry/) (polygon area, Gaussian quadrature, wave spectra, and differentiable root-finding).
- **[Language specification](docs/language.md):** syntax, type rules, fusion semantics, and gradient behavior.
- **[laminate-physics](https://github.com/electricshipwrights/laminate-physics):** larger simulations written in Laminate, including hydrodynamics, turbulence, and two-phase flow.

## Development

```bash
git clone https://github.com/electricshipwrights/laminate
cd laminate
go build -o lam ./cmd/lam
go test ./...
```

Tests that require Metal or Swift are skipped where unavailable.

| Directory | Contents |
|---|---|
| [`cmd/lam`](cmd/lam/) | Command-line tool |
| [`pkg/ast`](pkg/ast/) | Parsers, package loader, and type checker |
| [`pkg/lam`](pkg/lam/) | Interpreter, automatic differentiation, code generation, and verification |
| [`stdlib`](stdlib/) | Bundled standard library (`math`, `complex`, `vec3`, `pegasus`) |
| [`examples`](examples/) | Example packages with test fixtures |

## License

Laminate is available under the [MIT License](LICENSE).
