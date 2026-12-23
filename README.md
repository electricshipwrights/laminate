# Laminate

**Write numerical kernels as plain math. Get fast C, Metal GPU shaders, and gradients.**

Laminate is a small, Scala-flavored language for numerical computing, and `lam` is its compiler. You describe the math once, and `lam` can:

- **run it on the CPU or GPU**, by generating C99 and Apple Metal code;
- **differentiate it**, by synthesizing reverse-mode gradients for anything marked `@grad`;
- **call it from Swift**, through typed Swift 6 bindings;
- **check it**, by comparing backends against each other and gradients against finite differences.

It's a good fit for simulation, geometry, and shape optimization: problems where you want GPU speed and trustworthy derivatives without writing shaders or adjoints by hand. The language is kept small and the checks are automated so that both people and LLM coding agents can work in it productively.

> Laminate is under active development, and the language and generated APIs may still change.

## A first kernel

A Laminate package is a pair of files. Here's one that computes the energy stored in a collection of springs.

The **ply**, `springs.lam`, is the math for a single element. It has no type annotations, so the same code works in 32- or 64-bit precision:

```scala
package springs

import stdlib.math.*

case class Spring(stretch, stiffness) {
  def energy = 0.5 * stiffness * stretch.sq
}
```

The **layup**, `springs.lay`, is typed. It says how that math is applied across whole buffers:

```scala
package springs

@grad
kernel def totalEnergy[N](springs: Buf[Spring[F32], N]): F32 = {
  springs.map { s => s.energy }.sum
}
```

`N` is known only at runtime, so one compiled kernel handles any number of springs. `@grad` asks for the derivative of the energy with respect to every input.

## Try it

You'll need Go 1.23.3 or newer to install `lam`:

```bash
go install github.com/electricshipwrights/laminate/cmd/lam@latest
```

Save the two files above, and add a test case in `problems.json`. Each spring lists its fields by name:

```json
[
  {
    "id": "totalEnergy",
    "tests": [
      {
        "in": [[
          { "stretch": 1.0, "stiffness": 2.0 },
          { "stretch": 2.0, "stiffness": 3.0 }
        ]],
        "out": 7.0
      }
    ]
  }
]
```

Run the test in Laminate's built-in interpreter, which needs no other tools:

```bash
lam check -corpus springs.lay -problems problems.json -all
```

On a Mac with Xcode or its command line tools, you can also test the gradients and compare every backend, GPU included:

```bash
lam check -corpus springs.lay -problems problems.json -all -grad -backend all
```

### Call it from Swift

```bash
lam compile -target swift -out Generated springs.lay
```

Add the generated Swift files to your project, and the kernel and its gradient are ordinary function calls:

```swift
let kernels = try SpringsKernels()
let springs = [
    Spring<Float>(stretch: 1, stiffness: 2),
    Spring<Float>(stretch: 2, stiffness: 3),
]

let energy = try kernels.totalEnergy(springs: springs)                 // 7.0
let grad = try kernels.totalEnergy.vjp(springs: springs, dOut: 1)      // grad.springs[0].stretch == 2.0
```

### Generate C and Metal

```bash
lam compile -corpus springs.lay -entry totalEnergy -out build
```

This writes `kernel.h`, `kernel.c`, and `kernel.metal`, along with small benchmark programs.

The C code can use multiple cores. That's automatic on macOS; on Linux, compile it with `-fopenmp` or `-pthread -DLAM_USE_PTHREADS`. Set `LAM_THREADS` to choose the number of threads.

## What's in the language

- **Value types:** `case class`es, tuples, and fixed-size arrays that compile down to plain registers, with no runtime objects.
- **Buffers and views:** 1D and 2D buffers with runtime sizes, plus lazy views that let you control what gets fused and what gets stored.
- **Parallel operations:** `map`, `zip`, `sum`, `fold`, `reduce2d`, `tabulate2d`, `scatterAdd`, and 3D stencils with periodic or zero boundaries.
- **Differentiable solvers:** dense LU, conjugate gradient, BiCGSTAB, fixed-point iteration, and checkpointed time stepping.
- **Double precision on the GPU:** Metal has no native 64-bit floats, so Laminate emulates `F64` with pairs of 32-bit values.
- **Explicit faults:** problems such as out-of-bounds reads and solvers that don't converge are reported to the caller.

## The `lam` command

| Command | What it does |
|---|---|
| `lam check` | Type-checks a package and runs its tests, optionally across backends and with gradient checks |
| `lam compile` | Generates C99 and Metal, or Swift bindings with `-target swift` |
| `lam grad` | Prints the synthesized gradient code so you can read it |
| `lam stats` | Reports operation counts, GPU dispatches, and memory use |
| `lam primitives` | Lists the built-in operations and their gradient support |

Run `lam <command> -h` for the options.

### Platform support

| | macOS | Linux |
|---|:---:|:---:|
| Compiler and interpreter | ✓ | ✓ |
| C99 backend (needs a C compiler) | ✓ | ✓ |
| Metal backend and running Swift bindings | ✓ | – |

## Learn more

- **Examples:** [`examples/stencil3d`](examples/stencil3d/) is a short 3D heat diffusion step. [`examples/geometry`](examples/geometry/) covers polygon area, quadrature, wave spectra, and differentiable root-finding.
- **[Language specification](docs/language.md):** the full syntax, type rules, and gradient semantics.
- **[laminate-physics](https://github.com/electricshipwrights/laminate-physics):** larger simulations written in Laminate, including hydrodynamics, turbulence, and two-phase flow.

## Working on Laminate

```bash
git clone https://github.com/electricshipwrights/laminate
cd laminate
go build -o lam ./cmd/lam
go test ./...
```

Tests that need Metal or Swift are skipped where those aren't available.

| Directory | Contents |
|---|---|
| [`cmd/lam`](cmd/lam/) | The command-line tool |
| [`pkg/ast`](pkg/ast/) | Parsers, package loading, and type checking |
| [`pkg/lam`](pkg/lam/) | Interpreter, automatic differentiation, code generation, and verification |
| [`stdlib`](stdlib/) | Standard library for math, complex numbers, 3D vectors, and root-finding, bundled into `lam` |
| [`examples`](examples/) | Example packages with test cases |

## License

Laminate is available under the [MIT License](LICENSE).
