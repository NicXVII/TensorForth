# TensorForth

An interpreter, written in C, for a small stack-based language that works directly on tensors. It is inspired by Forth, and its numeric operations run in parallel with OpenMP.

A few characters are enough to process an image. This program blurs a photo with a 5×5 averaging kernel:

```forth
"examples/cray-2.pgm" ( [ 5 5 ] [ 0.04 ] f c "examples/cray-2-blurred.pgm" )
```

| Original | Blur |
|:---:|:---:|
| ![Original photo of a Cray-2](docs/images/original.png) | ![Blurred photo](docs/images/blurred.png) |
| **Edge detection** | **Threshold** |
| ![Edges of the photo](docs/images/edges.png) | ![Black and white version of the photo](docs/images/threshold.png) |

All of these images were produced by the programs in [`examples/`](examples).

## Features

- 31 single-character operators: arithmetic, comparison, logic, matrix product, 2D convolution, reshaping, stack manipulation and I/O
- Element-wise operations, reductions, matrix product and convolution parallelized with OpenMP
- Reference-counted tensors: duplicating a tensor on the stack does not copy its data
- Tensors loaded from disk through `mmap`, without copying them into a buffer
- Reads and writes binary PGM (grayscale) images
- Explicit errors for missing operands, wrong types and incompatible shapes, with a non-zero exit code

## Getting started

You need `make` and GCC with OpenMP support. On macOS, install OpenMP with `brew install libomp`.

```bash
git clone https://github.com/NicXVII/TensorForth.git
cd TensorForth
make
./tensorforth examples/duplicate.tensorforth
```

```
Tensor(shape=[2], data=[10.0000, 10.0000])
```

| Command | What it does |
|---|---|
| `make` | Builds the `tensorforth` executable |
| `make examples` | Runs every example program |
| `make test` | Runs the stack and lexer smoke tests |
| `make clean` | Removes the build output |

Run the examples from the project root, because their image paths are relative to it.

## The language

A program is a sequence of tokens separated by whitespace and read from left to right. Tensors and strings are pushed onto the stack; operators take their operands from the top of the stack and push the result.

```forth
[ 1 2 3 ] [ 4 5 6 ] + p
```

This pushes two vectors, adds them and prints `Tensor(shape=[3], data=[5.0000, 7.0000, 9.0000])`.

Tensors hold single-precision floats and have one or two dimensions. The spaces inside the brackets are required. A literal is always 1D, so a matrix is made by reshaping one: `[ 1 2 3 4 ] [ 2 2 ] r`.

### Operators

The stack effect is written `( before -- after )`, with the top of the stack on the right.

| Operator | Stack effect | Description |
|:---:|---|---|
| `+` `-` `*` | `( b a -- a∘b )` | Element-wise arithmetic |
| `<` `>` `=` | `( b a -- a∘b )` | Element-wise comparison, giving 1.0 or 0.0 |
| `&` `\|` | `( b a -- a∘b )` | Element-wise AND and OR on 0/1 tensors |
| `!` | `( a -- !a )` | Element-wise NOT on a 0/1 tensor |
| `$` | `( b a m -- m?a:b )` | Picks from `a` where the mask `m` is 1, otherwise from `b` |
| `@` | `( b a -- a@b )` | Matrix product |
| `.` | `( b a -- a.b )` | Dot product of two vectors |
| `c` | `( a k -- a' )` | 2D convolution of `a` with kernel `k`, stride 1, zero padding |
| `R` | `( a -- relu(a) )` | Replaces negative values with 0 |
| `m` `M` | `( b a -- a' )` | Element-wise minimum and maximum |
| `S` | `( a -- sum )` | Sum of all elements |
| `f` | `( s v -- a )` | New tensor of shape `s`, filled by repeating the values of `v` |
| `?` | `( s -- a )` | New tensor of shape `s` with random values between 0 and 1 |
| `r` | `( a s -- a' )` | Reshapes `a` to shape `s` |
| `_` | `( a -- a' )` | Flattens `a` to 1D |
| `#` | `( a -- s )` | Shape of `a` |
| `d` | `( a -- a a )` | Duplicates the top element |
| `s` | `( b a -- a b )` | Swaps the top two elements |
| `o` | `( b a -- b a b )` | Copies the second element to the top |
| `D` | `( a -- )` | Drops the top element |
| `p` | `( a -- )` | Prints a tensor and removes it |
| `(` | `( file -- a )` | Reads a PGM image, scaling pixels to the 0–1 range |
| `)` | `( a file -- )` | Writes a 2D tensor as a PGM image |
| `{` | `( file -- a )` | Loads a binary tensor with `mmap` |
| `}` | `( a file -- )` | Saves a tensor in binary format |

### Example: Game of Life

[`game_of_life.tensorforth`](examples/game_of_life.tensorforth) computes one generation on a random 1000×1000 grid. A convolution counts the neighbours of every cell, then comparisons and logical operators apply the rules.

| Initial state (detail) | Next generation (detail) |
|:---:|:---:|
| ![Random initial grid](docs/images/life-initial.png) | ![Grid after one generation](docs/images/life-next.png) |

## How it works

The lexer reads one token at a time from the source file. The main loop pushes values onto the stack and passes operators to `execute_op`, which calls the matching function.

```
TensorForth/
├── src/
│   ├── main.c        # Interpreter loop
│   ├── lexer.c       # Source text to tokens
│   ├── stack.c       # Stack of tensors and strings
│   ├── tensor.c      # Allocation and reference counting
│   ├── ops.c         # Operators, PGM and binary I/O
│   └── ops_utils.c   # Operand checks and shared helpers
├── include/          # Header files
├── examples/         # TensorForth programs and the sample image
├── tests/            # Smoke tests
├── docs/images/      # Images used in this README
└── Makefile
```

- **Memory:** each tensor carries a reference count. `d` and `o` only increase it, and the data is released when it reaches zero. Reshaping happens in place when nothing else refers to the tensor; otherwise the data is copied.
- **Matrix product:** the loops run in `i, k, j` order, which reads both matrices row by row and makes better use of the cache. Rows of the result are computed in parallel.
- **Binary format:** a short header stores the shape and the position of the data, which starts at a 64-byte boundary.

## Background

I built this project for a university course in Advanced and Parallel Programming. The language specification and the example programs come from the course assignment; the interpreter is my own work. Source comments and error messages are in Italian.

## License

Released under the [Apache License 2.0](LICENSE).
