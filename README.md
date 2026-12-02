# Procimg

Build the app from any working directory with the repository's `build.sh`.
The script registers the `procimg:` Odin collection for all local imports.
Odin, OpenCV, FFTW3 single precision (`fftw3f`), and the CUDA libraries used
by `odin-opencv` must be installed.

```sh
./build.sh                               # build procimg.bin
./build.sh build . -o:speed -out:procimg.bin
./build.sh test stencil
./build.sh build bench -o:speed -out:bench.bin
```

Package paths are relative to the repository root. To run a CUDA binary or
CUDA tests on the local setup, `source cuda_env.sh` first. The benchmark
script (`bash bench/bench.sh`) uses the same build entry point.

## Maps and movement

The optional positional argument is either an image path or a built-in map:
`caverns` (default), `open`, `hills`, `swamp`, `u-trap`, `rectangles`, or `maze`.
Press **R** to regenerate the selected preset. Image paths are still read as
raw grayscale ease; black is impassable.

```sh
./procimg.bin --movement heat-method swamp
./procimg.bin --movement heat-stencil open
./procimg.bin --movement heat-fft u-trap  # deliberately ignores interior walls in its solve
./procimg.bin --movement wavefront maze
./procimg.bin --cuda --movement heat-mg rectangles
./procimg.bin --cuda --movement tropical open
```

`heat-mg` is an alias for `heat`. CPU also accepts `greedy` and `bfs`
(an alias for `wavefront`). The CUDA backend supports `heat-mg`, `heat-stencil`, and `tropical`.
See [slides/README.md](slides/README.md) for the assignment, measurements,
and how to reproduce the Raylib videos.
