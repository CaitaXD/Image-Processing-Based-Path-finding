# Procimg

Build the app from any working directory with the repository's `build.sh`.
The script registers the `procimg:` Odin collection for all local imports.
Odin, OpenCV, FFTW3 single precision (`fftw3f`), and the CUDA libraries used
by `odin-opencv` (including cuFFT) must be installed. The build checks
`/opt/cuda/lib64` by default; set `CUDA_LIB_DIR` if your toolkit is elsewhere.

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
./procimg.bin --movement heat-blur open
./procimg.bin --movement heat-fft u-trap       # open-box DCT; interior walls are ignored
./procimg.bin --movement heat-fft-cap caverns # DCT with dense capacitance correction on CPU
./procimg.bin --movement wavefront maze
./procimg.bin --cuda --movement heat-pde-mg rectangles
./procimg.bin --cuda --movement heat-pde caverns
./procimg.bin --cuda --movement wavefront open
./procimg.bin --cuda --movement heat-method swamp
./procimg.bin --cuda --movement heat-fft-cap caverns # matrix-free capacitance with PCG
```

`heat-pde-mg` is the multigrid-preconditioned PDE solve; `heat-pde` uses only
the diagonal preconditioner. CPU also accepts `greedy`; `bfs` and `tropical`
are legacy aliases for `wavefront`. CUDA also supports `heat-pde`, `heat-pde-mg`,
`heat-blur`, `wavefront`, `heat-method`, `heat-fft`, and matrix-free `heat-fft-cap`.
See [slides/README.md](slides/README.md) for the assignment, measurements,
and how to reproduce the Raylib videos.
