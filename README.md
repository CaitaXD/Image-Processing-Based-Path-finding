# Procimg

Build the app from any working directory with the repository's `build.sh`.
The script registers the `procimg:` Odin collection for all local imports.
Odin, OpenCV, and the CUDA libraries used by `odin-opencv` must be installed.

```sh
./build.sh                               # build procimg.bin
./build.sh build . -o:speed -out:procimg.bin
./build.sh test multigrid/stencil
./build.sh build bench -o:speed -out:bench.bin
```

Package paths are relative to the repository root. To run a CUDA binary or
CUDA tests on the local setup, `source cuda_env.sh` first. The benchmark
script (`bash bench/bench.sh`) uses the same build entry point.
