#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$ROOT"

if (($# == 0)); then
    set -- build . -out:procimg.bin
fi

case "$1" in
    -h|--help)
        echo "Usage: ./build.sh <build|run|check|test> <package> [Odin options]"
        echo "With no arguments, builds the app to procimg.bin."
        echo "App build/run defaults to -o:speed unless -debug or -o:<mode> is passed."
        exit 0
        ;;
    build|run|check|test)
        command=$1
        shift
        ;;
    *)
        echo "Unknown command: $1 (see ./build.sh --help)" >&2
        exit 2
        ;;
esac

if (($# == 0)); then
    echo "Specify a package for '$command' (use . for the app)." >&2
    exit 2
fi

package=$1
shift

# Interactive CPU solvers need optimized loops to stay within the frame budget.
# Respect explicit optimization and debugging options.
flags=()
if [[ $package == . && ( $command == build || $command == run ) ]]; then
    flags=(-o:speed)
    for arg in "$@"; do
        case "$arg" in
            --) break ;;
            -o:*|-debug) flags=(); break ;;
        esac
    done
fi
cuda_lib_dir=${CUDA_LIB_DIR:-/opt/cuda/lib64}
cufft_lib_dir=${CUFFT_LIB_DIR:-/tmp/opencode/cufft12}
if [[ -d $cufft_lib_dir ]]; then
    export LIBRARY_PATH="$cufft_lib_dir${LIBRARY_PATH:+:$LIBRARY_PATH}"
fi
if [[ -d $cuda_lib_dir ]]; then
    export LIBRARY_PATH="$cuda_lib_dir${LIBRARY_PATH:+:$LIBRARY_PATH}"
fi
exec "${ODIN:-odin}" "$command" "$package" "-collection:procimg=$ROOT" "${flags[@]}" "$@"
