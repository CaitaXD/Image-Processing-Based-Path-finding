package main

import "core:fmt"
import "core:os"
import cuda_runner "procimg:cuda"
import gpu "procimg:cuda/simulation"
import "procimg:maps"
import sim "procimg:simulation"
import rl "vendor:raylib"

main :: proc() {
    movement := sim.Movement.HEAT
    preset := maps.Preset.CAVERNS
    cuda := false
    image_path := ""
    args := os.args[1:]
    for i := 0; i < len(args); i += 1 {
        if args[i] == "--cuda" {
            cuda = true
            continue
        }
        if args[i] == "--help" || args[i] == "-h" {
            fmt.println("Usage: procimg [--cuda] [--movement MODE] [MAP | IMAGE]")
            fmt.println("Maps: caverns (default), open, hills, swamp, u-trap, rectangles, maze")
            fmt.println("CPU modes: wavefront, wavefront-ponderado, heat-blur, heat-fft, heat-fft-cap, heat-pde, heat-pde-mg, heat-method, greedy")
            fmt.println("CUDA modes: heat-pde, heat-pde-mg, heat-blur, wavefront, heat-method, heat-fft, heat-fft-cap (matrix-free)")
            return
        }
        if args[i] != "--movement" {
            if builtin_map, ok := maps.parse_preset(args[i]); ok {
                preset = builtin_map
                image_path = ""
            } else {
                image_path = args[i]
            }
            continue
        }
        if i + 1 >= len(args) {
            fmt.eprintln("--movement requires a mode; see --help")
            os.exit(2)
        }
        i += 1
        mode, ok := sim.parse_movement(args[i])
        if !ok {
            fmt.eprintln("unknown movement:", args[i])
            os.exit(2)
        }
        movement = mode
    }

    cuda_ok := gpu.movement_supported(gpu.Movement(movement))
    if cuda && !cuda_ok {
        fmt.eprintln("unsupported movement for this backend; see --help")
        os.exit(2)
    }
    rl.InitWindow(800, 600, "Heat and navigation")
    defer rl.CloseWindow()
    rl.SetTargetFPS(sim.FPS)
    if cuda {
        cuda_runner.run(movement, image_path, preset)
    } else {
        run_cpu(movement, image_path, preset)
    }
}
