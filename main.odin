package main

import "core:fmt"
import "core:os"
import cuda_runner "procimg:cuda"
import sim "procimg:simulation"
import rl "vendor:raylib"

main :: proc() {
    rl.InitWindow(800, 600, "Caverns")
    defer rl.CloseWindow()
    rl.SetTargetFPS(sim.FPS)

    movement := sim.Movement.HEAT
    cuda := false
    image_path := ""
    args := os.args[1:]
    for i := 0; i < len(args); i += 1 {
        if args[i] == "--cuda" {
            cuda = true
            continue
        }
        if args[i] != "--movement" {
            image_path = args[i]
            continue
        }
        if i + 1 >= len(args) {
            fmt.eprintln("--movement needs one of: heat, bfs, greedy, tropical, heatmethod")
            os.exit(2)
        }
        i += 1
        switch args[i] {
        case "heat":
            movement = sim.Movement.HEAT
        case "bfs":
            movement = sim.Movement.BFS
        case "greedy":
            movement = sim.Movement.GREEDY
        case "tropical":
            movement = sim.Movement.TROPICAL
        case "heatmethod", "heat-method":
            movement = sim.Movement.HEAT_METHOD
        case:
            fmt.eprintln("unknown movement:", args[i])
            os.exit(2)
        }
    }

    if cuda {
        cuda_runner.run(movement, image_path)
    } else {
        run_cpu(movement, image_path)
    }
}
