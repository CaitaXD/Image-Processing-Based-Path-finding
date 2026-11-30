package main

import "core:fmt"
import "core:math"
import "core:os"
import cv "odin-opencv"
import sim "simulation"
import rl "vendor:raylib"

WINDOW_SCALE :: 3
ZOOM_MAX     :: 64.0
ZOOM_STEP    :: 1.2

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
            fmt.eprintln("--movement needs one of: heat, geodesic, greedy, tropical")
            os.exit(2)
        }
        i += 1
        switch args[i] {
        case "heat":
            movement = sim.Movement.HEAT
        case "geodesic":
            movement = sim.Movement.GEODESIC
        case "greedy":
            movement = sim.Movement.GREEDY
        case "tropical":
            movement = sim.Movement.TROPICAL
        case:
            fmt.eprintln("unknown movement:", args[i])
            os.exit(2)
        }
    }

    if cuda {
        run_cuda(movement, image_path)
    } else {
        run_cpu(movement, image_path)
    }
}

zoom_at :: proc(camera: ^rl.Camera2D, screen: rl.Vector2, factor, min_zoom, max_zoom: f32) {
    before := rl.GetScreenToWorld2D(screen, camera^)
    camera.zoom = clamp(camera.zoom * factor, min_zoom, max_zoom)
    after := rl.GetScreenToWorld2D(screen, camera^)
    camera.target += before - after
}
