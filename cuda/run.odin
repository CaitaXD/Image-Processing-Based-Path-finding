package cuda_runner

import "core:fmt"
import "core:math"
import cv "procimg:odin-opencv"
import "procimg:maps"
import sim "procimg:simulation"
import sim_cuda "procimg:cuda/simulation"
import "procimg:ui"
import rl "vendor:raylib"

run :: proc(mode: sim.Movement, image_path: string, preset: maps.Preset) {
    movement := sim_cuda.Movement(mode)
    dims := [2]int{sim_cuda.W, sim_cuda.H}
    s := sim_cuda.make(dims, 0, movement, preset)

    if image_path != "" {
        img, ok := cv.imread(fmt.ctprintf("%s", image_path))
        if ok {
            sim_cuda.load_map(&s, img)
        } else {
            fmt.eprintln("Failed to load image:", image_path)
        }
    }
    defer {
        rl.UnloadTexture(s.map_tex)
        rl.UnloadTexture(s.heat_tex)
        rl.UnloadImage(s.heat_img)
    }

    running := true
    active_visualization := sim_cuda.Visualization.NONE
    recorder: ui.Recorder
    defer ui.record_stop(&recorder)

    camera := rl.Camera2D {
        target = {f32(dims[0]) / 2, f32(dims[1]) / 2},
        zoom   = 2,
    }
    record_camera: rl.Camera2D

    for !rl.WindowShouldClose() {
        if rl.IsKeyPressed(.R) && !recorder.active {
            sim_cuda.regenerate(&s)
        }

        if rl.IsFileDropped() {
            dropped := rl.LoadDroppedFiles()
            if dropped.count > 0 {
                img, ok := cv.imread(dropped.paths[0])
                rl.UnloadDroppedFiles(dropped)
                if ok {
                    sim_cuda.load_map(&s, img)
                }
            }
        }

        if rl.IsKeyPressed(.P) {
            running = !running
        }

        if rl.IsKeyPressed(.V) {
            if recorder.active {
                ui.record_stop(&recorder)
            } 
            else {
                sim_cuda.reset(&s)
                running = true
                record_camera = rl.Camera2D {
                    target = {f32(dims[0]) / 2, f32(dims[1]) / 2},
                    offset = {f32(ui.RECORD_WIDTH) / 2, f32(ui.RECORD_HEIGHT) / 2},
                    zoom   = max(min(f32(ui.RECORD_WIDTH) / f32(dims[0]), f32(ui.RECORD_HEIGHT) / f32(dims[1])), 0.001),
                }
                _ = ui.record_start(&recorder)
            }
        }

        if rl.IsKeyPressed(.ZERO) {
            active_visualization = .NONE
        }
        if rl.IsKeyPressed(.ONE) {
            active_visualization = .HEAT
        }
        if rl.IsKeyPressed(.TWO) {
            active_visualization = .FLOW
        }
        if rl.IsKeyPressed(.THREE) {
            active_visualization = .TERRAIN
        }

        if running || recorder.active || rl.IsKeyPressed(.SPACE) {
            if !(recorder.active && recorder.frames == 0) {
                sim_cuda.step(&s, sim_cuda.SIM_DT)
            }
        }
        if recorder.active || active_visualization == .HEAT {
            sim_cuda.update_heat(&s)
        }

        screen := [2]f32{f32(rl.GetScreenWidth()), f32(rl.GetScreenHeight())}
        min_zoom := max(min(screen[0] / f32(dims[0]), screen[1] / f32(dims[1])), 0.001)

        camera.offset = screen / 2
        camera.zoom = clamp(camera.zoom, min_zoom, ui.ZOOM_MAX)

        if wheel := rl.GetMouseWheelMove(); wheel != 0 {
            ui.zoom_at(&camera, rl.GetMousePosition(), math.pow(ui.ZOOM_STEP, wheel), min_zoom, ui.ZOOM_MAX)
        }

        if rl.IsMouseButtonDown(.MIDDLE) || rl.IsMouseButtonDown(.RIGHT) {
            camera.target -= rl.GetMouseDelta() / camera.zoom
        }

        camera.target[0] = clamp(camera.target[0], 0, f32(dims[0]))
        camera.target[1] = clamp(camera.target[1], 0, f32(dims[1]))

        rl.BeginDrawing()
        rl.ClearBackground({0x18, 0x18, 0x18, 255})

        if recorder.active {
            ui.record_capture(&recorder, draw_cuda, &s, record_camera)
        }

        sim_cuda.draw(&s, active_visualization, camera)

        rl.DrawText(rl.TextFormat("zoom: %.2fx", camera.zoom), 10, 10, 20, rl.WHITE)
        rl.DrawText("Wheel: zoom   RMB/MMB: pan   Space: step   P: run/pause   R: regenerate   V: record   0: none   1: heat   2: flow   3: terrain   drag-and-drop: load image", 10, 34, 16, rl.LIGHTGRAY)

        if recorder.active {
            label := rl.TextFormat("REC all views %d/%d", recorder.frames, ui.RECORD_SECONDS * sim_cuda.FPS)
            rl.DrawText(label, 10, 58, 16, rl.RED)
        }

        rl.EndDrawing()
    }
}

draw_cuda :: proc(s: rawptr, v: sim.Visualization, camera: rl.Camera2D) {
    sim_cuda.draw((^sim_cuda.Simulation)(s), sim_cuda.Visualization(v), camera)
}
