package main

import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:time"
import gpu "procimg:cuda/simulation"
import "procimg:fields/heat"
import gpu_heat "procimg:fields/cuda/heat"
import "procimg:maps"
import cv "procimg:odin-opencv"
import cuda "procimg:odin-opencv/cuda"
import sim "procimg:simulation"
import "procimg:ui"
import rl "vendor:raylib"

GRID: int = 192
PIXELS :: 720
HEIGHT :: 816
TRIALS :: 45
WARMUP :: 10
MG_ITERS :: 120
MG_TOL :: f32(1e-5)

Scene :: struct {
    mode, map_name, output: string,
    preset: maps.Preset,
    movement: sim.Movement,
    frames: int,
    grid: int,
    agents_pct: f32,
    goals_pct: f32,
}

Recorder :: struct {
    target: rl.RenderTexture2D,
    pipe: ^os.File,
    process: os.Process,
}

Trace :: struct {
    positions: [dynamic]int,
    reached: int,
    cost: f64,
    min_ease: f32,
}

main :: proc() {
    if len(os.args) == 3 && os.args[1] == "atlas" {
        open_window()
        defer rl.CloseWindow()
        atlas(os.args[2])
        return
    }
    if len(os.args) < 4 {
        fmt.eprintln("Usage: demo MODE MAP OUTPUT_PREFIX [FRAMES] [--grid N] [--cuda]")
        fmt.eprintln("       demo atlas OUTPUT_PNG")
        os.exit(2)
    }
    movement, movement_ok := sim.parse_movement(os.args[1])
    preset, map_ok := maps.parse_preset(os.args[2])
    assert(movement_ok && map_ok, "unknown demo mode or map")
    scene := Scene{os.args[1], os.args[2], os.args[3], preset, movement, 216, GRID, 0, 0}
    use_gpu := false
    args := os.args[4:]
    for i := 0; i < len(args); i += 1 {
        arg := args[i]
        if arg == "--cuda" {
            use_gpu = true
        } else if arg == "--grid" {
            i += 1
            g, ok := strconv.parse_int(args[i])
            assert(ok && g >= 16)
            scene.grid = g
        } else if arg == "--agents-pct" {
            i += 1
            v, ok := strconv.parse_f32(args[i])
            assert(ok && v > 0)
            scene.agents_pct = v
        } else if arg == "--goals-pct" {
            i += 1
            v, ok := strconv.parse_f32(args[i])
            assert(ok && v > 0)
            scene.goals_pct = v
        } else {
            frames, ok := strconv.parse_int(arg)
            assert(ok && frames >= 2)
            scene.frames = frames
        }
    }
    GRID = scene.grid
    assert(use_gpu ? (movement == .HEAT || movement == .TROPICAL || movement == .HEAT_STENCIL) :
           (movement != .TROPICAL && movement != .GREEDY))
    open_window()
    defer rl.CloseWindow()
    if use_gpu { run_gpu(scene) } else { run_cpu(scene) }
}

open_window :: proc() {
    rl.SetConfigFlags({.WINDOW_HIDDEN})
    rl.SetTraceLogLevel(.WARNING)
    rl.InitWindow(PIXELS, HEIGHT, "Procimg presentation capture")
    assert(rl.IsWindowReady(), "Raylib needs an available display")
}

atlas :: proc(output: string) {
    presets := [7]maps.Preset{.OPEN, .CAVERNS, .U_TRAP, .RECTANGLES, .MAZE, .HILLS, .SWAMP}
    labels := [7]cstring{"open", "caverns", "u-trap", "rectangles", "maze", "hills", "swamp"}
    target := rl.LoadRenderTexture(PIXELS, HEIGHT)
    defer rl.UnloadRenderTexture(target)
    navmap: cv.Mat(f32)
    workspace: maps.Automata_Workspace
    img := rl.GenImageColor(i32(GRID), i32(GRID), rl.BLACK)
    defer rl.UnloadImage(img)
    images: [7]rl.Texture2D
    defer for texture in images do rl.UnloadTexture(texture)
    pixels := cast([^]rl.Color)img.data
    for preset, i in presets {
        maps.generate(&navmap, {GRID, GRID}, sim.SEED, &workspace, preset)
        for v, j in cv.pixels(navmap) {
            if v == 0 {
                pixels[j] = {23, 32, 50, 255}
            } else {
                pixels[j] = {u8(28+132*v), u8(51+172*v), u8(38+105*v), 255}
            }
        }
        images[i] = rl.LoadTextureFromImage(img)
        rl.SetTextureFilter(images[i], .POINT)
    }
    rl.BeginTextureMode(target)
    rl.ClearBackground({18, 23, 34, 255})
    rl.DrawText("Map presets", 22, 18, 33, rl.WHITE)
    rl.DrawText("Dark blue: wall   |   Green: traversable ease", 23, 57, 18, {148,173,198,255})
    for texture, i in images {
        x, y := 22+(i%3)*235, 88+(i/3)*235
        rl.DrawTextureEx(texture, {f32(x), f32(y)}, 0, 208.0/f32(GRID), rl.WHITE)
        rl.DrawText(labels[i], i32(x), i32(y+212), 17, rl.WHITE)
    }
    rl.EndTextureMode()
    screenshot := rl.LoadImageFromTexture(target.texture)
    defer rl.UnloadImage(screenshot)
    rl.ImageFlipVertical(&screenshot)
    assert(rl.ExportImage(screenshot, fmt.ctprintf("%s", output)))
}

scene_points :: proc(preset: maps.Preset, navmap: cv.Mat(f32)) -> (start, goal: int) {
    a, b := [2]f32{0.23,0.68}, [2]f32{0.70,0.42}
    switch preset {
    case .U_TRAP: a, b = {0.42,0.50}, {0.74,0.50}
    case .SWAMP: a, b = {0.25,0.33}, {0.74,0.33}
    case .CAVERNS, .OPEN, .HILLS, .RECTANGLES, .MAZE:
    }
    return nearest_open(navmap, a), nearest_open(navmap, b)
}

nearest_open :: proc(navmap: cv.Mat(f32), xy: [2]f32) -> int {
    tx, ty := int(xy[0]*f32(GRID)), int(xy[1]*f32(GRID))
    result, best := -1, max(int)
    for v, i in cv.pixels(navmap) {
        if v <= 0 do continue
        dx, dy := i%GRID-tx, i/GRID-ty
        d := dx*dx+dy*dy
        if d < best do result, best = i, d
    }
    assert(result >= 0)
    return result
}

trial_goal :: proc(goal: int, sample: int, navmap: cv.Mat(f32)) -> int {
    dy := (sample/2)%7 - 3
    if sample%2 != 0 do dy = -dy
    x, y := goal%GRID, clamp(goal/GRID+dy, 0, GRID-1)
    if navmap.data[x+y*GRID] > 0 do return x+y*GRID
    return nearest_open(navmap, {f32(x)/f32(GRID), f32(y)/f32(GRID)})
}

place_random :: proc(dst: ^cv.Mat(f32), navmap: cv.Mat(f32), count: int, seed: u64) {
    cv.fill(dst, 0)
    n := GRID * GRID
    state := seed
    placed := 0
    for attempts := 0; placed < count && attempts < count * 200; attempts += 1 {
        state += 0x9E3779B97F4A7C15
        z := (state ~ (state >> 30)) * 0xBF58476D1CE4E5B9
        z = (z ~ (z >> 27)) * 0x94D049BB133111EB
        idx := int((z ~ (z >> 31)) % u64(n))
        if navmap.data[idx] <= 0 || dst.data[idx] > 0 do continue
        dst.data[idx] = 1
        placed += 1
    }
}

run_cpu :: proc(scene: Scene) {
    s := sim.make({GRID, GRID}, 0, scene.movement, scene.preset)
    start, goal := scene_points(scene.preset, s.navmap)
    cv.fill(&s.units, 0)
    cv.fill(&s.goal, 0)
    s.units.data[start], s.goal.data[goal] = 1, 1
    sim.prepare_fields(&s)
    samples: [TRIALS]f64
    last := goal
    for i in 0..<WARMUP+TRIALS {
        s.goal.data[last] = 0
        last = trial_goal(goal, i, s.navmap)
        s.goal.data[last] = 1
        stamp := time.tick_now()
        cpu_field(&s)
        if i >= WARMUP do samples[i-WARMUP] = time.duration_milliseconds(time.tick_since(stamp))
    }
    s.goal.data[last] = 0
    s.goal.data[goal] = 1
    sim.prepare_fields(&s)
    if scene.movement == .HEAT do cpu_field(&s)
    rec := record_start(scene.output)
    trace := Trace{reached = -1, min_ease = 1}
    for frame in 0..<scene.frames {
        cell := track(&trace, s.units, s.navmap, goal, frame)
        sim.update_heat(&s)
        capture(&rec, scene, frame, &trace, cell, goal, &s, draw_cpu)
        if trace.reached < 0 {
            s.frame += 1
            if scene.movement == .HEAT_METHOD {
                cpu_field(&s)
                sim.move_units(&s, &s.units)
            } else {
                if scene.movement == .HEAT_STENCIL do cpu_field(&s)
                next := follow(s.navmap, sim.potential(&s), cell, scene.movement == .BFS)
                s.units.data[cell], s.units.data[next] = 0, 1
            }
        }
    }
    record_end(&rec)
    show_result(scene, false, samples[:], trace)
}

run_gpu :: proc(scene: Scene) {
    s := gpu.make({GRID, GRID}, 0, gpu.Movement(scene.movement), scene.preset)
    start, goal := scene_points(scene.preset, s.navmap)
    sample_goal, units, field: cv.Mat(f32)
    cv.realloc(&sample_goal, GRID, GRID)
    cv.realloc(&units, GRID, GRID)
    cv.realloc(&field, GRID, GRID)
    cv.fill(&sample_goal, 0)
    cv.fill(&units, 0)
    units.data[start] = 1
    cuda.gpu_mat_upload(s.units, &units)
    samples: [TRIALS]f64
    event := cuda.event_create()
    defer cuda.event_destroy(event)
    last := goal
    for i in 0..<WARMUP+TRIALS {
        sample_goal.data[last] = 0
        last = trial_goal(goal, i, s.navmap)
        sample_goal.data[last] = 1
        cuda.gpu_mat_upload(s.goal, &sample_goal)
        stamp := time.tick_now()
        gpu_field(&s)
        cuda.event_record(event)
        cuda.event_sync(event)
        if i >= WARMUP do samples[i-WARMUP] = time.duration_milliseconds(time.tick_since(stamp))
    }
    sample_goal.data[last] = 0
    sample_goal.data[goal] = 1
    cuda.gpu_mat_upload(s.goal, &sample_goal)
    gpu_field(&s)
    if s.movement == .HEAT_STENCIL {
        cuda.gpu_mat_download(s.stencil_heat.field, &field)
    } else {
        cuda.gpu_mat_download(s.heat.field, &field)
    }
    rec := record_start(scene.output)
    trace := Trace{reached = -1, min_ease = 1}
    for frame in 0..<scene.frames {
        cell := track(&trace, units, s.navmap, goal, frame)
        gpu.update_heat(&s)
        capture(&rec, scene, frame, &trace, cell, goal, &s, draw_gpu)
        if trace.reached < 0 {
            next := follow(s.navmap, field, cell, scene.movement == .TROPICAL)
            units.data[cell], units.data[next] = 0, 1
            cuda.gpu_mat_upload(s.units, &units)
        }
    }
    record_end(&rec)
    show_result(scene, true, samples[:], trace)
}

gpu_field :: proc(s: ^gpu.Simulation) {
    if s.movement == .TROPICAL {
        gpu.tropical_field(s)
    } else if s.movement == .HEAT_STENCIL {
        gpu_heat.stencil_step(&s.stencil_heat, s.goal, sim.HEAT_STENCIL_SWEEPS)
    } else {
        gpu_heat.solve_steady_gpu(&s.heat, s.goal, MG_ITERS, MG_TOL)
    }
}

cpu_field :: proc(s: ^sim.Simulation) {
    if s.movement == .HEAT {
        heat.solve(&s.heat, &s.goal, MG_ITERS, MG_TOL)
    } else {
        sim.pipeline_heat(s)
    }
}

// Use the same strictly ascending sampler for the controlled comparisons,
// independent of the interactive app's remap heuristics.
follow :: proc(navmap, field: cv.Mat(f32), cell: int, cardinal: bool) -> int {
    x, y := cell%GRID, cell/GRID
    result, best := cell, f32(0)
    for d, k in ([8][2]int{{1,0},{-1,0},{0,1},{0,-1},{1,1},{1,-1},{-1,1},{-1,-1}}) {
        if cardinal && k >= 4 do break
        nx, ny := x+d[0], y+d[1]
        if nx < 0 || nx >= GRID || ny < 0 || ny >= GRID do continue
        dest := nx+ny*GRID
        if navmap.data[dest] <= 0 do continue
        if k >= 4 && (navmap.data[cell+d[0]] <= 0 || navmap.data[cell+d[1]*GRID] <= 0) do continue
        score := field.data[dest]-field.data[cell]
        if k >= 4 do score *= 0.70710678
        if score > best do result, best = dest, score
    }
    return result
}

track :: proc(trace: ^Trace, units, navmap: cv.Mat(f32), goal, frame: int) -> int {
    cell := -1
    for v, i in cv.pixels(units) {
        if v > 0 { cell = i; break }
    }
    assert(cell >= 0 && navmap.data[cell] > 0, "demo unit lost or moved onto a wall")
    n := len(trace.positions)
    if n == 0 || trace.positions[n-1] != cell {
        if n > 0 {
            old := trace.positions[n-1]
            dx, dy := cell%GRID-old%GRID, cell/GRID-old/GRID
            trace.cost += math.sqrt(f64(dx*dx+dy*dy))/f64(navmap.data[cell])
        }
        append(&trace.positions, cell)
        trace.min_ease = min(trace.min_ease, navmap.data[cell])
    }
    if cell == goal && trace.reached < 0 do trace.reached = frame
    return cell
}

show_result :: proc(scene: Scene, use_gpu: bool, samples: []f64, trace: Trace) {
    slice.sort(samples)
    fmt.printf("RESULT,%s,%s,%s,%d,%d,%.5f,%.5f,%d,%d,%.3f,%.3f\n",
        scene.mode, scene.map_name, use_gpu ? "CUDA" : "CPU", scene.grid, len(samples),
        samples[len(samples)/2], samples[int(0.95*f64(len(samples)-1))],
        trace.reached, len(trace.positions)-1, trace.cost, trace.min_ease)
}

draw_cpu :: proc(s: rawptr, view: sim.Visualization, camera: rl.Camera2D) {
    sim.draw((^sim.Simulation)(s), view, camera)
}

draw_gpu :: proc(s: rawptr, view: sim.Visualization, camera: rl.Camera2D) {
    gpu.draw((^gpu.Simulation)(s), gpu.Visualization(view), camera)
}

record_start :: proc(output: string) -> Recorder {
    r, w, err := os.pipe()
    assert(err == nil)
    encoder := ui.record_find_encoder()
    command := []string{"ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
        "-pixel_format", "rgba", "-video_size", fmt.tprintf("%dx%d", PIXELS, HEIGHT),
        "-framerate", fmt.tprintf("%d", sim.FPS), "-i", "-", "-an",
        "-c:v", encoder, "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        fmt.tprintf("%s.mp4", output)}
    process, start_err := os.process_start(os.Process_Desc{command = command, stdin = r, stderr = os.stderr})
    os.close(r)
    assert(start_err == nil, "failed to launch FFmpeg")
    return {rl.LoadRenderTexture(PIXELS, HEIGHT), w, process}
}

record_end :: proc(rec: ^Recorder) {
    os.close(rec.pipe)
    status, wait_err := os.process_wait(rec.process)
    rl.UnloadRenderTexture(rec.target)
    assert(wait_err == nil && status.success && status.exit_code == 0, "FFmpeg failed to encode the simulation")
}

capture :: proc(rec: ^Recorder, scene: Scene, frame: int, trace: ^Trace, cell, goal: int, state: rawptr, draw: ui.DrawFunc) {
    camera := rl.Camera2D{offset = {20, f32(HEIGHT-(PIXELS-40))/2}, zoom = f32(PIXELS-40)/f32(GRID)}
    rl.BeginTextureMode(rec.target)
    rl.ClearBackground({18,23,34,255})
    draw(state, scene.preset == .SWAMP ? .TERRAIN : .HEAT, camera)
    ink := rl.Color{255,211,100,255}
    rl.BeginMode2D(camera)
    for i in 1..<len(trace.positions) {
        rl.DrawLineEx(point(trace.positions[i-1]), point(trace.positions[i]), 0.75, ink)
    }
    rl.DrawCircleV(point(goal), 2.3, {70,178,255,255})
    rl.DrawCircleV(point(cell), 1.6, ink)
    rl.EndMode2D()
    rl.DrawText(rl.TextFormat("%dx%d  |  1 agente  |  1 meta", GRID, GRID), 20, i32(HEIGHT)-34, 20, {148,173,198,255})
    rl.EndTextureMode()
    img := rl.LoadImageFromTexture(rec.target.texture)
    defer rl.UnloadImage(img)
    rl.ImageFlipVertical(&img)
    if frame == scene.frames-1 do assert(rl.ExportImage(img, fmt.ctprintf("%s.png", scene.output)))
    data := (cast([^]byte)img.data)[:PIXELS*HEIGHT*4]
    for len(data) > 0 {
        written, err := os.write(rec.pipe, data)
        assert(err == nil && written > 0)
        data = data[written:]
    }
}

point :: proc(i: int) -> [2]f32 {
    return {f32(i%GRID)+0.5, f32(i/GRID)+0.5}
}
