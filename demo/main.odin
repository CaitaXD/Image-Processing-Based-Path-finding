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
import gpu_hm "procimg:fields/cuda/heatmethod"
import "procimg:maps"
import wf "procimg:fields/wavefront"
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
    positions: [3][dynamic]int,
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
        fmt.eprintln("       demo intro MAP OUTPUT_PREFIX [FRAMES] [--grid N]")
        fmt.eprintln("       demo atlas OUTPUT_PNG")
        os.exit(2)
    }
    if os.args[1] == "intro" {
        preset, map_ok := maps.parse_preset(os.args[2])
        assert(map_ok, "unknown demo map")
        scene := Scene{"intro", os.args[2], os.args[3], preset, .HEAT_BLUR, 192, GRID, 0, 0}
        args := os.args[4:]
        for i := 0; i < len(args); i += 1 {
            arg := args[i]
            if arg == "--grid" {
                i += 1
                g, ok := strconv.parse_int(args[i])
                assert(ok && g >= 16)
                scene.grid = g
            } else {
                frames, ok := strconv.parse_int(arg)
                assert(ok && frames >= 2)
                scene.frames = frames
            }
        }
        GRID = scene.grid
        open_window()
        defer rl.CloseWindow()
        run_intro(scene)
        return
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
    assert(!use_gpu || gpu.movement_supported(gpu.Movement(movement)), "unsupported CUDA movement")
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

scene_points :: proc(preset: maps.Preset, navmap: cv.Mat(f32)) -> (starts, goals: [3]int) {
    a := [3][2]f32{{0.20,0.72}, {0.22,0.34}, {0.50,0.78}}
    b := [3][2]f32{{0.78,0.28}, {0.76,0.68}, {0.50,0.20}}
    switch preset {
    case .U_TRAP:
        a = {{0.18,0.50}, {0.24,0.30}, {0.24,0.72}}
        b = {{0.82,0.50}, {0.76,0.30}, {0.76,0.72}}
    case .SWAMP:
        a = {{0.18,0.33}, {0.22,0.68}, {0.50,0.78}}
        b = {{0.82,0.33}, {0.76,0.68}, {0.50,0.20}}
    case .CAVERNS, .OPEN, .HILLS, .RECTANGLES, .MAZE:
    }
    for i in 0..<3 {
        starts[i] = nearest_open(navmap, a[i], starts[:i])
        goals[i] = nearest_open(navmap, b[i], goals[:i])
    }
    return
}

nearest_open :: proc(navmap: cv.Mat(f32), xy: [2]f32, avoid: []int = {}) -> int {
    tx, ty := int(xy[0]*f32(GRID)), int(xy[1]*f32(GRID))
    result, best := -1, max(int)
    for v, i in cv.pixels(navmap) {
        if v <= 0 do continue
        used := false
        for a in avoid do if a == i { used = true; break }
        if used do continue
        dx, dy := i%GRID-tx, i/GRID-ty
        d := dx*dx+dy*dy
        if d < best do result, best = i, d
    }
    assert(result >= 0)
    return result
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

set_cells :: proc(dst: ^cv.Mat(f32), cells: []int) {
    cv.fill(dst, 0)
    for c in cells do if c >= 0 do dst.data[c] = 1
}

run_intro :: proc(scene: Scene) {
    s := sim.make({GRID, GRID}, 0, sim.Movement.HEAT_BLUR, scene.preset)
    starts, goals := scene_points(scene.preset, s.navmap)
    set_cells(&s.goal, goals[:])
    set_cells(&s.units, starts[:])
    sim.prepare_fields(&s)
    // Intro only: no decay so the field spreads visibly across the whole map.
    heat.blur_potential_init(&s.blur_heat, s.navmap, 0.8, 0)
    cv.fill(&s.blur_heat.field, 0)

    rec := record_start(scene.output)
    trace := Trace{reached = -1, min_ease = 1}
    empty_units: cv.Mat(f32)
    cv.realloc(&empty_units, GRID, GRID)
    cv.fill(&empty_units, 0)
    no_goals: [0]int

    total := scene.frames
    spread_frames := total * 4 / 8
    sobel_frames  := total * 1 / 8
    sobel2_frames := total * 1 / 8
    flow_frames   := total - spread_frames - sobel_frames - sobel2_frames

    // Phase 1: field spreading (intro only: no decay + more sweeps so spread is visible).
    snaps: [dynamic][]f32
    cv.fill(&s.blur_heat.field, 0)
    append(&snaps, clone_field(s.blur_heat.field, context.temp_allocator))
    for step in 0..<1000 {
        heat.blur_potential_step(&s.blur_heat, &s.goal, 4)
        append(&snaps, clone_field(s.blur_heat.field, context.temp_allocator))
    }
    field_max: f32 = 0
    last := snaps[len(snaps) - 1]
    for v in last { if v > field_max do field_max = v }
    if field_max <= 0 do field_max = 1
    cv.fill(&s.blur_heat.field, 0)

    for frame in 0 ..< spread_frames {
        // Map frames across the recorded spread; skip snap 0 (empty) so frame 0 shows early growth.
        idx := 1 + (frame * (len(snaps) - 1)) / max(spread_frames - 1, 1)
        if idx >= len(snaps) do idx = len(snaps) - 1
        snap := snaps[idx]
        dst := sim.potential(&s)
        copy(dst.data[:len(snap)], snap)
        // Visual-only boost for intro: values are physically small but correct; make spread obvious.
        maxv_frame: f32 = 0
        for v in snap { if v > maxv_frame do maxv_frame = v }
        if maxv_frame > 0 {
            inv := 1 / maxv_frame
            for i in 0..<len(snap) {
                t := dst.data[i] * inv
                if t > 0 {
                    // Strong gamma + floor so the expanding front is clearly visible.
                    dst.data[i] = (0.18 + 0.82 * math.pow(t, 0.20)) * maxv_frame
                }
            }
        }
        sim.update_heat(&s, maxv_frame)
        capture(&rec, scene, frame, &trace, &empty_units, goals[:], &s, draw_cpu, "", .HEAT, "campo se espalhando (heat blur)")
    }

    // Converged field for Sobel + flow phases.
    dst := sim.potential(&s)
    copy(dst.data[:len(last)], last)
    sim.update_heat(&s, field_max)
    sim.pipeline_flow(&s)

    // Phase 2: Sobel Gx.
    sim.update_sobel(&s, 0, 0.12, .GX)
    for i in 0 ..< sobel_frames {
        frame := spread_frames + i
        capture(&rec, scene, frame, &trace, &empty_units, goals[:], &s, draw_cpu, "", .SOBEL_GX, "Sobel Gx (gradiente horizontal)")
    }

    // Phase 3: Sobel Gy.
    sim.update_sobel(&s, 0, 0.12, .GY)
    for i in 0 ..< sobel2_frames {
        frame := spread_frames + sobel_frames + i
        capture(&rec, scene, frame, &trace, &empty_units, goals[:], &s, draw_cpu, "", .SOBEL_GY, "Sobel Gy (gradiente vertical)")
    }

    // Phase 4: vector field with arrows.
    for i in 0 ..< flow_frames {
        frame := spread_frames + sobel_frames + sobel2_frames + i
        capture(&rec, scene, frame, &trace, &empty_units, goals[:], &s, draw_cpu, "", .FLOW, "campo vetorial (setas de fluxo)")
    }

    record_end(&rec)
    fmt.printf("RESULT,intro,%s,CPU,%d,0,0,0,-1,0,0,0\n", scene.map_name, GRID)
    _ = no_goals
}

run_cpu :: proc(scene: Scene) {
    s := sim.make({GRID, GRID}, 0, scene.movement, scene.preset)
    starts, goals := scene_points(scene.preset, s.navmap)
    set_cells(&s.units, starts[:])
    set_cells(&s.goal, goals[:])
    sim.prepare_fields(&s)
    // Timing sample (single representative solve).
    samples: [TRIALS]f64
    for i in 0..<WARMUP+TRIALS {
        stamp := time.tick_now()
        cpu_field(&s)
        if i >= WARMUP do samples[i-WARMUP] = time.duration_milliseconds(time.tick_since(stamp))
    }
    // Stable color normalization for the video (avoid colormap jumps).
    cpu_field(&s)
    field_max: f32 = 0
    for v in cv.pixels(sim.potential(&s)) { if v > field_max do field_max = v }
    if field_max <= 0 do field_max = 1
    // Reset for the recorded visualization.
    set_cells(&s.units, starts[:])
    set_cells(&s.goal, goals[:])
    sim.prepare_fields(&s)
    cv.fill(&s.heat.field, 0)
    cv.fill(&s.blur_heat.field, 0)

    rec := record_start(scene.output)
    trace := Trace{reached = -1, min_ease = 1}
    hm_view_state: HM_View
    defer hm_view_destroy(hm_view_state)
    form_frames := 3 * sim.FPS
    if spectral_demo(scene) || scene.movement == .HEAT_METHOD do form_frames = min(form_frames, scene.frames - 1)
    move_frames := scene.frames - form_frames
    if move_frames < 1 { move_frames = 1 }
    if spectral_demo(scene) {
        record_dct_cpu(&rec, scene, &s, form_frames)
        if scene.movement == .HEAT_FFT_CAP {
            starts = spectral_starts(s.navmap, sim.potential(&s), starts, goals, move_frames)
            set_cells(&s.units, starts[:])
        }
    } else if scene.movement == .HEAT_METHOD {
        s.hm.solved = false
        cv.fill(&s.hm.diffusion.field, 0)
        cpu_field(&s)
        hm_view_state = hm_view(s.navmap, s.hm.diffusion.field, s.hm.field)
        record_hm_transition(&rec, scene, hm_view_state, goals[:], form_frames)
        starts = spectral_starts(s.navmap, s.hm.field, starts, goals, move_frames)
        set_cells(&s.units, starts[:])
    } else {
        // Formation phase: record real convergence, then replay compressed to exactly 3s.
        snaps := record_formation(&s, context.temp_allocator)
        for frame in 0..<form_frames {
            idx := (frame * len(snaps)) / form_frames
            if idx >= len(snaps) do idx = len(snaps) - 1
            snap := snaps[idx]
            dst := sim.potential(&s)
            copy(dst.data[:len(snap)], snap)
            sim.update_heat(&s, field_max)
            capture(&rec, scene, frame, &trace, &s.units, goals[:], &s, draw_cpu, "formando campo")
        }
        // Blur/wavefront were formed progressively; don't re-solve (would jump).
        if s.movement != .HEAT_BLUR && s.movement != .WAVEFRONT do cpu_field(&s)
    }
    sim.update_heat(&s, field_max)
    track_multi(&trace, s.units, s.navmap, goals[:], form_frames)
    for frame in 0..<move_frames {
        abs_frame := form_frames + frame
        sim.update_heat(&s, field_max)
        if scene.movement == .HEAT_METHOD {
            capture(&rec, scene, abs_frame, &trace, &s.units, goals[:], &hm_view_state, draw_hm_distance,
                    label_override = "CPU  |  3 agentes, 3 metas  |  seguindo a descida do campo")
        } else {
            capture(&rec, scene, abs_frame, &trace, &s.units, goals[:], &s, draw_cpu, "movendo unidades",
                    label_override = dct_walk_label(scene))
        }
        // Move all units one step along the shared potential.
        cpu_move_all(&s, goals[:], scene.movement)
        track_multi(&trace, s.units, s.navmap, goals[:], abs_frame)
        // Refresh field for methods that depend on current state.
        switch scene.movement {
        case .HEAT_BLUR:
            heat.blur_potential_step(&s.blur_heat, &s.goal, 2) // keep smooth, no jump
        case .WAVEFRONT, .WAVEFRONT_UNIFORM:
            cpu_field(&s)
        case .HEAT, .HEAT_PDE:
            cpu_field(&s)
        case .GREEDY, .HEAT_FFT, .HEAT_FFT_CAP, .HEAT_METHOD, .HEAT_METHOD_UNIFORM: // Fixed sources.
        }
    }
    record_end(&rec)
    show_result(scene, false, samples[:], trace)
}

clone_field :: proc(src: cv.Mat(f32), allocator := context.allocator) -> []f32 {
    n := int(src.rows * src.cols)
    out := make([]f32, n, allocator)
    copy(out, src.data[:n])
    return out
}

record_formation :: proc(s: ^sim.Simulation, allocator := context.allocator) -> [dynamic][]f32 {
    snaps: [dynamic][]f32
    n := int(s.navmap.rows * s.navmap.cols)
    switch s.movement {
    case .WAVEFRONT, .WAVEFRONT_UNIFORM:
        wf_reset(s)
        // initial empty field
        cv.fill(&s.heat.field, 0)
        append(&snaps, clone_field(s.heat.field, allocator))
        for {
            dist := s.goal_dist.data[:n]
            done := wf.distance_partial(s.navmap, dist, 1)
            far := i32(0)
            for i in 0..<n { if dist[i] > far do far = dist[i] }
            for i in 0..<n {
                if dist[i] < 0 { s.heat.field.data[i] = 0 } else { s.heat.field.data[i] = f32(far + 1 - dist[i]) }
            }
            append(&snaps, clone_field(s.heat.field, allocator))
            if done do break
        }
    case .HEAT_BLUR:
        cv.fill(&s.blur_heat.field, 0)
        append(&snaps, clone_field(s.blur_heat.field, allocator))
        prev_max: f32 = 0
        stable := 0
        for step in 0..<2000 {
            heat.blur_potential_step(&s.blur_heat, &s.goal, 1)
            append(&snaps, clone_field(s.blur_heat.field, allocator))
            // stop when field stabilizes (converged)
            maxv: f32 = 0
            for v in cv.pixels(&s.blur_heat.field) { if v > maxv do maxv = v }
            if abs(maxv - prev_max) < 1e-5 { stable += 1 } else { stable = 0 }
            prev_max = maxv
            if stable >= 20 do break
        }
    case .HEAT, .HEAT_PDE:
        cv.fill(&s.heat.field, 0)
        append(&snaps, clone_field(s.heat.field, allocator))
        for step in 0..<2000 {
            if s.movement == .HEAT {
                heat.solve(&s.heat, &s.goal, 1, MG_TOL)
            } else {
                heat.solve_diagonal(&s.heat, &s.goal, 20, MG_TOL)
            }
            append(&snaps, clone_field(s.heat.field, allocator))
            // simple convergence check
            if step > 10 && step % 5 == 0 {
                // heuristic: enough frames recorded
            }
            // stop after enough iters for visual
            if s.movement == .HEAT && step >= 120 do break
            if s.movement == .HEAT_PDE && step >= 120 do break
        }
    case .HEAT_METHOD, .HEAT_METHOD_UNIFORM, .HEAT_FFT, .HEAT_FFT_CAP, .GREEDY:
        cpu_field(s)
        append(&snaps, clone_field(sim.potential(s), allocator))
    }
    if len(snaps) == 0 {
        append(&snaps, clone_field(sim.potential(s), allocator))
    }
    return snaps
}

wf_reset :: proc(s: ^sim.Simulation) {
    wf.distance_reset(s.navmap, s.goal)
    cv.fill(&s.heat.field, 0)
}

wf_step :: proc(s: ^sim.Simulation, steps: int) {
    n := int(s.navmap.rows * s.navmap.cols)
    dist := s.goal_dist.data[:n]
    _ = wf.distance_partial(s.navmap, dist, steps)
    far := i32(0)
    for i in 0..<n { if dist[i] > far do far = dist[i] }
    for i in 0..<n {
        if dist[i] < 0 { s.heat.field.data[i] = 0 }
        else { s.heat.field.data[i] = f32(far + 1 - dist[i]) }
    }
}

cpu_move_all :: proc(s: ^sim.Simulation, goals: []int, movement: sim.Movement) {
    w := int(s.navmap.cols)
    h := int(s.navmap.rows)
    n := w*h
    // collect unit positions
    units: [8]int
    count := 0
    for v, i in cv.pixels(s.units) {
        if v > 0 && count < len(units) { units[count] = i; count += 1 }
    }
    occupied := make([]bool, n, context.temp_allocator)
    for i in 0..<count do occupied[units[i]] = true
    // Goals are targets, but a goal already occupied by a unit is blocked.
    for g in goals {
        occupied_by_unit := false
        for i in 0..<count do if units[i] == g { occupied_by_unit = true; break }
        if !occupied_by_unit do occupied[g] = false
    }
    out: [8]int
    for i in 0..<count do out[i] = units[i]
    for i in 0..<count {
        cell := units[i]
        on_goal := false
        for g in goals do if cell == g { on_goal = true; break }
        if on_goal { out[i] = cell; continue }
        next := follow(s.navmap, sim.potential(s), cell, movement == .WAVEFRONT)
        if next != cell && !occupied[next] {
            occupied[cell] = false
            occupied[next] = true
            out[i] = next
        } else {
            out[i] = cell
        }
    }
    cv.fill(&s.units, 0)
    for i in 0..<count do s.units.data[out[i]] = 1
}

run_gpu :: proc(scene: Scene) {
    s := gpu.make({GRID, GRID}, 0, gpu.Movement(scene.movement), scene.preset)
    starts, goals := scene_points(scene.preset, s.navmap)
    goal_mat, units, field: cv.Mat(f32)
    cv.realloc(&goal_mat, GRID, GRID)
    cv.realloc(&units, GRID, GRID)
    cv.realloc(&field, GRID, GRID)
    set_cells(&goal_mat, goals[:])
    set_cells(&units, starts[:])
    cuda.gpu_mat_upload(s.goal, &goal_mat)
    cuda.gpu_mat_upload(s.units, &units)

    samples: [TRIALS]f64
    event := cuda.event_create()
    defer cuda.event_destroy(event)
    for i in 0..<WARMUP+TRIALS {
        stamp := time.tick_now()
        gpu_field(&s)
        cuda.event_record(event)
        cuda.event_sync(event)
        if i >= WARMUP do samples[i-WARMUP] = time.duration_milliseconds(time.tick_since(stamp))
    }
    // Reset for recording.
    set_cells(&goal_mat, goals[:])
    set_cells(&units, starts[:])
    cuda.gpu_mat_upload(s.goal, &goal_mat)
    cuda.gpu_mat_upload(s.units, &units)
    // zero field
    cv.fill(&field, 0)
    if !spectral_demo(scene) do cuda.gpu_mat_upload(gpu.field_gpu(&s), &field)

    rec := record_start(scene.output)
    trace := Trace{reached = -1, min_ease = 1}
    hm_view_state: HM_View
    defer hm_view_destroy(hm_view_state)
    form_frames := 3 * sim.FPS
    if spectral_demo(scene) || scene.movement == .HEAT_METHOD do form_frames = min(form_frames, scene.frames - 1)
    move_frames := scene.frames - form_frames
    if move_frames < 1 { move_frames = 1 }
    // Formation phase: record real convergence, then replay compressed to exactly 3s.
    snaps: [dynamic][]f32
    if spectral_demo(scene) {
        record_dct_cuda(&rec, scene, &s, form_frames)
        if scene.movement == .HEAT_FFT_CAP {
            cuda.gpu_mat_download(gpu.field_gpu(&s), &field)
            starts = spectral_starts(s.navmap, field, starts, goals, move_frames)
            set_cells(&units, starts[:])
            cuda.gpu_mat_upload(s.units, &units)
        }
    } else if scene.movement == .WAVEFRONT {
        goal_host: cv.Mat(f32)
        cv.realloc(&goal_host, GRID, GRID, context.temp_allocator)
        cuda.gpu_mat_download(s.goal, &goal_host)
        wf.distance_reset(s.navmap, goal_host)
        cv.fill(&field, 0)
        append(&snaps, clone_field(field, context.temp_allocator))
        for {
            dist := make([]i32, GRID*GRID, context.temp_allocator)
            done := wf.distance_partial(s.navmap, dist, 1)
            far := i32(0)
            for i in 0..<GRID*GRID { if dist[i] > far do far = dist[i] }
            for i in 0..<GRID*GRID {
                if dist[i] < 0 { field.data[i] = 0 } else { field.data[i] = f32(far + 1 - dist[i]) }
            }
            append(&snaps, clone_field(field, context.temp_allocator))
            if done do break
        }
    } else if scene.movement == .HEAT_BLUR {
        cv.fill(&field, 0)
        cuda.gpu_mat_upload(s.blur_heat.field, &field)
        append(&snaps, clone_field(field, context.temp_allocator))
        prev_max: f32 = 0
        stable := 0
        for step in 0..<2000 {
            gpu_heat.blur_step(&s.blur_heat, s.goal, 1)
            cuda.gpu_mat_download(s.blur_heat.field, &field)
            append(&snaps, clone_field(field, context.temp_allocator))
            maxv: f32 = 0
            for v in cv.pixels(&field) { if v > maxv do maxv = v }
            if abs(maxv - prev_max) < 1e-5 { stable += 1 } else { stable = 0 }
            prev_max = maxv
            if stable >= 20 do break
        }
    } else if scene.movement == .HEAT_METHOD {
        gpu_hm.reset(&s.hm)
        gpu_field(&s)
        thermal: cv.Mat(f32)
        cv.realloc(&thermal, GRID, GRID)
        defer cv.mat_destroy(&thermal)
        cuda.gpu_mat_download(s.hm.diffusion.field, &thermal)
        cuda.gpu_mat_download(s.hm.field, &field)
        hm_view_state = hm_view(s.navmap, thermal, field)
        record_hm_transition(&rec, scene, hm_view_state, goals[:], form_frames)
        starts = spectral_starts(s.navmap, field, starts, goals, move_frames)
        set_cells(&units, starts[:])
        cuda.gpu_mat_upload(s.units, &units)
    } else {
        gpu_field(&s)
        cuda.gpu_mat_download(s.heat.field, &field)
        append(&snaps, clone_field(field, context.temp_allocator))
    }
    for frame in 0..<form_frames {
        if spectral_demo(scene) || scene.movement == .HEAT_METHOD do break
        idx := (frame * len(snaps)) / form_frames
        if idx >= len(snaps) do idx = len(snaps) - 1
        snap := snaps[idx]
        copy(field.data[:len(snap)], snap)
        cuda.gpu_mat_upload(gpu.field_gpu(&s), &field)
        gpu.update_heat(&s)
        capture(&rec, scene, frame, &trace, &units, goals[:], &s, draw_gpu, "formando campo")
    }
    // Ensure field is ready for movement.
    if !spectral_demo(scene) && scene.movement != .HEAT_METHOD {
        last_snap := snaps[len(snaps)-1]
        copy(field.data[:len(last_snap)], last_snap)
        cuda.gpu_mat_upload(gpu.field_gpu(&s), &field)
        if scene.movement == .WAVEFRONT do gpu_field(&s)
    }
    gpu.update_heat(&s)
    track_multi(&trace, units, s.navmap, goals[:], form_frames)
    for frame in 0..<move_frames {
        abs_frame := form_frames + frame
        gpu.update_heat(&s)
        if scene.movement == .HEAT_METHOD {
            capture(&rec, scene, abs_frame, &trace, &units, goals[:], &hm_view_state, draw_hm_distance,
                    label_override = "CUDA  |  3 agentes, 3 metas  |  seguindo a descida do campo")
        } else {
            capture(&rec, scene, abs_frame, &trace, &units, goals[:], &s, draw_gpu, "movendo unidades",
                    label_override = dct_walk_label(scene))
        }
        gpu_move_all(&s, &units, &field, goals[:], scene.movement)
        track_multi(&trace, units, s.navmap, goals[:], abs_frame)
        if scene.movement == .HEAT_BLUR {
            gpu_heat.blur_step(&s.blur_heat, s.goal, 2) // keep smooth
        } else if !spectral_demo(scene) && scene.movement != .HEAT_METHOD {
            gpu_field(&s)
        }
    }
    record_end(&rec)
    show_result(scene, true, samples[:], trace)
}

gpu_form_step :: proc(s: ^gpu.Simulation, frame, total: int, done_steps: ^int, started: ^bool) {
    if s.movement == .HEAT_BLUR {
        target := ((frame + 1) * sim.HEAT_BLUR_SWEEPS + total - 1) / total
        delta := target - done_steps^
        if delta > 0 {
            gpu_heat.blur_step(&s.blur_heat, s.goal, delta)
            done_steps^ = target
        }
    } else if  (s.movement == .WAVEFRONT || s.movement == .WAVEFRONT_UNIFORM) {
        // Show the same morphological dilation forming on host for visualization.
        if !started^ {
            goal_host: cv.Mat(f32)
            cv.realloc(&goal_host, GRID, GRID, context.temp_allocator)
            cuda.gpu_mat_download(s.goal, &goal_host)
            wf.distance_reset(s.navmap, goal_host)
            started^ = true
            done_steps^ = 0
        }
        target := ((frame + 1) * (GRID + GRID) + total - 1) / total
        delta := target - done_steps^
        if delta > 0 {
            n := GRID * GRID
            dist := make([]i32, n, context.temp_allocator)
            _ = wf.distance_partial(s.navmap, dist, delta)
            far := i32(0)
            for i in 0..<n { if dist[i] > far do far = dist[i] }
            tmp: cv.Mat(f32)
            cv.realloc(&tmp, GRID, GRID, context.temp_allocator)
            for i in 0..<n {
                if dist[i] < 0 { tmp.data[i] = 0 } else { tmp.data[i] = f32(far + 1 - dist[i]) }
            }
            cuda.gpu_mat_upload(s.heat.field, &tmp)
            done_steps^ = target
        }
    } else if frame+1 == total {
        gpu_field(s)
    }
}

gpu_move_all :: proc(s: ^gpu.Simulation, units, field: ^cv.Mat(f32), goals: []int, movement: sim.Movement) {
    cuda.gpu_mat_download(gpu.field_gpu(s), field)
    w := int(s.navmap.cols)
    h := int(s.navmap.rows)
    n := w*h
    pos: [8]int
    count := 0
    for v, i in cv.pixels(units^) {
        if v > 0 && count < len(pos) { pos[count] = i; count += 1 }
    }
    occupied := make([]bool, n, context.temp_allocator)
    for i in 0..<count do occupied[pos[i]] = true
    for g in goals {
        occupied_by_unit := false
        for i in 0..<count do if pos[i] == g { occupied_by_unit = true; break }
        if !occupied_by_unit do occupied[g] = false
    }
    out: [8]int
    for i in 0..<count do out[i] = pos[i]
    for i in 0..<count {
        cell := pos[i]
        on_goal := false
        for g in goals do if cell == g { on_goal = true; break }
        if on_goal { out[i] = cell; continue }
        next := follow(s.navmap, field^, cell, movement == .WAVEFRONT)
        if next != cell && !occupied[next] {
            occupied[cell] = false
            occupied[next] = true
            out[i] = next
        }
    }
    cv.fill(units, 0)
    for i in 0..<count do units.data[out[i]] = 1
    cuda.gpu_mat_upload(s.units, units)
}

gpu_field :: proc(s: ^gpu.Simulation) {
    if  (s.movement == .WAVEFRONT || s.movement == .WAVEFRONT_UNIFORM) {
        gpu.wavefront_field(s)
    } else if s.movement == .HEAT_BLUR {
        gpu_heat.blur_step(&s.blur_heat, s.goal, sim.HEAT_BLUR_SWEEPS)
    } else if s.movement == .HEAT_FFT || s.movement == .HEAT_FFT_CAP || s.movement == .HEAT_METHOD || s.movement == .HEAT_METHOD_UNIFORM {
        gpu.pipeline_heat(s)
    } else if s.movement == .HEAT_PDE {
        gpu_heat.solve_steady_gpu(&s.heat, s.goal, 4000, MG_TOL, diagonal = true)
    } else {
        gpu_heat.solve_steady_gpu(&s.heat, s.goal, MG_ITERS, MG_TOL)
    }
}

cpu_field :: proc(s: ^sim.Simulation) {
    if s.movement == .HEAT {
        heat.solve(&s.heat, &s.goal, MG_ITERS, MG_TOL)
    } else if s.movement == .HEAT_PDE {
        // Same full solve budget as heat-pde-mg: only the preconditioner
        // differs. The interactive pipeline's 10-iteration budget is not
        // enough for plain diagonal PCG to converge.
        heat.solve_diagonal(&s.heat, &s.goal, 4000, MG_TOL)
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
    if cell < 0 do return -1
    n := len(trace.positions[0])
    if n == 0 || trace.positions[0][n-1] != cell {
        if n > 0 {
            old := trace.positions[0][n-1]
            dx, dy := cell%GRID-old%GRID, cell/GRID-old/GRID
            trace.cost += math.sqrt(f64(dx*dx+dy*dy))/f64(navmap.data[cell])
        }
        append(&trace.positions[0], cell)
        trace.min_ease = min(trace.min_ease, navmap.data[cell])
    }
    if cell == goal && trace.reached < 0 do trace.reached = frame
    return cell
}

track_multi :: proc(trace: ^Trace, units, navmap: cv.Mat(f32), goals: []int, frame: int) {
    pos: [3]int = {-1, -1, -1}
    count := 0
    for v, i in cv.pixels(units) {
        if v > 0 && count < 3 { pos[count] = i; count += 1 }
    }
    used: [3]bool
    // Assign each trail the nearest current position (stable identity).
    for t in 0..<3 {
        ntrail := len(trace.positions[t])
        best_j := -1
        best_d := max(int)
        for j in 0..<count {
            if used[j] do continue
            if ntrail == 0 {
                // initial seeding: keep scan order
                best_j = j
                break
            }
            last := trace.positions[t][ntrail-1]
            dx, dy := pos[j]%GRID-last%GRID, pos[j]/GRID-last/GRID
            d := dx*dx + dy*dy
            if d < best_d { best_d = d; best_j = j }
        }
        if best_j < 0 do continue
        used[best_j] = true
        cell := pos[best_j]
        if ntrail == 0 || trace.positions[t][ntrail-1] != cell {
            if ntrail > 0 {
                old := trace.positions[t][ntrail-1]
                dx, dy := cell%GRID-old%GRID, cell/GRID-old/GRID
                trace.cost += math.sqrt(f64(dx*dx+dy*dy)) / f64(max(navmap.data[cell], 0.001))
            }
            append(&trace.positions[t], cell)
            trace.min_ease = min(trace.min_ease, navmap.data[cell])
        }
    }
    all_reached := count >= len(goals)
    if all_reached {
        for g in goals {
            found := false
            for j in 0..<count do if pos[j] == g { found = true; break }
            if !found { all_reached = false; break }
        }
    }
    if all_reached && trace.reached < 0 do trace.reached = frame
}

show_result :: proc(scene: Scene, use_gpu: bool, samples: []f64, trace: Trace) {
    slice.sort(samples)
    moves := 0
    for t in 0..<3 do if len(trace.positions[t]) > 0 do moves += len(trace.positions[t]) - 1
    fmt.printf("RESULT,%s,%s,%s,%d,%d,%.5f,%.5f,%d,%d,%.3f,%.3f\n",
        scene.mode, scene.map_name, use_gpu ? "CUDA" : "CPU", scene.grid, len(samples),
        samples[len(samples)/2], samples[int(0.95*f64(len(samples)-1))],
        trace.reached, moves, trace.cost, trace.min_ease)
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

capture :: proc(rec: ^Recorder, scene: Scene, frame: int, trace: ^Trace, units_mat: ^cv.Mat(f32), goals: []int, state: rawptr, draw: ui.DrawFunc, phase: cstring = "", view: sim.Visualization = .NONE, label_override: cstring = "") {
    camera := rl.Camera2D{offset = {20, f32(HEIGHT-(PIXELS-40))/2}, zoom = f32(PIXELS-40)/f32(GRID)}
    rl.BeginTextureMode(rec.target)
    rl.ClearBackground({18,23,34,255})
    actual_view := view
    if actual_view == .NONE {
        actual_view = scene.preset == .SWAMP ? sim.Visualization.TERRAIN : sim.Visualization.HEAT
    }
    draw(state, actual_view, camera)
    inks := [3]rl.Color{{255,211,100,255}, {255,211,100,255}, {255,211,100,255}}
    colored := spectral_demo(scene) || scene.movement == .HEAT_METHOD
    if colored do inks = {{255,211,100,255}, {255,143,225,255}, {123,255,198,255}}
    rl.BeginMode2D(camera)
    for g in goals do rl.DrawCircleV(point(g), 2.3, {70,178,255,255})
    for t in 0..<3 {
        trail := trace.positions[t]
        for i in 1..<len(trail) {
            rl.DrawLineEx(point(trail[i-1]), point(trail[i]), 0.75, inks[t])
        }
    }
    for v, i in cv.pixels(units_mat^) {
        if v <= 0 do continue
        ink := inks[0]
        if colored {
            for trail, t in trace.positions {
                if len(trail) > 0 && trail[len(trail)-1] == i do ink = inks[t]
            }
        }
        rl.DrawCircleV(point(i), 1.6, ink)
    }
    rl.EndMode2D()
    label := label_override
    if label == "" {
        label = phase
        if label == "" do label = "simulação"
        rl.DrawText(rl.TextFormat("%dx%d  |  3 agentes  |  3 metas  |  %s", GRID, GRID, label), 20, i32(HEIGHT)-34, 18, {148,173,198,255})
    } else {
        rl.DrawText(label, 20, i32(HEIGHT)-34, 18, {148,173,198,255})
    }
    rl.EndTextureMode()
    write_frame(rec, scene.output, frame == scene.frames-1 && !spectral_demo(scene))
}

write_frame :: proc(rec: ^Recorder, output: string, poster: bool) {
    img := rl.LoadImageFromTexture(rec.target.texture)
    defer rl.UnloadImage(img)
    rl.ImageFlipVertical(&img)
    if poster do assert(rl.ExportImage(img, fmt.ctprintf("%s.png", output)))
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
