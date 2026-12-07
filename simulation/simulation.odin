package simulation

import "core:math"
import heat_field "procimg:fields/heat"
import heatmethod "procimg:fields/heatmethod"
import "procimg:maps"
import "procimg:nav"
import cv "procimg:odin-opencv"
import rl "vendor:raylib"

W :: #config(SIM_W, 400)
H :: #config(SIM_H, 400)

FPS                  :: 24
SIM_DT               :: f32(1.0 / FPS)

UNIT_MARKER_PX :: 6
GOAL_MARKER_PX :: 6

SEED                 :: u64(42)
UNIT_COUNT           :: 100
HEAT_SUBSTEPS        :: 2
HEAT_STEADY_MAX_ITER :: 10
HEAT_STEADY_TOL      :: f32(1e-1)
HEAT_RATE            :: 0.8
HEAT_DECAY           :: f32(1e-4)
HEAT_BLUR_SWEEPS  :: #config(HEAT_BLUR_SWEEPS, 128)
CAVERN_UNIT_SPACING  :: f32(0.35) // Preference for less crowded forward steps.
GOAL_COUNT           :: 10
SPAWN_FRACTION       :: 1.0
GOAL_SAMPLES         :: 128
UNIT_SPEED           :: 12.0
MAX_MOVE_STEP        :: 0.25

FLOW_STRIDE       :: 8
FLOW_ARROW_LENGTH :: 3.0
FLOW_ARROW_PX     :: 2.0
FLOW_ARROW_HEAD   :: 0.35

Visualization :: enum {
    NONE,
    HEAT,
    SOBEL,
    SOBEL_GX,
    SOBEL_GY,
    FLOW,
    TERRAIN,
}

VISUALIZATIONS  :: [?]Visualization{.NONE, .HEAT, .SOBEL, .FLOW, .TERRAIN}

Simulation :: struct {
    generation:  u64,
    dims:        [2]int,
    heat:        heat_field.HeatSolver,
    blur_heat: heat_field.Blur_Potential,
    fft_heat:    heat_field.FFT_Potential,
    fft_cap_heat: heat_field.FFT_Capacitance,
    hm:          heatmethod.HeatMethodSolver,
    heat_method_spacing: f32,
    movement:    Movement,
    last_heat_iterations: int,
    flow:        nav.FlowField,
    navmap:      cv.Mat(f32),
    units:       cv.Mat(f32),
    units_next:  cv.Mat(f32),
    goal:        cv.Mat(f32),
    rng_state:   u64,
    frame:       u64,
    map_img:     rl.Image,
    map_tex:     rl.Texture2D,
    map_gray:    []u8,
    preset:      maps.Preset,
    heat_img:    rl.Image,
    heat_tex:    rl.Texture2D,
    sobel_img:   rl.Image,
    sobel_tex:   rl.Texture2D,
    terrain_img: rl.Image,
    terrain_tex: rl.Texture2D,
    pipe:        ^Pipeline,
    automata:    maps.Automata_Workspace,
    goal_dist:   cv.Mat(i32),
    goal_queue:  cv.Mat(i32),
}

make :: proc(dims: [2]int, generation: u64, movement: Movement = .HEAT, preset: maps.Preset = .CAVERNS) -> Simulation {
    s := Simulation {
        dims        = dims,
        generation  = generation,
        movement    = movement,
        preset      = preset,
        heat_img    = rl.GenImageColor(cast(i32)dims[0], cast(i32)dims[1], rl.BLACK),
        map_img     = rl.GenImageColor(cast(i32)dims[0], cast(i32)dims[1], rl.BLACK),
        sobel_img   = rl.GenImageColor(cast(i32)dims[0], cast(i32)dims[1], rl.BLACK),
        terrain_img = rl.GenImageColor(cast(i32)dims[0], cast(i32)dims[1], rl.BLANK),
    }
    s.heat_tex = rl.LoadTextureFromImage(s.heat_img)
    rl.SetTextureFilter(s.heat_tex, .BILINEAR)
    s.map_tex = rl.LoadTextureFromImage(s.map_img)
    rl.SetTextureFilter(s.map_tex, .POINT)
    s.sobel_tex = rl.LoadTextureFromImage(s.sobel_img)
    rl.SetTextureFilter(s.sobel_tex, .BILINEAR)
    s.terrain_tex = rl.LoadTextureFromImage(s.terrain_img)
    rl.SetTextureFilter(s.terrain_tex, .POINT)

    reset(&s)
    return s
}

reset :: proc(s: ^Simulation) {
    seed := SEED + s.generation
    s.map_gray = nil
    maps.generate(&s.navmap, s.dims, seed, &s.automata, s.preset)
    rebuild(s)
}

rebuild :: proc(s: ^Simulation) {
    seed := SEED + s.generation
    units_comb_filter(&s.units, s.navmap, seed, UNIT_COUNT, SPAWN_FRACTION)
    cv.realloc(&s.goal_dist, s.dims[1], s.dims[0])
    cv.realloc(&s.goal_queue, s.dims[1], s.dims[0])
    
    
    
    goal_units_buf, _ := cv.mat_new(f32, int(s.units.rows), int(s.units.cols), context.temp_allocator)
    copy(goal_units_buf.data[:int(s.units.rows*s.units.cols)], s.units.data[:int(s.units.rows*s.units.cols)])
    cv.realloc(&s.goal, s.dims[1], s.dims[0])
    cv.fill(&s.goal, 0)
    for g in 0..<GOAL_COUNT {
        goal_pos := goal_cell(s.navmap, goal_units_buf, seed + u64(g) * 97, GOAL_SAMPLES, &s.goal_dist, &s.goal_queue)
        if goal_pos[0] >= 0 && goal_pos[1] >= 0 {
            goal_units_buf.data[goal_pos[0] + goal_pos[1] * int(s.navmap.cols)] = 1
            s.goal.data[goal_pos[0] + goal_pos[1] * int(s.navmap.cols)] = 1
        }
    }
    s.rng_state = seed
    cv.realloc(&s.units_next, int(s.units.rows), int(s.units.cols))
    prepare_fields(s)
    map_texture_update(s)
}

// Also used by the presentation runner after placing a fixed scene.
prepare_fields :: proc(s: ^Simulation) {
    w, h := s.dims[0], s.dims[1]
    switch s.movement {
    case .HEAT, .HEAT_PDE:
        heat_field.init(&s.heat, s.navmap, HEAT_RATE, HEAT_DECAY)
    case .HEAT_BLUR:
        heat_field.blur_potential_init(&s.blur_heat, s.navmap, HEAT_RATE, HEAT_DECAY)
    case .HEAT_FFT:
        heat_field.fft_potential_init(&s.fft_heat, w, h, HEAT_RATE, HEAT_DECAY)
    case .HEAT_FFT_CAP:
        heat_field.fft_cap_init(&s.fft_cap_heat, s.navmap, HEAT_RATE, HEAT_DECAY)
    case .HEAT_METHOD:
        s.heat_method_spacing = s.map_gray == nil && s.preset == .CAVERNS ? CAVERN_UNIT_SPACING : 0
        heatmethod.init(&s.hm, s.navmap)
    case .HEAT_METHOD_UNIFORM:
        s.heat_method_spacing = s.map_gray == nil && s.preset == .CAVERNS ? CAVERN_UNIT_SPACING : 0
        heatmethod.init(&s.hm, s.navmap, respect_cost = false)
    case .WAVEFRONT, .WAVEFRONT_UNIFORM:
        cv.realloc(&s.heat.field, h, w)
    case .GREEDY:
    }
    pipeline_setup(s)
    if s.movement == .GREEDY do return
    nav.flow_init(&s.flow, s.navmap)
    if s.movement == .HEAT {
        heat_field.solve(&s.heat, &s.goal)
    } else {
        pipeline_heat(s)
    }
    pipeline_flow(s)
}

load_map :: proc(s: ^Simulation, img: cv.Mat(u8)) {
    
    src := img
    resized_u8: cv.Mat(u8)
    if int(img.rows) != H || int(img.cols) != W {
        cv.resize(&src, &resized_u8, W, H)
    } else {
        resized_u8 = img
    }

    cv.realloc(&s.navmap, H, W)
    if s.map_gray == nil {
        s.map_gray = make_slice([]u8, W * H)
    }
    
    for y in 0..<H {
        for x in 0..<W {
            val := f32(resized_u8.data[x + y * W]) / 255.0
            s.map_gray[x + y * W] = resized_u8.data[x + y * W]
            s.navmap.data[x + y * W] = val
        }
    }

    rebuild(s)
}

regenerate :: proc(s: ^Simulation) {
    s.generation += 1
    reset(s)
}

set_movement :: proc(s: ^Simulation, m: Movement) {
    s.movement = m
    rebuild(s)
}

next_u64 :: proc(state: ^u64) -> u64 {
    state^ += 0x9E3779B97F4A7C15
    a := state^
    b := (a ~ (a >> 30)) * 0xBF58476D1CE4E5B9
    c := (b ~ (b >> 27)) * 0x94D049BB133111EB
    return (c) ~ (c >> 31)
}

pick :: proc(state: ^u64, n: int) -> int {
    assert(n > 0)
    return int(next_u64(state) % cast(u64)(n))
}

units_comb_filter :: proc(comb: ^cv.Mat(f32), navmap: cv.Mat(f32), seed: u64, count: int, spawn_fraction: f32) {
    cv.realloc(comb, int(navmap.rows), int(navmap.cols))
    cv.fill(comb, 0)

    band := max(1, int(f32(navmap.cols) * spawn_fraction))
    state := seed
    placed := 0
    for attempts := 0; placed < count && attempts < count * 200; attempts += 1 {
        x := pick(&state, band)
        y := pick(&state, int(navmap.rows))
        if navmap.data[x + y * int(navmap.cols)] <= 0 {
            continue
        }
        index := x + y * int(navmap.cols)
        if comb.data[index] != 0 {
            continue
        }
        comb.data[index] = 1
        placed += 1
    }
    assert(placed > 0, "spawn_comb: the spawn band must hold at least one walkable cell")
}

goal_cell :: proc(navmap: cv.Mat(f32), units: cv.Mat(f32), seed: u64, samples: int, dist, queue: ^cv.Mat(i32)) -> [2]int {
    w := int(navmap.cols)
    h := int(navmap.rows)

    for i in 0..<w * h {
        dist.data[i] = -1
    }

    tail := 0
    for i in 0..<w * h {
        if units.data[i] <= 0 {
            continue
        }
        dist.data[i] = 0
        queue.data[tail] = i32(i)
        tail += 1
    }

    head := 0
    for head < tail {
        i := int(queue.data[head])
        head += 1
        x := i % w
        y := i / w
        d := int(dist.data[i]) + 1

        if x > 0 && dist.data[i - 1] == -1 && navmap.data[i - 1] > 0 {
            dist.data[i - 1] = i32(d)
            queue.data[tail] = i32(i) - 1
            tail += 1
        }
        if x + 1 < w && dist.data[i + 1] == -1 && navmap.data[i + 1] > 0 {
            dist.data[i + 1] = i32(d)
            queue.data[tail] = i32(i) + 1
            tail += 1
        }
        if y > 0 && dist.data[i - w] == -1 && navmap.data[i - w] > 0 {
            dist.data[i - w] = i32(d)
            queue.data[tail] = i32(i - w)
            tail += 1
        }
        if y + 1 < h && dist.data[i + w] == -1 && navmap.data[i + w] > 0 {
            dist.data[i + w] = i32(d)
            queue.data[tail] = i32(i + w)
            tail += 1
        }
    }

    state := seed ~ 0xD1B54A32D192ED03
    best_x := 0
    best_y := 0
    best_d: int = 0
    found := false
    for _ in 0..<samples * 16 {
        x := pick(&state, w)
        y := pick(&state, h)
        index := x + y * w
        if dist.data[index] <= 0 {
            continue
        }
        if !found || int(dist.data[index]) > best_d {
            found = true
            best_d = int(dist.data[index])
            best_x = x
            best_y = y
        }
    }
    assert(found, "goal_cell: a reachable cell clear of the spawns must exist")

    return {best_x, best_y}
}

step :: proc(s: ^Simulation, dt: f32) {
    pipeline_step(s)
}

update_heat :: proc(s: ^Simulation, fixed_max: f32 = 0) {
    if s.movement == .GREEDY do return
    view := heat_field.HeatSolver{navmap = s.navmap, field = potential(s)}
    heat_field.update_texture(s.heat_tex, &s.heat_img, &view, fixed_max)
}

SobelComponent :: enum { MAG, GX, GY }

update_sobel :: proc(s: ^Simulation, fixed_max: f32 = 0, gamma: f32 = 1, component: SobelComponent = .MAG) {
    if s.movement == .GREEDY do return
    field := potential(s)
    w := int(s.navmap.cols)
    h := int(s.navmap.rows)
    max_mag := fixed_max
    mag_for :: proc(gx, gy: f32, component: SobelComponent) -> f32 {
        switch component {
        case .MAG: return abs(gx) + abs(gy)
        case .GX:  return abs(gx)
        case .GY:  return abs(gy)
        }
        return abs(gx) + abs(gy)
    }
    if max_mag <= 0 {
        for y in 1 ..< h - 1 {
            for x in 1 ..< w - 1 {
                i := x + y * w
                if s.navmap.data[i] <= 0 do continue
                gx := -field.data[(x - 1) + (y - 1) * w] - 2 * field.data[(x - 1) + y * w] - field.data[(x - 1) + (y + 1) * w] +
                       field.data[(x + 1) + (y - 1) * w] + 2 * field.data[(x + 1) + y * w] + field.data[(x + 1) + (y + 1) * w]
                gy := -field.data[(x - 1) + (y - 1) * w] - 2 * field.data[x + (y - 1) * w] - field.data[(x + 1) + (y - 1) * w] +
                       field.data[(x - 1) + (y + 1) * w] + 2 * field.data[x + (y + 1) * w] + field.data[(x + 1) + (y + 1) * w]
                m := mag_for(gx, gy, component)
                if m > max_mag do max_mag = m
            }
        }
    }
    inv := f32(1) / max(max_mag, f32(1e-6))
    pixels := cast([^]rl.Color)s.sobel_img.data
    for y in 0 ..< h {
        for x in 0 ..< w {
            i := x + y * w
            if s.navmap.data[i] <= 0 || x == 0 || y == 0 || x == w - 1 || y == h - 1 {
                pixels[i] = {0, 0, 0, 0}
                continue
            }
            gx := -field.data[(x - 1) + (y - 1) * w] - 2 * field.data[(x - 1) + y * w] - field.data[(x - 1) + (y + 1) * w] +
                   field.data[(x + 1) + (y - 1) * w] + 2 * field.data[(x + 1) + y * w] + field.data[(x + 1) + (y + 1) * w]
            gy := -field.data[(x - 1) + (y - 1) * w] - 2 * field.data[x + (y - 1) * w] - field.data[(x + 1) + (y - 1) * w] +
                       field.data[(x - 1) + (y + 1) * w] + 2 * field.data[x + (y + 1) * w] + field.data[(x + 1) + (y + 1) * w]
            t := clamp(mag_for(gx, gy, component) * inv, 0, 1)
            if gamma != 1 && t > 0 { t = math.pow(t, gamma) }
            if t > 0 { t = 0.04 + 0.96 * t } // small floor, higher contrast
            shade := u8(255 * t)
            pixels[i] = {u8(20 * t), u8(255 * t), u8(200 * t), u8(255 * clamp(t * 1.8, 0, 1))}
        }
    }
    rl.UpdateTexture(s.sobel_tex, s.sobel_img.data)
}

draw :: proc(s: ^Simulation, visualization: Visualization, camera: rl.Camera2D) {
    rl.BeginMode2D(camera)
    shown := visualization
    if s.movement == .GREEDY && (shown == .HEAT || shown == .SOBEL || shown == .FLOW) {
        shown = .NONE
    }
    map_tint := rl.WHITE
    if shown == .FLOW {
        // Dim the board so the overlay remains the focus.
        map_tint = {150, 150, 150, 255}
    }
    if shown != .SOBEL && shown != .SOBEL_GX && shown != .SOBEL_GY {
        rl.DrawTextureEx(s.map_tex, {0, 0}, 0, 1, map_tint)
    }
    switch shown {
    case .HEAT:
        rl.DrawTextureEx(s.heat_tex, {0, 0}, 0, 1, rl.WHITE)
    case .SOBEL, .SOBEL_GX, .SOBEL_GY:
        rl.DrawTextureEx(s.sobel_tex, {0, 0}, 0, 1, rl.WHITE)
    case .FLOW:
        draw_flow_field(s, camera)
    case .TERRAIN:
        rl.DrawTextureEx(s.terrain_tex, {0, 0}, 0, 1, rl.WHITE)
    case .NONE:
    }

    unit_size := max(1, UNIT_MARKER_PX / camera.zoom)
    goal_size := max(1, GOAL_MARKER_PX / camera.zoom)
    if s.movement == .HEAT_METHOD || s.movement == .HEAT_METHOD_UNIFORM {
        // Leave a visible blue border around units occupying goal cells.
        draw_markers(s.goal, goal_size, rl.BLUE)
        draw_markers(s.units, unit_size, rl.RED, &s.goal)
    } else {
        draw_markers(s.units, unit_size, rl.RED)
        draw_markers(s.goal, goal_size, rl.BLUE)
    }
    rl.EndMode2D()
}

draw_markers :: proc(img: cv.Mat(f32), size: f32, color: rl.Color, inset_at: ^cv.Mat(f32) = nil) {
    for y in 0..<int(img.rows) {
        for x in 0..<int(img.cols) {
            i := x + y * int(img.cols)
            if img.data[i] <= 0 {
                continue
            }
            px := inset_at != nil && inset_at.data[i] > 0 ? size*0.5 : size
            corner := [2]f32{f32(x) + 0.5, f32(y) + 0.5} - {px / 2, px / 2}
            rl.DrawRectangleV(corner, {px, px}, color)
        }
    }
}

map_texture_update :: proc(s: ^Simulation) {
    pixels := cast([^]rl.Color)s.map_img.data
    if s.map_gray != nil {
        
        for y in 0..<s.dims[1] {
            for x in 0..<s.dims[0] {
                g := s.map_gray[x + y * s.dims[0]]
                pixels[x + y * s.dims[0]] = rl.Color{g, g, g, 255}
            }
        }
    } else {
        
        for y in 0..<s.dims[1] {
            for x in 0..<s.dims[0] {
                pixels[x + y * s.dims[0]] = rl.Color{u8(s.navmap.data[x + y * s.dims[0]] * 255), u8(s.navmap.data[x + y * s.dims[0]] * 255), u8(s.navmap.data[x + y * s.dims[0]] * 255), 255}
            }
        }
    }
    
    if s.map_tex.id != 0 {
        rl.UnloadTexture(s.map_tex)
    }
    s.map_tex = rl.LoadTextureFromImage(s.map_img)
    rl.SetTextureFilter(s.map_tex, .POINT)

    terrain_texture_update(s)
}

terrain_texture_update :: proc(s: ^Simulation) {
    if s.terrain_img.data == nil || s.navmap.data == nil do return
    pixels := cast([^]rl.Color)s.terrain_img.data
    for y in 0..<s.dims[1] {
        for x in 0..<s.dims[0] {
            cost := s.navmap.data[x + y * s.dims[0]]
            if cost <= 0 {
                pixels[x + y * s.dims[0]] = rl.Color{220, 60, 60, 170}
            } else {
                c := clamp(cost, 0, 1)
                g := u8(90 + 140 * c)
                pixels[x + y * s.dims[0]] = rl.Color{40, g, 60, 150}
            }
        }
    }
    if s.terrain_tex.id != 0 {
        rl.UnloadTexture(s.terrain_tex)
    }
    s.terrain_tex = rl.LoadTextureFromImage(s.terrain_img)
    rl.SetTextureFilter(s.terrain_tex, .POINT)
}

draw_flow_field :: proc(s: ^Simulation, camera: rl.Camera2D) {
    thickness := max(0.5, FLOW_ARROW_PX / camera.zoom)

    for y := FLOW_STRIDE / 2; y < int(s.flow.field.rows); y += FLOW_STRIDE {
        for x := FLOW_STRIDE / 2; x < int(s.flow.field.cols); x += FLOW_STRIDE {
            dir := cv.at(&s.flow.field, x, y)^
            if dir[0] == 0 && dir[1] == 0 {
                continue
            }

            start := [2]f32{f32(x) + 0.5, f32(y) + 0.5}
            tip := start + dir * FLOW_ARROW_LENGTH

            angle := math.atan2(dir[1], dir[0])
            hue := (angle + f32(math.PI)) / (2 * f32(math.PI)) * 360
            color := rl.ColorFromHSV(hue, 0.85, 1.0)

            rl.DrawLineEx(start, tip, thickness, color)

            head_len := f32(FLOW_ARROW_LENGTH * FLOW_ARROW_HEAD)
            turn := f32(math.PI) * 5 / 6
            head_a := tip + [2]f32{
                math.cos(angle + turn) * head_len,
                math.sin(angle + turn) * head_len,
            }
            head_b := tip + [2]f32{
                math.cos(angle - turn) * head_len,
                math.sin(angle - turn) * head_len,
            }
            rl.DrawLineEx(tip, head_a, thickness, color)
            rl.DrawLineEx(tip, head_b, thickness, color)
        }
    }
}
