package simulation

import "core:fmt"
import "core:math"
import "../odin-opencv/buffers"
import "../heat"
import "../maps"
import "../nav"
import cv "../odin-opencv"
import rl "vendor:raylib"

W :: 400
H :: 400

FPS                  :: 24
SIM_DT               :: f32(1.0 / FPS)

UNIT_MARKER_PX :: 6
GOAL_MARKER_PX :: 10

SEED                 :: u64(42)
UNIT_COUNT           :: 100
HEAT_SUBSTEPS        :: 2
HEAT_RATE            :: 0.5
HEAT_DECAY           :: 0.000002
GOAL_RADIUS          :: 1.0
SPAWN_FRACTION       :: 0.2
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
    FLOW,
}

VISUALIZATIONS  :: [?]Visualization{.NONE, .HEAT, .FLOW}

GifFrame :: struct {
    navmap:   cv.Mat(f32),
    heat:     cv.Mat(f32),
    flow:     cv.Mat([2]f32),
    map_gray: []u8,
}

Simulation :: struct {
    generation:  u64,
    dims:        [2]int,
    heat:        heat.HeatSolver,
    flow:        nav.FlowField,
    navmap:      cv.Mat(f32),
    units:       cv.Mat(f32),
    units_next:  cv.Mat(f32),
    goal:        cv.Mat(f32),
    map_img:     rl.Image,
    map_tex:     rl.Texture2D,
    map_gray:    []u8,
    gif_frames:  []GifFrame,
    gif_frame:   int,
    gif_active:  bool,
    gif_timer:   int,
    gif_speed:   int,
    heat_img:    rl.Image,
    heat_tex:    rl.Texture2D,
    pipe:        ^Pipeline,
    automata:    maps.Automata_Workspace,
    goal_dist:   cv.Mat(i32),
    goal_queue:  cv.Mat(i32),
}

make :: proc(dims: [2]int, generation: u64) -> Simulation {
    s := Simulation {
        dims        = dims,
        generation  = generation,
        heat_img    = rl.GenImageColor(cast(i32)dims[0], cast(i32)dims[1], rl.BLACK),
        map_img     = rl.GenImageColor(cast(i32)dims[0], cast(i32)dims[1], rl.BLACK),
        gif_speed   = 12,
    }
    s.heat_tex = rl.LoadTextureFromImage(s.heat_img)
    rl.SetTextureFilter(s.heat_tex, .BILINEAR)
    s.map_tex = rl.LoadTextureFromImage(s.map_img)
    rl.SetTextureFilter(s.map_tex, .POINT)

    reset(&s)
    return s
}

reset :: proc(s: ^Simulation) {
    seed := SEED + s.generation
    s.map_gray = nil
    maps.cellular_automata(&s.navmap, s.dims, seed, &s.automata)
    rebuild(s)
}

// rebuild rebuilds the heat, flow, units, and goal from the current navmap.
rebuild :: proc(s: ^Simulation) {
    seed := SEED + s.generation
    heat.solver_init(&s.heat, s.navmap, HEAT_RATE, HEAT_DECAY)
    units_comb_filter(&s.units, s.navmap, seed, UNIT_COUNT, SPAWN_FRACTION)
    buffers.resize(&s.goal_dist, s.dims[1], s.dims[0])
    buffers.resize(&s.goal_queue, s.dims[1], s.dims[0])
    goal_pos := goal_cell(s.navmap, s.units, seed, GOAL_SAMPLES, &s.goal_dist, &s.goal_queue)
    heat.splat_goal_disc_into(&s.goal, s.navmap, goal_pos, GOAL_RADIUS)
    buffers.resize(&s.units_next, int(s.units.rows), int(s.units.cols))
    heat.solve_steady(&s.heat, &s.goal)
    nav.flow_init(&s.flow, s.navmap)
    pipeline_setup(s)
    nav.update(&s.flow, &s.heat)

    map_texture_update(s)
}

// load_map replaces the navmap with one sampled from a raylib image. The image is
// converted to grayscale, resized to the grid, and thresholded: bright pixels become
// walkable, dark pixels become obstacles.
// compute_highpass applies high-pass filter to resized_u8, writing results into navmap and map_gray.
// Returns the number of walkable cells.
compute_highpass :: proc(navmap: ^cv.Mat(f32), map_gray: []u8, resized_u8: cv.Mat(u8)) -> int {
    src := resized_u8
    resized := cv.Mat(f32){}
    cv.convert_to(&src, &resized, cv.mat_type_of(f32), 1, 0)

    blurred := cv.Mat(f32){}
    cv.gaussian_blur(&resized, &blurred, {9, 9}, {3.0, 3.0}, cv.BorderType.REFLECT_101)

    neg_blurred := cv.Mat(f32){}
    cv.convert_to(&blurred, &neg_blurred, cv.mat_type_of(f32), -1, 0)
    highpass := cv.Mat(f32){}
    cv.add(&resized, &neg_blurred, &highpass)

    neg_hp := cv.Mat(f32){}
    cv.convert_to(&highpass, &neg_hp, cv.mat_type_of(f32), -1, 0)
    abs_hp := cv.Mat(f32){}
    cv.max(&highpass, &neg_hp, &abs_hp)

    max_val := f32(0)
    for i in 0..<W * H {
        if abs_hp.data[i] > max_val {
            max_val = abs_hp.data[i]
        }
    }
    if max_val < 1e-6 {
        max_val = 1
    }
    cv.convert_to(&abs_hp, &abs_hp, cv.mat_type_of(f32), 255.0 / f64(max_val), 0)

    walkable := 0
    for y in 0..<H {
        for x in 0..<W {
            val := u8(abs_hp.data[x + y * W])
            map_gray[x + y * W] = val
            if val > 8 {
                navmap.data[x + y * W] = maps.WALKABLE
                walkable += 1
            } else {
                navmap.data[x + y * W] = maps.OBSTACLE
            }
        }
    }
    return walkable
}

// apply_highpass converts an image to a high-pass filtered navmap and grayscale display.
// Returns the number of walkable cells.
apply_highpass :: proc(s: ^Simulation, resized_u8: cv.Mat(u8)) -> int {
    buffers.resize(&s.navmap, H, W)
    if s.map_gray == nil {
        s.map_gray = make_slice([]u8, W * H)
    }
    return compute_highpass(&s.navmap, s.map_gray, resized_u8)
}

load_map :: proc(s: ^Simulation, img: cv.Mat(u8)) {
    // Resize to grid if needed
    src := img
    resized: cv.Mat(u8)
    if int(img.rows) != H || int(img.cols) != W {
        cv.resize(&src, &resized, W, H)
    } else {
        resized = img
    }

    apply_highpass(s, resized)
    rebuild(s)
}

// clamp_units_to_walkable moves units on obstacle cells to the nearest walkable cell.
clamp_units_to_walkable :: proc(s: ^Simulation) {
    for i in 0..<int(s.units.rows * s.units.cols) {
        if s.units.data[i] > 0 && s.navmap.data[i] != maps.WALKABLE {
            best := -1
            best_dist := f32(1e9)
            x := i % int(s.units.cols)
            y := i / int(s.units.cols)
            for j in 0..<int(s.units.rows * s.units.cols) {
                if s.navmap.data[j] != maps.WALKABLE || s.units.data[j] > 0 {
                    continue
                }
                jx := j % int(s.units.cols)
                jy := j / int(s.units.cols)
                dx := f32(x - jx)
                dy := f32(y - jy)
                d := dx * dx + dy * dy
                if d < best_dist {
                    best_dist = d
                    best = j
                }
            }
            if best >= 0 {
                s.units.data[best] = s.units.data[i]
                s.units.data[i] = 0
            } else {
                s.units.data[i] = 0
            }
        }
    }
}

// load_gif reads all frames from a GIF file, prebakes the field for each, and sets
// up animated map playback. No heat/flow recomputation happens during playback.
load_gif :: proc(s: ^Simulation, path: string) -> bool {
    n := cv.gif_frame_count(fmt.ctprintf("%s", path))
    if n <= 0 {
        return false
    }
    raw_frames, ok := cv.read_gif_frames(fmt.ctprintf("%s", path))
    if !ok || len(raw_frames) == 0 {
        return false
    }

    // Cancel previous GIF
    s.gif_active = false

    // Prebake each frame: navmap, heat field, flow field, map_gray
    prebaked := make_slice([]GifFrame, len(raw_frames))
    goal_pos: [2]int
    goal_set := false
    for fi in 0..<len(raw_frames) {
        // Compute navmap from frame
        src := raw_frames[fi]
        resized: cv.Mat(u8)
        if int(src.rows) != H || int(src.cols) != W {
            cv.resize(&src, &resized, W, H)
        } else {
            resized = src
        }

        navmap := cv.Mat(f32){}
        buffers.resize(&navmap, H, W)
        map_gray := make_slice([]u8, W * H)
        walkable := compute_highpass(&navmap, map_gray, resized)
        if walkable == 0 {
            continue
        }

        // Compute goal position on first frame only
        if !goal_set {
            seed := SEED + s.generation
            units := cv.Mat(f32){}
            units_comb_filter(&units, navmap, seed, UNIT_COUNT, SPAWN_FRACTION)
            dist := cv.Mat(i32){}
            queue := cv.Mat(i32){}
            buffers.resize(&dist, H, W)
            buffers.resize(&queue, H, W)
            goal_pos = goal_cell(navmap, units, seed, GOAL_SAMPLES, &dist, &queue)
            goal_set = true
        }

        // Clamp goal to walkable if needed
        gx := goal_pos[0]
        gy := goal_pos[1]
        if gx < 0 || gx >= W || gy < 0 || gy >= H || navmap.data[gx + gy * W] != maps.WALKABLE {
            // Find nearest walkable
            found := false
            for i in 0..<W * H {
                if navmap.data[i] == maps.WALKABLE {
                    gx = i % W
                    gy = i / W
                    found = true
                    break
                }
            }
            if !found {
                continue
            }
        }

        // Solve heat
        solver := heat.HeatSolver{}
        heat.solver_init(&solver, navmap, HEAT_RATE, HEAT_DECAY)
        goal_mat := cv.Mat(f32){}
        heat.splat_goal_disc_into(&goal_mat, navmap, [2]int{gx, gy}, GOAL_RADIUS)
        heat.solve_steady(&solver, &goal_mat)

        // Compute flow
        flow := nav.FlowField{}
        nav.flow_init(&flow, navmap)
        nav.update(&flow, &solver)

        prebaked[fi] = GifFrame{
            navmap   = navmap,
            heat     = solver.field,
            flow     = flow.field,
            map_gray = map_gray,
        }
    }

    // Filter out skipped frames
    valid: [dynamic]GifFrame
    reserve(&valid, len(prebaked))
    for f in prebaked {
        if f.navmap.data != nil {
            append(&valid, f)
        }
    }
    if len(valid) == 0 {
        return false
    }

    s.gif_frames = valid[:]
    s.gif_frame = 0
    s.gif_timer = 0
    s.gif_active = true

    // Use first frame as current map
    first := &s.gif_frames[0]
    buffers.resize(&s.navmap, H, W)
    nn := int(s.navmap.rows) * int(s.navmap.cols)
    copy(s.navmap.data[:nn], first.navmap.data[:nn])
    buffers.resize(&s.goal, H, W)
    cv.fill(&s.goal, 0)
    copy(s.map_gray, first.map_gray)
    cv.fill(&s.heat.field, 0)
    copy(s.heat.field.data[:nn], first.heat.data[:nn])
    nav.flow_init(&s.flow, s.navmap)
    copy(s.flow.field.data[:nn], first.flow.data[:nn])
    map_texture_update(s)

    // Clamp units
    clamp_units_to_walkable(s)

    return true
}

// advance_gif swaps to the next prebaked GIF frame (no recomputation).
advance_gif :: proc(s: ^Simulation) {
    if !s.gif_active || len(s.gif_frames) <= 1 {
        return
    }
    s.gif_timer += 1
    if s.gif_timer < s.gif_speed {
        return
    }
    s.gif_timer = 0
    s.gif_frame = (s.gif_frame + 1) % len(s.gif_frames)

    frame := &s.gif_frames[s.gif_frame]
    n := int(s.navmap.rows) * int(s.navmap.cols)
    copy(s.navmap.data[:n], frame.navmap.data[:n])
    copy(s.flow.field.data[:n], frame.flow.data[:n])
    copy(s.map_gray, frame.map_gray)
    map_texture_update(s)
}

// update_map updates the heat, flow, and map texture from the current navmap
// without resetting units or goal. Units on obstacles are moved to the nearest
// walkable cell.
update_map :: proc(s: ^Simulation) {
    heat.solver_update_navmap(&s.heat, s.navmap)
    heat.solve_steady(&s.heat, &s.goal)
    nav.flow_init(&s.flow, s.navmap)
    nav.update(&s.flow, &s.heat)
    pipeline_setup(s)
    map_texture_update(s)

    // Clamp units to walkable cells
    for i in 0..<int(s.units.rows * s.units.cols) {
        if s.units.data[i] > 0 && s.navmap.data[i] != maps.WALKABLE {
            best := -1
            best_dist := f32(1e9)
            x := i % int(s.units.cols)
            y := i / int(s.units.cols)
            for j in 0..<int(s.units.rows * s.units.cols) {
                if s.navmap.data[j] != maps.WALKABLE || s.units.data[j] > 0 {
                    continue
                }
                jx := j % int(s.units.cols)
                jy := j / int(s.units.cols)
                dx := f32(x - jx)
                dy := f32(y - jy)
                d := dx * dx + dy * dy
                if d < best_dist {
                    best_dist = d
                    best = j
                }
            }
            if best >= 0 {
                s.units.data[best] = s.units.data[i]
                s.units.data[i] = 0
            } else {
                s.units.data[i] = 0
            }
        }
    }

    // Clamp goal to walkable cells
    goal_has_walkable := false
    for i in 0..<int(s.goal.rows * s.goal.cols) {
        if s.goal.data[i] > 0 && s.navmap.data[i] == maps.WALKABLE {
            goal_has_walkable = true
            break
        }
    }
    if !goal_has_walkable {
        for i in 0..<int(s.goal.rows * s.goal.cols) {
            if s.goal.data[i] > 0 {
                s.goal.data[i] = 0
            }
        }
        for i in 0..<int(s.goal.rows * s.goal.cols) {
            if s.navmap.data[i] == maps.WALKABLE {
                s.goal.data[i] = 1
                break
            }
        }
    }
}

regenerate :: proc(s: ^Simulation) {
    s.generation += 1
    reset(s)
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
    buffers.resize(comb, int(navmap.rows), int(navmap.cols))
    cv.fill(comb, 0)

    band := max(1, int(f32(navmap.cols) * spawn_fraction))
    // Fall back to the whole map if the spawn band has no walkable cells
    if band > 1 {
        has_walkable := false
        for x in 0..<band {
            for y in 0..<int(navmap.rows) {
                if navmap.data[x + y * int(navmap.cols)] == maps.WALKABLE {
                    has_walkable = true
                    break
                }
            }
            if has_walkable do break
        }
        if !has_walkable do band = int(navmap.cols)
    }
    state := seed
    placed := 0
    for attempts := 0; placed < count && attempts < count * 200; attempts += 1 {
        x := pick(&state, band)
        y := pick(&state, int(navmap.rows))
        if navmap.data[x + y * int(navmap.cols)] != maps.WALKABLE {
            continue
        }
        index := x + y * int(navmap.cols)
        if comb.data[index] != 0 {
            continue
        }
        comb.data[index] = 1
        placed += 1
    }
    // If we couldn't place any units, place them on any walkable cell
    if placed == 0 {
        for i in 0..<int(navmap.rows * navmap.cols) {
            if navmap.data[i] == maps.WALKABLE && comb.data[i] == 0 {
                comb.data[i] = 1
                placed += 1
                if placed >= count do break
            }
        }
    }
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

        if x > 0 && dist.data[i - 1] == -1 && navmap.data[i - 1] == maps.WALKABLE {
            dist.data[i - 1] = i32(d)
            queue.data[tail] = i32(i) - 1
            tail += 1
        }
        if x + 1 < w && dist.data[i + 1] == -1 && navmap.data[i + 1] == maps.WALKABLE {
            dist.data[i + 1] = i32(d)
            queue.data[tail] = i32(i) + 1
            tail += 1
        }
        if y > 0 && dist.data[i - w] == -1 && navmap.data[i - w] == maps.WALKABLE {
            dist.data[i - w] = i32(d)
            queue.data[tail] = i32(i - w)
            tail += 1
        }
        if y + 1 < h && dist.data[i + w] == -1 && navmap.data[i + w] == maps.WALKABLE {
            dist.data[i + w] = i32(d)
            queue.data[tail] = i32(i + w)
            tail += 1
        }
    }

    state := seed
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
    if !found {
        // Fall back to the first walkable cell
        for i in 0..<w * h {
            if navmap.data[i] == maps.WALKABLE {
                return {i % w, i / w}
            }
        }
        return {0, 0}
    }

    return {best_x, best_y}
}

step :: proc(s: ^Simulation, dt: f32) {
    advance_gif(s)
    pipeline_step(s)
}

update_heat :: proc(s: ^Simulation) {
    heat.update_texture(s.heat_tex, &s.heat_img, &s.heat)
}

draw :: proc(s: ^Simulation, visualization: Visualization, camera: rl.Camera2D) {
    rl.BeginMode2D(camera)
    rl.DrawTextureEx(s.map_tex, {0, 0}, 0, 1, rl.WHITE)
    switch visualization {
    case .HEAT:
        rl.DrawTextureEx(s.heat_tex, {0, 0}, 0, 1, rl.WHITE)
    case .FLOW:
        draw_flow_field(s, camera)
    case .NONE:
    }

    unit_size := max(1, UNIT_MARKER_PX / camera.zoom)
    goal_size := max(1, GOAL_MARKER_PX / camera.zoom)
    draw_markers(s.units, unit_size, rl.RED)
    draw_markers(s.goal, goal_size, rl.BLUE)
    rl.EndMode2D()
}

draw_markers :: proc(img: cv.Mat(f32), size: f32, color: rl.Color) {
    for y in 0..<int(img.rows) {
        for x in 0..<int(img.cols) {
            if img.data[x + y * int(img.cols)] <= 0 {
                continue
            }
            corner := [2]f32{f32(x) + 0.5, f32(y) + 0.5} - {size / 2, size / 2}
            rl.DrawRectangleV(corner, {size, size}, color)
        }
    }
}

map_texture_update :: proc(s: ^Simulation) {
    pixels := cast([^]rl.Color)s.map_img.data
    if s.map_gray != nil {
        // Show the original grayscale image
        for y in 0..<s.dims[1] {
            for x in 0..<s.dims[0] {
                g := s.map_gray[x + y * s.dims[0]]
                pixels[x + y * s.dims[0]] = rl.Color{g, g, g, 255}
            }
        }
    } else {
        // Default: binary walkable/obstacle
        for y in 0..<s.dims[1] {
            for x in 0..<s.dims[0] {
                pixels[x + y * s.dims[0]] = s.navmap.data[x + y * s.dims[0]] == maps.WALKABLE ? rl.GRAY : rl.BLACK
            }
        }
    }
    // Unload old texture and create a new one from the updated image
    if s.map_tex.id != 0 {
        rl.UnloadTexture(s.map_tex)
    }
    s.map_tex = rl.LoadTextureFromImage(s.map_img)
    rl.SetTextureFilter(s.map_tex, .POINT)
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
