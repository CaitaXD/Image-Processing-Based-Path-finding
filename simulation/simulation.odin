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
    gif_frames:  []cv.Mat(u8),
    gif_navmaps: []cv.Mat(f32),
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
// apply_highpass converts an image to a high-pass filtered navmap and grayscale display.
// Returns the number of walkable cells.
apply_highpass :: proc(s: ^Simulation, resized_u8: cv.Mat(u8)) -> int {
    // Convert to f32 for signed high-pass computation
    src := resized_u8
    resized := cv.Mat(f32){}
    cv.convert_to(&src, &resized, cv.mat_type_of(f32), 1, 0)

    // Low-pass: Gaussian blur
    blurred := cv.Mat(f32){}
    cv.gaussian_blur(&resized, &blurred, {9, 9}, {3.0, 3.0}, cv.BorderType.REFLECT_101)

    // High-pass: original - blurred
    neg_blurred := cv.Mat(f32){}
    cv.convert_to(&blurred, &neg_blurred, cv.mat_type_of(f32), -1, 0)
    highpass := cv.Mat(f32){}
    cv.add(&resized, &neg_blurred, &highpass)

    // Absolute value: max(highpass, -highpass)
    neg_hp := cv.Mat(f32){}
    cv.convert_to(&highpass, &neg_hp, cv.mat_type_of(f32), -1, 0)
    abs_hp := cv.Mat(f32){}
    cv.max(&highpass, &neg_hp, &abs_hp)

    // Normalize to 0..255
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

    buffers.resize(&s.navmap, H, W)
    if s.map_gray == nil {
        s.map_gray = make_slice([]u8, W * H)
    }
    walkable := 0
    for y in 0..<H {
        for x in 0..<W {
            val := u8(abs_hp.data[x + y * W])
            s.map_gray[x + y * W] = val
            if val > 8 {
                s.navmap.data[x + y * W] = maps.WALKABLE
                walkable += 1
            } else {
                s.navmap.data[x + y * W] = maps.OBSTACLE
            }
        }
    }
    return walkable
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

// load_gif reads all frames from a GIF file and sets up animated map playback.
load_gif :: proc(s: ^Simulation, path: string) -> bool {
    n := cv.gif_frame_count(fmt.ctprintf("%s", path))
    if n <= 0 {
        return false
    }
    frames, ok := cv.read_gif_frames(fmt.ctprintf("%s", path))
    if !ok || len(frames) == 0 {
        return false
    }

    // Cancel previous GIF
    s.gif_active = false
    s.gif_frames = frames
    s.gif_frame = 0
    s.gif_timer = 0

    // Prebake all frames: high-pass filter + threshold into navmaps
    navmaps := make_slice([]cv.Mat(f32), len(frames))
    for i in 0..<len(frames) {
        buffers.resize(&navmaps[i], H, W)
        src := frames[i]
        resized: cv.Mat(u8)
        if int(frames[i].rows) != H || int(frames[i].cols) != W {
            cv.resize(&src, &resized, W, H)
        } else {
            resized = frames[i]
        }
        // Apply high-pass filter
        resized_f32 := cv.Mat(f32){}
        cv.convert_to(&resized, &resized_f32, cv.mat_type_of(f32), 1, 0)
        blurred := cv.Mat(f32){}
        cv.gaussian_blur(&resized_f32, &blurred, {9, 9}, {3.0, 3.0}, cv.BorderType.REFLECT_101)
        neg_blurred := cv.Mat(f32){}
        cv.convert_to(&blurred, &neg_blurred, cv.mat_type_of(f32), -1, 0)
        highpass := cv.Mat(f32){}
        cv.add(&resized_f32, &neg_blurred, &highpass)
        neg_hp := cv.Mat(f32){}
        cv.convert_to(&highpass, &neg_hp, cv.mat_type_of(f32), -1, 0)
        abs_hp := cv.Mat(f32){}
        cv.max(&highpass, &neg_hp, &abs_hp)
        max_val := f32(0)
        for j in 0..<W * H {
            if abs_hp.data[j] > max_val {
                max_val = abs_hp.data[j]
            }
        }
        if max_val < 1e-6 {
            max_val = 1
        }
        cv.convert_to(&abs_hp, &abs_hp, cv.mat_type_of(f32), 255.0 / f64(max_val), 0)
        for y in 0..<H {
            for x in 0..<W {
                val := u8(abs_hp.data[x + y * W])
                navmaps[i].data[x + y * W] = maps.WALKABLE if val > 8 else maps.OBSTACLE
            }
        }
    }
    s.gif_navmaps = navmaps
    s.gif_frame = 0
    s.gif_timer = 0
    s.gif_active = true

    // Use first frame as the map
    buffers.resize(&s.navmap, H, W)
    if s.map_gray == nil {
        s.map_gray = make_slice([]u8, W * H)
    }
    for i in 0..<W * H {
        s.navmap.data[i] = s.gif_navmaps[0].data[i]
        s.map_gray[i] = u8(s.gif_navmaps[0].data[i] == maps.WALKABLE ? 255 : 0)
    }
    update_map(s)
    return true
}

// advance_gif advances to the next GIF frame if enough time has passed.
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

    // Use prebaked navmap
    navmap := s.gif_navmaps[s.gif_frame]
    has_walkable := false
    for i in 0..<W * H {
        s.navmap.data[i] = navmap.data[i]
        s.map_gray[i] = u8(navmap.data[i] == maps.WALKABLE ? 255 : 0)
        if navmap.data[i] == maps.WALKABLE {
            has_walkable = true
        }
    }
    if !has_walkable {
        // Skip this frame, try next
        s.gif_frame = (s.gif_frame + 1) % len(s.gif_frames)
        return
    }
    update_map(s)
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
