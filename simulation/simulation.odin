package simulation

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
GOAL_MARKER_PX :: 4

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
    goal_x:      int,
    goal_y:      int,
    goal_dx:     int,
    goal_dy:     int,
    rng_state:   u64,
    map_img:     rl.Image,
    map_tex:     rl.Texture2D,
    map_gray:    []u8,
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
    s.goal_x = goal_pos[0]
    s.goal_y = goal_pos[1]
    s.goal_dx = 0
    s.goal_dy = 0
    s.rng_state = seed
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
load_map :: proc(s: ^Simulation, img: cv.Mat(u8)) {
    // Resize to grid if needed
    src := img
    resized_u8: cv.Mat(u8)
    if int(img.rows) != H || int(img.cols) != W {
        cv.resize(&src, &resized_u8, W, H)
    } else {
        resized_u8 = img
    }

    buffers.resize(&s.navmap, H, W)
    if s.map_gray == nil {
        s.map_gray = make_slice([]u8, W * H)
    }
    // Find min and max for contrast stretching (normalize so lowest=0, highest=255)
    min_val := u8(255)
    max_val := u8(0)
    for i in 0..<W * H {
        v := resized_u8.data[i]
        if v < min_val { min_val = v }
        if v > max_val { max_val = v }
    }
    range := f32(max_val) - f32(min_val)
    if range < 1 { range = 1 }
    for y in 0..<H {
        for x in 0..<W {
            val := (f32(resized_u8.data[x + y * W]) - f32(min_val)) / range
            s.map_gray[x + y * W] = 255 if val > 0.5 else 0
            s.navmap.data[x + y * W] = maps.WALKABLE if val > 0.5 else maps.OBSTACLE
        }
    }

    rebuild(s)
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
    assert(found, "goal_cell: a reachable cell clear of the spawns must exist")

    return {best_x, best_y}
}

step :: proc(s: ^Simulation, dt: f32) {
    pipeline_step(s)
}

// move_goal performs one step of a random walk on the goal. It collects all
// walkable neighbours, avoids reversing the previous direction when possible,
// and picks randomly among the remaining options so the goal does not get
// stuck bouncing off a single wall.
move_goal :: proc(s: ^Simulation) {
    w := int(s.navmap.cols)
    h := int(s.navmap.rows)
    dirs := [4][2]int{{1, 0}, {-1, 0}, {0, 1}, {0, -1}}

    // Collect walkable neighbours, preferring open areas over tight corners.
    cands_idx: [4]int
    cands_deg: [4]int
    ncand := 0
    for d in 0..<4 {
        nx := s.goal_x + dirs[d][0]
        ny := s.goal_y + dirs[d][1]
        if nx < 0 || ny < 0 || nx >= w || ny >= h {
            continue
        }
        if s.navmap.data[nx + ny * w] != maps.WALKABLE {
            continue
        }
        // Avoid immediate reversal when there are other options
        if s.goal_dx == -dirs[d][0] && s.goal_dy == -dirs[d][1] && ncand > 0 {
            continue
        }
        // Compute openness of target cell
        deg := 0
        for d2 in 0..<4 {
            tx := nx + dirs[d2][0]
            ty := ny + dirs[d2][1]
            if tx >= 0 && ty >= 0 && tx < w && ty < h && s.navmap.data[tx + ty * w] == maps.WALKABLE {
                deg += 1
            }
        }
        cands_idx[ncand] = d
        cands_deg[ncand] = deg
        ncand += 1
    }

    if ncand == 0 {
        // Truly stuck: try reversing
        for d in 0..<4 {
            nx := s.goal_x + dirs[d][0]
            ny := s.goal_y + dirs[d][1]
            if nx >= 0 && ny >= 0 && nx < w && ny < h && s.navmap.data[nx + ny * w] == maps.WALKABLE {
                s.goal_x = nx
                s.goal_y = ny
                s.goal_dx = dirs[d][0]
                s.goal_dy = dirs[d][1]
                heat.splat_goal_disc_into(&s.goal, s.navmap, {nx, ny}, GOAL_RADIUS)
                return
            }
        }
        return
    }

    // Pick from candidates, preferring the most open ones (highest degree).
    // Among ties, pick randomly.
    best_deg := 0
    for i in 0..<ncand {
        if cands_deg[i] > best_deg {
            best_deg = cands_deg[i]
        }
    }
    top: [4]int
    ntop := 0
    for i in 0..<ncand {
        if cands_deg[i] == best_deg {
            top[ntop] = cands_idx[i]
            ntop += 1
        }
    }
    // Pick randomly among top candidates
    pick_idx := top[pick(&s.rng_state, ntop)]
    nx := s.goal_x + dirs[pick_idx][0]
    ny := s.goal_y + dirs[pick_idx][1]
    s.goal_x = nx
    s.goal_y = ny
    s.goal_dx = dirs[pick_idx][0]
    s.goal_dy = dirs[pick_idx][1]
    heat.splat_goal_disc_into(&s.goal, s.navmap, {nx, ny}, GOAL_RADIUS)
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
    // Draw the goal as a single marker at its centre, not the whole disc
    corner := [2]f32{f32(s.goal_x) + 0.5, f32(s.goal_y) + 0.5} - {goal_size / 2, goal_size / 2}
    rl.DrawRectangleV(corner, {goal_size, goal_size}, rl.BLUE)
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
        // Show binary black/white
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
                pixels[x + y * s.dims[0]] = s.navmap.data[x + y * s.dims[0]] == maps.WALKABLE ? rl.WHITE : rl.BLACK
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
