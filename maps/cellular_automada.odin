package maps

import "base:runtime"
import "core:math/rand"
import cv "procimg:odin-opencv"

OBSTACLE :: f32(0)
WALKABLE :: f32(1)

Automata_Workspace :: struct {
    neighbours:  cv.Mat(f32),
    to_walkable: cv.Mat(f32),
    to_obstacle: cv.Mat(f32),
    unchanged:   cv.Mat(f32),
    kept_value:  cv.Mat(f32),
    tmp:         cv.Mat(f32),
    ring:        cv.Mat(f32),
}

cellular_automata :: proc(g: ^cv.Mat(f32), dims: [2]int, seed: u64, ws: ^Automata_Workspace, obstacle_rate:f32=0.45, relaxation_steps := 5) {
    cv.realloc(g, dims[1], dims[0])
    cv.realloc(&ws.neighbours, dims[1], dims[0])
    cv.realloc(&ws.to_walkable, dims[1], dims[0])
    cv.realloc(&ws.to_obstacle, dims[1], dims[0])
    cv.realloc(&ws.unchanged, dims[1], dims[0])
    cv.realloc(&ws.kept_value, dims[1], dims[0])
    cv.realloc(&ws.tmp, dims[1], dims[0])
    cv.realloc(&ws.ring, 3, 3)
    ring_values := [9]f32{1, 1, 1, 1, 0, 1, 1, 1, 1}
    copy(ws.ring.data[:9], ring_values[:])

    r := rand.create(u64(seed))
    gen := runtime.default_random_generator(&r)
    cv.fill(g, 0)
    for x in 0..<dims[0] {
        for y in 0..<dims[1] {
            noise := rand.float32(gen)
            if noise >= obstacle_rate {
                cv.at(g, x, y)^ = WALKABLE
            }
        }
    }

    src := g
    dst := &ws.tmp
    for _ in 0..<relaxation_steps {
        cv.filter_2d(src, &ws.neighbours, &ws.ring)
        cv.threshold(&ws.neighbours, &ws.to_walkable, 4.5, 1, .BINARY)
        cv.threshold(&ws.neighbours, &ws.to_obstacle, 3.5, 1, .BINARY_INV)
        cv.add(&ws.to_walkable, &ws.to_obstacle, &ws.unchanged)
        cv.convert_to(&ws.unchanged, &ws.unchanged, cv.mat_type_of(f32), -1, 1)
        cv.mul(&ws.unchanged, src, &ws.kept_value)
        cv.add(&ws.to_walkable, &ws.kept_value, dst)
        src, dst = dst, src
    }

    if src != g {
        n := int(g.rows * g.cols)
        copy(g.data[:n], src.data[:n])
    }
}

Hills_Workspace :: struct {
    noise:  cv.Mat(f32),
    tmp:    cv.Mat(f32),
    kernel: cv.Mat(f32),
}

// hills generates a grayscale cost map: peaks are impassable (0), valleys are cheap (high).
// Cost increases as you go up (1 - normalized elevation), so going downhill reduces cost.
hills :: proc(g: ^cv.Mat(f32), dims: [2]int, seed: u64, ws: ^Hills_Workspace, peak_threshold: f32 = 0.82, smooth_passes := 4) {
    cv.realloc(g, dims[1], dims[0])
    cv.realloc(&ws.noise, dims[1], dims[0])
    cv.realloc(&ws.tmp, dims[1], dims[0])
    cv.realloc(&ws.kernel, 5, 5)
    for i in 0..<25 { ws.kernel.data[i] = 1.0 / 25.0 }

    r := rand.create(u64(seed))
    gen := runtime.default_random_generator(&r)
    for x in 0..<dims[0] {
        for y in 0..<dims[1] {
            cv.at(g, x, y)^ = rand.float32(gen)
        }
    }

    // Smooth to form hills.
    src := g
    dst := &ws.tmp
    for _ in 0..<smooth_passes {
        cv.filter_2d(src, dst, &ws.kernel)
        src, dst = dst, src
    }
    if src != g {
        n := int(g.rows * g.cols)
        copy(g.data[:n], src.data[:n])
    }

    // Normalize to [0,1].
    n := int(g.rows * g.cols)
    min_v := g.data[0]
    max_v := g.data[0]
    for i in 1..<n {
        if g.data[i] < min_v do min_v = g.data[i]
        if g.data[i] > max_v do max_v = g.data[i]
    }
    span := max_v - min_v
    if span == 0 do span = 1
    for i in 0..<n {
        g.data[i] = (g.data[i] - min_v) / span
    }

    // Convert elevation to cost: peaks -> 0 (impassable), valleys -> 1 (cheap).
    for i in 0..<n {
        e := g.data[i]
        if e >= peak_threshold {
            g.data[i] = 0
        } else {
            g.data[i] = 1 - (e / peak_threshold)
        }
    }
}
