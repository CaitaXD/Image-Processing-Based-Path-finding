package maps

import "base:runtime"
import "core:math/rand"
import "../odin-opencv/buffers"
import cv "../odin-opencv"

OBSTACLE :: f32(0)
WALKABLE :: f32(1)

// The relaxation's scratch images. Every buffer is reused by later calls.
Automata_Workspace :: struct {
    neighbours:  cv.Mat(f32),
    to_walkable: cv.Mat(f32),
    to_obstacle: cv.Mat(f32),
    unchanged:   cv.Mat(f32),
    kept_value:  cv.Mat(f32),
    tmp:         cv.Mat(f32),
    ring:        cv.Mat(f32),
}

// cellular_automata writes the map into g, reusing g and the workspace.
cellular_automata :: proc(g: ^cv.Mat(f32), dims: [2]int, seed: u64, ws: ^Automata_Workspace, obstacle_rate:f32=0.45, relaxation_steps := 5) {
    buffers.resize(g, dims[1], dims[0])
    buffers.resize(&ws.neighbours, dims[1], dims[0])
    buffers.resize(&ws.to_walkable, dims[1], dims[0])
    buffers.resize(&ws.to_obstacle, dims[1], dims[0])
    buffers.resize(&ws.unchanged, dims[1], dims[0])
    buffers.resize(&ws.kept_value, dims[1], dims[0])
    buffers.resize(&ws.tmp, dims[1], dims[0])
    buffers.resize(&ws.ring, 3, 3)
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
