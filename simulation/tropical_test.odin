package simulation

import "core:testing"
import "../fields/heat"
import tropical "../fields/tropical"
import "../maps"
import cv "../odin-opencv"

@(test)
tropical_matches_geodesic :: proc(t: ^testing.T) {
    w, h := 24, 24
    navmap: cv.Mat(f32)
    cv.realloc(&navmap, h, w)
    for y in 0..<h {
        for x in 0..<w {
            navmap.data[x + y*w] = (x == 12 || (x + y*3) % 7 == 0) ? maps.OBSTACLE : maps.WALKABLE
        }
    }

    s: Simulation
    s.dims = {w, h}
    s.navmap = navmap
    s.movement = .TROPICAL
    heat.solver_init(&s.heat, navmap, HEAT_RATE, HEAT_DECAY)
    cv.realloc(&s.goal, h, w)
    cv.fill(&s.goal, 0)
    s.goal.data[8 + 12*w] = 1
    cv.realloc(&s.goal_dist, h, w)
    cv.realloc(&s.goal_queue, h, w)

    geodesic_field(&s)
    expected: cv.Mat(f32)
    cv.realloc(&expected, h, w)
    copy(expected.data[:w*h], s.heat.field.data[:w*h])

    tropical_field(&s)
    for i in 0..<w*h {
        assert(abs(s.heat.field.data[i] - expected.data[i]) < 1e-6,
            "tropical convolution must match BFS geodesic distance")
    }
    for y in 0..<h {
        for x in 13..<w {
            assert(s.heat.field.data[x + y*w] == 0,
                "unreachable cells must stay zero and must not poison far")
        }
    }
}

