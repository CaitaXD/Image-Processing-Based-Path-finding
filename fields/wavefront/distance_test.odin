package wavefront

import "core:testing"
import cv "procimg:odin-opencv"

@(test)
unit_cost_matches_brushfire_distance :: proc(t: ^testing.T) {
    w, h := 11, 7
    nav, goal: cv.Mat(f32)
    cv.realloc(&nav, h, w)
    cv.realloc(&goal, h, w)
    cv.fill(&nav, 1)
    cv.fill(&goal, 0)
    goal.data[10+3*w] = 1
    dist := make([]i32, w*h)
    queue := make([]i32, w*h)
    distance(nav, goal, dist, queue)
    testing.expect(t, dist[10+3*w] == 0)
    testing.expect(t, dist[5+3*w] == 5)
    testing.expect(t, dist[0+3*w] == 10)
    testing.expect(t, dist[10] == 3)
}

@(test)
costly_strip_delays_the_wavefront :: proc(t: ^testing.T) {
    w, h := 11, 7
    nav, goal: cv.Mat(f32)
    cv.realloc(&nav, h, w)
    cv.realloc(&goal, h, w)
    cv.fill(&nav, 1)
    cv.fill(&goal, 0)
    for y in 0..<h do nav.data[5+y*w] = 0.1
    goal.data[10+3*w] = 1
    dist := make([]i32, w*h)
    queue := make([]i32, w*h)
    distance(nav, goal, dist, queue)
    // Entering and leaving a 0.1-cost cell each cost 1/0.1 = 10 steps.
    testing.expect(t, dist[5+3*w] == 14)
    testing.expect(t, dist[0+3*w] == 28)
    // A path that avoids the strip still costs the same three steps.
    testing.expect(t, dist[10] == 3)
}

@(test)
walls_stay_unreachable :: proc(t: ^testing.T) {
    w, h := 9, 5
    nav, goal: cv.Mat(f32)
    cv.realloc(&nav, h, w)
    cv.realloc(&goal, h, w)
    cv.fill(&nav, 1)
    cv.fill(&goal, 0)
    for y in 0..<h do nav.data[4+y*w] = 0
    goal.data[8+2*w] = 1
    dist := make([]i32, w*h)
    queue := make([]i32, w*h)
    distance(nav, goal, dist, queue)
    testing.expect(t, dist[0+2*w] == -1)
    testing.expect(t, dist[8+2*w] == 0)
}
