package wavefront

import "base:runtime"
import "core:math"
import cv "procimg:odin-opencv"

// Weighted wavefront by grey-level morphological dilation.
//
// The front is a grey-level image: each newly reached cell carries its
// arrival time. One dilation expands it with an additive structuring element
// whose weight is the time to cross an edge (the reciprocal of the smaller
// traversal cost of its endpoints). A cell is labelled when first reached.
// No priority queue is involved: propagation is a dense morphological
// dilation followed by a mask of previously unvisited cells. With unit costs
// every weight is 1 and this is the classic binary brushfire wavefront.

INF :: f32(1e30)

@(private="file")
Workspace :: struct {
    rows, cols: int,
    passable:   cv.Mat(f32),
    front:      cv.Mat(f32),
    dilated:    cv.Mat(f32),
    next_front: cv.Mat(f32),
    dist:       cv.Mat(f32),
}

@(private="file")
ws: Workspace

edge_time :: proc(a, b: f32) -> f32 {
    if a <= 0 || b <= 0 do return INF
    return 1 / min(a, b)
}

@(private="file")
ensure_workspace :: proc(rows, cols: int) {
    if ws.rows == rows && ws.cols == cols && ws.dist.data != nil do return
    // Persistent workspace: it is shared across calls and survives the
    // caller's temp allocator scope.
    allocator := runtime.default_allocator()
    cv.realloc(&ws.passable, rows, cols, allocator)
    cv.realloc(&ws.front, rows, cols, allocator)
    cv.realloc(&ws.dilated, rows, cols, allocator)
    cv.realloc(&ws.next_front, rows, cols, allocator)
    cv.realloc(&ws.dist, rows, cols, allocator)
    ws.rows, ws.cols = rows, cols
}

// distance computes the arrival time from goal cells over a 4-neighborhood.
// dist gets -1 for unreachable cells, else the arrival time rounded to the
// nearest integer step. queue is kept for API compatibility and unused.
// distance_partial runs at most max_steps dilation levels and reports whether
// the front was exhausted. State is kept in the package workspace so the next
// call with more steps continues the same propagation (call distance_reset
// when the goal/navmap changes).
distance_reset :: proc(navmap: cv.Mat(f32), goal: cv.Mat(f32)) {
    w := int(navmap.cols)
    h := int(navmap.rows)
    if w <= 0 || h <= 0 do return
    ensure_workspace(h, w)
    nav := navmap
    cv.threshold(&nav, &ws.passable, 0, 1, .BINARY)
    cv.fill(&ws.dist, f64(INF))
    cv.fill(&ws.front, f64(INF))
    cv.fill(&ws.next_front, f64(INF))
    pass := ws.passable.data
    for i in 0..<w*h {
        if pass[i] > 0 && goal.data[i] > 0 {
            ws.dist.data[i] = 0
            ws.front.data[i] = 0
        }
    }
}

distance_partial :: proc(navmap: cv.Mat(f32), dist_out: []i32, max_steps: int) -> bool {
    w := int(navmap.cols)
    h := int(navmap.rows)
    if w <= 0 || h <= 0 do return true
    ensure_workspace(h, w)
    cost := navmap.data
    pass := ws.passable.data
    done := false
    steps := max_steps > 0 ? max_steps : w+h
    for iteration in 0..<steps {
        front, dilated, next := ws.front.data, ws.dilated.data, ws.next_front.data
        for y in 0..<h {
            for x in 0..<w {
                i := x + y*w
                if pass[i] <= 0 {
                    dilated[i] = INF
                    continue
                }
                best := front[i]
                if x > 0 && front[i-1] < INF {
                    candidate := front[i-1] + edge_time(cost[i], cost[i-1])
                    if candidate < best do best = candidate
                }
                if x < w-1 && front[i+1] < INF {
                    candidate := front[i+1] + edge_time(cost[i], cost[i+1])
                    if candidate < best do best = candidate
                }
                if y > 0 && front[i-w] < INF {
                    candidate := front[i-w] + edge_time(cost[i], cost[i-w])
                    if candidate < best do best = candidate
                }
                if y < h-1 && front[i+w] < INF {
                    candidate := front[i+w] + edge_time(cost[i], cost[i+w])
                    if candidate < best do best = candidate
                }
                dilated[i] = best
            }
        }
        changed := 0
        for i in 0..<w*h {
            if pass[i] > 0 && ws.dist.data[i] >= INF && dilated[i] < INF {
                ws.dist.data[i] = dilated[i]
                next[i] = dilated[i]
                changed += 1
            }
        }
        ws.front, ws.next_front = ws.next_front, ws.front
        cv.fill(&ws.next_front, f64(INF))
        if changed == 0 { done = true; break }
    }
    for i in 0..<w*h {
        d := ws.dist.data[i]
        dist_out[i] = d >= INF ? -1 : i32(math.round(d))
    }
    return done
}

distance :: proc(navmap: cv.Mat(f32), goal: cv.Mat(f32), dist, queue: []i32) {
    w := int(navmap.cols)
    h := int(navmap.rows)
    distance_reset(navmap, goal)
    distance_partial(navmap, dist, w+h)
}
