package maps

import "base:runtime"
import "core:math/rand"
import cv "procimg:odin-opencv"

Preset :: enum { CAVERNS, OPEN, HILLS, SWAMP, U_TRAP, RECTANGLES, MAZE }

parse_preset :: proc(name: string) -> (Preset, bool) {
    switch name {
    case "caverns": return .CAVERNS, true
    case "open": return .OPEN, true
    case "hills": return .HILLS, true
    case "swamp": return .SWAMP, true
    case "u-trap": return .U_TRAP, true
    case "rectangles": return .RECTANGLES, true
    case "maze": return .MAZE, true
    }
    return .CAVERNS, false
}

generate :: proc(g: ^cv.Mat(f32), dims: [2]int, seed: u64, ws: ^Automata_Workspace, preset: Preset) {
    if preset == .CAVERNS {
        cellular_automata(g, dims, seed, ws)
        return
    }
    cv.realloc(g, dims[1], dims[0])
    cv.fill(g, f64(WALKABLE))
    switch preset {
    case .CAVERNS, .OPEN:
    case .HILLS, .SWAMP:
        wetness(g, seed, ws, preset == .SWAMP)
    case .U_TRAP:
        // Closed on the right; a unit inside must initially move left.
        rectangle(g, {22, 26}, {55, 30}, OBSTACLE)
        rectangle(g, {51, 26}, {55, 74}, OBSTACLE)
        rectangle(g, {22, 70}, {55, 74}, OBSTACLE)
    case .RECTANGLES:
        for bounds in ([?][4]int{{16,12,27,64}, {40,42,55,87}, {67,8,76,56}, {78,69,91,83}}) {
            rectangle(g, {bounds[0], bounds[1]}, {bounds[2], bounds[3]}, OBSTACLE)
        }
    case .MAZE:
        maze(g, seed)
    }
}

@(private)
rectangle :: proc(g: ^cv.Mat(f32), lo, hi: [2]int, value: f32) {
    w, h := int(g.cols), int(g.rows)
    for y in lo[1]*h/100..<hi[1]*h/100 {
        for x in lo[0]*w/100..<hi[0]*w/100 do g.data[x+y*w] = value
    }
}

@(private)
wetness :: proc(g: ^cv.Mat(f32), seed: u64, ws: ^Automata_Workspace, swamp: bool) {
    w, h := int(g.cols), int(g.rows)
    cv.realloc(&ws.tmp, h, w)
    cv.realloc(&ws.ring, 3, 3)
    cv.fill(&ws.ring, 1.0/9.0)
    // Correlated seed cells followed by synchronous local averaging.
    // A central wet belt on the swamp keeps the cost contrast visible.
    r := rand.create(seed)
    gen := runtime.default_random_generator(&r)
    block := max(1, min(w, h)/28)
    for by := 0; by < h; by += block {
        for bx := 0; bx < w; bx += block {
            noise := rand.float32(gen)
            for y in by..<min(h, by+block) {
                for x in bx..<min(w, bx+block) {
                    v := noise
                    if swamp {
                        dx := (f32(x)+0.5)/f32(w)-0.5
                        dy := (f32(y)+0.5)/f32(h)-0.5
                        belt := clamp((1-(dx/0.14)*(dx/0.14)-(dy/0.24)*(dy/0.24))*1.8, 0, 1)
                        v = belt*(0.72+0.28*noise) + (1-belt)*0.12*noise
                    }
                    g.data[x+y*w] = v
                }
            }
        }
    }
    src, dst := g, &ws.tmp
    for _ in 0..<6 {
        cv.filter_2d(src, dst, &ws.ring, border_type = .REPLICATE)
        src, dst = dst, src
    }
    for v, i in cv.pixels(src) {
        // A sharp wet/dry shoulder makes the choice of a cheaper next
        // step visible, while both the mud and the banks stay walkable.
        wet := swamp ? clamp((v-0.42)*16, 0, 1) : v
        g.data[i] = clamp(1-0.82*wet-0.12*v, 0.06, 1)
    }
}

@(private)
maze :: proc(g: ^cv.Mat(f32), seed: u64) {
    w, h := int(g.cols), int(g.rows)
    mw, mh := min(11, (w-1)/2), min(11, (h-1)/2)
    if mw < 2 || mh < 2 do return
    tw, th := 2*mw+1, 2*mh+1
    tiles: [23*23]bool
    seen: [11*11]bool
    stack: [dynamic; 121]int
    append(&stack, 0)
    seen[0], tiles[1+tw] = true, true
    r := rand.create(seed)
    gen := runtime.default_random_generator(&r)
    for len(stack) > 0 {
        i := stack[len(stack)-1]
        x, y := i%mw, i/mw
        choices: [dynamic; 4][2]int
        for d in ([4][2]int{{1,0},{-1,0},{0,1},{0,-1}}) {
            nx, ny := x+d[0], y+d[1]
            if nx >= 0 && nx < mw && ny >= 0 && ny < mh && !seen[nx+ny*mw] do append(&choices, d)
        }
        if len(choices) == 0 {
            pop(&stack)
            continue
        }
        d := choices[rand.int_max(len(choices), gen)]
        tx, ty := 2*x+1, 2*y+1
        tiles[tx+d[0]+(ty+d[1])*tw] = true
        tiles[tx+2*d[0]+(ty+2*d[1])*tw] = true
        j := (x+d[0])+(y+d[1])*mw
        seen[j] = true
        append(&stack, j)
    }
    for y in 0..<h {
        for x in 0..<w {
            g.data[x+y*w] = tiles[x*tw/w+(y*th/h)*tw] ? WALKABLE : OBSTACLE
        }
    }
}
