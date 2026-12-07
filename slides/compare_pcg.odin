// From the repository root:
// ./build.sh run slides/compare_pcg.odin -file -o:speed -- slides/demos 256
package main

import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:time"
import rl "vendor:raylib"
import heat "procimg:fields/heat"
import "procimg:maps"
import cv "procimg:odin-opencv"
import "procimg:stencil"

GRID: int = 256
RATE :: f32(0.8)
DECAY :: f32(1e-4)
TARGET :: f32(1e-3)
SNAPSHOT :: 128
CHECK_EVERY :: 128
LIMIT :: 100000
SAMPLES :: 3
WARMUPS :: 1

main :: proc() {
    assert(len(os.args) == 2 || len(os.args) == 3, "usage: compare_pcg OUTPUT_DIRECTORY [GRID]")
    rl.SetTraceLogLevel(.WARNING)
    dir := os.args[1]
    if len(os.args) == 3 {
        size, ok := strconv.parse_int(os.args[2])
        assert(ok && size >= 16)
        GRID = size
    }
    navmap, g, applied: cv.Mat(f32)
    ws: maps.Automata_Workspace
    maps.generate(&navmap, {GRID, GRID}, 42, &ws, .CAVERNS)
    cv.realloc(&g, GRID, GRID)
    cv.fill(&g, 0)
    cv.realloc(&applied, GRID, GRID)
    set_goals(&g, navmap)

    blur: heat.Blur_Potential
    pcg: heat.HeatSolver
    heat.blur_potential_init(&blur, navmap, RATE, DECAY)
    heat.init(&pcg, navmap, RATE, DECAY)
    a := &pcg.stencil[0]

    // The PCG driver makes one initial application of A, then one per iteration.
    heat.blur_potential_step(&blur, &g, SNAPSHOT)
    snapshot_iters := heat.solve_diagonal(&pcg, &g, SNAPSHOT - 1, 0)
    assert(snapshot_iters + 1 == SNAPSHOT)
    blur_shot := residual(a, &blur.field, &g, &applied)
    pcg_shot := residual(a, &pcg.field, &g, &applied)
    peak: f32
    for v, i in cv.pixels(&pcg.field) do peak = max(peak, v, blur.field.data[i])
    if GRID == 256 {
        export_field(fmt.ctprintf("%s/pcg-compare-blur.png", dir), blur.field, navmap, g, peak)
        export_field(fmt.ctprintf("%s/pcg-compare-diagonal.png", dir), pcg.field, navmap, g, peak)
    }

    // Calibrate the first qualifying batch, then time the actual sweep pass
    // without the extra residual probes. Both solvers start from zero.
    blur_steps := SNAPSHOT
    for residual(a, &blur.field, &g, &applied) > f64(TARGET) {
        assert(blur_steps < LIMIT, "blur did not reach the benchmark tolerance")
        heat.blur_potential_step(&blur, &g, CHECK_EVERY)
        blur_steps += CHECK_EVERY
    }

    blur_ms, pcg_ms, mg_ms: [SAMPLES]f64
    pcg_steps, mg_steps: int
    blur_r, pcg_r, mg_r, blur_diff, mg_diff: f64
    for i in 0..<WARMUPS+SAMPLES {
        cv.fill(&blur.field, 0)
        stamp := time.tick_now()
        heat.blur_potential_step(&blur, &g, blur_steps)
        elapsed := time.duration_milliseconds(time.tick_since(stamp))
        if i >= WARMUPS do blur_ms[i-WARMUPS] = elapsed
        blur_r = residual(a, &blur.field, &g, &applied)

        cv.fill(&pcg.field, 0)
        stamp = time.tick_now()
        pcg_steps = heat.solve_diagonal(&pcg, &g, LIMIT, TARGET*0.99)
        elapsed = time.duration_milliseconds(time.tick_since(stamp))
        if i >= WARMUPS do pcg_ms[i-WARMUPS] = elapsed
        pcg_r = residual(a, &pcg.field, &g, &applied)
        blur_diff = relative_difference(blur.field, pcg.field)
        copy(applied.data[:GRID*GRID], pcg.field.data[:GRID*GRID])

        cv.fill(&pcg.field, 0)
        stamp = time.tick_now()
        mg_steps = heat.solve(&pcg, &g, LIMIT, TARGET*0.99)
        elapsed = time.duration_milliseconds(time.tick_since(stamp))
        if i >= WARMUPS do mg_ms[i-WARMUPS] = elapsed
        mg_diff = relative_difference(pcg.field, applied)
        mg_r = residual(a, &pcg.field, &g, &applied)
        assert(max(blur_r, pcg_r, mg_r) <= f64(TARGET), "a measured field is above tolerance")
    }
    slice.sort(blur_ms[:])
    slice.sort(pcg_ms[:])
    slice.sort(mg_ms[:])
    fmt.println("method,grid,samples,warmups,target,snapshot_passes,snapshot_residual,steps,median_ms,residual,difference_vs_pcg")
    rows := [?]struct {
        method: string, steps: int, median_ms, residual, snapshot_residual, difference: f64,
    }{
        {"heat-blur", blur_steps, blur_ms[SAMPLES/2], blur_r, blur_shot, blur_diff},
        {"heat-pde", pcg_steps, pcg_ms[SAMPLES/2], pcg_r, pcg_shot, 0},
        {"heat-pde-mg", mg_steps, mg_ms[SAMPLES/2], mg_r, 0, mg_diff},
    }
    for row in rows {
        fmt.printf("%s,%d,%d,%d,%.8g,%d,%.8g,%d,%.6f,%.8g,%.8g\n", row.method,
            GRID, SAMPLES, WARMUPS, TARGET, SNAPSHOT, row.snapshot_residual, row.steps,
            row.median_ms, row.residual, row.difference)
    }
}

set_goals :: proc(g: ^cv.Mat(f32), navmap: cv.Mat(f32)) {
    // Same positions (snapped to open cells) as the caverns demo.
    goals := [?][2]f32{{0.78, 0.28}, {0.76, 0.68}, {0.50, 0.20}}
    for xy in goals {
        x, y := int(xy[0]*f32(GRID)), int(xy[1]*f32(GRID))
        best, at := max(int), -1
        for v, i in cv.pixels(navmap) {
            if v <= 0 || g.data[i] > 0 do continue
            dx, dy := i%GRID-x, i/GRID-y
            d := dx*dx+dy*dy
            if d < best do best, at = d, i
        }
        assert(at >= 0)
        g.data[at] = 1
    }
}

residual :: proc(a: ^stencil.Kernel, field, g, applied: ^cv.Mat(f32)) -> f64 {
    stencil.apply(a, field, applied)
    return relative_difference(applied^, g^)
}

relative_difference :: proc(field, reference: cv.Mat(f32)) -> f64 {
    diff_sq, norm_sq: f64
    for v, i in cv.pixels(reference) {
        d := f64(field.data[i]) - f64(v)
        diff_sq += d*d
        norm_sq += f64(v)*f64(v)
    }
    return math.sqrt(diff_sq/norm_sq)
}

export_field :: proc(path: cstring, field, navmap, g: cv.Mat(f32), peak: f32) {
    image := rl.GenImageColor(i32(GRID), i32(GRID), {15, 23, 38, 255})
    defer rl.UnloadImage(image)
    pixels := cast([^]rl.Color)image.data
    for v, i in cv.pixels(field) {
        if navmap.data[i] <= 0 do continue
        t := math.pow(clamp(v/peak, 0, 1), f32(0.4))
        pixels[i] = heat.heat_color(t)
    }
    for goal, i in cv.pixels(g) {
        if goal <= 0 do continue
        pos := [2]f32{f32(i%GRID), f32(i/GRID)}
        rl.ImageDrawCircleV(&image, pos, 2, rl.WHITE)
    }
    assert(rl.ExportImage(image, path), "could not write comparison field")
}
