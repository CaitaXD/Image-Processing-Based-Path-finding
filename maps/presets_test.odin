package maps

import "base:runtime"
import "core:testing"
import cv "procimg:odin-opencv"

@(test)
presets_generate_the_expected_terrain :: proc(t: ^testing.T) {
    runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
    context.allocator = context.temp_allocator
    w, h := 128, 96
    a, b: cv.Mat(f32)
    ws: Automata_Workspace
    for preset in ([?]Preset{.CAVERNS, .OPEN, .HILLS, .SWAMP, .U_TRAP, .RECTANGLES, .MAZE}) {
        generate(&a, {w, h}, 42, &ws, preset)
        generate(&b, {w, h}, 42, &ws, preset)
        lo, hi, walls := f32(1), f32(0), 0
        valid := true
        for v, i in cv.pixels(&a) {
            lo, hi = min(lo, v), max(hi, v)
            if v == 0 do walls += 1
            valid = valid && v >= 0 && v <= 1 && v == b.data[i]
        }
        testing.expectf(t, valid && hi > 0, "%v should be walkable and deterministic", preset)
        switch preset {
        case .OPEN: testing.expect(t, lo == 1)
        case .HILLS, .SWAMP: testing.expect(t, lo > 0 && hi-lo > 0.5)
        case .CAVERNS, .U_TRAP, .RECTANGLES, .MAZE: testing.expect(t, walls > 0)
        }
    }
}
