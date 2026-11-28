package nav

import "base:runtime"
import "../odin-opencv/buffers"
import "../heat"
import "../maps"
import cv "../odin-opencv"

FlowField :: struct {
    navmap:    cv.Mat(f32),
    field:     cv.Mat([2]f32),
    gx:        cv.Mat(f32),
    gy:        cv.Mat(f32),
    mag:       cv.Mat(f32),
    wall_mask: cv.Mat(u8),
    lo:        cv.Mat(f32),
    hi:        cv.Mat(f32),
    tmp:       cv.Mat(f32),
    lo_wall:   cv.Mat(u8),
    hi_wall:   cv.Mat(u8),
}

// flow_init sets f up for walls, reusing every buffer it already owns.
flow_init :: proc(f: ^FlowField, walls: cv.Mat(f32), allocator := context.allocator) {
    f.navmap = walls

    w := int(walls.cols)
    h := int(walls.rows)

    buffers.resize(&f.field, h, w, allocator)
    buffers.resize(&f.gx, h, w, allocator)
    buffers.resize(&f.gy, h, w, allocator)
    buffers.resize(&f.mag, h, w, allocator)
    buffers.resize(&f.wall_mask, h, w, allocator)
    buffers.resize(&f.lo, h, w, allocator)
    buffers.resize(&f.hi, h, w, allocator)
    buffers.resize(&f.tmp, h, w, allocator)
    buffers.resize(&f.lo_wall, h, w, allocator)
    buffers.resize(&f.hi_wall, h, w, allocator)

    prepare(f)
}

make :: proc(walls: cv.Mat(f32), allocator := context.allocator) -> (f: FlowField, err: runtime.Allocator_Error) #optional_allocator_error {
    flow_init(&f, walls, allocator)
    return
}

update :: proc(f: ^FlowField, s: ^heat.HeatSolver) {
    assert(s.field.cols == f.navmap.cols && s.field.rows == f.navmap.rows)

    central_diff(f, &s.field, 1, 0, &f.gx)
    central_diff(f, &s.field, 0, 1, &f.gy)
    cv.magnitude(&f.gx, &f.gy, &f.mag)
    cv.max_scalar(&f.mag, 1e-30, &f.mag)
    cv.div(&f.gx, &f.mag, &f.lo)
    cv.div(&f.gy, &f.mag, &f.hi)
    cv.merge(&f.lo, &f.hi, &f.field)
}

// Central difference along (dx, dy), with a wall neighbour replaced by the cell's own
// value, so the difference across a wall is zero. Walls get zero gradient.
@(private)
central_diff :: proc(f: ^FlowField, u: ^cv.Mat(f32), dx, dy: int, out: ^cv.Mat(f32)) {
    cv.copy_to(u, &f.lo)
    cv.shift_copy(u, dx, dy, &f.lo)
    cv.fill(&f.lo_wall, 0)
    cv.shift_copy(&f.wall_mask, dx, dy, &f.lo_wall)
    cv.copy_to_masked(u, &f.lo, &f.lo_wall)

    cv.copy_to(u, &f.hi)
    cv.shift_copy(u, -dx, -dy, &f.hi)
    cv.fill(&f.hi_wall, 0)
    cv.shift_copy(&f.wall_mask, -dx, -dy, &f.hi_wall)
    cv.copy_to_masked(u, &f.hi, &f.hi_wall)

    cv.convert_to(&f.lo, &f.tmp, cv.mat_type_of(f32), -1)
    cv.add(&f.hi, &f.tmp, &f.tmp)
    cv.convert_to(&f.tmp, out, cv.mat_type_of(f32), 0.5)
    cv.set_to(out, 0, &f.wall_mask)
}

@(private)
prepare :: proc(f: ^FlowField) {
    cv.threshold(&f.navmap, &f.tmp, 0.5, 1, .BINARY_INV)
    cv.convert_to(&f.tmp, &f.wall_mask, cv.mat_type_of(u8), 1)
}
