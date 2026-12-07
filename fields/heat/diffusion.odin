package heat

import cv "procimg:odin-opencv"
import "procimg:stencil"

step :: proc(s: ^HeatSolver, source: ^cv.Mat(f32), substeps: int) {
    assert(source == nil || (source.rows == s.field.rows && source.cols == s.field.cols))

    if substeps <= 0 {
        return
    }

    for _ in 0..<substeps {
        diffuse(s)
        if source != nil {
            tmp := s.work.a
            copy(tmp.data[:int(s.field.rows*s.field.cols)], source.data[:int(source.rows*source.cols)])
            cv.add(&s.field, &tmp, &s.field)
        }
    }
}

seed_source :: proc(s: ^HeatSolver, source: cv.Mat(f32)) {
    assert(source.cols == s.field.cols && source.rows == s.field.rows)

    n := int(s.field.rows * s.field.cols)
    tmp := s.work.a
    copy(tmp.data[:n], source.data[:n])

    if s.decay > 0 {
        cv.convert_to(&tmp, &s.field, cv.mat_type_of(f32), f64(1 / s.decay))
    } else {
        cv.convert_to(&tmp, &s.field, cv.mat_type_of(f32))
    }
}

@(private)
diffuse :: proc(s: ^HeatSolver) {
    // One explicit step of the same weighted operator the steady solver uses:
    // H_(k+1) = H_k - A H_k. Walls are decoupled by the unit diagonal there.
    stencil.apply(&s.stencil[0], &s.field, &s.work.a)
    for value, i in cv.pixels(&s.work.a) do s.field.data[i] -= value
}