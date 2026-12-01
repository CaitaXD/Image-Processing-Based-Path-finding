package heat

import cv "procimg:odin-opencv"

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
    cv.filter_2d(&s.field, &s.field, &s.kernel)
    cv.div(&s.field, &s.coverage, &s.field)
    cv.mul(&s.field, &s.navmap, &s.field)
}