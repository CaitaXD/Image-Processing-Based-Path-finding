package heat

import cv "procimg:odin-opencv"
import "procimg:stencil"

Blur_Potential :: struct {
    field, next, source: cv.Mat(f32),
    kernel: stencil.Kernel,
}

// An explicit, locally reflecting heat update. No coarse levels and no
// linear solver: H_(k+1) = keep * (I - rate/4 * L_mask) H_k + source.
blur_potential_init :: proc(s: ^Blur_Potential, navmap: cv.Mat(f32), rate, decay: f32) {
    w, h := int(navmap.cols), int(navmap.rows)
    cv.realloc(&s.field, h, w)
    cv.realloc(&s.next, h, w)
    cv.realloc(&s.source, h, w)
    cv.fill(&s.field, 0)
    s.kernel.used = {1, 3, 4, 5, 7}
    cv.realloc(&s.kernel.active, h, w)
    for k in s.kernel.used do cv.realloc(&s.kernel.coef[k], h, w)

    // Conductance of a face is the smaller traversal cost of its two cells,
    // so a cheap cell cannot pour heat through an expensive neighbour.
    stencil.load_weighted_iteration(&s.kernel, navmap.data[:w*h], rate, decay)
}

blur_potential_step :: proc(s: ^Blur_Potential, goal: ^cv.Mat(f32), sweeps: int) {
    for value, i in cv.pixels(goal) {
        s.source.data[i] = s.kernel.active.data[i] > 0 ? value : 0
    }
    for _ in 0..<sweeps {
        stencil.apply(&s.kernel, &s.field, &s.next)
        cv.add(&s.next, &s.source, &s.next)
        s.field, s.next = s.next, s.field
    }
}
