package heat

import cv "procimg:odin-opencv"
import "procimg:stencil"

Stencil_Potential :: struct {
    field, next, source: cv.Mat(f32),
    kernel: stencil.Kernel,
}

// An explicit, locally reflecting heat update. No coarse levels and no
// linear solver: H_(k+1) = keep * (I - rate/4 * L_mask) H_k + source.
stencil_potential_init :: proc(s: ^Stencil_Potential, navmap: cv.Mat(f32), rate, decay: f32) {
    w, h := int(navmap.cols), int(navmap.rows)
    cv.realloc(&s.field, h, w)
    cv.realloc(&s.next, h, w)
    cv.realloc(&s.source, h, w)
    cv.fill(&s.field, 0)
    s.kernel.used = {1, 3, 4, 5, 7}
    cv.realloc(&s.kernel.active, h, w)
    for k in s.kernel.used do cv.realloc(&s.kernel.coef[k], h, w)

    keep := 1-decay
    arm := keep*rate/4
    for y in 0..<h {
        for x in 0..<w {
            i := x+y*w
            open := navmap.data[i] > 0
            s.kernel.active.data[i] = open ? 1 : 0
            north := open && y > 0 && navmap.data[i-w] > 0
            west := open && x > 0 && navmap.data[i-1] > 0
            east := open && x+1 < w && navmap.data[i+1] > 0
            south := open && y+1 < h && navmap.data[i+w] > 0
            s.kernel.coef[1].data[i] = north ? arm : 0
            s.kernel.coef[3].data[i] = west ? arm : 0
            s.kernel.coef[5].data[i] = east ? arm : 0
            s.kernel.coef[7].data[i] = south ? arm : 0
            degree := int(north)+int(west)+int(east)+int(south)
            s.kernel.coef[4].data[i] = open ? keep-f32(degree)*arm : 0
        }
    }
}

stencil_potential_step :: proc(s: ^Stencil_Potential, goal: ^cv.Mat(f32), sweeps: int) {
    for value, i in cv.pixels(goal) {
        s.source.data[i] = s.kernel.active.data[i] > 0 ? value : 0
    }
    for _ in 0..<sweeps {
        stencil.apply(&s.kernel, &s.field, &s.next)
        cv.add(&s.next, &s.source, &s.next)
        s.field, s.next = s.next, s.field
    }
}
