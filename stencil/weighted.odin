package stencil

import cv "procimg:odin-opencv"

// Conductance of the edge between two cells. A non-positive traversal cost
// blocks the edge entirely. Otherwise the weaker endpoint limits flow, so the
// weight is symmetric and an expensive cell cannot be crossed cheaply.
edge_weight :: #force_inline proc(a, b: f32) -> f32 {
    if a <= 0 || b <= 0 do return 0
    return min(a, b)
}

// Build the fine operator A = decay*I + arm*L_w from a traversal-cost map.
// coef[4] = decay + arm*sum_j w_ij, coef[j] = -arm*w_ij. Walls get a unit
// diagonal and are marked inactive, so they stay decoupled from the solve.
load_weighted :: proc(k: ^Kernel, weights: []f32, rate, decay: f32) {
    h, w := int(k.active.rows), int(k.active.cols)
    keep := 1 - clamp(decay, 0, 1)
    arm := keep * clamp(rate, 0, 1) / 4
    for y in 0..<h {
        for x in 0..<w {
            i := x + y * w
            k.coef[1].data[i] = 0
            k.coef[3].data[i] = 0
            k.coef[4].data[i] = 0
            k.coef[5].data[i] = 0
            k.coef[7].data[i] = 0
            c := weights[i]
            if c <= 0 {
                k.active.data[i] = 0
                k.coef[4].data[i] = 1
                continue
            }
            k.active.data[i] = 1
            total := f32(0)
            if y > 0 {
                e := edge_weight(c, weights[i-w])
                k.coef[1].data[i] = -arm * e
                total += e
            }
            if x > 0 {
                e := edge_weight(c, weights[i-1])
                k.coef[3].data[i] = -arm * e
                total += e
            }
            if x+1 < w {
                e := edge_weight(c, weights[i+1])
                k.coef[5].data[i] = -arm * e
                total += e
            }
            if y+1 < h {
                e := edge_weight(c, weights[i+w])
                k.coef[7].data[i] = -arm * e
                total += e
            }
            k.coef[4].data[i] = decay + arm * total
        }
    }
    k.used = {1, 3, 4, 5, 7}
}

// Build the explicit iteration operator M = I - A, so that
// H_(k+1) = M H_k + source advances the same weighted diffusion whose fixed
// point A solves. For unit costs and no decay this reduces to the original
// keep*(I - rate/4*L) stencil.
load_weighted_iteration :: proc(k: ^Kernel, weights: []f32, rate, decay: f32) {
    h, w := int(k.active.rows), int(k.active.cols)
    keep := 1 - clamp(decay, 0, 1)
    arm := keep * clamp(rate, 0, 1) / 4
    for y in 0..<h {
        for x in 0..<w {
            i := x + y * w
            k.coef[1].data[i] = 0
            k.coef[3].data[i] = 0
            k.coef[4].data[i] = 0
            k.coef[5].data[i] = 0
            k.coef[7].data[i] = 0
            c := weights[i]
            if c <= 0 {
                k.active.data[i] = 0
                continue
            }
            k.active.data[i] = 1
            total := f32(0)
            if y > 0 {
                e := edge_weight(c, weights[i-w])
                k.coef[1].data[i] = arm * e
                total += e
            }
            if x > 0 {
                e := edge_weight(c, weights[i-1])
                k.coef[3].data[i] = arm * e
                total += e
            }
            if x+1 < w {
                e := edge_weight(c, weights[i+1])
                k.coef[5].data[i] = arm * e
                total += e
            }
            if y+1 < h {
                e := edge_weight(c, weights[i+w])
                k.coef[7].data[i] = arm * e
                total += e
            }
            k.coef[4].data[i] = keep - arm * total
        }
    }
    k.used = {1, 3, 4, 5, 7}
}
