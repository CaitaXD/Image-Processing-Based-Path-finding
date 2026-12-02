package stencil

import cv "procimg:odin-opencv"
import "procimg:multigrid"

Kernel :: struct {
    coef:   [9]cv.Mat(f32),
    used:   bit_set[0..<9; u16],
    active: cv.Mat(f32),
}

realloc :: proc(kernels: ^[dynamic]Kernel, mg: ^multigrid.Multigrid, allocator := context.allocator) {
    if kernels.allocator.procedure == nil do kernels.allocator = allocator
    resize(kernels, len(mg.levels))
    for i in 0..<len(mg.levels) {
        w, h := mg.levels[i].w, mg.levels[i].h
        cv.realloc(&kernels[i].active, h, w, allocator)
        for k in 0..<9 {
            cv.realloc(&kernels[i].coef[k], h, w, allocator)
        }
    }
}

destroy :: proc(kernels: ^[dynamic]Kernel) {
    for i in 0..<len(kernels^) {
        for k in 0..<9 {
            if kernels^[i].coef[k].data != nil do cv.mat_destroy(&kernels^[i].coef[k])
        }
        if kernels^[i].active.data != nil do cv.mat_destroy(&kernels^[i].active)
    }
    if kernels^ != nil do delete(kernels^)
    kernels^ = {}
}

load_weights :: proc(k: ^Kernel, weights: []f32) {
    w, h := int(k.active.cols), int(k.active.rows)
    for c in 0..<9 {
        cv.fill(&k.coef[c], 0)
    }
    cv.fill(&k.active, 0)
    for y in 0..<h {
        for x in 0..<w {
            i := x + y * w
            k.active.data[i] = 1
            for c in 0..<9 {
                nx := x + c % 3 - 1
                ny := y + c / 3 - 1
                if nx < 0 || ny < 0 || nx >= w || ny >= h { continue }
                k.coef[c].data[i] = weights[c]
            }
        }
    }
}

diag_scale :: proc(k: ^Kernel, scale: []f32) {
    w, h := int(k.active.cols), int(k.active.rows)
    for y in 0..<h {
        for x in 0..<w {
            i := x + y * w
            si := scale[i]
            if si == 0 {
                k.active.data[i] = 0
                for c in 0..<9 { k.coef[c].data[i] = 0 }
                k.coef[4].data[i] = 1
                continue
            }
            k.active.data[i] = 1
            kii := k.coef[4].data[i]
            k.coef[4].data[i] = 1 - si * si * kii
            for c in 0..<9 {
                if c == 4 do continue
                nx := x + c % 3 - 1
                ny := y + c / 3 - 1
                if nx < 0 || ny < 0 || nx >= w || ny >= h { k.coef[c].data[i] = 0; continue }
                j := nx + ny * w
                k.coef[c].data[i] = -si * k.coef[c].data[i] * scale[j]
            }
        }
    }
}

apply :: proc(k: ^Kernel, x, out: ^cv.Mat(f32)) {
    if k.used == {1, 3, 4, 5, 7} && x.data != out.data {
        cv.realloc(out, int(x.rows), int(x.cols))
        apply_cross(k, x, out)
        return
    }
    tmp: cv.Mat(f32)
    defer if tmp.data != nil do cv.mat_destroy(&tmp)
    cv.realloc(&tmp, int(x.rows), int(x.cols), context.allocator)
    cv.mul(&k.coef[4], x, out)
    for c in 0..<9 {
        if c == 4 || c not_in k.used do continue
        dx := c % 3 - 1
        dy := c / 3 - 1
        cv.fill(&tmp, 0)
        cv.shift_copy(x, -dx, -dy, &tmp)
        cv.mul(&k.coef[c], &tmp, &tmp)
        cv.add(out, &tmp, out)
    }
}

coarsen :: proc(mg: ^multigrid.Multigrid, kernels: []Kernel) {
    finalize_level(mg, kernels, 0)
    for i in 0..<len(mg.levels) - 1 {
        coarsen_kernels(mg, kernels, i, i + 1)
    }
}

@(private)
coarsen_kernels :: proc(mg: ^multigrid.Multigrid, kernels: []Kernel, fi, ci: int) {
    fw, fh := mg.levels[fi].w, mg.levels[fi].h
    cw, ch := mg.levels[ci].w, mg.levels[ci].h
    for k in 0..<9 {
        for i in 0..<cw * ch {
            kernels[ci].coef[k].data[i] = 0
        }
    }
    for i in 0..<cw * ch {
        kernels[ci].active.data[i] = 0
    }
    for y in 0..<fh {
        for x in 0..<fw {
            i := x + y * fw
            if kernels[fi].active.data[i] == 0 do continue
            block := x / 2 + (y / 2) * cw
            kernels[ci].active.data[block] = 1
            for k in 0..<9 {
                nx := x + k % 3 - 1
                ny := y + k / 3 - 1
                if nx < 0 || ny < 0 || nx >= fw || ny >= fh do continue
                if kernels[fi].active.data[nx + ny * fw] == 0 do continue
                dcx := nx / 2 - x / 2
                dcy := ny / 2 - y / 2
                kernels[ci].coef[(dcy + 1) * 3 + dcx + 1].data[block] += kernels[fi].coef[k].data[i]
            }
        }
    }
    for i in 0..<cw * ch {
        if kernels[ci].active.data[i] == 0 do kernels[ci].coef[4].data[i] = 1
    }
    finalize_level(mg, kernels, ci)
}

@(private)
finalize_level :: proc(mg: ^multigrid.Multigrid, kernels: []Kernel, i: int) {
    kernels[i].used = {4}
    for k in 0..<9 {
        if k == 4 do continue
        for j in 0..<mg.levels[i].w * mg.levels[i].h {
            if kernels[i].coef[k].data[j] != 0 {
                kernels[i].used += {k}
                break
            }
        }
    }
}
