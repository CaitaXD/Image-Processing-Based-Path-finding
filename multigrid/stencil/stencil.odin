package multigrid_stencil

import cv "procimg:odin-opencv"
import "procimg:multigrid"

Kernel :: struct {
    coef:   [9]cv.Mat(f32),
    used:   bit_set[0..<9; u16],
    active: cv.Mat(f32),
}

ensure :: proc(kernels: ^[dynamic]Kernel, mg: ^multigrid.Multigrid, allocator := context.allocator) {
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

build_coarse_levels :: proc(mg: ^multigrid.Multigrid, kernels: []Kernel) {
    finalize_level(mg, kernels, 0)
    for i in 0..<len(mg.levels) - 1 {
        coarsen(mg, kernels, i, i + 1)
    }
}

coarsen :: proc(mg: ^multigrid.Multigrid, kernels: []Kernel, fi, ci: int) {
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

build_fine :: proc(coef: []cv.Mat(f32), active: ^cv.Mat(f32), inv_sqrt, kernel: []f32, w, h: int) {
    for k in 0..<9 {
        cv.fill(&coef[k], 0)
    }
    cv.fill(active, 0)
    for y in 0..<h {
        for x in 0..<w {
            i := x + y * w
            inv := inv_sqrt[i]
            if inv == 0 {
                coef[4].data[i] = 1
                continue
            }
            active.data[i] = 1
            coef[4].data[i] = 1 - inv * inv * kernel[4]
            for k in 0..<9 {
                if k == 4 do continue
                nx := x + k % 3 - 1
                ny := y + k / 3 - 1
                if nx < 0 || ny < 0 || nx >= w || ny >= h do continue
                j := nx + ny * w
                coef[k].data[i] = -inv * kernel[k] * inv_sqrt[j]
            }
        }
    }
}

apply :: proc(kernels: []Kernel, i: int, x, out: ^cv.Mat(f32)) {
    tmp: cv.Mat(f32)
    defer if tmp.data != nil do cv.mat_destroy(&tmp)
    cv.realloc(&tmp, int(x.rows), int(x.cols), context.allocator)
    cv.mul(&kernels[i].coef[4], x, out)
    for k in 0..<9 {
        if k == 4 || k not_in kernels[i].used do continue
        dx := k % 3 - 1
        dy := k / 3 - 1
        cv.fill(&tmp, 0)
        cv.shift_copy(x, -dx, -dy, &tmp)
        cv.mul(&kernels[i].coef[k], &tmp, &tmp)
        cv.add(out, &tmp, out)
    }
}