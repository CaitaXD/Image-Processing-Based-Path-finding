package jacobi

import stencil "procimg:multigrid/stencil"
import cv "procimg:odin-opencv"
import "procimg:multigrid"

Config :: struct {
    omega:         f32,
    pre_sweeps:    int,
    post_sweeps:   int,
    coarse_sweeps: int,
}

DEFAULT_CONFIG :: Config{
    omega         = 0.7,
    pre_sweeps    = 2,
    post_sweeps   = 2,
    coarse_sweeps = 40,
}

Workspace :: struct {
    inv_diag, x, b, r: cv.Mat(f32),
}

ensure :: proc(workspaces: ^[dynamic]Workspace, mg: ^multigrid.Multigrid, allocator := context.allocator) {
    if workspaces.allocator.procedure == nil do workspaces.allocator = allocator
    resize(workspaces, len(mg.levels))
    for i in 0..<len(mg.levels) {
        w, h := mg.levels[i].w, mg.levels[i].h
        cv.realloc(&workspaces[i].inv_diag, h, w, allocator)
        cv.realloc(&workspaces[i].x, h, w, allocator)
        cv.realloc(&workspaces[i].b, h, w, allocator)
        cv.realloc(&workspaces[i].r, h, w, allocator)
    }
}

destroy :: proc(workspaces: ^[dynamic]Workspace) {
    for i in 0..<len(workspaces^) {
        mats := [?]^cv.Mat(f32){&workspaces^[i].inv_diag, &workspaces^[i].x, &workspaces^[i].b, &workspaces^[i].r}
        for m in mats {
            if m.data != nil do cv.mat_destroy(m)
        }
    }
    if workspaces^ != nil do delete(workspaces^)
    workspaces^ = {}
}

level_init :: proc(mg: ^multigrid.Multigrid, kernels: []stencil.Kernel, workspaces: []Workspace, i: int) {
    w, h := mg.levels[i].w, mg.levels[i].h
    for k in 0..<(w * h) {
        workspaces[i].inv_diag.data[k] = 1 / kernels[i].coef[4].data[k]
    }
}

smooth :: proc(mg: ^multigrid.Multigrid, kernels: []stencil.Kernel, workspaces: []Workspace, i: int, sweeps: int, omega: f32) {
    w, h := mg.levels[i].w, mg.levels[i].h
    n := w * h
    for _ in 0..<sweeps {
        stencil.apply(kernels, i, &workspaces[i].x, &workspaces[i].r)
        cv.convert_to(&workspaces[i].r, &workspaces[i].r, cv.mat_type_of(f32), -1)
        cv.add(&workspaces[i].b, &workspaces[i].r, &workspaces[i].r)
        cv.mul(&workspaces[i].r, &workspaces[i].inv_diag, &workspaces[i].r)
        cv.convert_to(&workspaces[i].r, &workspaces[i].r, cv.mat_type_of(f32), f64(omega))
        cv.add(&workspaces[i].x, &workspaces[i].r, &workspaces[i].x)
        _ = n
    }
}

precondition :: proc(mg: ^multigrid.Multigrid, kernels: []stencil.Kernel, workspaces: []Workspace, config: Config, r, z: []f32) {
    w, h := mg.levels[0].w, mg.levels[0].h
    n := w * h
    copy(workspaces[0].b.data[:n], r)
    zero(workspaces, 0)
    vcycle(mg, kernels, workspaces, config, 0)
    copy(z, workspaces[0].x.data[:n])
}

zero :: proc(workspaces: []Workspace, i: int) {
    cv.fill(&workspaces[i].x, 0)
}

vcycle :: proc(mg: ^multigrid.Multigrid, kernels: []stencil.Kernel, workspaces: []Workspace, config: Config, index: int) {
    if index == len(mg.levels) - 1 {
        smooth(mg, kernels, workspaces, index, config.coarse_sweeps, config.omega)
        return
    }
    fine := index
    coarse := index + 1
    smooth(mg, kernels, workspaces, fine, config.pre_sweeps, config.omega)
    stencil.apply(kernels, fine, &workspaces[fine].x, &workspaces[fine].r)
    cv.convert_to(&workspaces[fine].r, &workspaces[fine].r, cv.mat_type_of(f32), -1)
    cv.add(&workspaces[fine].b, &workspaces[fine].r, &workspaces[fine].r)
    restrict(mg, workspaces, fine, coarse)
    zero(workspaces, coarse)
    vcycle(mg, kernels, workspaces, config, coarse)
    prolong_add(mg, kernels, workspaces, fine, coarse)
    smooth(mg, kernels, workspaces, fine, config.post_sweeps, config.omega)
}

restrict :: proc(mg: ^multigrid.Multigrid, workspaces: []Workspace, fi, ci: int) {
    fw, fh := mg.levels[fi].w, mg.levels[fi].h
    cw, ch := mg.levels[ci].w, mg.levels[ci].h
    for y in 0..<ch {
        top := 2 * y * fw
        bottom := top + fw
        dst := y * cw
        has_bottom := 2 * y + 1 < fh
        for x in 0..<fw / 2 {
            i := top + 2 * x
            sum := workspaces[fi].r.data[i] + workspaces[fi].r.data[i + 1]
            if has_bottom {
                sum += workspaces[fi].r.data[bottom + 2 * x]
                sum += workspaces[fi].r.data[bottom + 2 * x + 1]
            }
            workspaces[ci].b.data[dst + x] = sum
        }
        if fw % 2 != 0 {
            sum := workspaces[fi].r.data[top + fw - 1]
            if has_bottom do sum += workspaces[fi].r.data[bottom + fw - 1]
            workspaces[ci].b.data[dst + cw - 1] = sum
        }
    }
}

prolong_add :: proc(mg: ^multigrid.Multigrid, kernels: []stencil.Kernel, workspaces: []Workspace, fi, ci: int) {
    fw, fh := mg.levels[fi].w, mg.levels[fi].h
    cw := mg.levels[ci].w
    for y in 0..<fh {
        fine := y * fw
        coarse := (y / 2) * cw
        for x in 0..<fw {
            workspaces[fi].x.data[fine + x] += workspaces[ci].x.data[coarse + x / 2] * kernels[fi].active.data[fine + x]
        }
    }
}