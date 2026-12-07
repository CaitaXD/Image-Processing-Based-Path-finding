package jacobi

import "base:intrinsics"
import "core:simd"
import stencil "procimg:stencil"
import cv "procimg:odin-opencv"
import "procimg:multigrid"

CycleKind :: enum { V, W, K }
Preconditioner :: enum { Multigrid, Diagonal }

Config :: struct {
    omega:         f32,
    pre_sweeps:    int,
    post_sweeps:   int,
    coarse_sweeps: int,
    cycle:         CycleKind,
    preconditioner: Preconditioner,
}

DEFAULT_CONFIG :: Config{
    omega         = 0.7,
    pre_sweeps    = 2,
    post_sweeps   = 2,
    coarse_sweeps = 40,
    cycle         = .V,
    preconditioner = .Multigrid,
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
    ws := &workspaces[i]
    for _ in 0..<sweeps {
        stencil.apply(&kernels[i], &ws.x, &ws.r)
        relax(ws, n, omega)
    }
}

@(private)
relax :: proc(ws: ^Workspace, n: int, omega: f32) {
    x, b, ax, inv_diag := ws.x.data, ws.b.data, ws.r.data, ws.inv_diag.data
    weight := simd.f32x4{omega, omega, omega, omega}
    j := 0
    for ; j+4 <= n; j += 4 {
        px := (^simd.f32x4)(&x[j])
        v := intrinsics.unaligned_load(px)
        rhs := intrinsics.unaligned_load((^simd.f32x4)(&b[j]))
        applied := intrinsics.unaligned_load((^simd.f32x4)(&ax[j]))
        d := intrinsics.unaligned_load((^simd.f32x4)(&inv_diag[j]))
        intrinsics.unaligned_store(px, v + ((rhs - applied)*d)*weight)
    }
    for ; j < n; j += 1 {
        x[j] += ((b[j] - ax[j])*inv_diag[j])*omega
    }
}

precondition :: proc(mg: ^multigrid.Multigrid, kernels: []stencil.Kernel, workspaces: []Workspace, config: Config, r, z: []f32) {
    w, h := mg.levels[0].w, mg.levels[0].h
    n := w * h
    copy(workspaces[0].b.data[:n], r)
    zero(workspaces, 0)
    Cycle(mg, kernels, workspaces, config, 0)
    copy(z, workspaces[0].x.data[:n])
}

Cycle :: proc(mg: ^multigrid.Multigrid, kernels: []stencil.Kernel, workspaces: []Workspace, config: Config, index: int) {
    switch config.cycle {
    case .V: vcycle(mg, kernels, workspaces, config, index)
    case .W: wcycle(mg, kernels, workspaces, config, index)
    case .K: kcycle(mg, kernels, workspaces, config, index)
    }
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
    stencil.apply(&kernels[fine], &workspaces[fine].x, &workspaces[fine].r)
    cv.convert_to(&workspaces[fine].r, &workspaces[fine].r, cv.mat_type_of(f32), -1)
    cv.add(&workspaces[fine].b, &workspaces[fine].r, &workspaces[fine].r)
    restrict(mg, workspaces, fine, coarse)
    zero(workspaces, coarse)
    vcycle(mg, kernels, workspaces, config, coarse)
    prolong_add(mg, kernels, workspaces, fine, coarse)
    smooth(mg, kernels, workspaces, fine, config.post_sweeps, config.omega)
}

wcycle :: proc(mg: ^multigrid.Multigrid, kernels: []stencil.Kernel, workspaces: []Workspace, config: Config, index: int) {
    if index == len(mg.levels) - 1 {
        smooth(mg, kernels, workspaces, index, config.coarse_sweeps, config.omega)
        return
    }
    fine := index
    coarse := index + 1
    smooth(mg, kernels, workspaces, fine, config.pre_sweeps, config.omega)
    stencil.apply(&kernels[fine], &workspaces[fine].x, &workspaces[fine].r)
    cv.convert_to(&workspaces[fine].r, &workspaces[fine].r, cv.mat_type_of(f32), -1)
    cv.add(&workspaces[fine].b, &workspaces[fine].r, &workspaces[fine].r)
    restrict(mg, workspaces, fine, coarse)
    zero(workspaces, coarse)
    wcycle(mg, kernels, workspaces, config, coarse)
    wcycle(mg, kernels, workspaces, config, coarse)
    prolong_add(mg, kernels, workspaces, fine, coarse)
    smooth(mg, kernels, workspaces, fine, config.post_sweeps, config.omega)
}

kcycle :: proc(mg: ^multigrid.Multigrid, kernels: []stencil.Kernel, workspaces: []Workspace, config: Config, index: int) {
    if index == len(mg.levels) - 1 {
        smooth(mg, kernels, workspaces, index, config.coarse_sweeps, config.omega)
        return
    }
    fine := index
    coarse := index + 1
    smooth(mg, kernels, workspaces, fine, config.pre_sweeps, config.omega)
    stencil.apply(&kernels[fine], &workspaces[fine].x, &workspaces[fine].r)
    cv.convert_to(&workspaces[fine].r, &workspaces[fine].r, cv.mat_type_of(f32), -1)
    cv.add(&workspaces[fine].b, &workspaces[fine].r, &workspaces[fine].r)
    restrict(mg, workspaces, fine, coarse)
    zero(workspaces, coarse)
    kcycle(mg, kernels, workspaces, config, coarse)

    // K-cycle: one Krylov step combining d1 (current x_c) with d2 (another correction)
    cn := mg.levels[coarse].w * mg.levels[coarse].h
    d1 := make([]f32, cn, context.temp_allocator)
    copy(d1, workspaces[coarse].x.data[:cn])

    // r1 = b_c - A_c*d1
    stencil.apply(&kernels[coarse], &workspaces[coarse].x, &workspaces[coarse].r) // r_c = A_c*d1
    cv.convert_to(&workspaces[coarse].r, &workspaces[coarse].r, cv.mat_type_of(f32), -1)
    cv.add(&workspaces[coarse].b, &workspaces[coarse].r, &workspaces[coarse].r) // r_c = r1

    // save b_c, set b_c = r1, get d2
    bsave := make([]f32, cn, context.temp_allocator)
    copy(bsave, workspaces[coarse].b.data[:cn])
    copy(workspaces[coarse].b.data[:cn], workspaces[coarse].r.data[:cn])
    zero(workspaces, coarse)
    kcycle(mg, kernels, workspaces, config, coarse)
    // d2 is in x_c, r_c currently has r1 (overwritten? no, kcycle overwrote r_c). Need A_c*d2
    stencil.apply(&kernels[coarse], &workspaces[coarse].x, &workspaces[coarse].r) // r_c = A_c*d2

    // alpha = <r1, d2> / <A_c*d2, d2>  (minimize ||e-d1-alpha*d2||_A)
    r1d2: f32 = 0
    Ad2d2: f32 = 0
    for i in 0..<cn {
        d2i := workspaces[coarse].x.data[i]
        r1i := workspaces[coarse].b.data[i] // b_c currently holds r1
        Ad2i := workspaces[coarse].r.data[i]
        r1d2 += r1i * d2i
        Ad2d2 += Ad2i * d2i
    }
    alpha: f32 = 0
    if Ad2d2 != 0 && Ad2d2 == Ad2d2 && r1d2 == r1d2 { alpha = r1d2 / Ad2d2 }
    // x_c = d1 + alpha*d2
    if alpha == alpha {
        for i in 0..<cn {
            workspaces[coarse].x.data[i] = d1[i] + alpha * workspaces[coarse].x.data[i]
        }
    } else {
        copy(workspaces[coarse].x.data[:cn], d1)
    }
    // restore b_c
    copy(workspaces[coarse].b.data[:cn], bsave)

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
