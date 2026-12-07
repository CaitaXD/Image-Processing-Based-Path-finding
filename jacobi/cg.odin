package jacobi

import "base:intrinsics"
import "core:simd"
import cv "procimg:odin-opencv"
import "procimg:multigrid"
import "procimg:stencil"

CG_Workspace :: struct {
    r, p, q: cv.Mat(f32),
}

cg_ensure :: proc(cg: ^CG_Workspace, w, h: int, allocator := context.allocator) {
    cv.realloc(&cg.r, h, w, allocator)
    cv.realloc(&cg.p, h, w, allocator)
    cv.realloc(&cg.q, h, w, allocator)
}

// The preconditioner must be symmetric (for example, a V-cycle with equal
// pre- and post-smoothing). On a warm start, x contains the initial guess.
cg_solve :: proc(mg: ^multigrid.Multigrid, kernels: []stencil.Kernel, ws: []Workspace, config: Config, cg: ^CG_Workspace, b, x: ^cv.Mat(f32), iters: int, warm := false, tol: f32 = 0) -> int {
    r, p, q := cv.pixels(&cg.r), cv.pixels(&cg.p), cv.pixels(&cg.q)
    out := cv.pixels(x)
    rhs := cv.pixels(b)
    threshold: f32
    if tol > 0 {
        bnorm_sq := cg_dot(rhs, rhs)
        if bnorm_sq == 0 {
            cv.fill(x, 0)
            return 0
        }
        threshold = tol*tol*bnorm_sq
    }
    copy(r, rhs)
    if warm {
        stencil.apply(&kernels[0], x, &cg.q)
        for i in 0..<len(r) do r[i] -= q[i]
    } else {
        cv.fill(x, 0)
    }
    prev_rz: f32 = 0
    for iter in 0..<iters {
        if tol > 0 && cg_dot(r, r) <= threshold do return iter
        z := cv.pixels(&ws[0].x)
        if config.preconditioner == .Diagonal {
            inv := ws[0].inv_diag.data
            for i in 0..<len(z) do z[i] = inv[i] * r[i]
        } else {
            copy(cv.pixels(&ws[0].b), r)
            zero(ws, 0)
            Cycle(mg, kernels, ws, config, 0)
        }
        rz := cg_dot(r, z)
        if !(rz > 0) do return iter
        // The first direction is already in the preconditioner workspace.
        // Save it only if a later iteration will need it.
        direction := &cg.p
        if iter == 0 {
            direction = &ws[0].x
            if iters > 1 do copy(p, z)
        } else {
            beta := rz / prev_rz
            for i in 0..<len(p) do p[i] = z[i] + beta*p[i]
        }
        stencil.apply(&kernels[0], direction, &cg.q)
        d := cv.pixels(direction)
        pq := cg_dot(d, q)
        if !(pq > 0) do return iter
        alpha := rz / pq
        if iter+1 == iters {
            for i in 0..<len(out) do out[i] += alpha*d[i]
        } else {
            for i in 0..<len(out) {
                out[i] += alpha*d[i]
                r[i] -= alpha*q[i]
            }
        }
        prev_rz = rz
    }
    return iters
}

@(private)
cg_dot :: proc(a, b: []f32) -> f32 {
    assert(len(a) == len(b))
    aa, bb := raw_data(a), raw_data(b)
    sum: f64
    i := 0
    // Accumulate small SIMD blocks, then combine in double precision.
    for i+4 <= len(a) {
        acc: simd.f32x4
        end := min(i+1024, len(a))
        for ; i+4 <= end; i += 4 {
            av := intrinsics.unaligned_load((^simd.f32x4)(&aa[i]))
            bv := intrinsics.unaligned_load((^simd.f32x4)(&bb[i]))
            acc += av*bv
        }
        sum += f64(simd.reduce_add_bisect(acc))
    }
    for ; i < len(a); i += 1 do sum += f64(aa[i])*f64(bb[i])
    return f32(sum)
}
