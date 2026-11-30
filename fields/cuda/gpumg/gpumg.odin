package gpumg

import cuda "../../../odin-opencv/cuda"

foreign import lib "libgpumg.a"

@(default_calling_convention = "c")
foreign lib {
    @(link_name = "gpumg_apply")
    _apply :: proc(
        c0, c1, c2, c3, c4, c5, c6, c7, c8: rawptr,
        cstep: i32,
        x: rawptr, xstep: i32,
        out: rawptr, ostep: i32,
        w, h: i32,
    ) ---
    @(link_name = "gpumg_residual")
    _residual :: proc(
        c0, c1, c2, c3, c4, c5, c6, c7, c8: rawptr, cstep: i32,
        x: rawptr, xstep: i32, b: rawptr, bstep: i32,
        r: rawptr, rstep: i32, w, h: i32,
    ) ---
    @(link_name = "gpumg_dot_device")
    _dot_device :: proc(a: rawptr, astep: i32, b: rawptr, bstep: i32,
                        result: rawptr, offset: i32, w, h: i32) ---
    @(link_name = "gpumg_cg_update_vr")
    _cg_update_vr :: proc(v: rawptr, vstep: i32, r: rawptr, rstep: i32,
                          p: rawptr, pstep: i32, q: rawptr, qstep: i32,
                          scalars: rawptr, w, h: i32) ---
    @(link_name = "gpumg_cg_update_p")
    _cg_update_p :: proc(p: rawptr, pstep: i32, z: rawptr, zstep: i32,
                         scalars: rawptr, w, h: i32) ---
    @(link_name = "gpumg_cg_check")
    _cg_check :: proc(scalars, control: rawptr, tol: f32) ---
    @(link_name = "gpumg_read_float")
    _read_float :: proc(values: rawptr, offset: i32) -> f32 ---
    @(link_name = "gpumg_read_int")
    _read_int :: proc(value: rawptr) -> i32 ---
    @(link_name = "gpumg_dot")
    _dot :: proc(a: rawptr, astep: i32, b: rawptr, bstep: i32, result: rawptr, w, h: i32) -> f32 ---
    @(link_name = "gpumg_axpy")
    _axpy :: proc(y: rawptr, ystep: i32, x: rawptr, xstep: i32, alpha: f32, w, h: i32) ---
    @(link_name = "gpumg_scale_add")
    _scale_add :: proc(y: rawptr, ystep: i32, x: rawptr, xstep: i32, beta: f32, w, h: i32) ---
    @(link_name = "gpumg_coarse_smooth")
    _coarse_smooth :: proc(
        c0, c1, c2, c3, c4, c5, c6, c7, c8: rawptr, cstep: i32,
        inv_diag: rawptr, istep: i32,
        x: rawptr, xstep: i32, b: rawptr, bstep: i32,
        w, h: i32, omega: f32, sweeps: i32,
    ) ---
    @(link_name = "gpumg_restrict")
    _restrict :: proc(
        fine_r: rawptr, frstep: i32,
        coarse_b: rawptr, cbstep: i32, coarse_x: rawptr, cxstep: i32,
        fw, fh, cw, ch: i32,
    ) ---
    @(link_name = "gpumg_prolong")
    _prolong :: proc(
        coarse_x: rawptr, cxstep: i32,
        fine_active: rawptr, fastep: i32, fine_x: rawptr, fxstep: i32,
        fw, fh, cw, ch: i32,
    ) ---
    @(link_name = "gpumg_smooth")
    _smooth :: proc(
        c0, c1, c2, c3, c4, c5, c6, c7, c8: rawptr, cstep: i32,
        inv_diag: rawptr, istep: i32,
        x: rawptr, xstep: i32, b: rawptr, bstep: i32,
        r: rawptr, rstep: i32, w, h: i32, omega: f32, sweeps: i32,
    ) ---
}

coef_ptrs :: proc(coef: [9]cuda.GpuMat) -> [9]rawptr {
    return {
        cuda.gpu_mat_data(coef[0]), cuda.gpu_mat_data(coef[1]),
        cuda.gpu_mat_data(coef[2]), cuda.gpu_mat_data(coef[3]),
        cuda.gpu_mat_data(coef[4]), cuda.gpu_mat_data(coef[5]),
        cuda.gpu_mat_data(coef[6]), cuda.gpu_mat_data(coef[7]),
        cuda.gpu_mat_data(coef[8]),
    }
}

apply :: proc(coef: [9]cuda.GpuMat, x, out: cuda.GpuMat, w, h: int) {
    p := coef_ptrs(coef)
    _apply(
        p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8],
        cuda.gpu_mat_step(coef[0]) / 4,
        cuda.gpu_mat_data(x), cuda.gpu_mat_step(x) / 4,
        cuda.gpu_mat_data(out), cuda.gpu_mat_step(out) / 4,
        i32(w), i32(h),
    )
}

residual :: proc(coef: [9]cuda.GpuMat, x, b, r: cuda.GpuMat, w, h: int) {
    p := coef_ptrs(coef)
    _residual(
        p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8],
        cuda.gpu_mat_step(coef[0]) / 4,
        cuda.gpu_mat_data(x), cuda.gpu_mat_step(x) / 4,
        cuda.gpu_mat_data(b), cuda.gpu_mat_step(b) / 4,
        cuda.gpu_mat_data(r), cuda.gpu_mat_step(r) / 4,
        i32(w), i32(h),
    )
}

smooth :: proc(coef: [9]cuda.GpuMat, inv_diag, x, b, r: cuda.GpuMat, w, h: int, omega: f32, sweeps: int) {
    p := coef_ptrs(coef)
    _smooth(
        p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8],
        cuda.gpu_mat_step(coef[0]) / 4,
        cuda.gpu_mat_data(inv_diag), cuda.gpu_mat_step(inv_diag) / 4,
        cuda.gpu_mat_data(x), cuda.gpu_mat_step(x) / 4,
        cuda.gpu_mat_data(b), cuda.gpu_mat_step(b) / 4,
        cuda.gpu_mat_data(r), cuda.gpu_mat_step(r) / 4,
        i32(w), i32(h), omega, i32(sweeps),
    )
}

restrict :: proc(fine_r, coarse_b, coarse_x: cuda.GpuMat, fw, fh, cw, ch: int) {
    _restrict(
        cuda.gpu_mat_data(fine_r), cuda.gpu_mat_step(fine_r) / 4,
        cuda.gpu_mat_data(coarse_b), cuda.gpu_mat_step(coarse_b) / 4,
        cuda.gpu_mat_data(coarse_x), cuda.gpu_mat_step(coarse_x) / 4,
        i32(fw), i32(fh), i32(cw), i32(ch),
    )
}

prolong :: proc(coarse_x, fine_active, fine_x: cuda.GpuMat, fw, fh, cw, ch: int) {
    _prolong(
        cuda.gpu_mat_data(coarse_x), cuda.gpu_mat_step(coarse_x) / 4,
        cuda.gpu_mat_data(fine_active), cuda.gpu_mat_step(fine_active) / 4,
        cuda.gpu_mat_data(fine_x), cuda.gpu_mat_step(fine_x) / 4,
        i32(fw), i32(fh), i32(cw), i32(ch),
    )
}

coarse_smooth :: proc(coef: [9]cuda.GpuMat, inv_diag, x, b: cuda.GpuMat, w, h: int, omega: f32, sweeps: int) {
    p := coef_ptrs(coef)
    _coarse_smooth(
        p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8],
        cuda.gpu_mat_step(coef[0]) / 4,
        cuda.gpu_mat_data(inv_diag), cuda.gpu_mat_step(inv_diag) / 4,
        cuda.gpu_mat_data(x), cuda.gpu_mat_step(x) / 4,
        cuda.gpu_mat_data(b), cuda.gpu_mat_step(b) / 4,
        i32(w), i32(h), omega, i32(sweeps),
    )
}

axpy :: proc(y, x: cuda.GpuMat, alpha: f32, w, h: int) {
    _axpy(cuda.gpu_mat_data(y), cuda.gpu_mat_step(y) / 4,
          cuda.gpu_mat_data(x), cuda.gpu_mat_step(x) / 4,
          alpha, i32(w), i32(h))
}

scale_add :: proc(y, x: cuda.GpuMat, beta: f32, w, h: int) {
    _scale_add(cuda.gpu_mat_data(y), cuda.gpu_mat_step(y) / 4,
               cuda.gpu_mat_data(x), cuda.gpu_mat_step(x) / 4,
               beta, i32(w), i32(h))
}

dot :: proc(a, b, result: cuda.GpuMat, w, h: int) -> f32 {
    return _dot(
        cuda.gpu_mat_data(a), cuda.gpu_mat_step(a) / 4,
        cuda.gpu_mat_data(b), cuda.gpu_mat_step(b) / 4,
        cuda.gpu_mat_data(result), i32(w), i32(h),
    )
}




dot_device :: proc(a, b, result: cuda.GpuMat, offset, w, h: int) {
    _dot_device(cuda.gpu_mat_data(a), cuda.gpu_mat_step(a) / 4,
                cuda.gpu_mat_data(b), cuda.gpu_mat_step(b) / 4,
                cuda.gpu_mat_data(result), i32(offset), i32(w), i32(h))
}

cg_update_vr :: proc(v, r, p, q, scalars: cuda.GpuMat, w, h: int) {
    _cg_update_vr(cuda.gpu_mat_data(v), cuda.gpu_mat_step(v) / 4,
                  cuda.gpu_mat_data(r), cuda.gpu_mat_step(r) / 4,
                  cuda.gpu_mat_data(p), cuda.gpu_mat_step(p) / 4,
                  cuda.gpu_mat_data(q), cuda.gpu_mat_step(q) / 4,
                  cuda.gpu_mat_data(scalars), i32(w), i32(h))
}

cg_update_p :: proc(p, z, scalars: cuda.GpuMat, w, h: int) {
    _cg_update_p(cuda.gpu_mat_data(p), cuda.gpu_mat_step(p) / 4,
                 cuda.gpu_mat_data(z), cuda.gpu_mat_step(z) / 4,
                 cuda.gpu_mat_data(scalars), i32(w), i32(h))
}

cg_check :: proc(scalars, control: cuda.GpuMat, tol: f32) {
    _cg_check(cuda.gpu_mat_data(scalars), cuda.gpu_mat_data(control), tol)
}

read_float :: proc(values: cuda.GpuMat, offset: int) -> f32 {
    return _read_float(cuda.gpu_mat_data(values), i32(offset))
}

read_int :: proc(value: cuda.GpuMat) -> i32 {
    return _read_int(cuda.gpu_mat_data(value))
}
