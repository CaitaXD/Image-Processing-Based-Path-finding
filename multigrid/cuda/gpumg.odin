package gpumg

import cuda "procimg:odin-opencv/cuda"

foreign import lib "libgpumg.a"

@(default_calling_convention = "c")
foreign lib {
    @(link_name = "gpumg_apply")
    _apply :: proc(c0, c1, c2, c3, c4, c5, c6, c7, c8: rawptr, cstep: i32,
                   x: rawptr, xstep: i32, out: rawptr, ostep: i32,
                   w, h: i32, stream: rawptr) ---
    @(link_name = "gpumg_apply_dot")
    _apply_dot :: proc(c0, c1, c2, c3, c4, c5, c6, c7, c8: rawptr, cstep: i32,
                       x: rawptr, xstep: i32, out: rawptr, ostep: i32,
                       result: rawptr, offset: i32, w, h: i32, stream: rawptr) ---
    @(link_name = "gpumg_residual")
    _residual :: proc(c0, c1, c2, c3, c4, c5, c6, c7, c8: rawptr, cstep: i32,
                      x: rawptr, xstep: i32, b: rawptr, bstep: i32,
                      r: rawptr, rstep: i32, w, h: i32, stream: rawptr) ---
    @(link_name = "gpumg_residual_dot")
    _residual_dot :: proc(c0, c1, c2, c3, c4, c5, c6, c7, c8: rawptr, cstep: i32,
                          x: rawptr, xstep: i32, b: rawptr, bstep: i32,
                          r: rawptr, rstep: i32, result: rawptr, offset: i32,
                          w, h: i32, stream: rawptr) ---
    @(link_name = "gpumg_smooth")
    _smooth :: proc(c0, c1, c2, c3, c4, c5, c6, c7, c8: rawptr, cstep: i32,
                    inv_diag: rawptr, istep: i32, x: rawptr, xstep: i32,
                    b: rawptr, bstep: i32, r: rawptr, rstep: i32,
                    w, h: i32, omega: f32, sweeps: i32, stream: rawptr) ---
    @(link_name = "gpumg_restrict")
    _restrict :: proc(fine_r: rawptr, frstep: i32, coarse_b: rawptr, cbstep: i32,
                      coarse_x: rawptr, cxstep: i32, fw, fh, cw, ch: i32,
                      stream: rawptr) ---
    @(link_name = "gpumg_prolong")
    _prolong :: proc(coarse_x: rawptr, cxstep: i32, fine_active: rawptr, fastep: i32,
                     fine_x: rawptr, fxstep: i32, fw, fh, cw, ch: i32,
                     stream: rawptr) ---
    @(link_name = "gpumg_coarse_smooth")
    _coarse_smooth :: proc(c0, c1, c2, c3, c4, c5, c6, c7, c8: rawptr, cstep: i32,
                           inv_diag: rawptr, istep: i32, x: rawptr, xstep: i32,
                           b: rawptr, bstep: i32, w, h: i32, omega: f32,
                           sweeps: i32, stream: rawptr) ---
    @(link_name = "gpumg_dot_device")
    _dot_device :: proc(a: rawptr, astep: i32, b: rawptr, bstep: i32,
                        result: rawptr, offset: i32, w, h: i32, stream: rawptr) ---
    @(link_name = "gpumg_conjugate_gradient_update_vr")
    _conjugate_gradient_update_vr :: proc(v: rawptr, vstep: i32, r: rawptr, rstep: i32,
                                          p: rawptr, pstep: i32, q: rawptr, qstep: i32,
                                          scalars, control: rawptr,
                                          workspace: rawptr, wstep: i32,
                                          w, h: i32, stream: rawptr) ---
    @(link_name = "gpumg_conjugate_gradient_update_p")
    _conjugate_gradient_update_p :: proc(p: rawptr, pstep: i32, z: rawptr, zstep: i32,
                                         scalars, control: rawptr, w, h: i32,
                                         stream: rawptr) ---
    @(link_name = "gpumg_conjugate_gradient_check")
    _conjugate_gradient_check :: proc(scalars, control: rawptr, tol: f32,
                                      stream: rawptr) ---
    @(link_name = "gpumg_conjugate_gradient_init")
    _conjugate_gradient_init :: proc(x: rawptr, xstep: i32, z: rawptr, zstep: i32,
                                     scalars, control, iteration: rawptr, tol: f32,
                                     w, h: i32, stream: rawptr) ---
    @(link_name = "gpumg_read_float")
    _read_float :: proc(values: rawptr, offset: i32) -> f32 ---
    @(link_name = "gpumg_read_int")
    _read_int :: proc(value: rawptr) -> i32 ---
    @(link_name = "gpumg_copy")
    _copy :: proc(src: rawptr, sstep: i32, dst: rawptr, dstep: i32,
                  w, h: i32, stream: rawptr) ---
    @(link_name = "gpumg_copy_dot")
    _copy_dot :: proc(src: rawptr, sstep: i32, dst: rawptr, dstep: i32,
                      other: rawptr, ostep: i32, result: rawptr, offset: i32,
                      w, h: i32, stream: rawptr) ---
    @(link_name = "gpumg_fill")
    _fill :: proc(dst: rawptr, dstep: i32, value: f32,
                  w, h: i32, stream: rawptr) ---
    @(link_name = "gpumg_stream_create")
    _stream_create :: proc() -> rawptr ---
    @(link_name = "gpumg_stream_destroy")
    _stream_destroy :: proc(stream: rawptr) ---
    @(link_name = "gpumg_capture_begin")
    _capture_begin :: proc(stream: rawptr) ---
    @(link_name = "gpumg_capture_end")
    _capture_end :: proc(stream: rawptr) -> rawptr ---
    @(link_name = "gpumg_graph_instantiate")
    _graph_instantiate :: proc(graph: rawptr) -> rawptr ---
    @(link_name = "gpumg_graph_launch")
    _graph_launch :: proc(exec: rawptr) ---
    @(link_name = "gpumg_graph_destroy")
    _graph_destroy :: proc(exec, graph: rawptr) ---
    @(link_name = "gpumg_conditional_create")
    _conditional_create :: proc(control: rawptr) -> rawptr ---
    @(link_name = "gpumg_conditional_capture_begin")
    _conditional_capture_begin :: proc(obj: rawptr) -> rawptr ---
    @(link_name = "gpumg_conditional_capture_end")
    _conditional_capture_end :: proc(obj, stream: rawptr) ---
    @(link_name = "gpumg_conditional_check")
    _conditional_check :: proc(scalars, iteration, control: rawptr, max_iter: i32, tol: f32,
                               obj, stream: rawptr) ---
    @(link_name = "gpumg_conditional_launch")
    _conditional_launch :: proc(obj: rawptr) ---
    @(link_name = "gpumg_conditional_destroy")
    _conditional_destroy :: proc(obj: rawptr) ---
    @(link_name = "gpumg_conditional_add_before")
    _conditional_add_before :: proc(obj, child: rawptr) ---
    @(link_name = "gpumg_conditional_add_after")
    _conditional_add_after :: proc(obj, child: rawptr) ---
    @(link_name = "gpumg_conditional_reinstantiate")
    _conditional_reinstantiate :: proc(obj: rawptr) ---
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

apply :: proc(coef: [9]cuda.GpuMat, x, out: cuda.GpuMat, w, h: int, stream: rawptr = nil) {
    p := coef_ptrs(coef)
    _apply(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8],
           cuda.gpu_mat_step(coef[0]) / 4,
           cuda.gpu_mat_data(x), cuda.gpu_mat_step(x) / 4,
           cuda.gpu_mat_data(out), cuda.gpu_mat_step(out) / 4,
           i32(w), i32(h), stream)
}

apply_dot :: proc(coef: [9]cuda.GpuMat, x, out, result: cuda.GpuMat, offset, w, h: int, stream: rawptr = nil) {
    p := coef_ptrs(coef)
    _apply_dot(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8],
               cuda.gpu_mat_step(coef[0]) / 4,
               cuda.gpu_mat_data(x), cuda.gpu_mat_step(x) / 4,
               cuda.gpu_mat_data(out), cuda.gpu_mat_step(out) / 4,
               cuda.gpu_mat_data(result), i32(offset), i32(w), i32(h), stream)
}

residual :: proc(coef: [9]cuda.GpuMat, x, b, r: cuda.GpuMat, w, h: int, stream: rawptr = nil) {
    p := coef_ptrs(coef)
    _residual(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8],
              cuda.gpu_mat_step(coef[0]) / 4,
              cuda.gpu_mat_data(x), cuda.gpu_mat_step(x) / 4,
              cuda.gpu_mat_data(b), cuda.gpu_mat_step(b) / 4,
              cuda.gpu_mat_data(r), cuda.gpu_mat_step(r) / 4,
              i32(w), i32(h), stream)
}

residual_dot :: proc(coef: [9]cuda.GpuMat, x, b, r, result: cuda.GpuMat, offset, w, h: int, stream: rawptr = nil) {
    p := coef_ptrs(coef)
    _residual_dot(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8],
                  cuda.gpu_mat_step(coef[0]) / 4,
                  cuda.gpu_mat_data(x), cuda.gpu_mat_step(x) / 4,
                  cuda.gpu_mat_data(b), cuda.gpu_mat_step(b) / 4,
                  cuda.gpu_mat_data(r), cuda.gpu_mat_step(r) / 4,
                  cuda.gpu_mat_data(result), i32(offset), i32(w), i32(h), stream)
}

smooth :: proc(coef: [9]cuda.GpuMat, inv_diag, x, b, r: cuda.GpuMat,
               w, h: int, omega: f32, sweeps: int, stream: rawptr = nil) {
    p := coef_ptrs(coef)
    _smooth(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8],
            cuda.gpu_mat_step(coef[0]) / 4,
            cuda.gpu_mat_data(inv_diag), cuda.gpu_mat_step(inv_diag) / 4,
            cuda.gpu_mat_data(x), cuda.gpu_mat_step(x) / 4,
            cuda.gpu_mat_data(b), cuda.gpu_mat_step(b) / 4,
            cuda.gpu_mat_data(r), cuda.gpu_mat_step(r) / 4,
            i32(w), i32(h), omega, i32(sweeps), stream)
}

restrict :: proc(fine_r, coarse_b, coarse_x: cuda.GpuMat, fw, fh, cw, ch: int,
                 stream: rawptr = nil) {
    _restrict(cuda.gpu_mat_data(fine_r), cuda.gpu_mat_step(fine_r) / 4,
              cuda.gpu_mat_data(coarse_b), cuda.gpu_mat_step(coarse_b) / 4,
              cuda.gpu_mat_data(coarse_x), cuda.gpu_mat_step(coarse_x) / 4,
              i32(fw), i32(fh), i32(cw), i32(ch), stream)
}

prolong :: proc(coarse_x, fine_active, fine_x: cuda.GpuMat, fw, fh, cw, ch: int,
                stream: rawptr = nil) {
    _prolong(cuda.gpu_mat_data(coarse_x), cuda.gpu_mat_step(coarse_x) / 4,
             cuda.gpu_mat_data(fine_active), cuda.gpu_mat_step(fine_active) / 4,
             cuda.gpu_mat_data(fine_x), cuda.gpu_mat_step(fine_x) / 4,
             i32(fw), i32(fh), i32(cw), i32(ch), stream)
}

coarse_smooth :: proc(coef: [9]cuda.GpuMat, inv_diag, x, b: cuda.GpuMat,
                      w, h: int, omega: f32, sweeps: int, stream: rawptr = nil) {
    p := coef_ptrs(coef)
    _coarse_smooth(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8],
                   cuda.gpu_mat_step(coef[0]) / 4,
                   cuda.gpu_mat_data(inv_diag), cuda.gpu_mat_step(inv_diag) / 4,
                   cuda.gpu_mat_data(x), cuda.gpu_mat_step(x) / 4,
                   cuda.gpu_mat_data(b), cuda.gpu_mat_step(b) / 4,
                   i32(w), i32(h), omega, i32(sweeps), stream)
}

dot_device :: proc(a, b, result: cuda.GpuMat, offset, w, h: int, stream: rawptr = nil) {
    _dot_device(cuda.gpu_mat_data(a), cuda.gpu_mat_step(a) / 4,
                cuda.gpu_mat_data(b), cuda.gpu_mat_step(b) / 4,
                cuda.gpu_mat_data(result), i32(offset), i32(w), i32(h), stream)
}

conjugate_gradient_update_vr :: proc(v, r, p, q, scalars, control, workspace: cuda.GpuMat,
                                     w, h: int, stream: rawptr = nil) {
    _conjugate_gradient_update_vr(
        cuda.gpu_mat_data(v), cuda.gpu_mat_step(v) / 4,
        cuda.gpu_mat_data(r), cuda.gpu_mat_step(r) / 4,
        cuda.gpu_mat_data(p), cuda.gpu_mat_step(p) / 4,
        cuda.gpu_mat_data(q), cuda.gpu_mat_step(q) / 4,
        cuda.gpu_mat_data(scalars), cuda.gpu_mat_data(control),
        cuda.gpu_mat_data(workspace), cuda.gpu_mat_step(workspace) / 4,
        i32(w), i32(h), stream)
}

conjugate_gradient_update_p :: proc(p, z, scalars, control: cuda.GpuMat,
                                    w, h: int, stream: rawptr = nil) {
    _conjugate_gradient_update_p(
        cuda.gpu_mat_data(p), cuda.gpu_mat_step(p) / 4,
        cuda.gpu_mat_data(z), cuda.gpu_mat_step(z) / 4,
        cuda.gpu_mat_data(scalars), cuda.gpu_mat_data(control),
        i32(w), i32(h), stream)
}

conjugate_gradient_check :: proc(scalars, control: cuda.GpuMat, tol: f32,
                                 stream: rawptr = nil) {
    _conjugate_gradient_check(cuda.gpu_mat_data(scalars),
                              cuda.gpu_mat_data(control), tol, stream)
}

conjugate_gradient_init :: proc(x, z, scalars, control, iteration: cuda.GpuMat,
                                tol: f32, w, h: int, stream: rawptr) {
    _conjugate_gradient_init(cuda.gpu_mat_data(x), cuda.gpu_mat_step(x) / 4,
                             cuda.gpu_mat_data(z), cuda.gpu_mat_step(z) / 4,
                             cuda.gpu_mat_data(scalars), cuda.gpu_mat_data(control),
                             cuda.gpu_mat_data(iteration), tol, i32(w), i32(h), stream)
}

read_float :: proc(values: cuda.GpuMat, offset: int) -> f32 {
    return _read_float(cuda.gpu_mat_data(values), i32(offset))
}

read_int :: proc(value: cuda.GpuMat) -> i32 {
    return _read_int(cuda.gpu_mat_data(value))
}

copy :: proc(src, dst: cuda.GpuMat, w, h: int, stream: rawptr = nil) {
    _copy(cuda.gpu_mat_data(src), cuda.gpu_mat_step(src) / 4,
          cuda.gpu_mat_data(dst), cuda.gpu_mat_step(dst) / 4,
          i32(w), i32(h), stream)
}

copy_dot :: proc(src, dst, other, result: cuda.GpuMat, offset, w, h: int, stream: rawptr = nil) {
    _copy_dot(cuda.gpu_mat_data(src), cuda.gpu_mat_step(src) / 4,
              cuda.gpu_mat_data(dst), cuda.gpu_mat_step(dst) / 4,
              cuda.gpu_mat_data(other), cuda.gpu_mat_step(other) / 4,
              cuda.gpu_mat_data(result), i32(offset), i32(w), i32(h), stream)
}

fill :: proc(dst: cuda.GpuMat, value: f32, w, h: int, stream: rawptr = nil) {
    _fill(cuda.gpu_mat_data(dst), cuda.gpu_mat_step(dst) / 4,
          value, i32(w), i32(h), stream)
}

stream_create :: proc() -> rawptr { return _stream_create() }
stream_destroy :: proc(stream: rawptr) { _stream_destroy(stream) }
capture_begin :: proc(stream: rawptr) { _capture_begin(stream) }
capture_end :: proc(stream: rawptr) -> rawptr { return _capture_end(stream) }
graph_instantiate :: proc(graph: rawptr) -> rawptr { return _graph_instantiate(graph) }
graph_launch :: proc(exec: rawptr) { _graph_launch(exec) }
graph_destroy :: proc(exec, graph: rawptr) { _graph_destroy(exec, graph) }

conditional_create :: proc(control: cuda.GpuMat = {}) -> rawptr {
    return _conditional_create(cuda.gpu_mat_data(control) if control.ptr != nil else nil)
}
conditional_capture_begin :: proc(obj: rawptr) -> rawptr { return _conditional_capture_begin(obj) }
conditional_capture_end :: proc(obj, stream: rawptr) { _conditional_capture_end(obj, stream) }
conditional_check :: proc(scalars, iteration, control: cuda.GpuMat, max_iter: int, tol: f32,
                          obj: rawptr, stream: rawptr) {
    _conditional_check(cuda.gpu_mat_data(scalars), cuda.gpu_mat_data(iteration),
                       cuda.gpu_mat_data(control), i32(max_iter), tol, obj, stream)
}
conditional_launch :: proc(obj: rawptr) { _conditional_launch(obj) }
conditional_destroy :: proc(obj: rawptr) { _conditional_destroy(obj) }

conditional_add_before :: proc(obj, child: rawptr) { _conditional_add_before(obj, child) }
conditional_add_after :: proc(obj, child: rawptr) { _conditional_add_after(obj, child) }
conditional_reinstantiate :: proc(obj: rawptr) { _conditional_reinstantiate(obj) }
