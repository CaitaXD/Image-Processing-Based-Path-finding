package heat_cuda

import "core:math"
import "core:sync"
import c "core:c"
import cv "procimg:odin-opencv"
import cuda "procimg:odin-opencv/cuda"

foreign import fftw "system:fftw3f"

@(default_calling_convention = "c", link_prefix = "fftwf_")
foreign fftw {
    plan_r2r_2d :: proc(rows, cols: c.int, input, output: ^f32, kind_y, kind_x: c.int, flags: c.uint) -> rawptr ---
    execute :: proc(plan: rawptr) ---
    destroy_plan :: proc(plan: rawptr) ---
}

@(private)
fft_planner: sync.Mutex

FFT_Potential :: struct {
    field, spectrum, inverse_symbol, navmap, tmp: cuda.GpuMat,
    plan, cpu_forward, cpu_inverse: rawptr,
    host_src, host_dst: cv.Mat(f32),
    w, h: int,
}

fft_potential_init :: proc(s: ^FFT_Potential, w, h: int, rate, decay: f32, navmap: ^cv.Mat(f32) = nil) {
    fft_potential_destroy(s)
    s.w, s.h = w, h
    s.field = cuda.gpu_mat_new(i32(h), i32(w), 5)
    s.spectrum = cuda.gpu_mat_new(i32(h), i32(w), 5)
    s.inverse_symbol = cuda.gpu_mat_new(i32(h), i32(w), 5)
    s.tmp = cuda.gpu_mat_new(i32(h), i32(w), 5)
    cuda.gpu_mat_setTo(&s.field, 0)
    cuda.gpu_mat_setTo(&s.spectrum, 0)
    // Prefer cuFFT (works for sizes supported by this driver/runtime); fall back
    // to CPU FFTW when plan creation fails (e.g. 512/2048 on this sm_75+cu13 mix).
    s.plan = cuda.dct_plan_create(w, h)
    cv.realloc(&s.host_src, h, w)
    cv.realloc(&s.host_dst, h, w)
    REDFT10 :: 5
    REDFT01 :: 4
    ESTIMATE :: 64
    sync.mutex_lock(&fft_planner)
    s.cpu_forward = plan_r2r_2d(c.int(h), c.int(w), &s.host_src.data[0], &s.host_dst.data[0], REDFT10, REDFT10, ESTIMATE)
    s.cpu_inverse = plan_r2r_2d(c.int(h), c.int(w), &s.host_src.data[0], &s.host_dst.data[0], REDFT01, REDFT01, ESTIMATE)
    sync.mutex_unlock(&fft_planner)
    assert(s.cpu_forward != nil && s.cpu_inverse != nil, "could not create CPU FFTW plans")
    if navmap != nil {
        s.navmap = cuda.gpu_mat_new(i32(h), i32(w), 5)
        cuda.gpu_mat_upload(s.navmap, navmap)
    }

    normalization := 1/f64(4*w*h)
    for y in 0..<h {
        cy := math.cos(math.PI * f64(y)/f64(h))
        for x in 0..<w {
            cx := math.cos(math.PI * f64(x)/f64(w))
            symbol := f64(decay)+f64((1-decay)*rate)*(1-(cx+cy)*0.5)
            s.host_dst.data[x+y*w] = f32(normalization/symbol)
        }
    }
    cuda.gpu_mat_upload(s.inverse_symbol, &s.host_dst)
}

@(private)
cpu_dct :: proc(s: ^FFT_Potential, src, dst: cuda.GpuMat, forward: bool) {
    cuda.gpu_mat_download(src, &s.host_src)
    sync.mutex_lock(&fft_planner)
    execute(s.cpu_forward if forward else s.cpu_inverse)
    sync.mutex_unlock(&fft_planner)
    cuda.gpu_mat_upload(dst, &s.host_dst)
}

fft_potential_solve :: proc(s: ^FFT_Potential, goal: cuda.GpuMat,
    source_spectrum: ^cv.Mat(f32) = nil, solution_spectrum: ^cv.Mat(f32) = nil,
) {
    if s.plan != nil {
        assert(cuda.dct_plan_forward(s.plan, goal, s.spectrum), "CUDA DCT-II failed")
    } else {
        cpu_dct(s, goal, s.spectrum, true)
    }
    if source_spectrum != nil do cuda.gpu_mat_download(s.spectrum, source_spectrum)
    // spectrum *= inverse_symbol
    cuda.gpu_mat_multiply(&s.spectrum, &s.inverse_symbol, &s.spectrum, 1)
    if solution_spectrum != nil do cuda.gpu_mat_download(s.spectrum, solution_spectrum)
    if s.plan != nil {
        assert(cuda.dct_plan_inverse(s.plan, s.spectrum, s.field), "CUDA DCT-III failed")
    } else {
        cpu_dct(s, s.spectrum, s.field, false)
    }
}

fft_potential_solve_upload :: proc(s: ^FFT_Potential, goal: ^cv.Mat(f32)) {
    g := cuda.gpu_mat_new(i32(s.h), i32(s.w), 5)
    defer cuda.gpu_mat_destroy(g)
    cuda.gpu_mat_upload(g, goal)
    fft_potential_solve(s, g)
}

fft_potential_destroy :: proc(s: ^FFT_Potential) {
    if s.plan != nil do cuda.dct_plan_destroy(s.plan)
    if s.cpu_forward != nil || s.cpu_inverse != nil {
        sync.mutex_lock(&fft_planner)
        if s.cpu_forward != nil do destroy_plan(s.cpu_forward)
        if s.cpu_inverse != nil do destroy_plan(s.cpu_inverse)
        sync.mutex_unlock(&fft_planner)
    }
    if s.field.ptr != nil do cuda.gpu_mat_destroy(s.field)
    if s.spectrum.ptr != nil do cuda.gpu_mat_destroy(s.spectrum)
    if s.inverse_symbol.ptr != nil do cuda.gpu_mat_destroy(s.inverse_symbol)
    if s.navmap.ptr != nil do cuda.gpu_mat_destroy(s.navmap)
    if s.tmp.ptr != nil do cuda.gpu_mat_destroy(s.tmp)
    cv.mat_destroy(&s.host_src)
    cv.mat_destroy(&s.host_dst)
    s^ = {}
}
