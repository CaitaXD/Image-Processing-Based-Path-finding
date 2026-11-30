package heat_cuda

import cv "../../../odin-opencv"
import cuda "../../../odin-opencv/cuda"
import gpumg "../gpumg"

// Runtime level: everything the native V-cycle needs lives on the GPU.
MG_Level :: struct {
    w, h:     int,
    coef:     [9]cuda.GpuMat,
    inv_diag: cuda.GpuMat,
    active:   cuda.GpuMat,
    x, b, r:  cuda.GpuMat,
}

// Host mirror used only to construct the hierarchy once at setup.
MG_Level_CPU :: struct {
    w, h:     int,
    coef:     [9]cv.Mat(f32),
    inv_diag: cv.Mat(f32),
    active:   cv.Mat(f32),
}

MG_COARSEST :: 16
MG_OMEGA :: f32(0.7)
MG_PRE_SWEEPS :: 2
MG_POST_SWEEPS :: 2
MG_COARSE_SWEEPS :: 40

@(private)
mg_level_cpu_ensure :: proc(l: ^MG_Level_CPU, w, h: int, allocator := context.allocator) {
    l.w = w
    l.h = h
    cv.realloc(&l.inv_diag, h, w, allocator)
    cv.realloc(&l.active, h, w, allocator)
    for k in 0..<9 {
        cv.realloc(&l.coef[k], h, w, allocator)
    }
}

@(private)
mg_upload_level :: proc(g: ^MG_Level, c: ^MG_Level_CPU) {
    g.w = c.w
    g.h = c.h
    g.inv_diag = cuda.gpu_mat_new(i32(c.h), i32(c.w), 5)
    g.active = cuda.gpu_mat_new(i32(c.h), i32(c.w), 5)
    g.x = cuda.gpu_mat_new(i32(c.h), i32(c.w), 5)
    g.b = cuda.gpu_mat_new(i32(c.h), i32(c.w), 5)
    g.r = cuda.gpu_mat_new(i32(c.h), i32(c.w), 5)
    for k in 0..<9 {
        g.coef[k] = cuda.gpu_mat_new(i32(c.h), i32(c.w), 5)
        cuda.gpu_mat_upload(g.coef[k], &c.coef[k])
    }
    cuda.gpu_mat_upload(g.inv_diag, &c.inv_diag)
    cuda.gpu_mat_upload(g.active, &c.active)
    cuda.gpu_mat_setTo(&g.x, 0)
    cuda.gpu_mat_setTo(&g.b, 0)
    cuda.gpu_mat_setTo(&g.r, 0)
}

@(private)
mg_setup :: proc(s: ^HeatSolver, allocator := context.allocator) {
    context.allocator = allocator
    if s.mg_graph != nil do gpumg.conditional_destroy(s.mg_graph)
    if s.mg_stream != nil do gpumg.stream_destroy(s.mg_stream)
    s.mg_graph = nil
    s.mg_stream = nil
    s.mg_exec = nil
    s.graph_enabled = false
    count := 0
    cw := s.w
    ch := s.h
    cpu: [dynamic]MG_Level_CPU
    for {
        append(&cpu, MG_Level_CPU{})
        mg_level_cpu_ensure(&cpu[count], cw, ch, allocator)
        count += 1
        if cw <= MG_COARSEST && ch <= MG_COARSEST {
            break
        }
        cw = (cw + 1) / 2
        ch = (ch + 1) / 2
    }

    mg_fill_fine(s, &cpu[0])
    for i in 0..<count - 1 {
        mg_coarsen(&cpu[i], &cpu[i + 1])
    }

    resize(&s.mg, count)
    for i in 0..<count {
        mg_upload_level(&s.mg[i], &cpu[i])
    }
}

@(private)
mg_fill_fine :: proc(s: ^HeatSolver, f: ^MG_Level_CPU) {
    w := f.w
    h := f.h
    for k in 0..<9 {
        for i in 0..<w * h {
            f.coef[k].data[i] = 0
        }
    }
    for i in 0..<w * h {
        f.active.data[i] = 0
    }

    for y in 0..<h {
        for x in 0..<w {
            i := x + y * w
            inv := s.inv_sqrt_cpu.data[i]
            if inv == 0 {
                f.coef[4].data[i] = 1
                f.inv_diag.data[i] = 1
                continue
            }
            f.active.data[i] = 1
            f.coef[4].data[i] = 1 - inv * inv * s.kernel_cpu.data[4]
            f.inv_diag.data[i] = 1 / f.coef[4].data[i]
            for k in 0..<9 {
                if k == 4 do continue
                nx := x + k % 3 - 1
                ny := y + k / 3 - 1
                if nx < 0 || ny < 0 || nx >= w || ny >= h do continue
                j := nx + ny * w
                f.coef[k].data[i] = -inv * s.kernel_cpu.data[k] * s.inv_sqrt_cpu.data[j]
            }
        }
    }
}

@(private)
mg_coarsen :: proc(f, c: ^MG_Level_CPU) {
    for k in 0..<9 {
        for i in 0..<c.w * c.h {
            c.coef[k].data[i] = 0
        }
    }
    for i in 0..<c.w * c.h {
        c.active.data[i] = 0
    }

    for y in 0..<f.h {
        for x in 0..<f.w {
            i := x + y * f.w
            if f.active.data[i] == 0 do continue
            block := x / 2 + (y / 2) * c.w
            c.active.data[block] = 1

            for k in 0..<9 {
                nx := x + k % 3 - 1
                ny := y + k / 3 - 1
                if nx < 0 || ny < 0 || nx >= f.w || ny >= f.h do continue
                if f.active.data[nx + ny * f.w] == 0 do continue
                dcx := nx / 2 - x / 2
                dcy := ny / 2 - y / 2
                c.coef[(dcy + 1) * 3 + dcx + 1].data[block] += f.coef[k].data[i]
            }
        }
    }

    for i in 0..<c.w * c.h {
        if c.active.data[i] == 0 do c.coef[4].data[i] = 1
        c.inv_diag.data[i] = 1 / c.coef[4].data[i]
    }
}

@(private)
mg_smooth :: proc(f: ^MG_Level, sweeps: int, stream: rawptr) {
    gpumg.smooth(f.coef, f.inv_diag, f.x, f.b, f.r, f.w, f.h, MG_OMEGA, sweeps, stream)
}

@(private)
mg_residual :: proc(f: ^MG_Level, stream: rawptr) {
    gpumg.residual(f.coef, f.x, f.b, f.r, f.w, f.h, stream)
}

@(private)
mg_restrict :: proc(f, c: ^MG_Level, stream: rawptr) {
    gpumg.restrict(f.r, c.b, c.x, f.w, f.h, c.w, c.h, stream)
}

@(private)
mg_prolong :: proc(f, c: ^MG_Level, stream: rawptr) {
    gpumg.prolong(c.x, f.active, f.x, f.w, f.h, c.w, c.h, stream)
}

@(private)
mg_vcycle :: proc(levels: []MG_Level, l: int, stream: rawptr) {
    f := &levels[l]
    if l == len(levels) - 1 {
        gpumg.coarse_smooth(f.coef, f.inv_diag, f.x, f.b, f.w, f.h, MG_OMEGA, MG_COARSE_SWEEPS, stream)
        return
    }

    mg_smooth(f, MG_PRE_SWEEPS, stream)
    mg_residual(f, stream)
    c := &levels[l + 1]
    mg_restrict(f, c, stream)
    mg_vcycle(levels, l + 1, stream)
    mg_prolong(f, c, stream)
    mg_smooth(f, MG_POST_SWEEPS, stream)
}

mg_capture :: proc(s: ^HeatSolver, max_iter: int) {
    if s.mg_graph != nil do gpumg.conditional_destroy(s.mg_graph)
    if s.mg_stream != nil do gpumg.stream_destroy(s.mg_stream)
    s.mg_exec = nil
    s.mg_graph = gpumg.conditional_create()
    s.mg_stream = gpumg.conditional_capture_begin(s.mg_graph)
    conjugate_gradient_step(s, s.mg_stream)
    gpumg.dot_device(s.scratch[2], s.scratch[2], s.scalars, 1, s.w, s.h, s.mg_stream)
    gpumg.conditional_check(s.scalars, s.iteration, s.control, max_iter, s.graph_tol,
                            s.mg_graph, s.mg_stream)
    gpumg.conditional_capture_end(s.mg_graph, s.mg_stream)
    s.mg_stream = nil
}

mg_precondition_stream :: proc(s: ^HeatSolver, levels: []MG_Level, r, z: ^cuda.GpuMat, stream: rawptr, clear := true) {
    f := &levels[0]
    if cuda.gpu_mat_data(r^) != cuda.gpu_mat_data(f.b) {
        gpumg.copy(r^, f.b, f.w, f.h, stream)
    }
    if clear {
        gpumg.fill(f.x, 0, f.w, f.h, stream)
    }
    mg_vcycle(levels, 0, stream)
    if cuda.gpu_mat_data(f.x) != cuda.gpu_mat_data(z^) {
        gpumg.copy(f.x, z^, f.w, f.h, stream)
    }
}

mg_precondition :: proc(s: ^HeatSolver, levels: []MG_Level, r, z: ^cuda.GpuMat) {
    if s.mg_exec != nil {
        gpumg.graph_launch(s.mg_exec)
        return
    }
    mg_precondition_stream(s, levels, r, z, nil)
}
