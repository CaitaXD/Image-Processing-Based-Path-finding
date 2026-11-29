package heat

import cv "../odin-opencv"

MG_Level :: struct {
    w, h:        int,
    coef:        [9]cv.UMat(f32),
    used:        [9]bool,
    inv_diag:    cv.UMat(f32),
    active:      cv.UMat(f32),
    x, b, r:     cv.UMat(f32),
    tmp:         cv.UMat(f32),
    down:        cv.UMat(f32),
    block:       cv.UMat(f32),
    dec_x:       cv.UMat(f32),
    dec_y:       cv.UMat(f32),
    up_x:        cv.UMat(f32),
    up_y:        cv.UMat(f32),
}

MG_COARSEST :: 4
MG_OMEGA :: f32(0.7)
MG_PRE_SWEEPS :: 2
MG_POST_SWEEPS :: 2
MG_COARSE_SWEEPS :: 40

@(private)
mg_level_ensure :: proc(l: ^MG_Level, w, h: int, allocator := context.allocator) {
    l.w = w
    l.h = h
    cv.realloc(&l.inv_diag, h, w, allocator)
    cv.realloc(&l.active, h, w, allocator)
    cv.realloc(&l.x, h, w, allocator)
    cv.realloc(&l.b, h, w, allocator)
    cv.realloc(&l.r, h, w, allocator)
    cv.realloc(&l.tmp, h, w, allocator)
    cv.realloc(&l.down, h, w, allocator)
    cv.realloc(&l.up_x, h, w, allocator)
    cv.realloc(&l.up_y, h, w, allocator)
    for k in 0..<9 {
        cv.realloc(&l.coef[k], h, w, allocator)
    }
    cv.realloc(&l.block, 3, 3, allocator)
    block_values := [9]f32{0, 0, 0, 0, 1, 1, 0, 1, 1}
    copy(l.block.data[:9], block_values[:])
}

@(private)
mg_setup :: proc(s: ^HeatSolver, allocator := context.allocator) {
    context.allocator = allocator
    count := 0
    cw := int(s.field.cols)
    ch := int(s.field.rows)
    for {
        if count >= len(s.mg) {
            append(&s.mg, MG_Level{})
        }
        mg_level_ensure(&s.mg[count], cw, ch, allocator)
        count += 1
        if cw <= MG_COARSEST && ch <= MG_COARSEST {
            break
        }
        cw = (cw + 1) / 2
        ch = (ch + 1) / 2
    }
    resize(&s.mg, count)

    mg_fill_fine(s, &s.mg[0])
    for i in 0..<count - 1 {
        mg_coarsen(&s.mg[i], &s.mg[i + 1])
        mg_transfer_maps(&s.mg[i], &s.mg[i + 1], allocator)
    }
}

@(private)
mg_fill_fine :: proc(s: ^HeatSolver, f: ^MG_Level) {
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
            inv := s.inv_sqrt.data[i]
            if inv == 0 {
                f.coef[4].data[i] = 1
                f.inv_diag.data[i] = 1
                continue
            }
            f.active.data[i] = 1
            f.coef[4].data[i] = 1 - inv * inv * s.kernel.data[4]
            f.inv_diag.data[i] = 1 / f.coef[4].data[i]
            for k in 0..<9 {
                if k == 4 do continue
                nx := x + k % 3 - 1
                ny := y + k / 3 - 1
                if nx < 0 || ny < 0 || nx >= w || ny >= h do continue
                j := nx + ny * w
                f.coef[k].data[i] = -inv * s.kernel.data[k] * s.inv_sqrt.data[j]
            }
        }
    }
    mg_mark_used(f)
}

@(private)
mg_mark_used :: proc(f: ^MG_Level) {
    for k in 0..<9 {
        f.used[k] = k == 4
        for i in 0..<f.w * f.h {
            if f.coef[k].data[i] != 0 do f.used[k] = true
        }
    }
}

@(private)
mg_coarsen :: proc(f, c: ^MG_Level) {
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
    mg_mark_used(c)
}

@(private)
mg_transfer_maps :: proc(f, c: ^MG_Level, allocator := context.allocator) {
    cv.realloc(&f.dec_x, c.h, c.w, allocator)
    cv.realloc(&f.dec_y, c.h, c.w, allocator)
    for y in 0..<c.h {
        for x in 0..<c.w {
            f.dec_x.data[x + y * c.w] = f32(2 * x)
            f.dec_y.data[x + y * c.w] = f32(2 * y)
        }
    }

    for y in 0..<f.h {
        for x in 0..<f.w {
            f.up_x.data[x + y * f.w] = f32(x / 2)
            f.up_y.data[x + y * f.w] = f32(y / 2)
        }
    }
}

@(private)
mg_apply :: proc(f: ^MG_Level, x, out: ^cv.UMat(f32)) {
    cv.mul(&f.coef[4], x, out)
    for k in 0..<9 {
        if k == 4 || !f.used[k] do continue
        dx := k % 3 - 1
        dy := k / 3 - 1
        cv.fill(&f.tmp, 0)
        cv.shift_copy(x, -dx, -dy, &f.tmp)
        cv.mul(&f.coef[k], &f.tmp, &f.tmp)
        cv.add(out, &f.tmp, out)
    }
}

@(private)
mg_smooth :: proc(f: ^MG_Level, sweeps: int) {
    for _ in 0..<sweeps {
        mg_apply(f, &f.x, &f.r)
        cv.convert_to(&f.r, &f.r, cv.mat_type_of(f32), -1)
        cv.add(&f.b, &f.r, &f.r)
        cv.mul(&f.r, &f.inv_diag, &f.r)
        cv.convert_to(&f.r, &f.r, cv.mat_type_of(f32), f64(MG_OMEGA))
        cv.add(&f.x, &f.r, &f.x)
    }
}

@(private)
mg_residual :: proc(f: ^MG_Level) {
    mg_apply(f, &f.x, &f.r)
    cv.convert_to(&f.r, &f.r, cv.mat_type_of(f32), -1)
    cv.add(&f.b, &f.r, &f.r)
}

@(private)
mg_restrict :: proc(f, c: ^MG_Level) {
    cv.filter_2d(&f.r, &f.down, &f.block)
    cv.resample(&f.down, &c.b, &f.dec_x, &f.dec_y)
    cv.fill(&c.x, 0)
}

@(private)
mg_prolong :: proc(f, c: ^MG_Level) {
    cv.resample(&c.x, &f.tmp, &f.up_x, &f.up_y)
    cv.mul(&f.tmp, &f.active, &f.tmp)
    cv.add(&f.x, &f.tmp, &f.x)
}

@(private)
mg_vcycle :: proc(levels: []MG_Level, l: int) {
    f := &levels[l]
    if l == len(levels) - 1 {
        mg_smooth(f, MG_COARSE_SWEEPS)
        return
    }

    mg_smooth(f, MG_PRE_SWEEPS)
    mg_residual(f)
    c := &levels[l + 1]
    mg_restrict(f, c)
    mg_vcycle(levels, l + 1)
    mg_prolong(f, c)
    mg_smooth(f, MG_POST_SWEEPS)
}

mg_precondition :: proc(levels: []MG_Level, r, z: []f32) {
    f := &levels[0]
    copy(f.b.data[:f.w * f.h], r)
    cv.fill(&f.x, 0)
    mg_vcycle(levels, 0)
    copy(z, f.x.data[:f.w * f.h])
}
