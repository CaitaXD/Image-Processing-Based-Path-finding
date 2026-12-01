package multigrid_stencil

import "procimg:multigrid"
import cv "procimg:odin-opencv"

Level :: struct {
    w, h:        int,
    coef:        [9]cv.Mat(f32),
    used:        bit_set[0..<9; u16],
    inv_diag:    cv.Mat(f32),
    active:      cv.Mat(f32),
    x, b, r:     cv.Mat(f32),
    tmp:         cv.Mat(f32),
}

precondition :: proc(m: ^multigrid.Multigrid($Cycle, Level, $Config), r, z: []f32) {
    f := &m.levels[0]
    copy(f.b.data[:f.w * f.h], r)
    Cycle.zero(f, m.config)
    multigrid.vcycle(m)
    copy(z, f.x.data[:f.w * f.h])
}

prepare_levels :: proc(levels: ^[dynamic]Level, w, h, coarsest: int, allocator := context.allocator) -> ^Level {
    assert(w > 0 && h > 0 && coarsest > 0)
    if levels.allocator.procedure == nil do levels.allocator = allocator
    count := 0
    cw, ch := w, h
    for {
        if count >= len(levels^) {
            append(levels, Level{})
        }
        level_ensure(&levels^[count], cw, ch, allocator)
        count += 1
        if cw <= coarsest && ch <= coarsest {
            break
        }
        cw = (cw + 1) / 2
        ch = (ch + 1) / 2
    }
    for &l in levels^[count:] do level_destroy(&l)
    resize(levels, count)
    return &levels^[0]
}

// Finalize the caller's fine operator, then derive the coarser operators.
build_coarse_levels :: proc(levels: []Level) {
    finalize_level(&levels[0])
    for i in 0..<len(levels) - 1 {
        coarsen(&levels[i], &levels[i + 1])
    }
}

destroy :: proc(levels: ^[dynamic]Level) {
    for &l in levels^ do level_destroy(&l)
    if levels^ != nil do delete(levels^)
    levels^ = {}
}

@(private)
level_destroy :: proc(l: ^Level) {
    for &m in l.coef do cv.mat_destroy(&m)
    mats := [?]^cv.Mat(f32){&l.inv_diag, &l.active, &l.x, &l.b, &l.r, &l.tmp}
    for m in mats {
        if m.data != nil do cv.mat_destroy(m)
    }
    l^ = {}
}

@(private)
level_ensure :: proc(l: ^Level, w, h: int, allocator := context.allocator) {
    l.w = w
    l.h = h
    cv.realloc(&l.inv_diag, h, w, allocator)
    cv.realloc(&l.active, h, w, allocator)
    cv.realloc(&l.x, h, w, allocator)
    cv.realloc(&l.b, h, w, allocator)
    cv.realloc(&l.r, h, w, allocator)
    cv.realloc(&l.tmp, h, w, allocator)
    for k in 0..<9 {
        cv.realloc(&l.coef[k], h, w, allocator)
    }
}

@(private)
finalize_level :: proc(f: ^Level) {
    for i in 0..<f.w * f.h {
        f.inv_diag.data[i] = 1 / f.coef[4].data[i]
    }
    f.used = {4}
    for k in 0..<9 {
        if k == 4 do continue
        for i in 0..<f.w * f.h {
            if f.coef[k].data[i] != 0 {
                f.used += {k}
                break
            }
        }
    }
}

@(private)
coarsen :: proc(f, c: ^Level) {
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
    }
    finalize_level(c)
}

apply :: proc(f: ^Level, x, out: ^cv.Mat(f32)) {
    cv.mul(&f.coef[4], x, out)
    for k in 0..<9 {
        if k == 4 || k not_in f.used do continue
        dx := k % 3 - 1
        dy := k / 3 - 1
        cv.fill(&f.tmp, 0)
        cv.shift_copy(x, -dx, -dy, &f.tmp)
        cv.mul(&f.coef[k], &f.tmp, &f.tmp)
        cv.add(out, &f.tmp, out)
    }
}

residual :: proc(f: ^Level) {
    apply(f, &f.x, &f.r)
    cv.convert_to(&f.r, &f.r, cv.mat_type_of(f32), -1)
    cv.add(&f.b, &f.r, &f.r)
}

restrict :: proc(f, c: ^Level) {
    // Sum each 2×2 block. Missing cells on odd edges contribute zero.
    for y in 0..<c.h {
        top := 2*y * f.w
        bottom := top + f.w
        dst := y * c.w
        has_bottom := 2*y + 1 < f.h
        for x in 0..<f.w/2 {
            i := top + 2*x
            sum := f.r.data[i] + f.r.data[i+1]
            if has_bottom {
                sum += f.r.data[bottom+2*x]
                sum += f.r.data[bottom+2*x+1]
            }
            c.b.data[dst+x] = sum
        }
        if f.w % 2 != 0 {
            sum := f.r.data[top+f.w-1]
            if has_bottom do sum += f.r.data[bottom+f.w-1]
            c.b.data[dst+c.w-1] = sum
        }
    }
}

zero :: proc(f: ^Level) {
    cv.fill(&f.x, 0)
}

prolong_add :: proc(f, c: ^Level) {
    for y in 0..<f.h {
        fine := y * f.w
        coarse := (y / 2) * c.w
        for x in 0..<f.w {
            f.x.data[fine+x] += c.x.data[coarse+x/2] * f.active.data[fine+x]
        }
    }
}
