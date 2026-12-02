package stencil

import "core:testing"
import "procimg:multigrid"
import cv "procimg:odin-opencv"

@(test)
coarsest_controls_hierarchy_depth :: proc(t: ^testing.T) {
    mg: multigrid.Multigrid = {}
    defer multigrid.destroy(&mg)
    multigrid.init(&mg, 9, 5, 4)
    testing.expect(t, len(mg.levels) == 3 && mg.levels[2].w == 3 && mg.levels[2].h == 2)

    mg2: multigrid.Multigrid = {}
    defer multigrid.destroy(&mg2)
    multigrid.init(&mg2, 9, 5, 2)
    testing.expect(t, len(mg2.levels) == 4 && mg2.levels[3].w == 2 && mg2.levels[3].h == 1)
}

@(test)
cross_stencil_matches_zero_border :: proc(t: ^testing.T) {
    for dims in ([?][2]int{{1, 7}, {9, 1}, {10, 5}, {11, 8}}) {
        w, h := dims[0], dims[1]
        mg: multigrid.Multigrid
        kernels: [dynamic]Kernel
        x, out: cv.Mat(f32)
        defer {
            destroy(&kernels)
            multigrid.destroy(&mg)
            cv.mat_destroy(&x)
            cv.mat_destroy(&out)
        }
        multigrid.init(&mg, w, h, 4)
        realloc(&kernels, &mg)
        cv.realloc(&x, h, w)
        k := &kernels[0]
        k.used = {1, 3, 4, 5, 7}
        for i in 0..<w*h {
            x.data[i] = f32(i % 17 - 8)
            for c in k.used do k.coef[c].data[i] = f32((c+i) % 7 - 3)
        }
        apply(k, &x, &out)
        for i in 0..<w*h {
            expected: f32
            for c in k.used {
                nx, ny := i%w+c%3-1, i/w+c/3-1
                if nx >= 0 && nx < w && ny >= 0 && ny < h {
                    expected += k.coef[c].data[i]*x.data[nx+ny*w]
                }
            }
            testing.expect(t, out.data[i] == expected, "cross stencil must use a zero border")
        }
    }
}
