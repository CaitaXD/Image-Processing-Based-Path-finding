package stencil

import "base:intrinsics"
import "core:simd"
import cv "procimg:odin-opencv"

// Fuse the five-point stencil into a single pass instead of materializing
// four shifted images. The general apply path still handles other supports.
@(private)
apply_cross :: proc(k: ^Kernel, x, out: ^cv.Mat(f32)) {
    w, h := int(x.cols), int(x.rows)
    src, dst := x.data, out.data
    up, left, mid, right, down := k.coef[1].data, k.coef[3].data, k.coef[4].data, k.coef[5].data, k.coef[7].data
    for y in 0..<h {
        row := y*w
        if y == 0 || y+1 == h || w < 3 {
            for col in 0..<w {
                i := row+col
                v := mid[i]*src[i]
                if y > 0 do v += up[i]*src[i-w]
                if col > 0 do v += left[i]*src[i-1]
                if col+1 < w do v += right[i]*src[i+1]
                if y+1 < h do v += down[i]*src[i+w]
                dst[i] = v
            }
            continue
        }

        dst[row] = mid[row]*src[row] + up[row]*src[row-w] + right[row]*src[row+1] + down[row]*src[row+w]
        i := row+1
        end := row+w-1
        for ; i+4 <= end; i += 4 {
            v := load4(mid, i)*load4(src, i) +
                 load4(up, i)*load4(src, i-w) +
                 load4(left, i)*load4(src, i-1) +
                 load4(right, i)*load4(src, i+1) +
                 load4(down, i)*load4(src, i+w)
            intrinsics.unaligned_store((^simd.f32x4)(&dst[i]), v)
        }
        for ; i < end; i += 1 {
            dst[i] = mid[i]*src[i] + up[i]*src[i-w] + left[i]*src[i-1] + right[i]*src[i+1] + down[i]*src[i+w]
        }
        dst[end] = mid[end]*src[end] + up[end]*src[end-w] + left[end]*src[end-1] + down[end]*src[end+w]
    }
}

@(private)
load4 :: #force_inline proc(data: [^]f32, i: int) -> simd.f32x4 {
    return intrinsics.unaligned_load((^simd.f32x4)(&data[i]))
}
