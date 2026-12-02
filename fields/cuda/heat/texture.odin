package heat_cuda

import rl "vendor:raylib"
import cv "procimg:odin-opencv"
import cuda "procimg:odin-opencv/cuda"

update_texture_field :: proc(tex: rl.Texture2D, img: ^rl.Image, field, navmap: cuda.GpuMat, w, h: int) {
    field_cpu: cv.Mat(f32)
    navmap_cpu: cv.Mat(f32)
    cv.realloc(&field_cpu, h, w)
    cv.realloc(&navmap_cpu, h, w)
    cuda.gpu_mat_download(field, &field_cpu)
    cuda.gpu_mat_download(navmap, &navmap_cpu)

    max_u: f32
    for value in cv.pixels(field_cpu) {
        if value > max_u { max_u = value }
    }
    inv_max := 1 / max(max_u, f32(1e-6))

    pixels := cast([^]rl.Color)img.data
    for y in 0..<h {
        for x in 0..<w {
            index := x + y * w
            if cv.at(&navmap_cpu, x, y)^ <= 0 {
                pixels[index] = {0, 0, 0, 0}
            } else {
                pixels[index] = heat_color(cv.at(&field_cpu, x, y)^ * inv_max)
            }
        }
    }

    rl.UpdateTexture(tex, img.data)
}

update_texture :: proc(tex: rl.Texture2D, img: ^rl.Image, s: ^HeatSolver) {
    update_texture_field(tex, img, s.field, s.navmap, s.w, s.h)
}

heat_color :: proc(t: f32) -> rl.Color {
    t := clamp(t, 0, 1)
    r, g, b: f32
    if t < 0.25 {
        k := t / 0.25
        r, g, b = 0, k, 1
    } else if t < 0.5 {
        k := (t - 0.25) / 0.25
        r, g, b = 0, 1, 1 - k
    } else if t < 0.75 {
        k := (t - 0.5) / 0.25
        r, g, b = k, 1, 0
    } else {
        k := (t - 0.75) / 0.25
        r, g, b = 1, 1 - k, 0
    }
    shade := 0.15 + 0.85 * t
    return {
        u8(r * 255 * shade),
        u8(g * 255 * shade),
        u8(b * 255 * shade),
        255,
    }
}
