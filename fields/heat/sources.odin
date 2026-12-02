package heat

import "base:runtime"
import "core:math"
import cv "procimg:odin-opencv"

splat_heat_source_into :: proc(src: ^cv.Mat(f32), navmap: cv.Mat(f32), pos: [2]int, sigma, strength: f32, allocator := context.allocator) {
    cv.realloc(src, int(navmap.rows), int(navmap.cols), allocator)
    cv.fill(src, 0)
    if strength <= 0 do return

    splat_clipped(src, navmap, pos, sigma)
    total := f32(cv.sum(src))
    if total <= 0 do return

    cv.convert_to(src, src, cv.mat_type_of(f32), f64(strength / total))
}

splat_heat_source :: proc(navmap: cv.Mat(f32), pos: [2]int, sigma, strength: f32, allocator := context.allocator) -> (src: cv.Mat(f32), err: runtime.Allocator_Error) #optional_allocator_error {
    splat_heat_source_into(&src, navmap, pos, sigma, strength, allocator)
    return
}

splat_goal_disc_into :: proc(src: ^cv.Mat(f32), walls: cv.Mat(f32), pos: [2]int, radius: f32, allocator := context.allocator) {
    cv.realloc(src, int(walls.rows), int(walls.cols), allocator)
    cv.fill(src, 0)
    if radius <= 0 do return

    peak := splat_clipped(src, walls, pos, radius)
    cutoff := f64(peak) * 0.6065306597126334 * (1 - 1e-3)
    cv.threshold(src, src, cutoff, 1, .BINARY)
}

splat_goal_disc :: proc(walls: cv.Mat(f32), pos: [2]int, radius: f32, allocator := context.allocator) -> (src: cv.Mat(f32), err: runtime.Allocator_Error) #optional_allocator_error {
    splat_goal_disc_into(&src, walls, pos, radius, allocator)
    return
}

@(private)
splat_clipped :: proc(img: ^cv.Mat(f32), navmap: cv.Mat(f32), pos: [2]int, sigma: f32) -> (peak: f32) {
    x := clamp(pos[0], 0, int(img.cols) - 1)
    y := clamp(pos[1], 0, int(img.rows) - 1)
    splat(img, x, y, sigma)
    peak = cv.at(img, x, y)^
    nav := navmap
    walkable, _ := cv.mat_new(f32, int(navmap.rows), int(navmap.cols), context.temp_allocator)
    cv.threshold(&nav, &walkable, 0, 1, .BINARY)
    cv.mul(img, &walkable, img)
    return
}

@(private)
splat :: proc(img: ^cv.Mat(f32), x, y: int, sigma: f32) {
    cv.at(img, x, y)^ = 1

    size := i32(math.ceil(f64(sigma) * 6))
    if size % 2 == 0 {
        size += 1
    }
    cv.gaussian_blur(img, img, {size, size}, {f64(sigma), f64(sigma)}, cv.BorderType.CONSTANT)
}