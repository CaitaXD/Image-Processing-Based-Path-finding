package main

import "core:math"
import "procimg:fields/heat"
import cv "procimg:odin-opencv"
import sim "procimg:simulation"
import rl "vendor:raylib"

HM_View :: struct {
    heat, distance: rl.Texture2D,
}

hm_view :: proc(nav, thermal, reconstructed: cv.Mat(f32)) -> (view: HM_View) {
    thermal_max, nearest: f32
    lowest := max(f32)
    for u, i in cv.pixels(thermal) {
        if nav.data[i] <= 0 do continue
        thermal_max = max(thermal_max, u)
        nearest = max(nearest, reconstructed.data[i])
        lowest = min(lowest, reconstructed.data[i])
    }
    heat_range := max(thermal_max, f32(1e-6))
    distance_range := max(nearest-lowest, f32(1e-6))
    heat_img := rl.GenImageColor(nav.cols, nav.rows, {10, 15, 24, 255})
    dist_img := rl.GenImageColor(nav.cols, nav.rows, {10, 15, 24, 255})
    defer rl.UnloadImage(heat_img)
    defer rl.UnloadImage(dist_img)
    heat_pixels := cast([^]rl.Color)heat_img.data
    dist_pixels := cast([^]rl.Color)dist_img.data
    for u, i in cv.pixels(thermal) {
        if nav.data[i] <= 0 do continue
        heat_pixels[i] = heat.heat_color(math.pow(clamp(u/heat_range, 0, 1), f32(0.45)))
        // The implementation stores an ascent potential. Negate and shift it
        // for the distance view, so approaching a goal means descending.
        d := clamp((nearest - reconstructed.data[i])/distance_range, 0, 1)
        bands := d*12
        band := bands - f32(int(bands))
        l := band < 0.12 ? f32(1.17) : 1
        dist_pixels[i] = {
            u8(min(255.0, (12+207*d)*l)),
            u8(min(255.0, (163+32*(1-d))*l)),
            u8(min(255.0, (224-157*d)*l)),
            255,
        }
    }
    view.heat = rl.LoadTextureFromImage(heat_img)
    view.distance = rl.LoadTextureFromImage(dist_img)
    rl.SetTextureFilter(view.heat, .POINT)
    rl.SetTextureFilter(view.distance, .POINT)
    return
}

hm_view_destroy :: proc(view: HM_View) {
    if view.heat.id != 0 do rl.UnloadTexture(view.heat)
    if view.distance.id != 0 do rl.UnloadTexture(view.distance)
}

record_hm_transition :: proc(rec: ^Recorder, scene: Scene, view: HM_View, goals: []int, frames: int) {
    side := f32(PIXELS-40)
    x, y := f32(20), (f32(HEIGHT)-side)/2
    for frame in 0..<frames {
        elapsed := f32(frame)/f32(max(1, frames-1))
        // Wipe between *actual* solver stages; no interpolation of values or
        // fictional Poisson iterates. Keep both endpoints on screen.
        split := clamp((elapsed-0.25)/0.48, 0, 1)
        rl.BeginTextureMode(rec.target)
        rl.ClearBackground({18,23,34,255})
        rl.DrawTexturePro(view.heat, {0,0,f32(GRID),f32(GRID)}, {x,y,side,side}, {}, 0, rl.WHITE)
        if split > 0 {
            rl.DrawTexturePro(view.distance, {0,0,split*f32(GRID),f32(GRID)}, {x,y,split*side,side}, {}, 0, rl.WHITE)
        }
        if split > 0 && split < 1 do rl.DrawLineEx({x+split*side,y}, {x+split*side,y+side}, 2, rl.RAYWHITE)
        for goal in goals {
            p := point(goal)
            rl.DrawCircleV({x+p[0]*side/f32(GRID), y+p[1]*side/f32(GRID)}, 4, {240,248,255,255})
        }
        title, footer: cstring
        if split == 0 {
            title = "1 | Potencial termico"
            footer = "Difusao a partir das metas"
        } else if split < 1 {
            title = "2 | Do potencial a distancia"
            footer = "Gradiente normalizado  ->  divergencia  ->  Poisson"
        } else {
            title = "3 | Campo geodesico aproximado"
            footer = "Isolinhas de distancia  |  azul: perto  |  dourado: longe"
        }
        rl.DrawText(title, 20, 21, 28, rl.WHITE)
        rl.DrawText(footer, 20, HEIGHT-39, 19, {150,199,228,255})
        rl.EndTextureMode()
        write_frame(rec, scene.output, false)
    }
}

draw_hm_distance :: proc(state: rawptr, _: sim.Visualization, camera: rl.Camera2D) {
    view := cast(^HM_View)state
    rl.DrawText("Heat Method | Campo geodesico", 20, 21, 28, rl.WHITE)
    rl.BeginMode2D(camera)
    rl.DrawTexture(view.distance, 0, 0, rl.WHITE)
    rl.EndMode2D()
}
