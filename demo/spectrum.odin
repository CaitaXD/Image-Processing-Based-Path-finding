package main

import "core:fmt"
import "core:math"
import gpu "procimg:cuda/simulation"
import gpu_heat "procimg:fields/cuda/heat"
import "procimg:fields/heat"
import cv "procimg:odin-opencv"
import cuda "procimg:odin-opencv/cuda"
import sim "procimg:simulation"
import rl "vendor:raylib"

spectral_demo :: proc(scene: Scene) -> bool {
    return scene.movement == .HEAT_FFT || scene.movement == .HEAT_FFT_CAP
}

dct_walk_label :: proc(scene: Scene) -> cstring {
    if scene.movement != .HEAT_FFT do return ""
    return fmt.ctprintf("DCT pura  |  %s  |  O campo ignora as paredes", scene.map_name)
}

record_dct_cpu :: proc(rec: ^Recorder, scene: Scene, s: ^sim.Simulation, frames: int) {
    source := make([]f32, GRID*GRID, context.temp_allocator)
    box_field := make([]f32, GRID*GRID, context.temp_allocator)
    gain, corrected: []f32
    if scene.movement == .HEAT_FFT_CAP {
        corrected = make([]f32, GRID*GRID, context.temp_allocator)
        heat.fft_cap_solve(&s.fft_cap_heat, &s.goal,
            source_spectrum = source, box_spectrum = box_field, corrected_spectrum = corrected)
        gain = cv.pixels(s.fft_cap_heat.inverse_symbol)
    } else {
        heat.fft_potential_solve(&s.fft_heat, &s.goal, source, box_field)
        gain = cv.pixels(s.fft_heat.inverse_symbol)
    }
    record_dct(rec, scene, source, gain, box_field, corrected, frames)
}

record_dct_cuda :: proc(rec: ^Recorder, scene: Scene, s: ^gpu.Simulation, frames: int) {
    source, gain, box_field, corrected: cv.Mat(f32)
    cv.realloc(&source, GRID, GRID)
    cv.realloc(&gain, GRID, GRID)
    cv.realloc(&box_field, GRID, GRID)
    defer cv.mat_destroy(&source)
    defer cv.mat_destroy(&gain)
    defer cv.mat_destroy(&box_field)
    if scene.movement == .HEAT_FFT_CAP {
        cv.realloc(&corrected, GRID, GRID)
        defer cv.mat_destroy(&corrected)
        gpu_heat.fft_cap_solve(&s.cap_heat, s.goal, source_spectrum = &source,
                              box_spectrum = &box_field, corrected_spectrum = &corrected)
        cuda.gpu_mat_download(s.cap_heat.box.inverse_symbol, &gain)
        record_dct(rec, scene, cv.pixels(source), cv.pixels(gain), cv.pixels(box_field), cv.pixels(corrected), frames)
    } else {
        gpu_heat.fft_potential_solve(&s.fft_heat, s.goal, &source, &box_field)
        cuda.gpu_mat_download(s.fft_heat.inverse_symbol, &gain)
        record_dct(rec, scene, cv.pixels(source), cv.pixels(gain), cv.pixels(box_field), nil, frames)
    }
}

record_dct :: proc(rec: ^Recorder, scene: Scene, source, gain, box_field, corrected: []f32, frames: int) {
    source_tex := spectrum_texture(source, spectrum_peak(source))
    defer rl.UnloadTexture(source_tex)
    gain_tex := spectrum_texture(gain, spectrum_peak(gain), 8)
    defer rl.UnloadTexture(gain_tex)
    // The two solution spectra share their scale, so the wall correction is comparable.
    solved_peak := max(spectrum_peak(box_field), spectrum_peak(corrected))
    solved_tex := spectrum_texture(box_field, solved_peak, 8)
    defer rl.UnloadTexture(solved_tex)
    corrected_tex: rl.Texture2D
    if corrected != nil do corrected_tex = spectrum_texture(corrected, solved_peak, 8)
    defer if corrected_tex.id != 0 do rl.UnloadTexture(corrected_tex)

    source_frames := min(8, frames/5)
    correction_frames := corrected != nil ? min(14, frames/4) : 0
    multiply_frames := frames - source_frames - correction_frames
    for frame in 0..<frames {
        progress := f32(frame+1)/f32(frames)
        if frame < source_frames {
            label: cstring = corrected == nil ? "DCT pura: transformar as 3 metas" : "DCT-II: transformar as 3 metas"
            draw_spectrum(rec, source_tex, label,
                          "g_hat = DCT-II(g)", 0, correction_frames > 0 ? 3 : 2, progress)
        } else if frame < source_frames + multiply_frames {
            draw_dct_multiply(rec, {source_tex, gain_tex, solved_tex}, source, gain, box_field,
                              frame-source_frames, multiply_frames, progress, corrected == nil)
        } else {
            draw_spectrum(rec, corrected_tex, "Capacitancia: corrigir as paredes internas",
                          "u_hat = u0_hat + correcao_hat", 2, 3, progress)
        }
        // Keep the actual multiplication visible on the embedded poster.
        write_frame(rec, scene.output, frame == source_frames + multiply_frames - 1)
    }
}

// In the zoom as well as the full view, show the output only after its bin
// has been reached by the scan. This is a replay of independent products,
// not a convergence or diffusion process in frequency space.
draw_processed_bins :: proc(tex: rl.Texture2D, src, dst: rl.Rectangle, count: int) {
    ky, kx := count/GRID, count%GRID
    rows := clamp(f32(ky) - src.y, 0, src.height)
    sy, sx := dst.height/src.height, dst.width/src.width
    if rows > 0 {
        rl.DrawTexturePro(tex, {src.x, src.y, src.width, rows},
                          {dst.x, dst.y, dst.width, rows*sy}, {}, 0, rl.WHITE)
    }
    cols := clamp(f32(kx) - src.x, 0, src.width)
    if rows < src.height && f32(ky) >= src.y && cols > 0 {
        rl.DrawTexturePro(tex, {src.x, f32(ky), cols, 1},
                          {dst.x, dst.y + rows*sy, cols*sx, sy}, {}, 0, rl.WHITE)
    }
}

draw_dct_multiply :: proc(rec: ^Recorder, textures: [3]rl.Texture2D, source, gain, product: []f32,
    step, steps: int, progress: f32, pure: bool,
) {
    bg := rl.Color{18, 23, 34, 255}
    panel := rl.Color{25, 36, 55, 255}
    soft := rl.Color{155, 180, 208, 255}
    teal := rl.Color{97, 230, 215, 255}
    gold := rl.Color{255, 211, 100, 255}
    n := GRID*GRID
    count := (step+1)*n/steps
    // Hold the worked example for a few frames while every bin is revealed.
    group := (step/6)*6
    start, end := group*n/steps, (group+1)*n/steps
    k := start + (group*97)%max(1, end-start)
    kx, ky := k%GRID, k/GRID
    zoom :: 8
    zx, zy := clamp(kx-zoom/2, 0, GRID-zoom), clamp(ky-zoom/2, 0, GRID-zoom)
    labels := [3]cstring{"DCT das metas", "Ganho por modo", "Produto"}
    symbols := [3]cstring{"g_hat[k]", "1 / lambda[k]", "u_hat[k]"}
    // FFTW's inverse normalization was folded into the stored gain. Undo
    // it on gain/product so the displayed values use g_hat/lambda.
    norm := f32(4*n)
    values := [3]f32{source[k], gain[k]*norm, product[k]*norm}
    rl.BeginTextureMode(rec.target)
    rl.ClearBackground(bg)
    rl.DrawText("FREQUENCIA: MULTIPLICACAO PONTO A PONTO", 24, 22, 27, rl.WHITE)
    subtitle: cstring = pure ? "DCT pura: cada modo recebe o ganho da caixa livre." :
                               "Cada modo recebe seu ganho antes da correcao."
    rl.DrawText(subtitle, 25, 66, 20, teal)
    rl.DrawLine(24, 104, PIXELS-24, 104, soft)
    for tex, j in textures {
        x := i32(24 + j*230)
        rl.DrawText(labels[j], x, 127, 20, rl.WHITE)
        rl.DrawText(symbols[j], x, 153, 16, soft)
        full := rl.Rectangle{f32(x), 179, 210, 210}
        inset := rl.Rectangle{f32(x)+21, 466, 168, 168}
        full_src := rl.Rectangle{0, 0, f32(GRID), f32(GRID)}
        zoom_src := rl.Rectangle{f32(zx), f32(zy), zoom, zoom}
        rl.DrawRectangleRec(full, panel)
        rl.DrawRectangleRec(inset, panel)
        limit := j == 2 ? count : n
        draw_processed_bins(tex, full_src, full, limit)
        draw_processed_bins(tex, zoom_src, inset, limit)
        // Mark the same frequency coordinate in all three views.
        px, py := full.x + full.width*f32(kx)/f32(GRID), full.y + full.height*f32(ky)/f32(GRID)
        rl.DrawRectangleLinesEx({max(full.x, px-3), max(full.y, py-3), 7, 7}, 1, gold)
        rl.DrawRectangleLinesEx({inset.x+21*f32(kx-zx), inset.y+21*f32(ky-zy), 21, 21}, 2, gold)
        rl.DrawRectangle(x, 656, 210, 46, panel)
        value := fmt.ctprintf("%.4g", values[j])
        value_width := rl.MeasureText(value, 23)
        rl.DrawText(value, x + (210-value_width)/2, 668, 23, j == 2 ? teal : rl.WHITE)
    }
    rl.DrawText(rl.TextFormat("Modo destacado:  kx = %d, ky = %d", kx, ky), 24, 419, 21, gold)
    rl.DrawText("x", 238, 668, 23, gold)
    rl.DrawText("=", 468, 668, 23, gold)
    rl.DrawText(rl.TextFormat("%d / %d modos multiplicados  |  cor = sinal, brilho = modulo (log)", count, n),
                24, 730, 17, soft)
    rl.DrawRectangle(24, 774, PIXELS-48, 4, panel)
    rl.DrawRectangle(24, 774, i32(f32(PIXELS-48)*progress), 4, teal)
    rl.EndTextureMode()
}

spectrum_peak :: proc(values: []f32) -> f32 {
    peak: f32
    for v in values do peak = max(peak, abs(v))
    return peak
}

spectrum_texture :: proc(values: []f32, peak: f32, decades: f32 = 5) -> rl.Texture2D {
    image := rl.GenImageColor(i32(GRID), i32(GRID), {14, 20, 33, 255})
    defer rl.UnloadImage(image)
    pixels := cast([^]rl.Color)image.data
    for v, i in values {
        if v == 0 || peak == 0 do continue
        t := clamp(1 + math.log10(abs(v)/peak)/decades, 0, 1)
        pixels[i] = v > 0 ? {u8(14+241*t), u8(20+144*t), u8(33+53*t), 255} :
                            {u8(14+56*t), u8(20+161*t), u8(33+222*t), 255}
    }
    texture := rl.LoadTextureFromImage(image)
    rl.SetTextureFilter(texture, .POINT)
    return texture
}

draw_spectrum :: proc(rec: ^Recorder, tex: rl.Texture2D, label, equation: cstring,
    stage, stages: int, progress: f32,
) {
    bg := rl.Color{18, 23, 34, 255}
    panel := rl.Color{25, 36, 55, 255}
    soft := rl.Color{155, 180, 208, 255}
    teal := rl.Color{97, 230, 215, 255}
    rl.BeginTextureMode(rec.target)
    rl.ClearBackground(bg)
    rl.DrawText("DOMINIO DA FREQUENCIA", 24, 22, 34, rl.WHITE)
    rl.DrawText(rl.TextFormat("%d/%d  |  %s", stage+1, stages, label), 25, 72, 23, teal)
    rl.DrawLine(24, 116, PIXELS-24, 116, soft)

    rl.DrawText("MODOS DE COSSENO", 25, 139, 18, soft)
    rl.DrawTexturePro(tex, {0, 0, f32(GRID), f32(GRID)}, {25, 167, 476, 476}, {}, 0, rl.WHITE)
    rl.DrawText("kx: frequencia horizontal", 25, 652, 16, soft)
    rl.DrawText("ky: vertical", 391, 652, 16, soft)

    zoom := min(GRID, 16)
    rl.DrawText("MODOS BAIXOS", 524, 139, 18, soft)
    rl.DrawTexturePro(tex, {0, 0, f32(zoom), f32(zoom)}, {524, 167, 170, 170}, {}, 0, rl.WHITE)
    rl.DrawText(rl.TextFormat("kx, ky = 0 ... %d", zoom-1), 524, 351, 16, soft)
    rl.DrawText("Laranja: positivo", 524, 403, 16, {255, 164, 86, 255})
    rl.DrawText("Azul: negativo", 524, 428, 16, {70, 181, 255, 255})
    rl.DrawText("Brilho = modulo", 524, 478, 16, soft)
    rl.DrawText("(escala log)", 524, 502, 16, soft)
    rl.DrawText("DC no canto", 524, 554, 16, soft)
    rl.DrawText("superior esquerdo", 524, 578, 16, soft)

    rl.DrawRectangle(24, 695, PIXELS-48, 55, panel)
    rl.DrawText(equation, 37, 711, 23, rl.WHITE)
    rl.DrawRectangle(24, 774, PIXELS-48, 4, panel)
    rl.DrawRectangle(24, 774, i32(f32(PIXELS-48)*progress), 4, teal)
    rl.EndTextureMode()
}

// Choose nearby starting cells in different ascent basins. Units then follow the
// unchanged movement rule, and goals/obstacles stay exactly where they were.
spectral_starts :: proc(navmap, field: cv.Mat(f32), preferred, goals: [3]int, frames: int) -> (starts: [3]int) {
    starts = preferred
    limit := min(frames-1, 90)
    if limit < 1 do return
    min_walk := max(1, min(limit/2, 22))
    lengths := [3]int{}
    scores := [3]int{max(int), max(int), max(int)}
    for cost, i in cv.pixels(navmap) {
        if cost <= 0 do continue
        dest := i
        for steps in 0..=limit {
            settled := false
            for g, j in goals {
                if dest != g do continue
                if steps > 0 {
                    dx, dy := i%GRID-preferred[j]%GRID, i/GRID-preferred[j]/GRID
                    score := dx*dx + dy*dy
                    length := min(steps, min_walk)
                    if length > lengths[j] || (length == lengths[j] && score < scores[j]) {
                        starts[j], scores[j], lengths[j] = i, score, length
                    }
                }
                settled = true
                break
            }
            if settled do break
            next := follow(navmap, field, dest, false)
            if next == dest do break
            dest = next
        }
    }
    return
}
