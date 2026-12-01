package multigrid

Level :: struct { w, h: int }

Multigrid :: struct {
    levels: [dynamic]Level,
}

init :: proc(mg: ^Multigrid, w, h, coarsest: int, allocator := context.allocator) {
    assert(w > 0 && h > 0 && coarsest > 0)
    if mg.levels.allocator.procedure == nil do mg.levels.allocator = allocator
    count := 0
    cw, ch := w, h
    for {
        if count >= len(mg.levels) {
            append(&mg.levels, Level{})
        }
        mg.levels[count].w = cw
        mg.levels[count].h = ch
        count += 1
        if cw <= coarsest && ch <= coarsest {
            break
        }
        cw = (cw + 1) / 2
        ch = (ch + 1) / 2
    }
    resize(&mg.levels, count)
}

destroy :: proc(mg: ^Multigrid) {
    if mg.levels != nil do delete(mg.levels)
    mg.levels = {}
}
