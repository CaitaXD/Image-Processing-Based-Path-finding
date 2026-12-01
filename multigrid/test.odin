package multigrid

import "core:testing"

@(test)
init_depth :: proc(t: ^testing.T) {
    mg: Multigrid = {}
    defer destroy(&mg)
    init(&mg, 9, 5, 4)
    testing.expect(t, len(mg.levels) == 3 && mg.levels[2].w == 3 && mg.levels[2].h == 2)
}