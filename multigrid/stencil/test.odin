package multigrid_stencil

import "core:testing"
import "procimg:multigrid"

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