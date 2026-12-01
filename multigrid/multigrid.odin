package multigrid

import "base:intrinsics"

IS_STRUCT :: intrinsics.type_is_struct

Multigrid :: struct($Cycle, $Level, $Config: typeid) where IS_STRUCT(ICycle(Cycle, Level, Config)) {
    levels: [dynamic]Level,
    config: Config,
}

vcycle :: proc(m: ^$M/Multigrid) {
    assert(len(m.levels) > 0)
    vcycle_level(m, 0)
}

@(private)
vcycle_level :: proc(m: ^$M/Multigrid, index: int) {
    Cycle :: M.Cycle

    fine := &m.levels[index]
    if index == len(m.levels) - 1 {
        Cycle.coarse_solve(fine, m.config)
        return
    }

    coarse := &m.levels[index + 1]
    Cycle.smooth_before(fine, m.config)
    Cycle.residual(fine, m.config)
    Cycle.restrict(fine, coarse, m.config)
    Cycle.zero(coarse, m.config)
    vcycle_level(m, index + 1)
    Cycle.prolong_add(fine, coarse, m.config)
    Cycle.smooth_after(fine, m.config)
}

ICycle :: struct($Cycle, $Level, $Config: typeid) where intrinsics.type_is_specialized_polymorphic_record(Cycle),
    type_of(Cycle.smooth_before) == (proc(^Level, Config)),
    type_of(Cycle.smooth_after)  == (proc(^Level, Config)),
    type_of(Cycle.residual)      == (proc(^Level, Config)),
    type_of(Cycle.restrict)      == (proc(^Level, ^Level, Config)),
    type_of(Cycle.zero)          == (proc(^Level, Config)),
    type_of(Cycle.prolong_add)   == (proc(^Level, ^Level, Config)),
    type_of(Cycle.coarse_solve)  == (proc(^Level, Config))
{}
