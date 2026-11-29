package main

import "core:fmt"
import "core:os"
import "core:strconv"
import sim "../simulation"

MOVEMENT :: #config(BENCH_MOVEMENT, "heat")

main :: proc() {
	if len(os.args) != 3 {
		fmt.eprintln("usage: bench <units> <frames>")
		os.exit(2)
	}

	units, units_ok := strconv.parse_int(os.args[1])
	frames, frames_ok := strconv.parse_int(os.args[2])
	if !units_ok || !frames_ok {
		fmt.eprintln("units and frames must be integers")
		os.exit(2)
	}

	movement := sim.Movement.HEAT
	if MOVEMENT == "geodesic" {
		movement = .GEODESIC
	} else if MOVEMENT == "greedy" {
		movement = .GREEDY
	}

	mass := sim.run_bench(movement, units, frames)
	fmt.println("mass", mass)
}
