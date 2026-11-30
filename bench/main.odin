package main

import "core:fmt"
import "core:os"
import "core:strconv"
import sim "../simulation"
import sim_cuda "../simulation_cuda"

MOVEMENT :: #config(BENCH_MOVEMENT, "heat")

main :: proc() {
	cuda := false
	args := os.args[1:]
	units_str := ""
	frames_str := ""
	for i := 0; i < len(args); i += 1 {
		if args[i] == "--cuda" {
			cuda = true
			continue
		}
		if units_str == "" {
			units_str = args[i]
		} else if frames_str == "" {
			frames_str = args[i]
		}
	}
	if units_str == "" || frames_str == "" {
		fmt.eprintln("usage: bench [--cuda] <units> <frames>")
		os.exit(2)
	}

	units, units_ok := strconv.parse_int(units_str)
	frames, frames_ok := strconv.parse_int(frames_str)
	if !units_ok || !frames_ok {
		fmt.eprintln("units and frames must be integers")
		os.exit(2)
	}

	movement := sim.Movement.HEAT
	if MOVEMENT == "geodesic" {
		movement = .GEODESIC
	} else if MOVEMENT == "greedy" {
		movement = .GREEDY
	} else if MOVEMENT == "tropical" {
		movement = .TROPICAL
	}

	mass: f32
	if cuda {
		mass = sim_cuda.run_bench(sim_cuda.Movement(movement), units, frames)
	} else {
		mass = sim.run_bench(movement, units, frames)
	}
	fmt.println("mass", mass)
}
