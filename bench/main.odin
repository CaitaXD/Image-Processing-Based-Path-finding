package main

import "core:fmt"
import "core:os"
import "core:strconv"
import sim "procimg:simulation"
import sim_cuda "procimg:cuda/simulation"

MOVEMENT :: #config(BENCH_MOVEMENT, "heat")

main :: proc() {
	cuda := false
	args := os.args[1:]
	units_str := ""
	frames_str := ""
	warmup_str := ""
	for i := 0; i < len(args); i += 1 {
		if args[i] == "--cuda" {
			cuda = true
			continue
		}
		if units_str == "" {
			units_str = args[i]
		} else if frames_str == "" {
			frames_str = args[i]
		} else if warmup_str == "" {
			warmup_str = args[i]
		}
	}

	if units_str == "" || frames_str == "" {
		fmt.eprintln("usage: bench [--cuda] <units> <frames> [warmup]")
		os.exit(2)
	}

	units, units_ok := strconv.parse_int(units_str)
	frames, frames_ok := strconv.parse_int(frames_str)
	warmup := 5
	warmup_ok := true
	if warmup_str != "" {
		warmup, warmup_ok = strconv.parse_int(warmup_str)
	}
	if !units_ok || !frames_ok || !warmup_ok {
		fmt.eprintln("units, frames, and warmup must be integers")
		os.exit(2)
	}

	movement := sim.Movement.HEAT
	if MOVEMENT == "wavefront" || MOVEMENT == "bfs" || MOVEMENT == "tropical" {
		movement = .WAVEFRONT
	} else if MOVEMENT == "greedy" {
		movement = .GREEDY
		}

	if cuda {
		result := sim_cuda.run_bench(sim_cuda.Movement(movement), units, frames, warmup)
		frame_ms := f64(0)
		if result.frame_count > 0 do frame_ms = result.frame_seconds * 1000 / f64(result.frame_count)
		fmt.printf("setup_s %.9f frame_ms %.9f frames %d mass %.9f\n",
		           result.setup_seconds, frame_ms, result.frame_count, result.mass)
		if result.profile.total_ms > 0 {
			fmt.printf("profile_ms goal %.6f setup %.6f cg %.6f final %.6f nav %.6f route %.6f total %.6f cg_iterations %d cg_converged %d\n",
			           result.profile.goal_ms, result.profile.setup_ms, result.profile.cg_ms,
			           result.profile.final_ms, result.profile.nav_ms, result.profile.route_ms,
			           result.profile.total_ms, result.profile.cg_iterations, result.profile.cg_converged)
		}
	} else {
		result := sim.run_bench(movement, units, frames, warmup)
		frame_ms := f64(0)
		if result.frame_count > 0 do frame_ms = result.frame_seconds * 1000 / f64(result.frame_count)
		fmt.printf("setup_s %.9f frame_ms %.9f frames %d mass %.9f\n",
		           result.setup_seconds, frame_ms, result.frame_count, result.mass)
	}
}
