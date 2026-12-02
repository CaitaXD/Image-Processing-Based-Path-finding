"""Build and render the measured assignment demos with Raylib + FFmpeg."""
import argparse
import csv
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DST = HERE / "demos"
CASES = [
    ("01-wavefront-open", "wavefront", "open", 168, False),
    ("02-stencil-open", "heat-stencil", "open", 180, False),
    ("03-fft-open", "heat-fft", "open", 168, False),
    ("04-fft-u-trap", "heat-fft", "u-trap", 300, False),
    ("05-mg-cpu-u-trap", "heat-mg", "u-trap", 300, False),
    ("06-mg-cuda-u-trap", "heat-mg", "u-trap", 300, True),
    ("07-tropical-cuda-open", "tropical", "open", 168, True),
    ("08-mg-swamp", "heat-mg", "swamp", 168, False),
    ("09-heat-method-swamp", "heat-method", "swamp", 168, False),
    ("10-stencil-cuda-open", "heat-stencil", "open", 180, True),
    ("11-heat-mg-caverns", "heat-mg", "caverns", 300, False),
    ("12-heat-method-caverns", "heat-method", "caverns", 300, False),
]
LOADS = [("leve", 64), ("media", 256), ("pesada", 1024)]
HEADER = [
    "case", "mode", "map", "backend", "grid", "load", "samples", "median_ms", "p95_ms",
    "arrival_frame", "moves", "path_cost", "min_ease",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--grid", type=int, action="append", dest="grids")
    parser.add_argument("--case", action="append", dest="cases")
    args = parser.parse_args()
    DST.mkdir(exist_ok=True)
    grids = args.grids or [g for _, g in LOADS]
    case_filter = set(args.cases) if args.cases else None
    rows = []
    with tempfile.TemporaryDirectory(prefix="procimg-demo-") as tmp:
        executable = str(Path(tmp) / "capture")
        subprocess.run(
            ["./build.sh", "build", "demo", "-o:speed", f"-out:{executable}"],
            cwd=ROOT, check=True,
        )
        for load_name, grid in LOADS:
            if grid not in grids:
                continue
            for name, mode, preset, frames, cuda in CASES:
                case_name = f"{name}-g{grid}"
                if case_filter and name not in case_filter and case_name not in case_filter:
                    continue
                if cuda and args.cpu_only:
                    continue
                command = [executable, mode, preset, str(DST / case_name), str(frames), "--grid", str(grid)]
                if cuda:
                    command.append("--cuda")
                result = subprocess.run(command, cwd=ROOT, text=True, stdout=subprocess.PIPE)
                print(f"{case_name}: {result.stdout.strip()}", flush=True)
                result.check_returncode()
                record = next(line for line in result.stdout.splitlines() if line.startswith("RESULT,"))
                values = next(csv.reader([record]))[1:]
                rows.append([case_name, *values[:4], load_name, values[4], *values[5:]])
        subprocess.run([executable, "atlas", str(DST / "presets.png")], cwd=ROOT, check=True)
    csv_path = DST / "measurements.csv"
    merged = {}
    if csv_path.exists():
        with csv_path.open(newline="") as f:
            for r in csv.DictReader(f):
                merged[r["case"]] = [r.get(h, "") for h in HEADER]
    for row in rows:
        merged[row[0]] = row
    # preserve known case order, then append any unknown
    order = [f"{name}-g{g}" for _, g in LOADS for name, *_ in CASES]
    ordered = [merged[k] for k in order if k in merged]
    seen = set(order)
    ordered.extend(v for k, v in merged.items() if k not in seen)
    with csv_path.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(HEADER)
        writer.writerows(ordered)


if __name__ == "__main__":
    main()
