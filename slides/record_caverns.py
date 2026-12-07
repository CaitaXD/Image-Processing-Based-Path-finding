"""Record units moving on the caverns map, one video per movement method."""
import argparse
import csv
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DST = HERE / "demos"
GRID = 256
FRAMES = 192  # 3s formando campo + 5s movendo unidades (24 FPS)
METHODS = [
    ("01-wavefront", "wavefront", False),
    ("02-wavefront-ponderado", "wavefront-ponderado", False),
    ("03-heat-blur", "heat-blur", False),
    ("04-heat-fft", "heat-fft", False),
    ("05-heat-fft-cap", "heat-fft-cap", False),
    ("06-heat-pde", "heat-pde", False),
    ("07-heat-pde-mg", "heat-pde-mg", False),
    ("08-heat-method", "heat-method", False),
    ("10-wavefront-cuda", "wavefront", True),
    ("11-heat-blur-cuda", "heat-blur", True),
    ("12-heat-pde-mg-cuda", "heat-pde-mg", True),
]
HEADER = [
    "case", "mode", "map", "backend", "grid", "load", "samples", "median_ms", "p95_ms",
    "arrival_frame", "moves", "path_cost", "min_ease",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--grid", type=int, default=GRID)
    parser.add_argument("--frames", type=int, default=FRAMES)
    args = parser.parse_args()
    DST.mkdir(exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory(prefix="procimg-caverns-") as tmp:
        executable = str(Path(tmp) / "capture")
        subprocess.run(
            ["./build.sh", "build", "demo", "-o:speed", f"-out:{executable}"],
            cwd=ROOT, check=True,
        )
        for name, mode, cuda in METHODS:
            if cuda and args.cpu_only:
                continue
            case_name = f"caverns-{name}-g{args.grid}"
            command = [executable, mode, "caverns", str(DST / case_name), str(args.frames), "--grid", str(args.grid)]
            if cuda:
                command.append("--cuda")
            result = subprocess.run(command, cwd=ROOT, text=True, stdout=subprocess.PIPE)
            print(f"{case_name}: {result.stdout.strip()}", flush=True)
            result.check_returncode()
            record = next(line for line in result.stdout.splitlines() if line.startswith("RESULT,"))
            values = next(csv.reader([record]))[1:]
            rows.append([case_name, *values[:4], "media", values[4], *values[5:]])
    csv_path = DST / "caverns_measurements.csv"
    with csv_path.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(HEADER)
        writer.writerows(rows)


if __name__ == "__main__":
    main()
