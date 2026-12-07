"""Regenerate the deck's three-resolution tables (source cuda_env.sh first).

Capacitance has its own benchmark, compare_capacitance.odin.
"""

import csv
from pathlib import Path
from shutil import copyfile
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MEDIA = HERE / "demos"
GRIDS = (64, 256, 1024)
SUITES = (
    ("pcg", "pcg_comparison.csv"),
    ("fields", "field_scaling.csv"),
    ("cost", "weighted_navigation.csv"),
)


def main():
    preferred_tmp = Path("/tmp/opencode")
    with TemporaryDirectory(prefix="procimg-measure-", dir=preferred_tmp if preferred_tmp.is_dir() else None) as path:
        work = Path(path)
        blur_steps = {}
        for suite, output in SUITES:
            exe = work / suite
            subprocess.run(
                ["./build.sh", "build", f"slides/compare_{suite}.odin", "-file", "-o:speed", f"-out:{exe}"],
                cwd=ROOT, check=True,
            )
            rows = []
            for grid in GRIDS:
                print(f"{suite} · {grid}×{grid}", flush=True)
                args = [str(work), str(grid)] if suite == "pcg" else [str(grid)]
                if suite == "fields":
                    args.append(blur_steps[grid])
                result = subprocess.check_output([str(exe), *args], cwd=ROOT, text=True)
                current = list(csv.DictReader(result.splitlines()))
                if suite == "pcg":
                    blur_steps[grid] = next(r["steps"] for r in current if r["method"] == "heat-blur")
                rows.extend(current)
            with (work / output).open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        for _, output in SUITES:
            copyfile(work / output, MEDIA / output)
        for asset in ("pcg-compare-blur.png", "pcg-compare-diagonal.png"):
            copyfile(work / asset, MEDIA / asset)


if __name__ == "__main__":
    main()
