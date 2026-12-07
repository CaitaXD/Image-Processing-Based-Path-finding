#!/usr/bin/env python3
"""Time three solvers on identical masked image equations and save their outputs."""

import argparse
import csv
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from PIL import Image
from scipy import fft, linalg, ndimage, sparse
from scipy.sparse.linalg import LinearOperator, cg


OUT = Path(__file__).resolve().parent / "demos" / "image_solver_bench"
GRIDS = (64, 256, 1024)
CROSS = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
TOL = 1e-5
LIMIT = 100_000


def scene(x, y):
    """Deterministic landscape, with gradients as well as hard features."""
    image = .73 - .36 * y + .035 * np.cos(22 * y - 6 * x)
    moon = (x - .73)**2 + (y - .26)**2 < .084**2
    image[moon] = .94
    for ridge, shade in [
        (.58 - .12 * np.abs(np.sin(5 * x - .3)) - .035 * np.cos(24 * x), .40),
        (.71 - .09 * np.abs(np.sin(5 * x + 1.3)) - .03 * np.cos(19 * x), .27),
        (.82 - .08 * np.sin(8 * x) - .02 * np.cos(26 * x), .15),
    ]:
        hill = y > ridge
        image[hill] = (shade + .16 * (y - ridge) + .012 * np.sin(70 * x + 55 * y))[hill]
    house = (x > .42) & (x < .57) & (y > .65) & (y < .80)
    roof = (y <= .65) & (y > .59 + .78 * np.abs(x - .495))
    image[house], image[roof] = .45, .12
    image[house & (x > .45) & (x < .49) & (y < .71)] = .94
    image[house & (x > .53) & (x < .55) & (y > .72)] = .19
    return image


@dataclass
class Problem:
    name: str
    before: np.ndarray
    fixed: np.ndarray
    free: np.ndarray
    forcing: np.ndarray
    shift: float = 0


def problems(grid):
    y, x = np.mgrid[:grid, :grid] / grid
    clean = scene(x, y)
    scratch = (x > .10) & (x < .90) & (abs(y - .48 - .12 * np.sin(8 * x)) < .020)
    scratch |= (y > .18) & (y < .82) & (abs(x - .49 - .07 * np.sin(17 * y)) < .014)
    damaged = np.where(scratch, 0, clean)
    yield Problem("inpainting", damaged, damaged, scratch, np.zeros_like(clean))

    region = ((x - .53)**2 / .39**2 + (y - .48)**2 / .36**2
              < 1 + .22 * np.sin(19 * x) * np.cos(13 * y))
    rng = np.random.default_rng(31)
    noisy = np.where(region, np.clip(clean + rng.normal(0, .14, clean.shape), 0, 1), clean)
    yield Problem("denoise", noisy, noisy, region, .19 * noisy, shift=.19)

    patch = ((x - .37)**2 + (y - .32)**2 < .073**2 * (1 + .23 * np.sin(48 * x + 8 * y)))
    r2 = ((x - .37) / .047)**2 + ((y - .32) / .038)**2
    source = .24 + .48 * np.exp(-2.1 * r2) + .035 * np.exp(-2.7 * r2) * np.sin(74 * x + 31 * y)
    pasted = np.where(patch, source, clean)
    forcing = 4 * source - ndimage.correlate(source, CROSS, mode="constant")
    yield Problem("poisson_blending", pasted, clean, patch, forcing)


class MaskedStencil:
    """One common masked 3×3 operator and Dirichlet RHS for all backends."""

    def __init__(self, problem):
        self.problem = problem
        self.y, self.x = np.nonzero(problem.free)
        self.ids = np.arange(len(self.y))
        indices = np.full(problem.free.shape, -1, dtype=np.int32)
        indices[problem.free] = self.ids
        self.neighbors = [
            indices[self.y + dy, self.x + dx] for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]
        ]
        self.diag = 4 + problem.shift
        self.border = ndimage.binary_dilation(problem.free, structure=CROSS) & ~problem.free
        known = np.where(problem.free, 0, problem.fixed)
        self.rhs = (problem.forcing + ndimage.correlate(known, CROSS, mode="constant"))[problem.free]
        self.norm = np.linalg.norm(self.rhs)

    def neighbors_sum(self, padded):
        # -1 points to the extra zero slot for fixed neighbors (moved to rhs).
        up, down, left, right = self.neighbors
        return padded[up] + padded[down] + padded[left] + padded[right]

    def residual(self, values):
        padded = np.append(values, 0.0)
        r = self.rhs - self.diag * values + self.neighbors_sum(padded)
        return np.linalg.norm(r) / self.norm

    def sparse_matrix(self):
        rows, cols = [self.ids], [self.ids]
        coeffs = [np.full(self.ids.size, self.diag)]
        for j in self.neighbors:
            valid = j >= 0
            rows.append(self.ids[valid])
            cols.append(j[valid])
            coeffs.append(np.full(np.count_nonzero(valid), -1.0))
        return sparse.csr_matrix(
            (np.concatenate(coeffs), (np.concatenate(rows), np.concatenate(cols))),
            shape=(self.ids.size, self.ids.size),
        )


class Jacobi:
    def __init__(self, system):
        self.system = system

    def solve(self):
        s = self.system
        padded = np.zeros(s.ids.size + 1)
        u = padded[:-1]
        for step in range(1, LIMIT + 1):
            u[:] = (s.rhs + s.neighbors_sum(padded)) / s.diag
            if step % 16 == 0 and s.residual(u) <= TOL:
                return u, step
        raise RuntimeError("Jacobi did not reach the target")


def solve_cg(apply, rhs, **kwargs):
    steps = 0

    def count(_):
        nonlocal steps
        steps += 1

    result, info = cg(apply, rhs, maxiter=LIMIT, callback=count, **kwargs)
    if info:
        raise RuntimeError(f"CG did not converge (info={info})")
    return result, steps


class FFTCapacitance:
    """Dirichlet capacitance C = E G Eᵀ, applied without forming C."""

    def __init__(self, system):
        self.system = system
        self.shape = system.problem.free.shape
        h, w = self.shape
        ky = 4 * np.sin(np.pi * np.arange(1, h + 1) / (2 * h))**2
        kx = 4 * np.sin(np.pi * np.arange(1, w + 1) / (2 * w))**2
        self.gain = 1 / (ky[:, None] + kx[None, :] + system.problem.shift)
        self.faces = np.flatnonzero(system.border)
        self.known = system.problem.fixed.ravel()[self.faces]

    def box(self, f):
        # Odd reflection at the outer box faces. Free pixels never touch them.
        coeffs = fft.dstn(f, type=2, norm="ortho", workers=1)
        coeffs *= self.gain
        return fft.idstn(coeffs, type=2, norm="ortho", workers=1)

    def scatter(self, values):
        f = np.zeros(self.shape)
        f.ravel()[self.faces] = values
        return f

    def uncorrected(self):
        p = self.system.problem
        return self.box(np.where(p.free, p.forcing, 0))

    def solve(self):
        s = self.system
        u0 = self.uncorrected()

        def apply(q):
            return self.box(self.scatter(q)).ravel()[self.faces]

        cap = LinearOperator((self.faces.size, self.faces.size), matvec=apply, dtype=u0.dtype)
        # The coupling to the unknowns has norm at most 4. Use the same final
        # image-domain tolerance as the other solvers, not the face CG norm.
        q, steps = solve_cg(cap, self.known - u0.ravel()[self.faces],
                            rtol=0, atol=TOL * s.norm / 5)
        u0 += self.box(self.scatter(q))
        return u0[s.problem.free], steps


class Multigrid:
    """Smoothed geometric aggregation with Galerkin operators and a symmetric V-cycle."""

    def __init__(self, system):
        self.system = system
        self.matrix, self.levels, self.coarse = multigrid_hierarchy(system)
        self.preconditioner = LinearOperator(self.matrix.shape, matvec=lambda b: self.cycle(0, b),
                                             dtype=self.matrix.dtype)

    def cycle(self, level, b):
        if level == len(self.levels):
            return linalg.cho_solve(self.coarse, b, check_finite=False)
        a, omega_d, p, r = self.levels[level]
        x = omega_d * b
        x += omega_d * (b - a @ x)
        x += p @ self.cycle(level + 1, r @ (b - a @ x))
        for _ in range(2):
            x += omega_d * (b - a @ x)
        return x

    def solve(self):
        return solve_cg(self.matrix, self.system.rhs, M=self.preconditioner, rtol=TOL)


def multigrid_hierarchy(system):
    a = matrix = system.sparse_matrix()
    coords = np.column_stack([system.y, system.x])
    levels = []
    while a.shape[0] > 48:
        coords, aggregate = np.unique(coords // 2, axis=0, return_inverse=True)
        p0 = sparse.csr_matrix((np.ones(a.shape[0]), (np.arange(a.shape[0]), aggregate)),
                               shape=(a.shape[0], len(coords)))
        omega_d = (2 / 3) / a.diagonal()
        p = (p0 - (a @ p0).multiply(omega_d[:, None])).tocsr()
        r = p.T.tocsr()
        levels.append((a, omega_d, p, r))
        a = (r @ a @ p).tocsr()
    return matrix, levels, linalg.cho_factor(a.toarray())


METHODS = [
    ("kernel", Jacobi),
    ("fft_cap", FFTCapacitance),
    ("multigrid", Multigrid),
]


@dataclass
class Backend:
    label: str
    methods: list[tuple[str, Callable]]
    sync: Callable[[], None]
    to_host: Callable[..., np.ndarray]


def save_png(data, path):
    pixels = np.rint(255 * np.clip(data, 0.0, 1.0)).astype(np.uint8)
    Image.fromarray(pixels).save(path)


def benchmark(grid, problem, samples, warmups, output, visual_grid, backends):
    s = MaskedStencil(problem)
    measured = {}
    outputs = {}
    for backend in backends:
        for name, prepare in backend.methods:
            key = backend.label, name
            times = []
            worst_residual = 0.0
            for trial in range(warmups + samples):
                start = perf_counter()
                solver = prepare(s)
                backend.sync()
                ready = perf_counter()
                device_values, steps = solver.solve()
                backend.sync()
                elapsed = perf_counter()
                values = backend.to_host(device_values)
                residual = s.residual(values)
                if not np.isfinite(residual) or residual > TOL:
                    raise ValueError(f"{problem.name}/{grid}/{key}: residual {residual:.3g} > {TOL}")
                worst_residual = max(worst_residual, residual)
                if trial >= warmups:
                    times.append(tuple(1000 * t for t in (ready - start, elapsed - ready, elapsed - start)))
            measured[key] = (*map(median, zip(*times)), steps, worst_residual)
            outputs[key] = values
            print(f"{grid:4} {problem.name:16} {backend.label:4} {name:10} "
                  f"{measured[key][2]:10.3f} ms (total)", flush=True)
    worst = max(np.max(np.abs(outputs[a] - outputs[b]))
                for a in outputs for b in outputs if a != b)
    if worst > 1 / 255:
        raise ValueError(f"{problem.name}/{grid}: solver outputs disagree by {worst:.3g}")
    box_residual = s.residual(FFTCapacitance(s).uncorrected()[problem.free])
    if grid == visual_grid:
        save_png(problem.before, output / f"{problem.name}-before.png")
        for (backend, name), values in outputs.items():
            image = problem.fixed.copy()
            image[problem.free] = values
            suffix = "" if backend == "CPU" else f"-{backend.lower()}"
            save_png(image, output / f"{problem.name}-{name}{suffix}.png")
    return [
        dict(problem=problem.name, grid=grid, backend=backend, method=name, samples=samples,
             warmups=warmups, unknowns=s.ids.size, boundary=np.count_nonzero(s.border),
             setup_ms=f"{setup:.6f}", solve_ms=f"{solve:.6f}", total_ms=f"{total:.6f}",
             steps=steps, target=TOL, residual=f"{residual:.8g}",
             max_pairwise_error=f"{worst:.8g}", fft_only_residual=f"{box_residual:.8g}")
        for (backend, name), (setup, solve, total, steps, residual) in measured.items()
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grids", type=int, nargs="+", default=GRIDS)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--backends", choices=("cpu", "cuda"), nargs="+", default=("cpu",))
    parser.add_argument("--visual-grid", type=int, default=256)
    parser.add_argument("--out", type=Path, help="output directory; one-backend runs default to a separate directory")
    args = parser.parse_args()
    if min(args.grids) < 32 or args.samples < 1 or args.warmups < 0:
        parser.error("use grids ≥ 32, samples ≥ 1, and warmups ≥ 0")
    backend_names = list(dict.fromkeys(args.backends))
    if args.out is None:
        args.out = OUT if len(backend_names) == 2 else OUT.with_name(f"{OUT.name}_{backend_names[0]}")
    backends = []
    cuda_environment = None
    for name in backend_names:
        if name == "cpu":
            backends.append(Backend("CPU", METHODS, lambda: None, lambda values: values))
        else:
            import image_solvers_cuda as gpu
            backends.append(Backend("CUDA", gpu.METHODS, gpu.synchronize, gpu.to_host))
            cuda_environment = gpu.environment()
            print(f"CUDA: {cuda_environment}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for grid in args.grids:
        for problem in problems(grid):
            rows.extend(benchmark(grid, problem, args.samples, args.warmups,
                                  args.out, args.visual_grid, backends))
    with (args.out / "timings.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if cuda_environment is not None:
        (args.out / "cuda_environment.json").write_text(json.dumps(cuda_environment, indent=2) + "\n")


if __name__ == "__main__":
    main()
