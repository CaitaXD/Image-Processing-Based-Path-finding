"""CUDA solvers for the same masked image systems as the CPU benchmark."""

import cupy as cp
import numpy as np
from scipy.linalg import cho_solve
from cupyx.scipy import fft, sparse
from cupyx.scipy.sparse.linalg import LinearOperator, cg

from benchmark_image_solvers import LIMIT, TOL, multigrid_hierarchy


def synchronize():
    cp.cuda.get_current_stream().synchronize()


def to_host(values):
    return cp.asnumpy(values)


def environment():
    def version(code):
        return f"{code // 1000}.{code % 1000 // 10}"

    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    return {
        "device": props["name"].decode(),
        "cupy": cp.__version__,
        "runtime": version(cp.cuda.runtime.runtimeGetVersion()),
        "driver_api": version(cp.cuda.runtime.driverGetVersion()),
        "cufft": version(cp.cuda.cufft.getVersion()),
    }


_jacobi_step = cp.RawKernel(r"""
extern "C" __global__
void jacobi(const double *x, const double *rhs, const int *nbr,
            double *out, int n, double inv_diag) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double neighbors = x[nbr[i]] + x[nbr[n+i]] + x[nbr[2*n+i]] + x[nbr[3*n+i]];
    out[i] = (rhs[i] + neighbors) * inv_diag;
}
""", "jacobi")


class Jacobi:
    """One GPU thread per unknown pixel, with the same 3×3 Jacobi update."""

    def __init__(self, system):
        self.n = system.rhs.size
        self.rhs = cp.asarray(system.rhs)
        neighbors = np.stack(system.neighbors)
        neighbors[neighbors == -1] = self.n
        self.nbr = cp.asarray(neighbors)
        self.diag = system.diag
        self.norm = system.norm
        self.x = cp.zeros(self.n + 1)
        self.next_x = cp.zeros_like(self.x)

    def solve(self):
        x, next_x = self.x, self.next_x
        n, diag = self.n, self.diag
        up, down, left, right = self.nbr
        blocks, args = ((n + 127) // 128,), (np.int32(n), np.float64(1 / diag))
        threshold = TOL * self.norm
        for step in range(1, LIMIT + 1):
            _jacobi_step(blocks, (128,), (x, self.rhs, self.nbr, next_x, *args))
            x, next_x = next_x, x
            if step % 16 == 0:
                r = self.rhs - diag * x[:-1] + (x[up] + x[down] + x[left] + x[right])
                if float(cp.linalg.norm(r)) <= threshold:
                    return x[:-1], step
        raise RuntimeError("CUDA Jacobi did not reach the target")


def solve_cg(apply, rhs, **kwargs):
    steps = 0

    def count(_):
        nonlocal steps
        steps += 1

    u, info = cg(apply, rhs, maxiter=LIMIT, callback=count, **kwargs)
    if info:
        raise RuntimeError(f"CUDA CG did not converge (info={info})")
    return u, steps


class FFTCapacitance:
    """DST-II box solver on cuFFT with a matrix-free correction on mask boundaries."""

    def __init__(self, system):
        p = system.problem
        self.shape = p.free.shape
        h, w = self.shape
        ky = 4 * cp.sin(cp.pi * cp.arange(1, h + 1, dtype=cp.float64) / (2 * h))**2
        kx = 4 * cp.sin(cp.pi * cp.arange(1, w + 1, dtype=cp.float64) / (2 * w))**2
        self.gain = 1 / (ky[:, None] + kx[None, :] + p.shift)
        indices = np.flatnonzero(system.border)
        self.faces = cp.asarray(indices)
        self.free = cp.asarray(np.flatnonzero(p.free))
        self.known = cp.asarray(p.fixed.ravel()[indices])
        self.forcing = cp.asarray(np.where(p.free, p.forcing, 0))
        self.atol = TOL * system.norm / 5
        self.buffer = cp.zeros(self.shape)

    def box(self, image):
        coeffs = fft.dstn(image, type=2, norm="ortho")
        coeffs *= self.gain
        return fft.idstn(coeffs, type=2, norm="ortho")

    def scatter(self, q):
        self.buffer.fill(0)
        self.buffer.ravel()[self.faces] = q
        return self.buffer

    def solve(self):
        u0 = self.box(self.forcing)

        def apply(q):
            return self.box(self.scatter(q)).ravel()[self.faces]

        cap = LinearOperator((self.faces.size, self.faces.size), matvec=apply, dtype=u0.dtype)
        q, steps = solve_cg(cap, self.known - u0.ravel()[self.faces], atol=self.atol, rtol=0)
        u0 += self.box(self.scatter(q))
        return u0.ravel()[self.free], steps


class Multigrid:
    """Build the same hierarchy on the CPU, then run the entire PCG solve on CUDA."""

    def __init__(self, system):
        matrix, levels, coarse = multigrid_hierarchy(system)
        self.levels = [
            (sparse.csr_matrix(a), cp.asarray(omega_d), sparse.csr_matrix(p), sparse.csr_matrix(r))
            for a, omega_d, p, r in levels
        ]
        self.matrix = self.levels[0][0] if levels else sparse.csr_matrix(matrix)
        # At most 48 unknowns. Upload the inverse from the CPU Cholesky factor
        # so each coarse correction is a GPU matvec, with no host solve.
        self.coarse = cp.asarray(cho_solve(coarse, np.eye(coarse[0].shape[0]), check_finite=False))
        self.rhs = cp.asarray(system.rhs)
        self.preconditioner = LinearOperator(self.matrix.shape, matvec=lambda b: self.cycle(0, b),
                                             dtype=self.matrix.dtype)

    def cycle(self, level, b):
        if level == len(self.levels):
            return self.coarse @ b
        a, omega_d, p, r = self.levels[level]
        x = omega_d * b
        x += omega_d * (b - a @ x)
        x += p @ self.cycle(level + 1, r @ (b - a @ x))
        for _ in range(2):
            x += omega_d * (b - a @ x)
        return x

    def solve(self):
        return solve_cg(self.matrix, self.rhs, M=self.preconditioner, rtol=TOL)


METHODS = [
    ("kernel", Jacobi),
    ("fft_cap", FFTCapacitance),
    ("multigrid", Multigrid),
]
