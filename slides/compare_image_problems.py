#!/usr/bin/env python3
"""Benchmark generic-kernel iteration vs FFT vs PDE-solver numbers from this repo.

Measures kernel/FFT directly (NumPy) for representative image problems.
PDE (PCG/multigrid/Heat Method) numbers are loaded from measured CSVs in slides/demos.
"""
import csv, time, math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DEMOS = ROOT / 'demos'
GRIDS = [64, 256, 1024]
SAMPLES = 3
WARMUP = 1

def median_time(fn):
    times = []
    for i in range(WARMUP + SAMPLES):
        t0 = time.perf_counter(); fn(); dt = (time.perf_counter()-t0)*1000
        if i >= WARMUP: times.append(dt)
    times.sort(); return times[len(times)//2]

def make_problem(grid):
    y,x = np.mgrid[0:grid,0:grid]
    # source/target with a hole (inpainting mask) and gradients
    mask = np.ones((grid,grid), dtype=np.float32)
    mask[grid//4:3*grid//4, grid//4:3*grid//4] = 0.0
    img = ((x+y) / (2*grid)).astype(np.float32)
    # gradient field for Poisson reconstruction
    gx = np.zeros_like(img); gy = np.zeros_like(img)
    gx[:,1:-1] = 0.5*(img[:,2:] - img[:,:-2])
    gy[1:-1,:] = 0.5*(img[2:,:] - img[:-2,:])
    return img, mask, gx, gy

def blur_kernel_steps(u0, steps):
    u = u0.copy()
    for _ in range(steps):
        v = u.copy()
        v[1:-1,1:-1] = 0.2*u[1:-1,1:-1] + 0.2*(u[:-2,1:-1]+u[2:,1:-1]+u[1:-1,:-2]+u[1:-1,2:])
        u = v
    return u

def fft_blur(u0, sigma):
    # Gaussian via FFT
    h,w = u0.shape
    ky = np.fft.fftfreq(h)[:,None]
    kx = np.fft.fftfreq(w)[None,:]
    G = np.exp(-2*(np.pi**2)*(sigma**2)*(kx*kx+ky*ky)).astype(np.float32)
    return np.fft.ifft2(np.fft.fft2(u0)*G).real.astype(np.float32)

def poisson_fft(div, h=1.0):
    H,W = div.shape
    ky = np.fft.fftfreq(H)
    kx = np.fft.fftfreq(W)
    kx,ky = np.meshgrid(kx,ky)
    denom = (2*np.cos(2*np.pi*kx)+2*np.cos(2*np.pi*ky)-4)
    denom[0,0] = 1.0
    u = np.fft.ifft2(np.fft.fft2(div) / denom).real.astype(np.float32)
    u -= u.mean()
    return u

def jacobi_poisson(div, mask, steps, h=1.0):
    u = np.zeros_like(div)
    for _ in range(steps):
        v = u.copy()
        # 5-point Laplacian solve: (4*u_c - sum_n) = -div
        interior = mask[1:-1,1:-1] > 0
        v[1:-1,1:-1] = np.where(interior,
            0.25*(u[:-2,1:-1]+u[2:,1:-1]+u[1:-1,:-2]+u[1:-1,2:] - div[1:-1,1:-1]),
            u[1:-1,1:-1])
        u = v
    return u

def divergence(gx,gy):
    d = np.zeros_like(gx)
    d[:,1:-1] += 0.5*(gx[:,2:]-gx[:,:-2])
    d[1:-1,:] += 0.5*(gy[2:,:]-gy[:-2,:])
    return d

# load measured PDE numbers (CPU) from existing CSVs
pde = {}
with open(DEMOS/'pcg_comparison.csv') as f:
    for r in csv.DictReader(f):
        pde[('equilibrium_heat_pde_cpu',int(r['grid']))] = float(r['median_ms']) if r['method']=='heat-pde' else None
# heat-pde rows
with open(DEMOS/'pcg_comparison.csv') as f:
    for r in csv.DictReader(f):
        pde[(r['method'],int(r['grid']))] = float(r['median_ms'])
with open(DEMOS/'field_scaling.csv') as f:
    for r in csv.DictReader(f):
        pde[(r['method'],r['backend'],int(r['grid']))] = float(r['median_ms'])

rows = []
for grid in GRIDS:
    img, mask, gx, gy = make_problem(grid)
    div = divergence(gx,gy)
    # denoise/smoothing (linear diffusion) - kernel passes equivalent to blur
    steps = 128
    rows.append(dict(problem='denoise_diffusion', method='kernel_3x3_explicit', grid=grid, samples=SAMPLES, warmups=WARMUP,
        median_ms=median_time(lambda: blur_kernel_steps(img, steps)), note=f'{steps} passes'))
    rows.append(dict(problem='denoise_diffusion', method='fft_gaussian', grid=grid, samples=SAMPLES, warmups=WARMUP,
        median_ms=median_time(lambda: fft_blur(img, 3.0)), note='sigma=3 FFT'))
    # measured PDE-like equivalents
    for backend in ['CPU','CUDA']:
        key=('heat-blur-equilibrium',backend,grid) if backend=='CUDA' else ('heat-blur',grid)
        if key in pde:
            rows.append(dict(problem='denoise_diffusion', method=f'equilibrium_blur_{backend.lower()}', grid=grid, samples=3, warmups=1,
                median_ms=pde[key], note='measured equilibrium blur'))
    key=('heat-pde',grid)
    if key in pde:
        rows.append(dict(problem='denoise_diffusion', method='pde_pcg_cpu', grid=grid, samples=3, warmups=1,
            median_ms=pde[key], note='measured PCG diagonal'))
    key=('heat-pde','CUDA',grid)
    if key in pde:
        rows.append(dict(problem='denoise_diffusion', method='pde_pcg_cuda', grid=grid, samples=3, warmups=1,
            median_ms=pde[key], note='measured PCG diagonal'))

    # Poisson reconstruction / gradient-domain (box, no mask) 
    rows.append(dict(problem='poisson_reconstruction', method='fft_poisson_box', grid=grid, samples=SAMPLES, warmups=WARMUP,
        median_ms=median_time(lambda: poisson_fft(div)), note='FFT periodic/box'))
    # jacobi iterations for Poisson (representative)
    jsteps = 2000
    rows.append(dict(problem='poisson_reconstruction', method='jacobi_kernel_iterations', grid=grid, samples=SAMPLES, warmups=WARMUP,
        median_ms=median_time(lambda: jacobi_poisson(div, np.ones_like(div), jsteps)), note=f'{jsteps} Jacobi sweeps'))
    # inpainting (masked Poisson) - FFT not directly applicable
    rows.append(dict(problem='inpainting_masked_poisson', method='jacobi_kernel_iterations', grid=grid, samples=SAMPLES, warmups=WARMUP,
        median_ms=median_time(lambda: jacobi_poisson(div, mask, jsteps)), note=f'{jsteps} Jacobi sweeps, mask blocks FFT'))
    rows.append(dict(problem='inpainting_masked_poisson', method='fft_poisson_box', grid=grid, samples=SAMPLES, warmups=WARMUP,
        median_ms=float('nan'), note='N/A: máscara irregular quebra FFT global'))

out = ROOT/'demos'/'image_problems_comparison.csv'
with open(out,'w',newline='') as f:
    w=csv.DictWriter(f, fieldnames=['problem','method','grid','samples','warmups','median_ms','note'])
    w.writeheader(); w.writerows(rows)
print(out)
for r in rows:
    print(f"{r['problem']:28s} {r['method']:28s} {r['grid']:5d}  {r['median_ms']:10.3f} ms  {r['note']}")
