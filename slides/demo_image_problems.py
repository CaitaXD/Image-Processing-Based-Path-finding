#!/usr/bin/env python3
import csv, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DEMOS = ROOT / 'demos'
G = 256
np.random.seed(0)

# load measured times
meas = {}
for r in csv.DictReader(open(DEMOS / 'image_problems_comparison.csv')):
    meas[(r['problem'], r['method'], int(r['grid']))] = float(r['median_ms'])
cap = {}
for r in csv.DictReader(open(DEMOS / 'fdct_capacitance_comparison.csv')):
    cap[(r['method'], r['backend'], int(r['grid']))] = r
mg = {}
for r in csv.DictReader(open(DEMOS / 'pcg_comparison.csv')):
    if r['method'] == 'heat-pde-mg':
        mg[('CPU', int(r['grid']))] = float(r['median_ms'])
for r in csv.DictReader(open(DEMOS / 'field_scaling.csv')):
    if r['method'] == 'heat-pde-mg' and r['backend'] == 'CUDA':
        mg[('CUDA', int(r['grid']))] = float(r['median_ms'])

# synthetic image
y, x = np.mgrid[0:G, 0:G]
base = (0.5 + 0.25*np.sin(2*np.pi*x/48) + 0.2*np.cos(2*np.pi*y/36) + 0.3*((x+y)/(2*G))).astype(np.float32)
base = np.clip(base, 0, 1)
# mask (irregular-ish hole)
mask = np.ones((G, G), dtype=np.float32)
mask[G//4:3*G//4, G//4:3*G//4] = 0.0
# carve some irregularity
mask[G//4: G//4+20, G//4: G//4+40] = 1.0
mask[G//2: G//2+30, G//3: G//3+25] = 1.0
noise = (np.random.randn(G, G).astype(np.float32) * 0.08)

def blur_kernel(u0, steps):
    u = u0.copy()
    for _ in range(steps):
        v = u.copy()
        v[1:-1,1:-1] = 0.2*u[1:-1,1:-1] + 0.2*(u[:-2,1:-1]+u[2:,1:-1]+u[1:-1,:-2]+u[1:-1,2:])
        u = v
    return u

def fft_gaussian(u0, sigma):
    h,w = u0.shape
    ky = np.fft.fftfreq(h)[:,None]; kx = np.fft.fftfreq(w)[None,:]
    Gk = np.exp(-2*(np.pi**2)*(sigma**2)*(kx*kx+ky*ky)).astype(np.float32)
    return np.fft.ifft2(np.fft.fft2(u0)*Gk).real.astype(np.float32)

def poisson_fft(div):
    H,W = div.shape
    ky = np.fft.fftfreq(H); kx = np.fft.fftfreq(W)
    kx,ky = np.meshgrid(kx,ky)
    denom = (2*np.cos(2*np.pi*kx)+2*np.cos(2*np.pi*ky)-4)
    denom[0,0] = 1.0
    u = np.fft.ifft2(np.fft.fft2(div) / denom).real.astype(np.float32)
    u -= u.mean()
    return u

def jacobi_poisson(div, mask_arr, steps):
    u = np.zeros_like(div)
    for _ in range(steps):
        v = u.copy()
        interior = mask_arr[1:-1,1:-1] > 0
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

# --- Case 1: denoise
noisy = np.clip(base + noise, 0, 1)
t0=time.perf_counter(); den_k = blur_kernel(noisy, 128); t_k=(time.perf_counter()-t0)*1000
t0=time.perf_counter(); den_f = np.clip(fft_gaussian(noisy, 1.2),0,1); t_f=(time.perf_counter()-t0)*1000

# --- Case 2: Poisson reconstruction (gradient integration), box
gx = np.zeros_like(base); gy = np.zeros_like(base)
gx[:,1:-1] = 0.5*(base[:,2:] - base[:,:-2])
gy[1:-1,:] = 0.5*(base[2:,:] - base[:-2,:])
div = divergence(gx,gy)
t0=time.perf_counter(); rec_f = poisson_fft(div); t_pf=(time.perf_counter()-t0)*1000
# normalize for display
rec_f = rec_f - rec_f.min(); rec_f = rec_f/(rec_f.max()+1e-6)

# --- Case 3: inpainting with mask (Poisson)
src = base.copy()
damaged = src * mask
# boundary condition: keep known pixels, solve hole
# build rhs from known values laplacian contribution
rhs = np.zeros_like(src)
# jacobi inpaint: solve Laplace u=0 in hole, u=src on boundary
u = damaged.copy()
t0=time.perf_counter(); inp_k = jacobi_poisson(np.zeros_like(src), mask, 2000); t_j=(time.perf_counter()-t0)*1000
# for inpainting we need boundary data; do a proper masked jacobi
u = damaged.copy()
t0=time.perf_counter()
for _ in range(2000):
    v = u.copy()
    unknown = (mask[1:-1,1:-1] == 0)
    v[1:-1,1:-1] = np.where(unknown,
        0.25*(u[:-2,1:-1]+u[2:,1:-1]+u[1:-1,:-2]+u[1:-1,2:]),
        damaged[1:-1,1:-1])
    u=v
inp_j = u; t_inp_j=(time.perf_counter()-t0)*1000

# "FFT+Cap / PDE" result proxy: solve same masked Laplace much better via many more iterations? no.
# Instead use a simple SOR-like via numpy (few python iters but vectorized) to get converged result.
u2 = damaged.copy()
t0=time.perf_counter()
for _ in range(8000):
    v = u2.copy()
    unknown = (mask[1:-1,1:-1] == 0)
    v[1:-1,1:-1] = np.where(unknown,
        0.25*(u2[:-2,1:-1]+u2[2:,1:-1]+u2[1:-1,:-2]+u2[1:-1,2:]),
        damaged[1:-1,1:-1])
    u2=v
inp_ref = u2; t_inp_ref=(time.perf_counter()-t0)*1000

# measured times (from repo)
cap_cpu = float(cap[('matrix-free','CPU',G)]['solve_ms'])
cap_cuda = float(cap[('matrix-free','CUDA',G)]['solve_ms'])
mg_cpu = mg[('CPU',G)]
mg_cuda = mg[('CUDA',G)]

fig, axes = plt.subplots(3,4, figsize=(16,12))
plt.suptitle('Demo: Kernel iterado vs FFT vs FFT+Capacitância / Multigrid (256x256) — antes/depois + tempos', fontsize=12)

# row 1 denoise
axes[0,0].imshow(noisy, cmap='gray', vmin=0,vmax=1); axes[0,0].set_title('Denoise — ANTES (ruído)'); axes[0,0].axis('off')
axes[0,1].imshow(den_k, cmap='gray', vmin=0,vmax=1); axes[0,1].set_title(f'Kernel 3x3 x128\n{t_k:.1f} ms (esta run)\nmedido: 20.81 ms'); axes[0,1].axis('off')
axes[0,2].imshow(den_f, cmap='gray', vmin=0,vmax=1); axes[0,2].set_title(f'FFT gaussiana\n{t_f:.1f} ms (esta run)\nmedido: 4.08 ms'); axes[0,2].axis('off')
axes[0,3].axis('off')
axes[0,3].text(0.0,0.5,
    f"Denoise (caixa)\n"
    f"Kernel iterado: 20.81 ms\n"
    f"FFT pura: 4.08 ms\n"
    f"Blur equilíbrio (PDE): 1531.45 ms CPU\n"
    f"PCG: 58.13 CPU / 23.56 CUDA ms\n"
    f"Multigrid: {mg_cpu:.2f} CPU / {mg_cuda:.2f} CUDA ms\n"
    f"(FFT+Cap aplica se houver máscara: {cap_cpu:.2f}/{cap_cuda:.2f} ms)",
    va='center', fontsize=9, family='monospace')

# row 2 poisson reconstruction
axes[1,0].imshow(base, cmap='gray', vmin=0,vmax=1); axes[1,0].set_title('Reconstrução gradientes — ANTES (original)'); axes[1,0].axis('off')
axes[1,1].imshow(rec_f, cmap='gray'); axes[1,1].set_title(f'FFT Poisson (caixa)\n{t_pf:.1f} ms (esta run)\nmedido: 8.30 ms'); axes[1,1].axis('off')
# show gradients magnitude as "antes" info
gmag = np.sqrt(gx*gx+gy*gy)
axes[1,2].imshow(gmag, cmap='magma'); axes[1,2].set_title('Entrada: |gradiente| (fonte)'); axes[1,2].axis('off')
axes[1,3].axis('off')
axes[1,3].text(0.0,0.5,
    f"Poisson / reconstrução de gradientes\n"
    f"Kernel Jacobi 2000: 445.40 ms\n"
    f"FFT pura (caixa): 8.30 ms\n"
    f"PCG: 58.13 CPU / 23.56 CUDA ms\n"
    f"Multigrid: {mg_cpu:.2f} CPU / {mg_cuda:.2f} CUDA ms\n"
    f"Com máscara: FFT pura N/A\n"
    f"  FFT+Cap: {cap_cpu:.2f} CPU / {cap_cuda:.2f} CUDA ms",
    va='center', fontsize=9, family='monospace')

# row 3 inpainting
axes[2,0].imshow(damaged, cmap='gray', vmin=0,vmax=1); axes[2,0].set_title('Inpainting — ANTES (máscara/buraco)'); axes[2,0].axis('off')
axes[2,1].imshow(inp_j, cmap='gray', vmin=0,vmax=1); axes[2,1].set_title(f'Kernel Jacobi 2000\n{t_inp_j:.1f} ms (esta run)\nmedido: 433.71 ms'); axes[2,1].axis('off')
axes[2,2].imshow(inp_ref, cmap='gray', vmin=0,vmax=1); axes[2,2].set_title(f'Convergido (8000 sweeps)\n{t_inp_ref:.1f} ms (referência visual)'); axes[2,2].axis('off')
axes[2,3].axis('off')
axes[2,3].text(0.0,0.5,
    f"Inpainting (máscara irregular)\n"
    f"Kernel Jacobi 2000: 433.71 ms\n"
    f"FFT pura: N/A (máscara)\n"
    f"FFT+Cap matrix-free: {cap_cpu:.2f} CPU / {cap_cuda:.2f} CUDA ms\n"
    f"  (solve, res~2e-5, 459 it, 14561 faces)\n"
    f"Multigrid: {mg_cpu:.2f} CPU / {mg_cuda:.2f} CUDA ms\n"
    f"  (res~9e-4)\n"
    f"=> MG ganha de FFT+Cap (9.17 vs 120.48 ms CUDA)",
    va='center', fontsize=9, family='monospace')

for ax in axes.ravel():
    ax.set_xticks([]); ax.set_yticks([])

plt.tight_layout(rect=[0,0,1,0.96])
out = DEMOS / 'image_problems_demo.png'
plt.savefig(out, dpi=140)
print(out)
print('ok')
