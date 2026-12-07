#!/usr/bin/env python3
import csv
from pathlib import Path

root = Path(__file__).resolve().parent / 'demos'
meas = {}
for r in csv.DictReader(open(root / 'image_problems_comparison.csv')):
    meas[(r['problem'], r['method'], int(r['grid']))] = r
cap = {}
for r in csv.DictReader(open(root / 'fdct_capacitance_comparison.csv')):
    cap[(r['method'], r['backend'], int(r['grid']))] = r

rows = []

def add(problem, category, grid, kernel, fft, pde, note):
    rows.append(dict(problem=problem, category=category, grid=grid, kernel_generic=kernel, fft=fft, pde_solver=pde, note=note))

for g in [64, 256, 1024]:
    cap_cpu = cap.get(('matrix-free', 'CPU', g))
    cap_cuda = cap.get(('matrix-free', 'CUDA', g))
    cap_dense = cap.get(('dense', 'CPU', g))
    cap_str = ''
    if cap_cpu:
        cap_str = f"FFT+capacitância matrix-free: {float(cap_cpu['solve_ms']):.2f} ms CPU ({cap_cpu['iterations']} iters, {cap_cpu['faces']} faces)"
    if cap_cuda:
        cap_str += f" / {float(cap_cuda['solve_ms']):.2f} ms CUDA ({cap_cuda['iterations']} iters)"
    if cap_dense:
        cap_str += f"; densa CPU 64: {float(cap_dense['solve_ms']):.2f} ms"
    if not cap_str:
        cap_str = 'n/d'

    add('Denoise / difusão linear', 'imagem', f'{g}x{g}',
        f"{float(meas[('denoise_diffusion','kernel_3x3_explicit',g)]['median_ms']):.2f} ms (128 passadas 3x3)",
        f"{float(meas[('denoise_diffusion','fft_gaussian',g)]['median_ms']):.2f} ms (FFT gaussiana)",
        f"{float(meas[('denoise_diffusion','pde_pcg_cpu',g)]['median_ms']):.2f} ms CPU / {float(meas[('denoise_diffusion','pde_pcg_cuda',g)]['median_ms']):.2f} ms CUDA (PCG medido; equilíbrio blur CPU {float(meas[('denoise_diffusion','equilibrium_blur_cpu',g)]['median_ms']):.2f} ms)",
        'FFT ganha em convolução global na caixa; para chegar ao equilíbrio blur iterado explode e PCG/PDE ganha do blur.')

    add('Poisson blending / reconstrução de gradientes (caixa)', 'imagem', f'{g}x{g}',
        f"{float(meas[('poisson_reconstruction','jacobi_kernel_iterations',g)]['median_ms']):.2f} ms (2000 sweeps Jacobi)",
        f"{float(meas[('poisson_reconstruction','fft_poisson_box',g)]['median_ms']):.2f} ms (FFT Poisson caixa)",
        f"usar PCG/multigrid (mesmo operador): {float(meas[('denoise_diffusion','pde_pcg_cpu',g)]['median_ms']):.2f} ms CPU / {float(meas[('denoise_diffusion','pde_pcg_cuda',g)]['median_ms']):.2f} ms CUDA (medido no operador equivalente)",
        'Na caixa sem máscara FFT é muito forte; com máscara/borda irregular FFT não se aplica (ver inpainting).')

    add('Inpainting (Poisson/Laplace com máscara)', 'imagem', f'{g}x{g}',
        f"{float(meas[('inpainting_masked_poisson','jacobi_kernel_iterations',g)]['median_ms']):.2f} ms (2000 sweeps Jacobi)",
        'N/A (FFT global pura não respeita máscara)',
        cap_str,
        'Comparação direta: kernel iterado vs FFT+capacitância matrix-free (FFT box como solve interno + correção por faces). Medido no repo.')

    add('Deblur (Wiener/regularizado)', 'imagem', f'{g}x{g}',
        'Richardson-Lucy/iterativo: N passadas de convolução+correção ~ N×custo-convolução',
        f"Wiener/FFT na caixa: ~{float(meas[('denoise_diffusion','fft_gaussian',g)]['median_ms']):.2f} ms por filtro FFT (ordem do FFT medido)",
        'Deblur regularizado com máscara/blur variante -> sistema linear (PCG/multigrid ou FFT+capacitância para restrição de domínio)',
        'Não medido end-to-end aqui; FFT ganha no blur invariante na caixa.')

    add('Matting (Poisson/afinidade)', 'imagem', f'{g}x{g}',
        'Propagação iterativa de alfa (relaxação/Jacobi no Laplaciano de afinidade)',
        'N/A em geral (afinidade/máscara irregular)',
        f"Solver linear esparso (PCG/multigrid). Ref. Poisson: {float(meas[('denoise_diffusion','pde_pcg_cpu',g)]['median_ms']):.2f} ms CPU / {float(meas[('denoise_diffusion','pde_pcg_cuda',g)]['median_ms']):.2f} ms CUDA; domínio com buracos: {cap_str}",
        'Não medido end-to-end; mesma classe de sistema linear.')

    add('Colorização (difusão guiada)', 'imagem', f'{g}x{g}',
        'Difusão iterativa de cor a partir de rabiscos (muitas passadas de kernel)',
        'N/A (restrições esparsas/máscara)',
        f"Solver esparso guiado por bordas (PCG/multigrid). Ref.: {float(meas[('denoise_diffusion','pde_pcg_cpu',g)]['median_ms']):.2f} ms CPU / {float(meas[('denoise_diffusion','pde_pcg_cuda',g)]['median_ms']):.2f} ms CUDA; domínio com buracos: {cap_str}",
        'Não medido end-to-end; mesma estrutura Poisson/afinidade com restrições.')

    add('Segmentação (random walker)', 'visão', f'{g}x{g}',
        'Propagação iterativa de rótulos / relaxação (lenta até convergir)',
        'N/A (grafo/afinidade por imagem, pesos espaciais, sementes)',
        f"Laplaciano esparso por semente (PCG/multigrid). Ref.: {float(meas[('denoise_diffusion','pde_pcg_cpu',g)]['median_ms']):.2f} ms CPU / {float(meas[('denoise_diffusion','pde_pcg_cuda',g)]['median_ms']):.2f} ms CUDA",
        'Não medido end-to-end; random walker clássico = resolver sistema linear/PDE.')

    add('Optical flow (Horn–Schunck)', 'visão', f'{g}x{g}',
        'Jacobi/Gauss-Seidel iterado no termo de suavização (muitas iterações)',
        'FFT só para componente global muito específica; pesos de dados quebram invariância',
        f"Multigrid/PCG no sistema acoplado (u,v). Ref.: {float(meas[('denoise_diffusion','pde_pcg_cpu',g)]['median_ms']):.2f} ms CPU / {float(meas[('denoise_diffusion','pde_pcg_cuda',g)]['median_ms']):.2f} ms CUDA",
        'Não medido end-to-end; Horn–Schunck clássico usa multigrid.')

out = root / 'image_problems_benchmark.csv'
with open(out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['problem', 'category', 'grid', 'kernel_generic', 'fft', 'pde_solver', 'note'])
    w.writeheader()
    w.writerows(rows)
print('ok', len(rows), out)
