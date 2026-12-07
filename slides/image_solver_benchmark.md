# Imagem e visão computacional: demo de solvers

Os slides finais de `intro-wavefront-heat-blur.pptx` mostram três experimentos
em imagens sintéticas: **inpainting harmônico**, **denoise com região protegida**
e **Poisson blending com recorte irregular**. Cada quadro “depois” foi gerado
pela implementação em Odin correspondente e os tempos são destes experimentos,
não de navegação.

## Reproduzir

```sh
# Odin + FFTW (fftw3f) + OpenCV. Executar na raiz do repositório.
mkdir -p slides/demos/image_solver_bench
./build.sh run slides/compare_images.odin -file -o:speed -- slides/demos/image_solver_bench 64 256 1024 \
  > slides/demos/image_solver_bench/timings.csv
python3 slides/build_deck_1_2.py
```

O benchmark gera `demos/image_solver_bench/timings.csv` e as imagens de
256×256 usadas nas demonstrações. Os tempos são medidos em imagens de
64×64, 256×256 e 1024×1024, em `f32`, com um aquecimento e três amostras.
O tempo mostrado é a mediana de **preparo específico + solução**, sem a
construção comum da entrada, sem validação posterior e sem gravar PNGs.

## Equivalência

Cada método resolve o mesmo sistema unitário de Dirichlet nos mesmos pixels
livres, com os mesmos valores fixados nos vizinhos conhecidos:

`(4 + σ) * u_i - sum_{j vizinho livre} u_j = f_i + sum_{j vizinho fixo} g_j`

`σ` é zero para inpainting e blending. No denoise, `σ = 0.19` e
`f = σ × imagem ruidosa`. O forcing do Poisson blending é
`4*source - correlate(source, CROSS)` (laplaciano discreto da fonte).

| Método | O que executa |
|---|---|
| Kernel 3×3 | Jacobi no estêncil de quatro vizinhos, com checagem a cada 16 passadas. |
| FFT + capacitância matrix-free | Resolve a caixa de Dirichlet via DST-II/III (FFTW) e corrige os valores nas faces fixas adjacentes aos pixels livres. Aplica a capacitância `E G Eᵀ` por espalhar → resolver na caixa → coletar, sem formar a matriz. |
| PCG + multigrid | PCG com pré-condicionador multigrid geométrico (V-cycle, Jacobi suavizado) no operador local de Dirichlet. |

O benchmark exige resíduo relativo `||b - A u||₂ / ||b||₂ <= 10^-5` para cada
amostra. A diferença máxima entre saídas dos três métodos deve ficar abaixo de
um nível de cinza de 8 bits antes do arredondamento.

São implementações de referência em Odin, não uma previsão de tempos para
outros dispositivos ou operadores. A porta CUDA dos solvers de imagem com
Dirichlet fica como trabalho pendente; os resultados CUDA apresentados no deck
de navegação são de outro benchmark. Deblur, matting, colorização, random
walker, optical flow e reconstrução por gradientes são extensões propostas,
não medições no deck.
