| # | Item | O que é | CPU | CUDA |
|---|---|---|---|---|
| 1 | Wavefront | Dilatação morfológica da frente, com 4 vizinhos e sem fila. | `wavefront` | `wavefront` |
| 2 | Heat potential — kernel 3×3 | Kernel de 4 vizinhos aplicado iterativamente com fonte, produzindo um blur de tipo gaussiano. | `heat-blur` | `heat-blur` |
| 3 | Transformada cosseno | DCT-II/III na caixa aberta, sem paredes internas nem custo de terreno. | `heat-fft` | `heat-fft` |
| 4 | Kernel 3×3 sem vs. com solver | Blur iterado vs. o mesmo estêncil usado como operador `A`, resolvido por PCG com pré-condicionador diagonal. | `heat-blur` vs. `heat-pde` | `heat-blur` vs. `heat-pde` |
| 5 | Kernel 3×3 vs. PDE | Blur iterado vs. PDE estacionária resolvida por PCG diagonal. | `heat-blur` vs. `heat-pde` | `heat-blur` vs. `heat-pde` |
| 6 | Multigrid | Introdução das grades mais grossas e dos ciclos V/W como pré-condicionador. | `heat-pde-mg` | `heat-pde-mg` |
| 7 | Caminhos com custo | Peso `w_ij = min(c_i, c_j)` no operador e na equação de Poisson. | Ativo | Ativo |
| 8 | Wavefront-ponderado | Dilatação morfológica com elemento estruturante de custo `1/min(c_i, c_j)`, sem Dijkstra. | `wavefront-ponderado` | `wavefront` |
| 9 | Heat Method | Difusão → divergência → Poisson. | `heat-method` | `heat-method` |
| 10 | DCT com correção de capacitância | Mesma DCT do item 3, com correção do operador `A = A₀ − arm·BᵀB`. | Densa e matrix-free | Matrix-free |

As comparações usam 64×64, 256×256 e 1024×1024. A exceção é a matriz de
capacitância densa, medida em 64×64; a versão matrix-free cobre os três tamanhos.
