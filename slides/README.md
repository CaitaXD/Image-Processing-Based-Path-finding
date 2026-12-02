# Visão Computacional e Processamento de Imagens

- [Apresentação](apresentacao.pptx): slides em português com vídeos incorporados. Clique no vídeo em modo de apresentação.
- [Vídeos e screenshots](demos/): arquivos MP4 e PNG exportados pelo simulador em Raylib.
- [Dados medidos](demos/measurements.csv): tempos do campo, chegada, passos e custo observado.

## Protocolo

Três cargas: **leve 64×64**, **média 256×256**, **pesada 1024×1024**; semente 42, um agente e uma meta por caso. As latências do
campo usam 10 atualizações de aquecimento e 45 amostras, perturbando a fonte em
até três células na vertical. Excluem renderização, codificação, upload da
fonte e leitura para desenho. A medição CUDA inclui sincronização. Máquina
da captura: Intel Core i5-10300H, GeForce GTX 1650, driver 595.71.05.

Os vídeos usam uma meta fixa e 24 quadros/s. O seguidor para as comparações
de campos escolhe o vizinho estritamente ascendente: quatro vizinhos para
wavefront/tropical, até oito para potenciais de calor, sem cortar quinas. A
demonstração do Heat Method usa o movimento do app, que aplica custo após
Poisson. Portanto, o quadro de chegada não é uma medida direta do tempo
de resolução, e as chegadas em 4/8 vizinhos não são uma comparação de
velocidade da simulação. O custo soma `comprimento_do_passo / facilidade_do_destino`.

O estêncil explícito aplica 128 convoluções por atualização. A FFT usa DCTs
implementadas via FFTW e resolve a grade retangular sem **paredes internas**;
a máscara continua ativa no movimento. Multigrid compara CPU e CUDA usando
a mesma tolerância solicitada (`1e-5`) e limite de 120 iterações. A frente
tropical implementada faz varreduras densas e limita a propagação a `W + H`
níveis; a demonstração em mapa aberto não esbarra nesse limite.

## Reprodução

Requer um display para o contexto Raylib (a janela de captura fica oculta),
FFmpeg e as dependências do projeto; para o PPTX, `python-pptx`.

```sh
source cuda_env.sh  # apenas se necessário para o driver/runtime local
python3 slides/record_demos.py
python3 -m venv .slides-venv
.slides-venv/bin/pip install python-pptx==1.0.2
.slides-venv/bin/python slides/build_deck.py
```

Para capturar sem uma GPU, use `record_demos.py --cpu-only`. Isso grava
uma nova tabela sem os casos CUDA. Os slides então identificam os casos
sem medição, em vez de inventar tempos.
