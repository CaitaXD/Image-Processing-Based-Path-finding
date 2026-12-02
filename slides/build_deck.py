"""Build the Portuguese presentation from the actual Raylib recordings."""
import csv
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
MEDIA = HERE / "demos"
OUT = HERE / "apresentacao.pptx"

with (MEDIA / "measurements.csv").open(newline="") as data:
    rows = list(csv.DictReader(data))
results = {r["case"]: r for r in rows}
loads = []
for r in rows:
    load = r.get("load", "")
    if load and load not in loads:
        loads.append(load)
default_grid = "256" if any(r.get("grid") == "256" for r in rows) else (rows[0].get("grid", "192") if rows else "192")
LOADS = [("leve", "64"), ("média", "256"), ("pesada", "1024")]
seen = {(r.get("load",""), r.get("grid","")) for r in rows}
if not any(k in seen for k in LOADS):
    LOADS = [(r.get("load",""), r.get("grid","")) for r in rows if r.get("load")]

def case_key(case, grid=default_grid):
    key = f"{case}-g{grid}"
    return key if key in results else case

deck = Presentation()
deck.slide_width = Inches(13.333)
deck.slide_height = Inches(7.5)

BG, PANEL = "101521", "192437"
INK, SOFT, TEAL, GOLD = "F3F6FC", "A9BDD5", "5EE1D3", "FFD468"


def color(hex_rgb):
    return RGBColor.from_string(hex_rgb)


def text(slide, x, y, w, h, value, *, size=20, ink=INK, bold=False, align=None):
    frame = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = Inches(0.02)
    frame.margin_top = frame.margin_bottom = 0
    for index, line in enumerate(value.split("\n")):
        p = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        p.space_after = Pt(7)
        if align is not None:
            p.alignment = align
        r = p.add_run()
        r.text = line
        r.font.name = "Aptos"
        r.font.size = Pt(size)
        r.font.color.rgb = color(ink)
        r.font.bold = bold
    return frame


def box(slide, x, y, w, h, fill=PANEL):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color(fill)
    shape.line.fill.background()
    return shape


def slide(title, kicker, notes=""):
    s = deck.slides.add_slide(deck.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = color(BG)
    text(s, 0.62, 0.30, 11.5, 0.35, kicker, size=12, ink=TEAL, bold=True)
    text(s, 0.60, 0.73, 12.1, 0.66, title, size=32, bold=True)
    box(s, 0.62, 1.41, 12.05, 0.019, "33455F")
    text(s, 0.62, 7.17, 11.6, 0.2, "VISÃO COMPUTACIONAL  /  PROCESSAMENTO DE IMAGENS", size=9, ink=SOFT)
    text(s, 12.0, 7.13, 0.7, 0.24, f"{len(deck.slides):02d}", size=10, ink=SOFT, align=PP_ALIGN.RIGHT)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def eq(s, x, y, w, value, *, h=0.86, size=21):
    box(s, x, y, w, h)
    text(s, x + 0.18, y + 0.16, w - 0.32, h - 0.17, value, size=size, ink=TEAL)


def number(value, decimals=3):
    return f"{float(value):.{decimals}f}".replace(".", ",")


def timing(case, grid=default_grid):
    keys = [case_key(case, g) for _, g in LOADS] if LOADS else [case_key(case, grid)]
    parts = []
    for k in keys:
        r = results.get(k)
        if r is None: continue
        g = r.get("grid", "?")
        load = r.get("load", "")
        label = f"{load} {g}×{g}" if load else f"{g}×{g}"
        parts.append(f"{label}: {number(r['median_ms'])} ms (P95 {number(r['p95_ms'])})")
    return "\n".join(parts) if parts else "sem medição"


def arrival(case, grid=default_grid):
    r = results.get(case_key(case, grid))
    if r is None:
        return "sem captura"
    if int(r["arrival_frame"]) < 0:
        return "não chegou durante o vídeo"
    return f"chegou no quadro {r['arrival_frame']}"


def movie(s, case, x, y, h, grid=default_grid):
    w = h * 720 / 816
    key = case_key(case, grid)
    clip = MEDIA / f"{key}.mp4"
    poster = MEDIA / f"{key}.png"
    if not clip.exists():
        clip = MEDIA / f"{case}.mp4"
        poster = MEDIA / f"{case}.png"
    if not clip.exists():
        box(s, x, y, w, h)
        text(s, x + 0.25, y + 0.5, w - 0.5, 1.0, "Captura não disponível", ink=SOFT)
        return
    s.shapes.add_movie(str(clip), Inches(x), Inches(y), Inches(w), Inches(h),
                       poster_frame_image=str(poster), mime_type="video/mp4")


def method(s, case, formula, explanation, *, formula_h=1.05):
    eq(s, 0.62, 1.76, 6.70, formula, h=formula_h)
    text(s, 0.64, 2.05 + formula_h, 6.58, 2.55, explanation, size=18)
    text(s, 0.64, 5.72, 6.7, 0.82, timing(case), size=12, ink=GOLD, bold=True)
    text(s, 0.64, 6.58, 6.7, 0.28, arrival(case), size=13, ink=SOFT)
    movie(s, case, 7.84, 1.58, 5.50)


def pair(s, cases, labels, top=1.58, h=4.38):
    for idx, (case, label) in enumerate(zip(cases, labels)):
        x = 0.66 + idx * 6.08
        text(s, x, top, 5.9, 0.28, label, size=16, bold=True, align=PP_ALIGN.CENTER)
        movie(s, case, x + 1.06, top + 0.36, h)
        info_y = top + 0.36 + h + 0.06
        info_h = max(0.6, 7.08 - info_y)
        text(s, x, info_y, 5.9, info_h, f"{timing(case)}\n{arrival(case)}",
             size=10, ink=GOLD, align=PP_ALIGN.CENTER)


s = slide("Navegação em grade por campos escalares", "TRABALHO  /  VISÃO COMPUTACIONAL E PROCESSAMENTO DE IMAGENS",
          "Sequência: propagar distância, filtrar com calor, trocar para frequência, ver a FFT falhar com paredes, "
          "resolver o operador mascarado e acelerar com multigrid, comparar a frente tropical CUDA e introduzir custo de terreno.")
text(s, 0.65, 1.76, 6.6, 0.9, "O que muda quando acrescentamos paredes e custos?", size=29, bold=True)
text(s, 0.66, 3.02, 6.18, 1.9,
     "Imagem de entrada → campo escalar → passo local.\n"
     "Três cargas: leve 64×64, média 256×256, pesada 1024×1024. Cada demonstração tem 1 agente, 1 meta e vídeo capturado em Raylib.", size=22, ink=SOFT)
text(s, 0.66, 5.82, 6.40, 0.5, "Clique nas imagens para reproduzir os vídeos.", ink=GOLD, size=16)
movie(s, "04-fft-u-trap", 7.74, 1.61, 5.45)

s = slide("O experimento", "CONFIGURAÇÃO / MEDIÇÃO E CAPTURA",
          "Mesma semente, mesma meta fixa por cena e três cargas de grade. O tempo mede só a atualização do campo; "
          "o vídeo mostra o comportamento do caminho separado do custo de renderização.")
text(s, 0.68, 1.88, 5.95, 0.55, "Como comparamos", size=26, bold=True)
text(s, 0.70, 2.62, 5.90, 2.8,
     "• Cargas: leve 64×64, média 256×256, pesada 1024×1024.\n"
     "• Cada caso: 1 agente, 1 meta, semente 42.\n"
     "• Campo: 10 aquecimentos + 45 amostras; mediana e P95 em ms.\n"
     "• Captura: Raylib + FFmpeg, 24 FPS, janela oculta.\n"
     "• CUDA: sincronização incluída; upload da fonte e desenho excluídos.",
     size=20, ink=SOFT)
box(s, 7.0, 1.88, 5.55, 4.55)
text(s, 7.28, 2.16, 5.0, 0.45, "O que observar", size=24, bold=True, ink=GOLD)
text(s, 7.28, 2.82, 5.0, 3.2,
     "Tempo do solver/campo por carga.\n\n"
     "Se o agente chega e por qual trajetória.\n\n"
     "Quando um operador falha por não representar paredes ou custo.\n\n"
     "Diferença entre correção do campo e velocidade de execução.",
     size=20, ink=SOFT)

s = slide("Wavefront por convolução tropical", "01 / MAPA ABERTO · CPU",
          "Em vez de fila BFS, a frente avança por dilatação morfológica: uma convolução min-plus/densa sobre a grade. "
          "Cada nível propaga a distância para os quatro vizinhos, mascarando paredes e células já visitadas.")
method(s, "01-wavefront-open",
       "D(g) = 0;  D(p) = 1 + min D(q),  q ∈ N₄(p)",
       "Inicialize a máscara da meta. A cada passo k, dilate a frente com kernel 4-vizinhos, interseccione com células passáveis e não visitadas.\n"
       "As novas células recebem distância k; repita até a frente esvaziar. É o mesmo resultado da BFS em passos uniformes, mas calculado como operação densa de imagem.\n"
       "Custo O(N·D) no pior caso, pois cada nível varre a grade.")

s = slide("Potencial de calor só com estêncil", "02 / MAPA ABERTO · CPU E CUDA",
          "O operador de uma passagem é uma convolução 3×3. Em uma borda sem fluxo, um vizinho ausente equivale ao próprio centro. "
          "δ = 10⁻⁴, r = 0,8; 128 aplicações por atualização. É difusão explícita amortecida, não uma chamada ao solver multigrid.")
eq(s, 0.62, 1.76, 12.1, "Hᵏ⁺¹(p) = (1 − δ)[Hᵏ(p) + (r/4) Σ(Hᵏ(q) − Hᵏ(p))] + g(p)", h=1.0)
text(s, 0.64, 2.88, 12.0, 0.72,
     "O calor nasce na meta. A máscara 3 × 3 mistura centro e quatro vizinhos; paredes ficam fora do acoplamento. "
     "Cada passagem custa O(N); a versão CUDA faz o mesmo estêncil ponto a ponto na GPU.", size=17)
pair(s, ("02-stencil-open", "10-stencil-cuda-open"), ("CPU · estêncil ponto a ponto", "CUDA · estêncil ponto a ponto"), top=3.66, h=2.32)

s = slide("O mesmo equilíbrio no domínio da frequência", "03 / MAPA ABERTO · CPU · FFTW",
          "A DCT-II e a DCT-III são calculadas via FFT. A extensão par implementa exterior refletor "
          "na grade aberta, sem o atalho artificial do contorno periódico. "
          "ωₓ = πk/W e ωᵧ = πℓ/H. A fórmula é a transformada de (I − K)H = g no retângulo homogêneo.")
method(s, "03-fft-open",
       "Ĥ = ĝ / [δ + (1 − δ)r(1 − (cos ωₓ + cos ωᵧ)/2)]",
       "No equilíbrio, H = K*H + g. A transformada diagonaliza o estêncil homogêneo: uma divisão por frequência.\n"
       "Usamos transformadas cosseno implementadas via FFT para refletir nas bordas externas.\n"
       "Custo O(N log N), sem a propagação passo a passo.",
       formula_h=1.16)

s = slide("Paredes: por que a FFT perde a rota?", "04 / MESMO SOLVER · ARMADILHA EM U",
          "A captura mostra a parede preta e aplica a máscara no seguidor, não no operador espectral. "
          "O calor aberto ainda atravessa a região que deveria estar bloqueada; a trajetória chega à face interna em vez de sair pela esquerda.")
method(s, "04-fft-u-trap",
       "Kₚ ≠ K_q  ⇒  não há um único símbolo para a grade com paredes.",
       "A unidade precisa começar afastando-se da meta, pela abertura à esquerda.\n"
       "A FFT aberta não conhece a parede. O movimento não atravessa células bloqueadas, mas o campo ainda aponta através delas.\n"
       "O estêncil ponto a ponto não tem esse problema: ele aplica a máscara localmente. Medimos o tempo mesmo com a rota incorreta.",
       formula_h=1.12)

s = slide("Multigrid: acelerar o operador mascarado", "05 / PAREDES · CG PRÉ-CONDICIONADO",
          "O estêncil ponto a ponto respeita paredes, mas converge devagar: Jacobi suaviza rápido o erro de alta frequência, "
          "enquanto componentes suaves demoram muitas iterações. Multigrid resolve isso tratando cada escala na grade certa.")
eq(s, 0.66, 1.79, 12, "A = I − (1 − δ)D⁻½ K₀ D⁻½      ·      Av = b      ·      H = D⁻½v", h=0.88)
eq(s, 0.66, 2.87, 12, "r = b − Av   →   Aᶜeᶜ = Pᵀr   →   v ← v + Peᶜ", h=0.87)
text(s, 0.71, 4.05, 11.8, 2.52,
     "Como funciona: (1) relaxa com Jacobi para suavizar o erro; (2) calcula o resíduo r = b − Av; "
     "(3) restringe r para uma grade mais grossa, onde o erro suave vira alta frequência; "
     "(4) resolve/corrige na grade grossa (Aᶜ = PᵀAP); (5) interpola a correção de volta e relaxa de novo. Repetir isso forma o ciclo V.\n"
     "Por que é útil: resolve o mesmo sistema com paredes muito mais rápido que só estêncil/Jacobi, "
     "especialmente em grades grandes. Aqui o ciclo V pré-condiciona o gradiente conjugado (até 120 iterações, tol. 10⁻⁵).",
     size=18)

s = slide("Multigrid na armadilha: CPU × CUDA", "06 / COMPARAÇÃO COM O MESMO MAPA E FONTE",
          "O seguidor estritamente ascendente é o mesmo para os dois campos gravados. "
          "CUDA mede a resolução com sincronização, sem upload da fonte nem leitura para desenho.")
pair(s, ("05-mg-cpu-u-trap", "06-mg-cuda-u-trap"), ("CPU · operador com paredes", "CUDA · operador com paredes"))

s = slide("Wavefront denso em CUDA", "07 / CONVOLUÇÃO TROPICAL · MAPA ABERTO",
          "A versão CUDA do projeto usa min-plus (não soma de produtos) e dois buffers de distância. "
          "Faz um teste de estabilidade a cada 8 níveis e limita a W+H níveis; um labirinto mais longo "
          "pode atingir o limite. Na medição aberta, compare o custo denso em GPU com o wavefront por dilatação no CPU.")
method(s, "07-tropical-cuda-open",
       "Dᵏ⁺¹(p) = min{Dᵏ(p), 1 + min Dᵏ(q)}   q ∈ N₄(p)",
       "Troque soma por mínimo e produto por soma: um estêncil min-plus, com dois buffers.\n"
       "Uma thread por célula relaxa a distância; como no wavefront CPU denso, cada nível varre toda a grade.\n"
       f"Referência: wavefront CPU no mesmo mapa, {timing('01-wavefront-open')}.")

s = slide("Novo problema: custo sem parede", "08 / PÂNTANO · MESMA GEOMETRIA, OUTRA QUALIDADE DE ROTA",
          "A área escura é lama andável, não obstáculo. Para comparar, a circunferência azul é a meta "
          "e a trajetória amarela é a sequência de posições registrada pelo simulador.")
eq(s, 0.62, 1.77, 6.67, "c(p) = 1/e(p)    ·    C(γ) = Σ |Δp| / e(p)", h=0.86)
text(s, 0.64, 2.98, 6.43, 2.74,
     "e = 0: parede. e > 0: passagem possível, mesmo quando lenta.\n"
     "Uma trajetória curta em pixels pode atravessar lama e sair mais cara que outra um pouco mais longa.\n"
     "O calor binário não distingue lama de chão seco. Ele serve aqui de controle.", size=20)
text(s, 0.64, 5.82, 6.7, 0.90, f"Multigrid CPU\n{timing('08-mg-swamp')}", size=12, ink=GOLD, bold=True)
movie(s, "08-mg-swamp", 7.84, 1.58, 5.50)

s = slide("Heat Method: uma distância aproximada", "09 / DIFUSÃO → DIREÇÃO → POISSON",
          "A referência de Crane et al. reconstrói uma distância geodésica aproximada. Esta implementação "
          "faz diferenças em faces da grade e impõe fluxo nulo em paredes. O deslocamento μ regulariza "
          "o modo constante de Neumann. A normalização é não linear; os dois sistemas são lineares.")
eq(s, 0.65, 1.76, 12.0, "1    (I + τL)u ≈ g                      Difundir calor da fonte", h=0.78)
eq(s, 0.65, 2.69, 12.0, "2    X = −∇u / ‖∇u‖                   Normalizar a direção para fora", h=0.78)
eq(s, 0.65, 3.61, 12.0, "3    (L + μI)φ = div X                 Integrar; L ≈ −Δ, φ ≈ −distância", h=0.78)
text(s, 0.67, 4.78, 11.9, 1.82,
     "A divergência combina fluxos de face opostos entre vizinhos. Nas paredes, o fluxo é zero.\n"
     "A difusão e Poisson são lineares; a normalização não é. Com número fixo de ciclos multigrid, "
     "o trabalho por atualização é aproximadamente O(N).", size=20)

s = slide("Heat Method no pântano", "10 / CUSTO APLICADO DEPOIS DE POISSON",
          "O potencial é calculado somente a partir da geometria binária. O agente escolhe um passo "
          "admissível pelo ganho de potencial vezes a facilidade do destino, por distância. "
          "Isso é um viés local de navegação, não uma resolução exata da geodésica ponderada.")
pair(s, ("08-mg-swamp", "09-heat-method-swamp"), ("Calor binário · multigrid", "Heat Method + custo local"))
old, new = results.get(case_key("08-mg-swamp")), results.get(case_key("09-heat-method-swamp"))
if old and new:
    s.notes_slide.notes_text_frame.text += (
        f"\nCusto acumulado observado: {number(old['path_cost'], 1)} no calor binário, "
        f"{number(new['path_cost'], 1)} no Heat Method. Ganho local por passo: Δφ·e(q)/|q−p|."
    )

s = slide("O que foi medido", "11 / TRÊS CARGAS · 45 AMOSTRAS POR CASO · EXCLUI DESENHO E VÍDEO",
          "Cargas leve/média/pesada: 64×64, 256×256 e 1024×1024. Dez atualizações de aquecimento, depois 45 fontes perturbadas. "
          "O cronômetro cobre a atualização do campo; em CUDA a sincronização é incluída e o upload da fonte é excluído. "
          "As capturas são execução visual com meta fixa a 24 FPS; chegada não é a duração do solver.")
headers = ["Carga", "Grade", "Mapa", "Campo", "Backend", "Mediana (ms)", "P95 (ms)", "Chegada"]
data_rows = []
for r in results.values():
    data_rows.append([r.get("load", "—"), r.get("grid", "—"), r["map"], r["mode"], r["backend"],
                      number(r["median_ms"]), number(r["p95_ms"]),
                      r["arrival_frame"] if int(r["arrival_frame"]) >= 0 else "—"])

cost_note = "" if not (old and new) else (
    f"  ·  Custo acumulado no pântano: {number(old['path_cost'], 1)} (calor binário) "
    f"× {number(new['path_cost'], 1)} (Heat Method).")
note = "Campo em ms; chegada em quadros; — indica que não chegou no vídeo." + cost_note

def measurement_table(target_slide, rows, note_text):
    nrows = len(rows) + 1
    row_h = min(0.28, 4.55 / max(nrows, 1))
    table_h = row_h * nrows
    table = target_slide.shapes.add_table(nrows, len(headers), Inches(0.66), Inches(1.66), Inches(12.0), Inches(table_h)).table
    for column, width in zip(table.columns, (0.9, 0.8, 1.2, 2.2, 1.1, 1.8, 1.8, 2.2)):
        column.width = Inches(width)
    all_rows_local = [headers] + rows
    for i, row in enumerate(all_rows_local):
        for j, value in enumerate(row):
            cell = table.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = color(TEAL if i == 0 else (PANEL if i % 2 else "223149"))
            tf = cell.text_frame
            tf.word_wrap = False
            tf.margin_top = Pt(2)
            tf.margin_bottom = Pt(2)
            tf.margin_left = Pt(4)
            tf.margin_right = Pt(3)
            p = tf.paragraphs[0]
            p.space_after = Pt(0)
            run = p.add_run()
            run.text = value
            run.font.name = "Aptos"
            run.font.size = Pt(9 if i == 0 else 10)
            run.font.bold = i == 0
            run.font.color.rgb = color(BG if i == 0 else INK)
    text(target_slide, 0.66, 1.66 + table_h + 0.12, 12.0, 0.45, note_text, size=12, ink=SOFT)

mid = (len(data_rows) + 1) // 2
measurement_table(s, data_rows[:mid], note)
s2 = slide("O que foi medido (continuação)", "11 / TRÊS CARGAS · 45 AMOSTRAS POR CASO · EXCLUI DESENHO E VÍDEO",
           "Continuação da tabela de medições: cargas, modos e chegadas.")
measurement_table(s2, data_rows[mid:], note)

s = slide("Resumo e referências", "12 / O OPERADOR PRECISA REPRESENTAR O PROBLEMA",
          "Os tempos são desta máquina e desta grade, não uma previsão de desempenho universal. "
          "Os vídeos MP4 também são entregues separadamente para visualizadores que não reproduzem mídia incorporada.")
text(s, 0.68, 1.83, 11.90, 2.33,
     "Wavefront resolve a distância discreta. O estêncil explícito mostra a difusão. A FFT resolve de uma vez quando o operador é homogêneo.\n"
     "Paredes quebram a invariância da FFT; o estêncil ponto a ponto respeita a máscara e o multigrid acelera a solução. O pântano exige distinguir passagem possível de passagem barata.",
     size=23)
box(s, 0.67, 4.27, 12.0, 2.36)
text(s, 0.86, 4.48, 11.65, 1.93,
     "Crane, Weischedel & Wardetzky — Geodesics in Heat (2013).\n"
     "Briggs, Henson & McCormick — A Multigrid Tutorial (2000).\n"
     "Frigo & Johnson — The Design and Implementation of FFTW3 (2005).\n"
     "Raylib e FFmpeg para captura; dados e procedimento em slides/README.md.",
     size=18, ink=SOFT)

atlas = MEDIA / "presets.png"
if atlas.exists():
    s = slide("Mapas para reproduzir o experimento", "APÊNDICE / CAPTURA RAYLIB")
    text(s, 0.65, 1.81, 6.4, 2.7,
         "Passe o nome do mapa no lugar do arquivo de imagem.\n"
         "Abertura, cavernas, armadilha em U, retângulos e labirinto isolam a geometria.\n"
         "Colinas mostram gradientes suaves. O pântano destaca o desvio por custo sem introduzir paredes.",
         size=21)
    eq(s, 0.65, 5.12, 6.65, "./procimg.bin --movement heat-method swamp", h=0.94, size=17)
    h = 5.47
    s.shapes.add_picture(str(atlas), Inches(7.79), Inches(1.57), Inches(h * 720 / 816), Inches(h))

deck.save(OUT)
print(OUT)
