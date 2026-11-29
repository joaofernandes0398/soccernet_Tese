"""Duas figuras agrupadas para o Cap. 4 (substituem a vista vídeo a vídeo).
fig_numero_faixas: vídeos de cada subconjunto por faixa de ganho no número (mesmas faixas da Tab. 4.2).
fig_equipa_causas: vídeos que mudam na equipa (|delta| > 1 pp), agrupados pela causa.
Lê nosso_out/TABELA_VIDEO_A_VIDEO_conf.csv. Escreve PDF+PNG em FIG_OUT."""
import csv, os, collections
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

CSV = "/home/joao/soccernet/nosso_out/TABELA_VIDEO_A_VIDEO_conf.csv"
OUT = os.environ.get("FIG_OUT", "/home/joao/soccernet/tese/rever_figuras")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#777", "axes.linewidth": 0.6,
                     "xtick.color": "#444", "ytick.color": "#222", "axes.labelcolor": "#222",
                     "pdf.fonttype": 42, "ps.fonttype": 42})
COR = {"test": "#0072B2", "valid": "#E69F00", "train": "#009E73"}
NOME = {"test": "Teste", "valid": "Validação", "train": "Treino"}
ORDEM = ("test", "valid", "train")
rows = list(csv.DictReader(open(CSV)))
GAP = dict(edgecolor="white", linewidth=0.8)

# ---------- Figura A: número, faixas de ganho por subconjunto ----------
FAIXAS = [("Empate (±1 pp)", "#c9c8c4", lambda d: abs(d) <= 1),
          ("+1 a +10", "#86b6ef", lambda d: 1 < d <= 10),
          ("+10 a +20", "#5598e7", lambda d: 10 < d <= 20),
          ("+20 a +30", "#2a78d6", lambda d: 20 < d <= 30),
          ("+30 a +40", "#1c5cab", lambda d: 30 < d <= 40),
          ("Mais de +40", "#104281", lambda d: d > 40)]
cont = {s: [0] * len(FAIXAS) for s in ORDEM}
for r in rows:
    d = float(r["numero_nosso"]) - float(r["numero_original"])
    assert d >= -1, r["video"]  # nenhuma regressão, como na Tab. 4.2
    for i, (_, _, f) in enumerate(FAIXAS):
        if f(d):
            cont[r["split"]][i] += 1
            break
tot = [sum(cont[s][i] for s in ORDEM) for i in range(len(FAIXAS))]
print("faixas (total):", dict(zip([f[0] for f in FAIXAS], tot)))

fig, ax = plt.subplots(figsize=(6.3, 2.5))
for y, s in enumerate(ORDEM):
    n = sum(cont[s]); left = 0
    for i, (nome, cor, _) in enumerate(FAIXAS):
        k = cont[s][i]
        if not k: continue
        w = 100 * k / n
        ax.barh(y, w, left=left, height=0.62, color=cor, **GAP)
        if w >= 4:
            ax.text(left + w / 2, y, str(k), ha="center", va="center", fontsize=8,
                    color="white" if i >= 3 else "#1a1a1a")
        left += w
ax.set_yticks(range(len(ORDEM)))
ax.set_yticklabels([f"{NOME[s]} ({sum(cont[s])} vídeos)" for s in ORDEM])
ax.invert_yaxis()
ax.set_xlim(0, 100); ax.set_xlabel("Vídeos do subconjunto (%)")
ax.xaxis.grid(True, color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
_h = [Patch(facecolor=c, label=n) for n, c, _ in FAIXAS]
ax.legend(handles=[_h[i] for i in (0, 3, 1, 4, 2, 5)],  # lê-se por linhas
          title="Ganho de exatidão face à baseline (pp)", title_fontsize=8,
          loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3, frameon=False,
          fontsize=7.5, handlelength=1.2, columnspacing=1.0)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig_numero_faixas.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.04)
plt.close(fig)

# ---------- Figura B: equipa, vídeos que mudam agrupados pela causa ----------
def causa(r):
    vb, vn = r["visual_baseline"], r["visual_nosso"]
    if vb == "NOK-função": return "amarelo"
    if "invertida" in vb: return "anot"
    if vb == "NOK-lado" and vn.startswith("OK"): return "lado"
    if vn == "NOK-lado": return "lado_novo"
    if vn == "NOK-grupo" and not vb.startswith("NOK"): return "colapso"
    if vb == "NOK-grupo" and vn.startswith("OK"): return "grupo"
    return "poucos"

grupos = collections.defaultdict(lambda: collections.Counter())
for r in rows:
    d = float(r["equipa_nosso"]) - float(r["equipa_original"])
    if abs(d) <= 1: continue
    sentido = "melhora" if d > 0 else "piora"
    c = causa(r)
    if sentido == "piora" and c == "grupo": c = "poucos"  # SNGS-075: visualmente corrigido, perde 1 tracklet
    grupos[(sentido, c)][r["split"]] += 1

LINHAS = [("melhora", "lado", "Lado do campo corrigido"),
          ("melhora", "grupo", "Agrupamento corrigido"),
          ("melhora", "poucos", "Poucos tracklets corrigidos (1 a 7)"),
          ("melhora", "amarelo", "Equipa de amarelo: melhora sem resolver"),
          ("melhora", "anot", "Anotação invertida: melhoria aparente (SNGS-197)"),
          ("piora", "amarelo", "Equipa de amarelo"),
          ("piora", "poucos", "1 a 3 tracklets na equipa errada"),
          ("piora", "colapso", "Agrupamento colapsado (SNGS-069)"),
          ("piora", "lado_novo", "Lado trocado (SNGS-113)")]
n_mel = sum(sum(grupos[(s, c)].values()) for s, c, _ in LINHAS if s == "melhora")
n_pio = sum(sum(grupos[(s, c)].values()) for s, c, _ in LINHAS if s == "piora")
print("equipa: melhoram", n_mel, "pioram", n_pio,
      {f"{s}/{c}": dict(grupos[(s, c)]) for s, c, _ in LINHAS})

fig, ax = plt.subplots(figsize=(6.3, 3.6))
ys, y = [], 0
for i, (s, c, _) in enumerate(LINHAS):
    if i == 5: y += 0.9  # espaço entre os dois blocos
    ys.append(y); y += 1
for yy, (s, c, nome) in zip(ys, LINHAS):
    left = 0
    for sp in ORDEM:
        k = grupos[(s, c)][sp]
        if k:
            ax.barh(yy, k, left=left, height=0.62, color=COR[sp], **GAP); left += k
    ax.text(left + 0.3, yy, str(left), va="center", ha="left", fontsize=8, color="#1a1a1a")
ax.set_yticks(ys); ax.set_yticklabels([n for _, _, n in LINHAS], fontsize=8)
ax.invert_yaxis()
ax.text(-0.01, ys[0] - 0.75, f"Melhoram ({n_mel} vídeos)", transform=ax.get_yaxis_transform(),
        ha="right", va="center", fontsize=8.5, fontweight="bold")
ax.text(-0.01, ys[5] - 0.75, f"Pioram ({n_pio} vídeos)", transform=ax.get_yaxis_transform(),
        ha="right", va="center", fontsize=8.5, fontweight="bold")
ax.set_xlabel("Número de vídeos")
ax.xaxis.grid(True, color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
ax.set_xlim(0, max(sum(grupos[(s, c)].values()) for s, c, _ in LINHAS) + 2)
ax.xaxis.set_major_locator(MaxNLocator(integer=True))
ax.legend(handles=[Patch(facecolor=COR[s], label=NOME[s].lower()) for s in ORDEM],
          loc="lower right", bbox_to_anchor=(1, 1.0), frameon=False, fontsize=8, ncol=3)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig_equipa_causas.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.04)
plt.close(fig)
