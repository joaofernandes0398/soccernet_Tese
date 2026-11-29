"""Figura para o Cap. 4: exatidão por tracklet ao longo das versões dos dois módulos (159 vídeos).
Valores das Tabelas 4.1 e 4.8 (final e baseline) e das versões intermédias registadas:
número, primeira versão sem confiança 2131/5638 (41.7/37.1/35.3 por subconjunto);
equipa, versão antes da verificação do agrupamento colapsado 91.2% (95.8/81.9/94.3).
Escreve fig_cronologia.pdf/png em FIG_OUT."""
import os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.environ.get("FIG_OUT", "/home/joao/soccernet/tese/rever_figuras")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#777", "axes.linewidth": 0.6,
                     "xtick.color": "#444", "ytick.color": "#222", "axes.labelcolor": "#222",
                     "pdf.fonttype": 42, "ps.fonttype": 42})
COR = {"Teste": "#0072B2", "Validação": "#E69F00", "Treino": "#009E73"}

PAINEIS = [
    ("Número da camisola",
     ["Baseline\n(MMOCR)", "Qwen2.5-VL,\nvoto simples", "Com confiança\n(final)"],
     {"Teste": [19.2, 41.7, 46.8], "Validação": [15.8, 37.1, 41.8], "Treino": [12.0, 35.3, 39.8]},
     [15.3, 37.8, 42.6], (0, 60)),
    ("Equipa e lado do campo",
     ["Baseline", "Cor, cascata\ne guarda-redes", "Com verificação\n(final)"],
     {"Teste": [85.4, 95.8, 96.4], "Validação": [66.1, 81.9, 86.9], "Treino": [94.5, 94.3, 94.3]},
     [83.5, 91.2, 92.8], (60, 100)),
]

fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.0))
for ax, (titulo, etapas, por_conj, total, ylim) in zip(axes, PAINEIS):
    x = range(len(etapas))
    for nome, v in por_conj.items():
        ax.plot(x, v, marker="o", ms=3.5, lw=1.2, color=COR[nome], label=nome)
    ax.plot(x, total, marker="o", ms=5, lw=2.2, color="#222", label="Total (159 vídeos)", zorder=5)
    for xi, t in zip(x, total):
        ax.annotate(f"{t:.1f}", (xi, t), textcoords="offset points", xytext=(13, -11),
                    ha="center", fontsize=8, fontweight="bold", color="#222",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9), zorder=6)
    ax.set_xticks(list(x)); ax.set_xticklabels(etapas, fontsize=7.5)
    ax.set_xlim(-0.35, len(etapas) - 0.55)
    ax.set_ylim(*ylim)
    ax.set_title(titulo, fontsize=9, fontweight="bold", loc="left")
    ax.yaxis.grid(True, color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)
axes[0].set_ylabel("Exatidão por tracklet (%)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.07, 1, 1))
os.makedirs(OUT, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig_cronologia.{ext}", bbox_inches="tight", dpi=200)
print("ok")
