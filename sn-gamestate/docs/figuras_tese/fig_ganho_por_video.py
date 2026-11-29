"""Figura do Cap. 4 (Secção 4.3.2): ganho de GS-HOTA de cada vídeo (sistema proposto menos baseline),
por ordem crescente. Valores da Tabela A.1 (Attachments.tex)."""
import os, re
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
SRC = "/home/joao/soccernet/tese/overleaf_final/Chapters/Attachments.tex"
OUT = os.environ.get("FIG_OUT", "/home/joao/soccernet/tese/rever_figuras")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#777", "axes.linewidth": 0.6})
rows = []
for l in open(SRC, encoding="utf-8"):
    m = re.match(r"\s*SNGS-(\d+) & \S+ & [\d.]+ & [\d.]+ & [\d.]+ & [\d.]+ & ([\d.]+) & ([\d.]+) &", l)
    if m:
        rows.append((m.group(1), float(m.group(3)) - float(m.group(2))))
rows.sort(key=lambda r: r[1])
g = [r[1] for r in rows]
cor = ["#B2182B" if x < -1 else ("#BBBBBB" if x <= 1 else "#4A7FB5") for x in g]
fig, ax = plt.subplots(figsize=(6.3, 2.9))
ax.bar(range(len(g)), g, color=cor, width=1.0)
ax.axhline(0, color="#333", lw=0.7)
neg = [v for v, x in rows if x < -1]
ax.annotate("SNGS-" + ", ".join(neg), xy=(3, -12), xytext=(14, -18), fontsize=7, color="#B2182B",
            va="center", arrowprops=dict(arrowstyle="-", color="#B2182B", lw=0.7))
ax.set_xlim(-1, len(g)); ax.set_xticks([]); ax.set_ylim(-26, 50)
ax.set_xlabel("Os 159 vídeos, ordenados pelo ganho"); ax.set_ylabel("Ganho de GS-HOTA (pontos)")
ax.yaxis.grid(color="#eee", lw=0.5); ax.set_axisbelow(True)
n = lambda f: sum(f(x) for x in g)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#4A7FB5", label=f"melhora mais de 1 ponto ({n(lambda x: x > 1)} vídeos)"),
                   Patch(color="#BBBBBB", label=f"diferença até 1 ponto ({n(lambda x: -1 <= x <= 1)})"),
                   Patch(color="#B2182B", label=f"piora mais de 1 ponto ({n(lambda x: x < -1)})")],
          loc="upper left", frameon=False, fontsize=7.5)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig_ganho_por_video.{ext}", bbox_inches="tight", dpi=220)
import statistics as s; print(len(g), s.median(g), max(rows, key=lambda r: r[1]))
