"""Figura do Cap. 4 (Secção 4.3.2): vídeos agrupados pelo GS-HOTA da baseline; para cada grupo, a média
da baseline e do sistema proposto. Valores da Tabela A.1 (Attachments.tex)."""
import os, re
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
SRC = "/home/joao/soccernet/tese/overleaf_final/Chapters/Attachments.tex"
OUT = os.environ.get("FIG_OUT", "/home/joao/soccernet/tese/rever_figuras")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#777", "axes.linewidth": 0.6})
rows = []
for l in open(SRC, encoding="utf-8"):
    m = re.match(r"\s*SNGS-\d+ & \S+ & [\d.]+ & [\d.]+ & [\d.]+ & [\d.]+ & ([\d.]+) & ([\d.]+) &", l)
    if m: rows.append((float(m.group(1)), float(m.group(2))))
G = [(0, 20, "abaixo de 20%"), (20, 30, "20% a 30%"), (30, 40, "30% a 40%"), (40, 101, "40% ou mais")]
b, p, n, lab = [], [], [], []
for lo, hi, t in G:
    s = [(x, y) for x, y in rows if lo <= x < hi]
    b.append(np.mean([x for x, _ in s])); p.append(np.mean([y for _, y in s])); n.append(len(s))
    lab.append(f"{t}\n({len(s)} vídeos)")
x = np.arange(len(G)); w = 0.36
fig, ax = plt.subplots(figsize=(6.3, 3.0))
r1 = ax.bar(x - w / 2, b, w, color="#BBBBBB", label="baseline")
r2 = ax.bar(x + w / 2, p, w, color="#0072B2", label="sistema proposto")
for i in range(len(G)):
    ax.text(x[i] - w / 2, b[i] + 1, f"{b[i]:.1f}", ha="center", fontsize=7.5, color="#555")
    ax.text(x[i] + w / 2, p[i] + 1, f"{p[i]:.1f}", ha="center", fontsize=7.5, color="#0072B2", fontweight="bold")
    ax.text(x[i], max(b[i], p[i]) + 7, f"+{p[i] - b[i]:.1f}", ha="center", fontsize=8, color="#222")
ax.set_xticks(x); ax.set_xticklabels(lab)
ax.set_xlabel("GS-HOTA do vídeo na baseline"); ax.set_ylabel("GS-HOTA médio (%)")
ax.set_ylim(0, 72); ax.yaxis.grid(color="#eee", lw=0.5); ax.set_axisbelow(True)
ax.legend(loc="upper left", frameon=False, fontsize=7.5)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig_ganho_grupos.{ext}", bbox_inches="tight", dpi=220)
print(n, [round(v, 1) for v in b], [round(v, 1) for v in p], [round(q - a, 1) for a, q in zip(b, p)])
