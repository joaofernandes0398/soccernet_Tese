"""Figura do Cap. 4 (Secção 4.3.2): GS-HOTA por vídeo, baseline contra sistema proposto (159 vídeos).
Valores lidos da Tabela A.1 (Attachments.tex)."""
import os, re
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
SRC = "/home/joao/soccernet/tese/overleaf_final/Chapters/Attachments.tex"
OUT = os.environ.get("FIG_OUT", "/home/joao/soccernet/tese/rever_figuras")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#777", "axes.linewidth": 0.6})
rows = []
for l in open(SRC, encoding="utf-8"):
    m = re.match(r"\s*(SNGS-\d+) & (\w+ção|\w+) & ([\d.]+) & ([\d.]+) & ([\d.]+) & ([\d.]+) & ([\d.]+) & ([\d.]+) &", l)
    if m:
        rows.append((m.group(1), m.group(2), float(m.group(7)), float(m.group(8))))
print(len(rows))
COR = {"teste": "#0072B2", "validação": "#E69F00", "treino": "#009E73"}
fig, ax = plt.subplots(figsize=(5.6, 5.0))
ax.plot([0, 90], [0, 90], color="#999", lw=0.8, ls="--", zorder=1)
ax.text(78, 74, "igual à baseline", rotation=45, fontsize=7, color="#777", ha="center", va="top")
for sp in ("teste", "validação", "treino"):
    xs = [b for _, s, b, p in rows if s == sp]; ys = [p for _, s, b, p in rows if s == sp]
    ax.scatter(xs, ys, s=16, color=COR[sp], alpha=0.85, edgecolor="white", lw=0.4, label=f"{sp} ({len(xs)} vídeos)", zorder=3)
abaixo = [(v, b, p) for v, s, b, p in rows if p < b - 1]
for v, b, p in abaixo:
    ax.annotate(v.replace("SNGS-", ""), (b, p), xytext=(4, -3), textcoords="offset points", fontsize=6.5, color="#B2182B")
print("abaixo:", abaixo, "acima:", sum(p > b + 1 for _, _, b, p in rows))
ax.set_xlim(0, 90); ax.set_ylim(0, 90); ax.set_aspect("equal")
ax.set_xlabel("GS-HOTA da baseline (%)"); ax.set_ylabel("GS-HOTA do sistema proposto (%)")
ax.grid(color="#eee", lw=0.5); ax.set_axisbelow(True)
ax.legend(loc="upper left", frameon=False, fontsize=7.5)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig_gshota_por_video.{ext}", bbox_inches="tight", dpi=220)
