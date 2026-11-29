"""Figura do Cap. 4 (Secção 4.2.2): fração das deteções de jogadores no grupo menor do agrupamento,
antes da verificação, nos 159 vídeos (team_exp/degen.json, campo fd)."""
import os, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = os.environ.get("FIG_OUT", "/home/joao/soccernet/tese/rever_figuras")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#777", "axes.linewidth": 0.6})
d = json.load(open("/home/joao/soccernet/team_exp/degen.json"))
fd = np.array([x["fd"] * 100 for x in d])
am = np.array([39 <= int(x["v"][5:]) <= 58 for x in d])
bins = np.arange(0, 52, 2)
grupos = [(fd[fd < 8], "#B2182B", f"verificação dispara ({(fd < 8).sum()} vídeos)"),
          (fd[(fd >= 8) & am], "#E69F00", f"aceite, vídeos da equipa de amarelo ({((fd >= 8) & am).sum()})"),
          (fd[(fd >= 8) & ~am], "#9DB4CC", f"aceite, restantes vídeos ({((fd >= 8) & ~am).sum()})")]
fig, ax = plt.subplots(figsize=(6.3, 2.9))
ax.hist([g[0] for g in grupos], bins=bins, stacked=True, color=[g[1] for g in grupos],
        label=[g[2] for g in grupos], edgecolor="white", lw=0.5)
ax.axvline(8, color="#222", lw=1.0, ls="--")
ax.text(8.6, ax.get_ylim()[1] * 0.55, "limiar 8%", fontsize=7.5, va="top")
ax.set_xlabel("Deteções de jogadores no grupo menor (%)"); ax.set_ylabel("Vídeos")
ax.set_xlim(0, 51); ax.yaxis.grid(color="#eee", lw=0.5); ax.set_axisbelow(True)
ax.legend(loc="upper left", bbox_to_anchor=(0.3, 1.0), frameon=False, fontsize=7.5)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig_grupo_menor.{ext}", bbox_inches="tight", dpi=220)
print(sorted(fd)[:12], np.median(fd[fd >= 8]))
