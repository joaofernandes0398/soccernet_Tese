"""Figura do Cap. 4 (Secção 4.2.4): a regra da posição média sobre a anotação dos 160 vídeos.
Para cada vídeo, diferença entre a posição horizontal média dos jogadores anotados como right e como left
(positiva quando a regra concorda com a anotação). Assinala os casos em que discorda e separa os de
anotação invertida (guarda-redes do lado oposto ao dos seus jogadores de campo)."""
import os, json, glob
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.environ.get("FIG_OUT", "/home/joao/soccernet/tese/rever_figuras")
INV = {"SNGS-126", "SNGS-131", "SNGS-197", "SNGS-092", "SNGS-111"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#777", "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "ps.fonttype": 42})
rows = []
for f in sorted(glob.glob("/home/joao/soccernet/data/SoccerNetGS/*/SNGS-*/Labels-GameState.json")):
    v = f.split("/")[-2]; split = f.split("/")[-3]
    if split not in ("train", "valid", "test"):
        continue
    xs = {"left": [], "right": []}
    for a in json.load(open(f))["annotations"]:
        at = a.get("attributes") or {}
        if a.get("supercategory") != "object" or at.get("role") != "player" or at.get("team") not in xs:
            continue
        x = (a.get("bbox_pitch") or {}).get("x_bottom_middle")
        if x is not None and abs(x) <= 60:
            xs[at["team"]].append(x)
    if xs["left"] and xs["right"]:
        rows.append((v, split, np.mean(xs["right"]) - np.mean(xs["left"])))
print(len(rows), "vídeos")
rows.sort(key=lambda r: r[2])
dis = [r for r in rows if r[2] <= 0]
print("discordam:", [(r[0], round(r[2], 2)) for r in dis])

fig, ax = plt.subplots(figsize=(6.3, 2.9))
d = np.array([r[2] for r in rows])
cor = ["#CC3311" if r[0] in INV else ("#EE7733" if r[2] <= 0 else "#9DB4C8") for r in rows]
ax.bar(range(len(rows)), d, color=cor, width=0.85)
ax.axhline(0, color="#222", lw=0.7)
ax.set_xlim(-1, len(rows))
ax.set_xticks([])
ax.set_xlabel(f"Os {len(rows)} vídeos anotados, ordenados pela diferença")
ax.set_ylabel("Média right − média left (m)")
ax.yaxis.grid(True, color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)
h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#9DB4C8", "#EE7733", "#CC3311")]
ax.legend(h, ["a regra concorda com a anotação", "a regra erra, médias a menos de 1 m (038, 195)",
              "a anotação está invertida (092, 111, 126, 131, 197)"], frameon=False, fontsize=7.5, loc="upper left")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig_lado_anotacao.{ext}", bbox_inches="tight", dpi=200)
print("ok")
