"""Figura do Cap. 4: o filtro de relva do agrupamento de resgate no SNGS-069 (frame 219).
Aplica exatamente _TORSO_BOX e _GRASS_HSV de tracklet_team_clustering_api.py a um jogador de cada equipa
e mostra a fração do tronco retirada como relva."""
import os
import cv2, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.environ.get("FIG_OUT", "/home/joao/soccernet/tese/rever_figuras")
D = "/home/joao/soccernet/data/SoccerNetGS/train"
TORSO = (0.20, 0.12, 0.60, 0.40)
(H_LO, H_HI), S_MIN, V_MIN = (30, 90), 50, 40
JOG = [("SNGS-069\nverde e branco", "SNGS-069/img1/000219.jpg", (295, 734, 98, 169)),
       ("SNGS-069\nbranco", "SNGS-069/img1/000219.jpg", (1325, 552, 57, 122)),
       ("SNGS-077\nverde e branco", "SNGS-077/img1/000501.jpg", (424, 570, 48, 113)),
       ("SNGS-101\nvermelho", "SNGS-101/img1/000301.jpg", (241, 612, 60, 120))]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})

fig, axes = plt.subplots(4, 3, figsize=(6.3, 8.4), gridspec_kw={"width_ratios": [1, 1.1, 1.1]})
for r, (nome, fimg, (x, y, w, h)) in enumerate(JOG):
    im = cv2.imread(f"{D}/{fimg}")
    crop = im[y:y + h, x:x + w].copy()
    fx, fy, fw, fh = TORSO
    x0, y0 = int(fx * w), int(fy * h); x1, y1 = x0 + max(2, int(fw * w)), y0 + max(2, int(fh * h))
    torso = crop[y0:y1, x0:x1]
    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
    grass = (hsv[..., 0] >= H_LO) & (hsv[..., 0] <= H_HI) & (hsv[..., 1] >= S_MIN) & (hsv[..., 2] >= V_MIN)
    frac = grass.mean()
    print(nome, f"{100*frac:.0f}% do tronco retirado")
    show = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    a = axes[r, 0]; a.imshow(show)
    a.add_patch(plt.Rectangle((x0 - .5, y0 - .5), x1 - x0, y1 - y0, fill=False, ec="#FFD400", lw=1.6))
    a.set_ylabel(nome, fontsize=9)
    t = cv2.cvtColor(torso, cv2.COLOR_BGR2RGB)
    axes[r, 1].imshow(t, interpolation="nearest")
    m = t.copy(); m[grass] = (230, 0, 230)
    axes[r, 2].imshow(m, interpolation="nearest")
    axes[r, 2].text(0.5, -0.08, f"{100*frac:.0f}% do tronco retirado como relva", transform=axes[r, 2].transAxes,
                    ha="center", va="top", fontsize=9, fontweight="bold")
    for a in axes[r]:
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values(): s.set_visible(False)
for a, t in zip(axes[0], ["Recorte e região do tronco", "Tronco", "Píxeis tratados como relva (magenta)"]):
    a.set_title(t, fontsize=9)
fig.tight_layout(h_pad=2.6)
os.makedirs(OUT, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig_relva_069.{ext}", bbox_inches="tight", dpi=200)
print("ok")
