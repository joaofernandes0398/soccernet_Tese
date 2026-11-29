"""Figura do Cap. 3 (Secção 3.3.2): o histograma HSV do reagrupamento de resgate para quatro equipamentos.
Cálculo igual a _torso_color_hist (tracklet_team_clustering_api.py): região _TORSO_BOX da caixa,
sem os píxeis de relva (_GRASS_HSV), 8 intervalos por canal."""
import os
import cv2, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = "/home/joao/soccernet/data/SoccerNetGS"
OUT = os.environ.get("FIG_OUT", "/home/joao/soccernet/tese/rever_figuras")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#777",
                     "axes.linewidth": 0.6})
CASOS = [("SNGS-093, verde e branco", "valid/SNGS-093/img1/000301.jpg", (950, 774, 127, 201)),
         ("SNGS-093, azul", "valid/SNGS-093/img1/000301.jpg", (945, 613, 101, 166)),
         ("SNGS-101, vermelho", "train/SNGS-101/img1/000301.jpg", (241, 612, 60, 120)),
         ("SNGS-101, azul-escuro", "train/SNGS-101/img1/000301.jpg", (1669, 589, 59, 134))]
HUE = [cv2.cvtColor(np.uint8([[[int((i + 0.5) * 180 / 8), 200, 220]]]), cv2.COLOR_HSV2RGB)[0, 0] / 255 for i in range(8)]

fig, axes = plt.subplots(len(CASOS), 4, figsize=(6.3, 6.6), gridspec_kw={"width_ratios": [0.55, 1, 1, 1]})
for r, (nome, f, (x, y, w, h)) in enumerate(CASOS):
    im = cv2.imread(f"{D}/{f}")
    crop = im[y:y + h, x:x + w]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    x0, y0 = int(0.20 * w), int(0.12 * h); x1, y1 = x0 + int(0.60 * w), y0 + int(0.40 * h)
    box = np.zeros((h, w), bool); box[y0:y1, x0:x1] = True
    grass = (hsv[..., 0] >= 30) & (hsv[..., 0] <= 90) & (hsv[..., 1] >= 50) & (hsv[..., 2] >= 40)
    mask = (box & ~grass).astype(np.uint8)
    print(nome, "píxeis usados", int(mask.sum()), "de", int(box.sum()))
    a = axes[r, 0]
    show = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).copy()
    show[box & grass] = (230, 0, 230)
    a.imshow(show)
    a.add_patch(plt.Rectangle((x0 - .5, y0 - .5), x1 - x0, y1 - y0, fill=False, ec="#FFD400", lw=1.2))
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_visible(False)
    a.set_title(nome, fontsize=8, loc="left", x=-0.1)
    for c, (lo, hi, rot, cor) in enumerate([(0, 180, "matiz (H)", HUE), (0, 256, "saturação (S)", None),
                                           (0, 256, "valor (V)", None)]):
        hh = cv2.calcHist([hsv], [c], mask, [8], [lo, hi]).flatten(); hh = hh / hh.sum()
        a = axes[r, c + 1]
        cols = cor if cor is not None else [plt.cm.Greys(0.25 + 0.09 * i) for i in range(8)]
        a.bar(range(1, 9), hh, color=cols, edgecolor="#555", linewidth=0.4, width=0.85)
        a.set_ylim(0, 1); a.set_xticks(range(1, 9)); a.tick_params(labelsize=6.5)
        a.set_yticks([0, 0.5, 1]) if c == 0 else a.set_yticks([])
        if r == 0:
            a.set_title(rot, fontsize=8.5)
        print(nome, rot, np.round(hh, 2))
fig.tight_layout(h_pad=1.2, w_pad=0.6)
os.makedirs(OUT, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig_descritor_exemplos.{ext}", bbox_inches="tight", dpi=220)
print("ok")
