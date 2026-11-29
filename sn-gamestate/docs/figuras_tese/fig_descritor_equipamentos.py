"""Figura do Cap. 3 (Secção 3.3.1): o descritor de cor (24 valores HSV + 3 Lab) para três equipamentos.
Como o mapa do tronco do PRTreID não é guardado no estado, o tronco é aproximado pela mesma elipse da
Figura 3.7 (centro a 40% da altura, eixos de 85% da largura e 42% da altura). Serve para mostrar o formato."""
import os
import cv2, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = "/home/joao/soccernet/data/SoccerNetGS"
OUT = os.environ.get("FIG_OUT", "/home/joao/soccernet/tese/rever_figuras")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#777",
                     "axes.linewidth": 0.6})
CASOS = [("SNGS-121, branco", "test/SNGS-121/img1/000301.jpg", (1192, 731, 119, 251)),
         ("SNGS-133, vermelho e preto", "test/SNGS-133/img1/000401.jpg", (1140, 547, 42, 147)),
         ("SNGS-050, amarelo", "valid/SNGS-050/img1/000501.jpg", (282, 757, 49, 129))]
COR = ["#2a78d6"] * 8 + ["#6ea0e3"] * 8 + ["#a9c6ef"] * 8

fig, axes = plt.subplots(len(CASOS), 4, figsize=(6.3, 5.6), gridspec_kw={"width_ratios": [0.55, 0.55, 2.6, 0.7]})
for r, (nome, f, (x, y, w, h)) in enumerate(CASOS):
    crop = cv2.imread(f"{D}/{f}")[y:y + h, x:x + w]
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV); lab = cv2.cvtColor(crop, cv2.COLOR_BGR2Lab)
    mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(mask, (w // 2, int(0.40 * h)), (int(0.425 * w), int(0.21 * h)), 0, 0, 360, 1, -1)
    hist = []
    for c, hi in enumerate((180, 256, 256)):
        hh = cv2.calcHist([hsv], [c], mask, [8], [0, hi]).flatten(); hist.append(hh / hh.sum())
    hist = np.concatenate(hist)
    media = lab[mask > 0].mean(0).astype(np.uint8)
    swatch = cv2.cvtColor(media.reshape(1, 1, 3), cv2.COLOR_Lab2RGB)[0, 0]
    a = axes[r, 0]; a.imshow(rgb); a.set_title(nome, fontsize=8, loc="left", x=0, pad=4)
    sel = rgb.copy(); sel[mask == 0] = (235, 235, 232)
    b = axes[r, 1]; b.imshow(sel)
    for ax in (a, b):
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(False)
    c = axes[r, 2]
    c.bar(range(24), hist, color=COR, width=0.8)
    for i in (8, 16): c.axvline(i - 0.5, color="#ccc", lw=0.8)
    c.set_xticks([3.5, 11.5, 19.5]); c.set_xticklabels(["matiz (H)", "saturação (S)", "valor (V)"], fontsize=7.5)
    c.set_ylim(0, 1); c.set_yticks([0, 0.5, 1]); c.tick_params(labelsize=7)
    c.yaxis.grid(True, color="#eee", lw=0.5); c.set_axisbelow(True)
    d = axes[r, 3]; d.imshow(np.full((10, 10, 3), swatch, np.uint8)); d.set_xticks([]); d.set_yticks([])
    for s in d.spines.values(): s.set_edgecolor("#999")
    d.set_xlabel("cor média\n(Lab)", fontsize=7.5)
    print(nome, np.round(hist, 2), media)
axes[0, 1].set_xlabel("tronco", fontsize=7.5)
axes[1, 1].set_xlabel("tronco", fontsize=7.5)
axes[2, 1].set_xlabel("tronco", fontsize=7.5)
axes[0, 2].set_title("histogramas HSV, 3 × 8 intervalos = 24 valores", fontsize=8)
fig.tight_layout(h_pad=1.4, w_pad=0.8)
os.makedirs(OUT, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig_descritor_equipamentos.{ext}", bbox_inches="tight", dpi=220)
print("ok")
