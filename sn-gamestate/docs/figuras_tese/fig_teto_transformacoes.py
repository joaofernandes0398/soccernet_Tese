"""Figura do Cap. 4 (Secção 4.1.2): as transformações testadas no teto da abordagem, num tracklet difícil.
Em cima, recortes originais; a meio, os mesmos com realce de contraste por CLAHE (canal L do espaço Lab);
à direita, todos os recortes do tracklet numa só imagem em grelha. Ilustração com os recortes regenerados
em vlm_bench/exemplos (SNGS-196, tracklet 96, anotado com o 14)."""
import os, json
import cv2, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

B = "/home/joao/soccernet/vlm_bench/exemplos/recortes/SNGS-196"
OUT = os.environ.get("FIG_OUT", "/home/joao/soccernet/tese/rever_figuras")
TID = 96
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42, "ps.fonttype": 42})
meta = json.load(open(f"{B}/janelas.json"))
recs = []
for w in meta["janelas"]:
    if w["tid"] == TID:
        recs += w["recortes"]
recs = list(dict.fromkeys(recs))
print(len(recs), "recortes")
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


def realce(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


sel = [recs[i] for i in np.linspace(0, len(recs) - 1, 4).round().astype(int)]
fig = plt.figure(figsize=(6.3, 3.0))
gs = fig.add_gridspec(2, 6, width_ratios=[1, 1, 1, 1, 0.25, 3.2], wspace=0.12, hspace=0.25)
for k, r in enumerate(sel):
    im = cv2.imread(f"{B}/{r}")
    for row, img in enumerate((im, realce(im))):
        a = fig.add_subplot(gs[row, k])
        a.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), interpolation="bilinear")
        a.set_xticks([]); a.set_yticks([])
        if k == 0:
            a.set_ylabel(["Original", "CLAHE"][row], fontsize=8.5)
# grelha com todos os recortes do tracklet, redimensionados para a mesma altura
H, W = 48, 40
cols = 6
rows = int(np.ceil(len(recs) / cols))
grid = np.full((rows * H, cols * W, 3), 255, np.uint8)
for i, r in enumerate(recs):
    im = cv2.resize(cv2.imread(f"{B}/{r}"), (W, H), interpolation=cv2.INTER_LINEAR)
    y, x = divmod(i, cols)
    grid[y * H:(y + 1) * H, x * W:(x + 1) * W] = im
a = fig.add_subplot(gs[:, 5])
a.imshow(cv2.cvtColor(grid, cv2.COLOR_BGR2RGB), interpolation="bilinear")
a.set_xticks([]); a.set_yticks([])
a.set_title(f"Grelha com os {len(recs)} recortes do tracklet", fontsize=8.5)
for ax in fig.axes:
    for s in ax.spines.values(): s.set_edgecolor("#999"); s.set_linewidth(0.6)
os.makedirs(OUT, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig_teto_transformacoes.{ext}", bbox_inches="tight", dpi=220)
print("ok")
