"""Figura do Cap. 3 (Secção 3.2.3): recortes da região dorsal de quatro tracklets ao longo do tempo, em
vídeos diferentes. Recortes de vlm_bench/exemplos (extrai_recortes.py, igual ao módulo final)."""
import os, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

B = "/home/joao/soccernet/vlm_bench/exemplos/recortes"
OUT = os.environ.get("FIG_OUT", "/home/joao/soccernet/tese/rever_figuras")
N = 8
CASOS = [("SNGS-121", 24, "36"), ("SNGS-133", 75, "26"), ("SNGS-188", 2, "62"), ("SNGS-196", 26, "16")]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42, "ps.fonttype": 42})

fig, axes = plt.subplots(len(CASOS), N, figsize=(6.3, 5.4))
for r, (v, tid, num) in enumerate(CASOS):
    meta = json.load(open(f"{B}/{v}/janelas.json"))
    recs = []
    for w in meta["janelas"]:
        if w["tid"] == tid:
            recs += w["recortes"]
    recs = sorted(set(recs))
    sel = [recs[i] for i in np.linspace(0, len(recs) - 1, N).round().astype(int)]
    hs = []
    for k, rc in enumerate(sel):
        im = Image.open(f"{B}/{v}/{rc}").convert("RGB")
        hs.append(im.size[1])
        a = axes[r, k]
        a.imshow(np.asarray(im), interpolation="bilinear")
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values(): s.set_visible(False)
        a.set_xlabel(f"frame {int(os.path.basename(rc)[-7:-4])}", fontsize=6.5, color="#555", labelpad=1)
    axes[r, 0].set_ylabel(f"{v}\nn.º {num}\n{min(hs)} a {max(hs)} px", fontsize=8, rotation=0, ha="right", va="center", labelpad=6)
    print(v, tid, len(recs), "recortes, alturas", min(hs), "a", max(hs), "px")
fig.tight_layout(w_pad=0.3, h_pad=0.8)
os.makedirs(OUT, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig_recortes_tracklets.{ext}", bbox_inches="tight", dpi=220)
print("ok")
