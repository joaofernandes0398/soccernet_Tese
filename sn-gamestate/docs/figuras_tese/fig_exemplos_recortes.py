"""Figura do Cap. 4 (Secção 4.1.3): quatro tracklets reais, com um recorte de cada janela, a leitura do
Qwen2.5-VL-3B, a confiança e a decisão do tracklet. Recortes e leituras regenerados em vlm_bench/exemplos
(extrai_recortes.py e le_modelo.py, os mesmos do ensaio de 20 vídeos)."""
import os, json
from collections import Counter
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

B = "/home/joao/soccernet/vlm_bench/exemplos"
OUT = os.environ.get("FIG_OUT", "/home/joao/soccernet/tese/rever_figuras")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42, "ps.fonttype": 42})
LIM = 0.5
CASOS = [  # vídeo, tracklet, janelas mostradas, título
    ("SNGS-196", 26, [0, 4, 9, 12], "(a) Leitura\nsegura"),
    ("SNGS-196", 96, [0, 1, 2, 3], "(b) Pouca\nconfiança"),
    ("SNGS-133", 60, [2, 3, 4, 5], "(c) 14 e 16\ntrocados"),
    ("SNGS-188", 5, [0, 1, 3, 7], "(d) Anotação\nerrada"),
]

fig = plt.figure(figsize=(6.3, 6.6))
gs = fig.add_gridspec(len(CASOS), 6, width_ratios=[1.2, 1, 1, 1, 1, 1.35], wspace=0.18, hspace=0.62)
for i, (v, tid, js, titulo) in enumerate(CASOS):
    meta = json.load(open(f"{B}/recortes/{v}/janelas.json"))
    gt = meta["gt"][str(tid)]
    jan = {w["janela"]: w["recortes"] for w in meta["janelas"] if w["tid"] == tid}
    lei = {r["janela"]: r for r in map(json.loads, open(f"{B}/leituras/{v}.jsonl")) if r["tid"] == tid}
    votos = Counter(r["ans"] for r in lei.values() if r["ans"] and r["conf"] >= LIM)
    dec = votos.most_common(1)[0][0] if votos else None
    a = fig.add_subplot(gs[i, 0]); a.axis("off")
    a.text(0, 1.0, titulo, fontsize=8.5, fontweight="bold", va="top")
    a.text(0, 0.38, f"{v}\n{len(lei)} janelas\nanotado: {gt}", fontsize=8, va="top", color="#333")
    for k, j in enumerate(js):
        recs = jan[j]
        img = Image.open(f"{B}/recortes/{v}/{recs[len(recs) // 2]}").convert("RGB")
        a = fig.add_subplot(gs[i, k + 1])
        a.imshow(np.asarray(img), interpolation="bilinear", aspect="equal")
        r = lei[j]
        vota = bool(r["ans"]) and r["conf"] >= LIM
        cor = "#1B7837" if vota else "#999999"
        for s in a.spines.values():
            s.set_edgecolor(cor); s.set_linewidth(2.2 if vota else 1.0)
        a.set_xticks([]); a.set_yticks([])
        ans = f"«{r['ans']}»" if r["ans"] else "recusa"
        a.set_title(f"janela {j + 1}", fontsize=7.5, color="#555", pad=2)
        a.set_xlabel(f"{ans}  {r['conf']:.2f}" + ("" if vota else "\nnão vota"), fontsize=8, color=cor,
                     fontweight="bold" if vota else "normal", labelpad=2)
    a = fig.add_subplot(gs[i, 5]); a.axis("off")
    tally = ", ".join(f"{n}: {c}" for n, c in votos.most_common()) or "nenhuma janela vota"
    a.text(0.05, 0.85, "votos (≥ 0.5)", fontsize=7.5, color="#555", va="top")
    a.text(0.05, 0.68, tally, fontsize=8, va="top")
    res = "sem número" if dec is None else f"{dec}"
    a.text(0.05, 0.38, "decisão", fontsize=7.5, color="#555", va="top")
    a.text(0.05, 0.22, res, fontsize=13 if dec else 10, fontweight="bold", va="top",
           color="#B2182B" if (dec is not None and str(dec) != str(gt)) else ("#1B7837" if dec else "#555"))
    print(v, tid, "gt", gt, "decisão", dec, dict(votos))
os.makedirs(OUT, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig_exemplos_recortes.{ext}", bbox_inches="tight", dpi=220)
print("ok")
