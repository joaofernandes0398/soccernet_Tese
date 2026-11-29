"""Figuras do Cap. 4 a partir do ensaio de 20 vídeos (vlm_bench):
 fig_conf_janelas: distribuição da confiança das janelas do Qwen2.5-VL-3B, certas contra erradas;
 fig_limiares: tracklets certos contra errados de cada modelo quando o limiar varia de 0 a 0.95.
A decisão por tracklet é a de vlm_bench/avalia.py (votam as janelas com confiança >= limiar)."""
import os, json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

B = Path("/home/joao/soccernet/vlm_bench")
OUT = os.environ.get("FIG_OUT", "/home/joao/soccernet/tese/rever_figuras")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#777", "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "ps.fonttype": 42})
V = sum(json.load(open(B / "videos_ensaio.json")).values(), [])
GT = {v: json.load(open(B / "recortes" / v / "janelas.json"))["gt"] for v in V}


def leituras(m, v):
    por = defaultdict(list)
    for l in open(B / "leituras" / m / f"{v}.jsonl"):
        r = json.loads(l); por[str(r["tid"])].append(r)
    return por


def conta(m, lim):
    c = e = 0
    for v in V:
        por = leituras(m, v)
        for tid, num in GT[v].items():
            vt = Counter(r["ans"] for r in por.get(tid, []) if r["ans"] and r["conf"] >= lim)
            if vt:
                d = vt.most_common(1)[0][0]
                c += str(d) == str(num); e += str(d) != str(num)
    return c, e


# ---------- B: distribuição da confiança das janelas ----------
cert, err, recusa, n = [], [], 0, 0
for v in V:
    por = leituras("qwen25-3b", v)
    for tid, num in GT[v].items():
        for r in por.get(tid, []):
            n += 1
            if not r["ans"]: recusa += 1
            elif str(r["ans"]) == str(num): cert.append(r["conf"])
            else: err.append(r["conf"])
cert, err = np.array(cert), np.array(err)
print(f"janelas {n}: recusa {recusa} ({100*recusa/n:.1f}%), certas {len(cert)}, erradas {len(err)}")
print(f"certas >=0.5: {(cert>=.5).mean()*100:.1f}%  erradas >=0.5: {(err>=.5).mean()*100:.1f}%")
print(f"acima do limiar: {(cert>=.5).sum()} certas, {(err>=.5).sum()} erradas; abaixo: {(cert<.5).sum()} certas, {(err<.5).sum()} erradas")
print(f"mediana certas {np.median(cert):.2f}, erradas {np.median(err):.2f}")

fig, ax = plt.subplots(figsize=(6.3, 2.6))
ax.set_ylim(0, 820)
bins = np.linspace(0, 1, 21)
ax.hist(err, bins=bins, color="#D55E00", alpha=0.85, label=f"número errado ({len(err)} janelas)")
ax.hist(cert, bins=bins, color="#0072B2", alpha=0.6, label=f"número certo ({len(cert)} janelas)")
ax.axvline(0.5, color="#222", lw=1.1, ls="--", ymax=0.83)
ax.text(0.49, 470, "limiar 0.5", fontsize=8, ha="right", va="top")
ax.set_xlabel("Confiança da janela (produto das probabilidades dos dígitos)")
ax.set_ylabel("Janelas")
ax.set_xlim(0, 1)
ax.yaxis.grid(True, color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=2)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig_conf_janelas.{ext}", bbox_inches="tight", dpi=200)
plt.close(fig)

# ---------- C: certos contra errados com o limiar a variar ----------
MOD = [("qwen25-3b", "Qwen2.5-VL-3B", "#0072B2"), ("hunyuanocr-1.0", "HunyuanOCR 1.0", "#D55E00"),
       ("qwen3vl-4b", "Qwen3-VL-4B", "#009E73"), ("internvl25-4b-1bloco", "InternVL2.5-4B", "#CC79A7"),
       ("easyocr", "EasyOCR", "#999999"), ("qwen2vl-2b", "Qwen2-VL-2B", "#E69F00")]
LIM = np.round(np.arange(0, 0.951, 0.05), 2)
fig, ax = plt.subplots(figsize=(6.3, 3.4))
for m, nome, cor in MOD:
    pts = [conta(m, l) for l in LIM]
    c = [p[0] for p in pts]; e = [p[1] for p in pts]
    print(nome, "0.0:", pts[0], "0.5:", pts[10], "0.8:", pts[16])
    ax.plot(e, c, "-", color=cor, lw=1.4, label=nome, marker="o", ms=2)
    ax.plot(e[10], c[10], "o", color=cor, ms=6, mec="#222", mew=0.8, zorder=5)
ax.plot([], [], "o", color="white", mec="#222", ms=6, label="limiar 0.5")
ax.set_xlabel("Tracklets com o número errado")
ax.set_ylabel("Tracklets com o número certo")
ax.set_xlim(0, None); ax.set_ylim(0, None)
ax.grid(True, color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=7.5, loc="lower right", ncol=2)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig_limiares.{ext}", bbox_inches="tight", dpi=200)
print("ok")
