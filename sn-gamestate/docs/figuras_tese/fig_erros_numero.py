"""Figura do Cap. 4 (Secção 4.1.4): tracklets que o Qwen2.5-VL-3B ainda erra, com limiar 0.5, no ensaio de
20 vídeos (vlm_bench/leituras/qwen25-3b e vlm_bench/recortes). Mostra as janelas que votaram no número errado."""
import os, json
from collections import Counter, defaultdict
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

B = "/home/joao/soccernet/vlm_bench"
OUT = os.environ.get("FIG_OUT", "/home/joao/soccernet/tese/rever_figuras")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42, "ps.fonttype": 42})
LIM = 0.5

def le(v):
    gt = json.load(open(f"{B}/recortes/{v}/janelas.json"))
    por = defaultdict(list)
    for l in open(f"{B}/leituras/qwen25-3b/{v}.jsonl"):
        r = json.loads(l); por[str(r["tid"])].append(r)
    return gt, por

# estatística dos 26 errados
vids = open(f"{B}/videos_ensaio.txt").read().split()
err = []
for v in vids:
    meta, por = le(v)
    for tid, num in meta["gt"].items():
        c = Counter(r["ans"] for r in por.get(tid, []) if r["ans"] and r["conf"] >= LIM)
        if c and str(c.most_common(1)[0][0]) != str(num):
            err.append((v, tid, str(num), str(c.most_common(1)[0][0]), c))
um_dig = sum(len(g) == len(p) and sum(a != b for a, b in zip(g, p)) == 1 for _, _, g, p, _ in err)
tam = sum(len(g) != len(p) for _, _, g, p, _ in err)
um_voto = sum(sum(c.values()) == 1 for *_, c in err)
seis = sum(("6" in p) and p.count("6") > g.count("6") for _, _, g, p, _ in err)
print(f"errados {len(err)}: um algarismo trocado {um_dig}, nº de algarismos diferente {tam}, outros {len(err)-um_dig-tam}; "
      f"decididos por um só voto {um_voto}; com um 6 a mais {seis}")

CASOS = [("SNGS-163", "30", "(a) 14 lido\ncomo 16"), ("SNGS-169", "93", "(b) 4 lido\ncomo 6"),
         ("SNGS-131", "4", "(c) 50 lido\ncomo 60"), ("SNGS-123", "5", "(d) 8 lido\ncomo 18"), ("SNGS-089", "42", "(e) Outro\njogador")]
fig = plt.figure(figsize=(6.3, 7.1))
gs = fig.add_gridspec(len(CASOS), 6, width_ratios=[1.2, 1, 1, 1, 1, 1.35], wspace=0.18, hspace=0.62)
for i, (v, tid, titulo) in enumerate(CASOS):
    meta, por = le(v)
    gt = str(meta["gt"][tid]); L = por[tid]
    jan = {w["janela"]: w["recortes"] for w in meta["janelas"] if str(w["tid"]) == tid}
    votos = Counter(r["ans"] for r in L if r["ans"] and r["conf"] >= LIM)
    dec = votos.most_common(1)[0][0]
    errv = sorted([r for r in L if r["ans"] == dec and r["conf"] >= LIM], key=lambda r: -r["conf"])
    resto = sorted([r for r in L if r not in errv], key=lambda r: -(r["conf"] if r["ans"] else -1))
    sel = sorted((errv[:3] + resto)[:4], key=lambda r: r["janela"])
    a = fig.add_subplot(gs[i, 0]); a.axis("off")
    a.text(0, 1.0, titulo, fontsize=8.5, fontweight="bold", va="top")
    a.text(0, 0.38, f"{v}\n{len(L)} janelas\nanotado: {gt}", fontsize=8, va="top", color="#333")
    for k, r in enumerate(sel):
        recs = jan[r["janela"]]
        img = Image.open(f"{B}/recortes/{v}/{recs[len(recs) // 2]}").convert("RGB")
        a = fig.add_subplot(gs[i, k + 1])
        a.imshow(np.asarray(img), interpolation="bilinear")
        vota = bool(r["ans"]) and r["conf"] >= LIM
        cor = "#1B7837" if vota else "#999999"
        for s in a.spines.values():
            s.set_edgecolor(cor); s.set_linewidth(2.2 if vota else 1.0)
        a.set_xticks([]); a.set_yticks([])
        ans = f"«{r['ans']}»" if r["ans"] else "recusa"
        a.set_title(f"janela {r['janela'] + 1}", fontsize=7.5, color="#555", pad=2)
        a.set_xlabel(f"{ans}  {r['conf']:.2f}" + ("" if vota else "\nnão vota"), fontsize=8, color=cor,
                     fontweight="bold" if vota else "normal", labelpad=2)
    a = fig.add_subplot(gs[i, 5]); a.axis("off")
    a.text(0.05, 0.85, "votos (≥ 0.5)", fontsize=7.5, color="#555", va="top")
    a.text(0.05, 0.68, ", ".join(f"{n}: {c}" for n, c in votos.most_common()), fontsize=8, va="top")
    a.text(0.05, 0.38, "decisão", fontsize=7.5, color="#555", va="top")
    a.text(0.05, 0.22, dec, fontsize=13, fontweight="bold", va="top", color="#B2182B")
    print(v, tid, gt, dec, dict(votos), [(r["janela"], r["ans"], r["conf"]) for r in sel])
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig_erros_numero.{ext}", bbox_inches="tight", dpi=220)
