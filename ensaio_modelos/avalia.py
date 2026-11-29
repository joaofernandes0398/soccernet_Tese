"""Compara os modelos lidos em vlm_bench/leituras/: decisão por tracklet igual à da tese (votam as janelas
com confiança >= 0.5, ganha o número mais votado, sem voto fica sem número) e exatidão por tracklet sobre
os tracklets avaliáveis do vídeo (os que não têm recortes contam como errados, igual para todos).

Uso: venv_tl/bin/python vlm_bench/avalia.py SNGS-119 SNGS-146
"""
import sys, json
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path("/home/joao/soccernet/vlm_bench")
LIMIAR = 0.5


def decide(leituras):
    votos = Counter(r["ans"] for r in leituras if r["ans"] and r["conf"] >= LIMIAR)
    return votos.most_common(1)[0][0] if votos else None


def main():
    vids = sys.argv[1:]
    modelos = sorted(p.name for p in (BASE / "leituras").iterdir() if p.is_dir())
    linhas = []
    for m in modelos:
        tot = dict(certos=0, errados=0, sem=0, n=0, seg=0.0, janelas=0, pico=0.0, tok=[])
        for v in vids:
            f = BASE / "leituras" / m / f"{v}.jsonl"
            if not f.exists() or not (BASE / "leituras" / m / f"{v}_resumo.json").exists():
                break
            gt = json.load(open(BASE / "recortes" / v / "janelas.json"))["gt"]
            por = defaultdict(list)
            for l in open(f):
                r = json.loads(l); por[str(r["tid"])].append(r)
            for tid, num in gt.items():
                d = decide(por.get(tid, []))
                tot["n"] += 1
                if d is None: tot["sem"] += 1
                elif str(d) == str(num): tot["certos"] += 1
                else: tot["errados"] += 1
            res = json.load(open(BASE / "leituras" / m / f"{v}_resumo.json"))
            tot["seg"] += res["seg_total"]; tot["janelas"] += res["janelas"]
            tot["pico"] = max(tot["pico"], res["gpu_pico_gb"]); tot["tok"].append(res["tokens_entrada_mediana"])
        else:
            linhas.append((m, tot))
    print(f"{'modelo':16s} {'certos':>12s} {'errados':>8s} {'sem nº':>7s} {'s/janela':>9s} {'tokens':>7s} {'GPU GB':>7s}")
    for m, t in linhas:
        print(f"{m:16s} {t['certos']:3d}/{t['n']:<3d} {100*t['certos']/t['n']:5.1f}% {t['errados']:8d} {t['sem']:7d} "
              f"{t['seg']/max(t['janelas'],1):9.2f} {max(t['tok']):7d} {t['pico']:7.2f}")


if __name__ == "__main__":
    main()
