"""Decisão final do número por tracklet (Secção 3.2.3): votam só as janelas com número lido e confiança
>= 0.5, e o tracklet recebe o número mais votado; sem votos fica sem número.

Entrada: os ficheiros <ensaio>/releitura/<vídeo>.jsonl escritos por sn_gamestate/jersey/releitura_conf.py.
Saída: um JSON {vídeo: {track_id: número}}, o formato que avaliacao/compara_final_conf.py lê.

Uso: python avaliacao/decide_confianca.py <ensaio> <saida.json> [limiar]"""
import sys, json, glob, os
from collections import Counter, defaultdict

ensaio, saida = sys.argv[1], sys.argv[2]
limiar = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
dec = {}
for f in sorted(glob.glob(os.path.join(ensaio, "releitura", "*.jsonl"))):
    video = os.path.basename(f)[:-6]
    votos = defaultdict(Counter)
    for linha in open(f):
        r = json.loads(linha)
        if r.get("ans") and r["conf"] >= limiar:
            votos[str(r["tid"])][str(r["ans"])] += 1
    dec[video] = {tid: c.most_common(1)[0][0] for tid, c in votos.items()}
    print(f"{video}: {len(dec[video])} tracklets com número")
json.dump(dec, open(saida, "w"), indent=1)
