"""Categorias do número por deteção (Tabela 4.3 da dissertação), a partir das predições do GS-HOTA
(<pasta>/SoccerNetGS-<split>/tracklab/SNGS-*.json). Cada deteção de jogador emparelha com a caixa anotada de maior
IoU no mesmo frame (IoU >= 0.30, anotação com papel de jogador) e cai numa de cinco categorias.
Uso: SNGS_DATA=<pasta SoccerNetGS> python categorias_numero.py <pasta_preds> [player|any] [iou]
Uso: categorias_preds.py <pasta_preds> [papel_anotacao: player|any] [iou]"""
import sys, json, glob, os
import numpy as np
from collections import Counter, defaultdict
D = os.environ.get("SNGS_DATA", "sn-gamestate/data/SoccerNetGS")
P = sys.argv[1]; GTR = sys.argv[2] if len(sys.argv) > 2 else "player"; THR = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
def norm(j):
    if j is None: return None
    try: return str(int(float(j)))
    except Exception: return None
tot = Counter(); por = {}
for f in sorted(glob.glob(f"{P}/SoccerNetGS-*/tracklab/SNGS-*.json")):
    split = f.split("SoccerNetGS-")[1].split("/")[0]; V = os.path.basename(f)[:-5]
    gt = json.load(open(f"{D}/{split}/{V}/Labels-GameState.json"))
    fa = defaultdict(list)
    for a in gt["annotations"]:
        if "attributes" in a and "bbox_image" in a:
            b = a["bbox_image"]; fa[str(a["image_id"])].append(([b["x"], b["y"], b["w"], b["h"]], a["attributes"]))
    c = Counter(); byimg = defaultdict(list)
    for p in json.load(open(f))["predictions"]:
        if (p.get("attributes") or {}).get("role") == "player": byimg[str(p["image_id"])].append(p)
    for iid, ps in byimg.items():
        anns = fa.get(iid)
        if not anns: continue
        G = np.array([x[0] for x in anns], float)
        for p in ps:
            b = p["bbox_image"]; b = np.array([b["x"], b["y"], b["w"], b["h"]], float)
            x1 = np.maximum(b[0], G[:, 0]); y1 = np.maximum(b[1], G[:, 1])
            x2 = np.minimum(b[0] + b[2], G[:, 0] + G[:, 2]); y2 = np.minimum(b[1] + b[3], G[:, 1] + G[:, 3])
            inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None); v = inter / (b[2] * b[3] + G[:, 2] * G[:, 3] - inter)
            k = int(v.argmax())
            if v[k] < THR: continue
            if GTR == "player" and anns[k][1].get("role") != "player": continue
            ga = norm(anns[k][1].get("jersey")); pr = norm(p["attributes"].get("jersey"))
            if ga is not None: c["certo" if pr == ga else ("vazio" if pr is None else "errado")] += 1
            else: c["abstencao" if pr is None else "inventado"] += 1
    por[V] = dict(c, split=split); tot.update(c)
n = sum(tot.values())
print(P.rstrip("/").split("/")[-1], GTR, THR, n, {k: round(100 * tot[k] / n, 1) for k in ("certo", "abstencao", "errado", "vazio", "inventado")})
json.dump(por, open(f"cat_{P.rstrip('/').split('/')[-1]}_{GTR}_{THR}.json", "w"))
