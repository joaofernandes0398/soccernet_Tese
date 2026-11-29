"""Ensaio de modelos de leitura do número (passo 4 da tese).

Gera, a partir do estado guardado de um vídeo, os recortes dorsais que o módulo final usaria
(mesma pose YOLO26m, mesmo ROI e mesmo filtro de qualidade: 15x20 px e nitidez 15) e forma as
janelas de 6 recortes consecutivos, guardando os 5 mais nítidos de cada uma. Só entram os
tracklets avaliáveis (jogador com número anotado, critérios da Secção 4.1), para que todos os
modelos leiam exatamente as mesmas janelas.

Uso: venv_tl/bin/python vlm_bench/extrai_recortes.py SNGS-119 [SNGS-146 ...]
Saída: vlm_bench/recortes/<V>/<tid>/<frame>.png e vlm_bench/recortes/<V>/janelas.json
"""
import sys, os, json, zipfile, pickle, time
from collections import defaultdict
from pathlib import Path
import numpy as np, cv2

sys.path.insert(0, "/home/joao/soccernet/sn-gamestate")
sys.path.insert(0, "/home/joao/soccernet/calib_scripts")
from jnr_vote_ab import load_gt, match_tracklets               # mesma correspondência da tese
from sn_gamestate.jersey.tracklets_jnr_v2_module import _extract_back_roi

BASE = Path("/home/joao/soccernet")
OUT = BASE / "vlm_bench/recortes"
POSE = BASE / "weights/yolo26m-pose.pt"
PAD_X, PAD_Y_TOP, ROI_H = 0.55, 0.10, 0.90      # tracklets_jnr_v2.yaml
MIN_H, MIN_W, MIN_SHARP = 20, 15, 15.0           # filtro final (Secção 3.2.1)
WIN, TOP = 6, 5


def split_of(v):
    for s in ("test", "valid", "train"):
        if (BASE / f"data/SoccerNetGS/{s}/{v}").is_dir():
            return s


def sharp(bgr):
    return float(cv2.Laplacian(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def main():
    from ultralytics import YOLO
    pose = YOLO(str(POSE))
    for v in sys.argv[1:]:
        t0 = time.time()
        code = v.split("-")[1]
        zf = zipfile.ZipFile(BASE / f"nosso_out/states/{v}.pklz")
        df = pickle.load(zf.open(f"{code}.pkl"))
        imgs = pickle.load(zf.open(f"{code}_image.pkl"))
        path_of = dict(zip(imgs["id"].astype(str), imgs["file_path"]))
        frame_anns, gt_jersey = load_gt(BASE / f"data/SoccerNetGS/{split_of(v)}/{v}/Labels-GameState.json")
        gt_map = match_tracklets(df, frame_anns, gt_jersey)
        sub = df[df["track_id"].isin(list(gt_map))].copy()
        sub["image_id"] = sub["image_id"].astype(str)
        crops = defaultdict(list)
        for img_id, g in sub.groupby("image_id"):
            frame = cv2.imread(path_of[img_id])
            H, W = frame.shape[:2]
            bgrs, tids = [], []
            for _, r in g.iterrows():
                x, y, w, h = r["bbox_ltwh"]
                x1, y1 = max(0, int(x)), max(0, int(y))
                x2, y2 = min(W, int(x + w)), min(H, int(y + h))
                if x2 - x1 < 4 or y2 - y1 < 4:
                    continue
                bgrs.append(frame[y1:y2, x1:x2]); tids.append(r["track_id"])
            if not bgrs:
                continue
            preds = pose.predict(bgrs, conf=0.25, verbose=False, workers=0)
            for bgr, tid, p in zip(bgrs, tids, preds):
                if p.keypoints is None or len(p.keypoints.xy) == 0 or p.boxes is None or len(p.boxes.xyxy) == 0:
                    continue
                areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in p.boxes.xyxy.cpu().numpy()]
                i = int(np.argmax(areas))                # maior pessoa, como o módulo
                kxy = p.keypoints.xy[i].cpu().numpy(); kcf = p.keypoints.conf[i].cpu().numpy()
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                roi, _, _, _ = _extract_back_roi(rgb, kxy, kcf, PAD_X, PAD_Y_TOP, ROI_H, rgb.shape[1], rgb.shape[0])
                if roi is None:
                    continue
                ch, cw = roi.shape[:2]
                roi_bgr = cv2.cvtColor(roi, cv2.COLOR_RGB2BGR)
                if ch < MIN_H or cw < MIN_W or sharp(roi_bgr) < MIN_SHARP:
                    continue
                crops[tid].append((int(img_id), roi_bgr))
        janelas = []
        for tid, lst in crops.items():
            lst.sort(key=lambda t: t[0])
            d = OUT / v / str(int(tid)); d.mkdir(parents=True, exist_ok=True)
            for fid, c in lst:
                cv2.imwrite(str(d / f"{fid}.png"), c)
            for w in range(0, len(lst), WIN):
                grupo = lst[w:w + WIN]
                top = sorted(grupo, key=lambda t: sharp(t[1]), reverse=True)[:TOP]
                janelas.append(dict(tid=int(tid), janela=w // WIN,
                                    recortes=[f"{int(tid)}/{fid}.png" for fid, _ in sorted(top)]))
        meta = dict(video=v, gt={str(int(k)): str(j) for k, j in gt_map.items()},
                    tracklets_com_recortes=len(crops), janelas=janelas,
                    tamanhos=[list(c.shape[:2]) for l in crops.values() for _, c in l])
        (OUT / v).mkdir(parents=True, exist_ok=True)
        json.dump(meta, open(OUT / v / "janelas.json", "w"))
        hs = np.array([s[0] for s in meta["tamanhos"]]) if meta["tamanhos"] else np.array([0])
        print(f"{v}: {len(gt_map)} tracklets avaliáveis, {len(crops)} com recortes, "
              f"{sum(len(l) for l in crops.values())} recortes, {len(janelas)} janelas, "
              f"altura mediana {np.median(hs):.0f}px, {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
