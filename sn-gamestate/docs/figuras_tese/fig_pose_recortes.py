"""Figura do Cap. 3 (Secção 3.2.1): o recorte dorsal em várias deteções reais, com os pontos da pose
(YOLO26m-pose), a região de interesse e a decisão do módulo (aceite, de frente, ou pequeno/desfocado).
Usa _extract_back_roi e os mesmos parâmetros e filtro de vlm_bench/extrai_recortes.py.
Escolhe automaticamente as deteções nos frames indicados; imprime as escolhas."""
import os, sys, json
import cv2, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/joao/soccernet/sn-gamestate")
from sn_gamestate.jersey.tracklets_jnr_v2_module import _extract_back_roi

D = "/home/joao/soccernet/data/SoccerNetGS"
OUT = os.environ.get("FIG_OUT", "/home/joao/soccernet/tese/rever_figuras")
POSE = "/home/joao/soccernet/weights/yolo26m-pose.pt"
PAD_X, PAD_Y_TOP, ROI_H = 0.55, 0.10, 0.90
MIN_H, MIN_W, MIN_SHARP = 20, 15, 15.0
FRAMES = [("test", "SNGS-121", 300), ("test", "SNGS-133", 400), ("test", "SNGS-188", 200),
          ("test", "SNGS-196", 420), ("valid", "SNGS-093", 301), ("train", "SNGS-101", 301)]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42})


def sharp(rgb):
    return float(cv2.Laplacian(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())


from ultralytics import YOLO
pose = YOLO(POSE)
cands = {"aceite": [], "de frente": [], "pequeno ou desfocado": [], "sem pose": []}
for sp, v, k in FRAMES:
    d = json.load(open(f"{D}/{sp}/{v}/Labels-GameState.json"))
    imgs = {im["image_id"]: im["file_name"] for im in d["images"]}
    iid = d["images"][k]["image_id"]
    frame = cv2.imread(f"{D}/{sp}/{v}/img1/{imgs[iid]}")
    for a in d["annotations"]:
        at = a.get("attributes") or {}
        if a["image_id"] != iid or at.get("role") != "player":
            continue
        b = a["bbox_image"]; x, y, w, h = int(b["x"]), int(b["y"]), int(b["w"]), int(b["h"])
        if h < 35 or x < 0 or y < 0:
            continue
        bgr = frame[y:y + h, x:x + w]
        p = pose.predict([bgr], conf=0.25, verbose=False)[0]
        if p.keypoints is None or len(p.keypoints.xy) == 0 or p.boxes is None or len(p.boxes.xyxy) == 0:
            continue
        i = int(np.argmax([(q[2] - q[0]) * (q[3] - q[1]) for q in p.boxes.xyxy.cpu().numpy()]))
        kxy = p.keypoints.xy[i].cpu().numpy(); kcf = p.keypoints.conf[i].cpu().numpy()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        roi, coords, rej, face = _extract_back_roi(rgb, kxy, kcf, PAD_X, PAD_Y_TOP, ROI_H, w, h)
        item = dict(v=v, nome=at.get("jersey"), rgb=rgb, kxy=kxy, kcf=kcf, coords=coords, roi=roi, face=face, h=h)
        if rej and face > 0.6:
            cands["de frente"].append(item)
        elif rej or roi is None:
            cands["sem pose"].append(item)
        elif roi is not None and (roi.shape[0] < MIN_H or roi.shape[1] < MIN_W or sharp(roi) < MIN_SHARP):
            item["motivo"] = f"{roi.shape[1]}×{roi.shape[0]} px, nitidez {sharp(roi):.0f}"
            cands["pequeno ou desfocado"].append(item)
        elif roi is not None and not rej:
            item["motivo"] = f"{roi.shape[1]}×{roi.shape[0]} px"
            cands["aceite"].append(item)
for kk, l in cands.items():
    print(kk, len(l))

# três aceites de tamanhos diferentes, um de frente, um pequeno ou desfocado
ac = sorted(cands["aceite"], key=lambda it: it["h"])
esc = [("aceite", ac[-1]), ("aceite", ac[len(ac) // 2]), ("aceite", ac[len(ac) // 6]),
       ("de frente", max(cands["de frente"], key=lambda it: it["h"])),
       (("pequeno ou desfocado", max(cands["pequeno ou desfocado"], key=lambda it: it["h"]))
        if cands["pequeno ou desfocado"] else ("sem pose", max(cands["sem pose"], key=lambda it: it["h"])))]
fig, axes = plt.subplots(2, len(esc), figsize=(6.3, 4.4), gridspec_kw={"height_ratios": [2.2, 1]})
for c, (estado, it) in enumerate(esc):
    a = axes[0, c]; a.imshow(it["rgb"])
    for j in (5, 6, 11, 12):
        if it["kcf"][j] > 0.1:
            a.plot(*it["kxy"][j], "o", ms=3, color="#00E5FF", mec="#003", mew=0.4)
    for j in (0, 1, 2):
        if it["kcf"][j] > 0.6:
            a.plot(*it["kxy"][j], "o", ms=3, color="#FF3B30", mec="#300", mew=0.4)
    if it["coords"] is not None and estado != "de frente":
        x1, y1, x2, y2 = it["coords"]
        a.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="#FFD400", lw=1.3))
    a.set_title(f"{it['v']}", fontsize=7.5)
    a.set_xticks([]); a.set_yticks([])
    b = axes[1, c]; b.set_xticks([]); b.set_yticks([])
    for s in list(a.spines.values()) + list(b.spines.values()): s.set_visible(False)
    cor = "#1B7837" if estado == "aceite" else "#B2182B"
    if estado == "sem pose":
        b.text(0.5, 0.55, "rejeitado:\nvisto de lado", ha="center", va="center", fontsize=8, color=cor,
               fontweight="bold", transform=b.transAxes)
        tw = abs(it["kxy"][6][0] - it["kxy"][5][0])
        b.text(0.5, 0.1, f"ombros a {tw:.0f} px < 10", ha="center", fontsize=7, color="#555", transform=b.transAxes)
    elif estado == "de frente":
        b.text(0.5, 0.55, "rejeitado:\nde frente", ha="center", va="center", fontsize=8, color=cor, fontweight="bold",
               transform=b.transAxes)
        b.text(0.5, 0.1, f"rosto {it['face']:.2f} > 0.6", ha="center", fontsize=7, color="#555", transform=b.transAxes)
    else:
        b.imshow(it["roi"], interpolation="bilinear")
        b.set_xlabel(("aceite" if estado == "aceite" else "rejeitado:\npequeno ou desfocado") + f"\n{it['motivo']}",
                     fontsize=7, color=cor)
    print(estado, it["v"], it["nome"], it["h"], it.get("motivo"), f"rosto {it['face']:.2f}")
fig.tight_layout(w_pad=0.4)
os.makedirs(OUT, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig_pose_recortes.{ext}", bbox_inches="tight", dpi=220)
print("ok")
