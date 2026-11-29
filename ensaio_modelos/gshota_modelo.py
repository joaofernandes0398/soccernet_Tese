"""GS-HOTA oficial por modelo de leitura.

Parte do estado final de cada vídeo (nosso_out/states) e troca só o número dos tracklets avaliáveis pela
decisão do modelo (votam as leituras com confiança >= 0.5, ganha a mais votada, sem voto fica sem número).
Tudo o resto (deteção, tracking, papel, equipa e o número dos tracklets sem correspondência) fica igual,
para que a diferença venha só do modelo. As predições são gravadas com o mesmo save_for_eval do tracklab
e avaliadas com o TrackEval (SoccerNetGS) e a configuração de soccernet_gs.yaml.
A linha «estado» avalia o estado sem alterações e deve reproduzir os valores da tese.

Uso: venv_tl/bin/python vlm_bench/gshota_modelo.py <modelo|estado> [vídeos...]   (sem vídeos: os 20 do ensaio)
Saída: vlm_bench/gshota/<modelo>.json
"""
import sys, json, zipfile, pickle, shutil
from collections import Counter, defaultdict
from pathlib import Path
import pandas as pd

sys.path.insert(0, "/home/joao/soccernet/tracklab")
import trackeval
from tracklab.wrappers.datasets.soccernet.soccernet_game_state import SoccerNetGameState

B = Path("/home/joao/soccernet"); VB = B / "vlm_bench"
import os
LIMIAR = float(os.environ.get("LIMIAR", 0.5))
CFG = dict(EVAL_SPACE="pitch", USE_ROLES=True, USE_TEAMS=True, USE_JERSEY_NUMBERS=True, PRINT_CONFIG=False,
           DO_PREPROC=False, TRACKER_SUB_FOLDER="", OUTPUT_SUB_FOLDER="")


def split_of(v):
    for s in ("test", "valid", "train"):
        if (B / f"data/SoccerNetGS/{s}/{v}").is_dir():
            return s


def decisoes(modelo, v):
    por = defaultdict(list)
    for l in open(VB / "leituras" / modelo / f"{v}.jsonl"):
        r = json.loads(l); por[r["tid"]].append(r)
    gt = json.load(open(VB / "recortes" / v / "janelas.json"))["gt"]
    out = {}
    for tid in gt:
        votos = Counter(r["ans"] for r in por.get(int(tid), []) if r["ans"] and r["conf"] >= LIMIAR)
        out[float(tid)] = votos.most_common(1)[0][0] if votos else None
    return out


def main():
    modelo = sys.argv[1]
    vids = sys.argv[2:] or open(VB / "videos_ensaio.txt").read().split()
    tmp = VB / "gshota_tmp" / f"{modelo}_{LIMIAR}"
    shutil.rmtree(tmp, ignore_errors=True)
    enc = SoccerNetGameState.__new__(SoccerNetGameState)
    por_split = defaultdict(list)
    for v in vids:
        code = v.split("-")[1]
        z = zipfile.ZipFile(B / f"nosso_out/states/{v}.pklz")
        df = pickle.load(z.open(f"{code}.pkl")); im = pickle.load(z.open(f"{code}_image.pkl"))
        if modelo != "estado":
            for tid, num in decisoes(modelo, v).items():
                df.loc[df["track_id"] == tid, "jersey_number"] = num
        sp = split_of(v); por_split[sp].append(v)
        vm = pd.DataFrame({"name": [v], "nframes": [len(im)]}, index=[str(im["video_id"].iloc[0])])
        enc.save_for_eval(df, im, vm, tmp / f"SoccerNetGS-{sp}" / "tracklab", "bbox_ltwh", True)
    res = {}
    for sp, vs in por_split.items():
        dc = trackeval.datasets.SoccerNetGS.get_default_dataset_config()
        dc.update(CFG)
        dc.update(GT_FOLDER=str(B / "data/SoccerNetGS"), GT_LOC_FORMAT="{gt_folder}/{seq}/Labels-GameState.json",
                  TRACKERS_FOLDER=str(tmp), OUTPUT_FOLDER=str(tmp / "out"),
                  SPLIT_TO_EVAL=sp, BENCHMARK="SoccerNetGS", TRACKERS_TO_EVAL=["tracklab"],
                  SEQ_INFO={v: None for v in vs})
        # o tracklab passa nframes; aqui lê-se do próprio ficheiro de anotação
        for v in vs:
            dc["SEQ_INFO"][v] = len(json.load(open(B / f"data/SoccerNetGS/{sp}/{v}/Labels-GameState.json"))["images"])
        ds = trackeval.datasets.SoccerNetGS(dc)
        ec = trackeval.Evaluator.get_default_eval_config()
        ec.update(PRINT_RESULTS=False, PRINT_CONFIG=False, OUTPUT_SUMMARY=False, OUTPUT_DETAILED=False,
                  PLOT_CURVES=False, TIME_PROGRESS=False, USE_PARALLEL=False)
        out, _ = trackeval.Evaluator(ec).evaluate([ds], [trackeval.metrics.HOTA({"THRESHOLD": 0.5, "PRINT_CONFIG": False})],
                                                   show_progressbar=False)
        r = out[ds.get_name()]["tracklab"]
        for v in vs:
            k = "cls_comb_det_av" if "cls_comb_det_av" in r[v] else list(r[v])[0]; res[v] = round(100 * float(r[v][k]["HOTA"]["HOTA"].mean()), 2)
        res[f"_{sp}"] = round(100 * float(r["COMBINED_SEQ"][k]["HOTA"]["HOTA"].mean()), 2)
    (VB / "gshota").mkdir(exist_ok=True)
    json.dump(res, open(VB / "gshota" / (f"{modelo}.json" if LIMIAR == 0.5 else f"{modelo}_lim{LIMIAR}.json"), "w"), indent=1)
    shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
