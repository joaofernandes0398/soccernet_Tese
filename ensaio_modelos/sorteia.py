"""Sorteia os 20 vídeos do ensaio (semente fixa 2026): 7 teste, 7 validação, 6 treino.
Ficam de fora os dois vídeos do piloto (SNGS-119 e SNGS-146), escolhidos por serem bons para o Qwen."""
import random, json
from pathlib import Path
B = Path("/home/joao/soccernet")
estados = {p.stem for p in (B / "nosso_out/states").glob("*.pklz")}
piloto = {"SNGS-119", "SNGS-146"}
rng = random.Random(2026); escolha = {}
for s, n in (("test", 7), ("valid", 7), ("train", 6)):
    vs = sorted(v.name for v in (B / f"data/SoccerNetGS/{s}").iterdir() if v.name in estados and v.name not in piloto)
    escolha[s] = sorted(rng.sample(vs, n))
json.dump(escolha, open(B / "vlm_bench/videos_ensaio.json", "w"), indent=1)
print(json.dumps(escolha))
