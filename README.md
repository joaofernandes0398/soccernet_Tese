# Jersey Recognition and Team Affiliation on Soccer Game State Reconstruction

Código da dissertação de mestrado em Engenharia Eletrónica e de Computadores (IPCA, 2026).

O trabalho parte da *baseline* do desafio [SoccerNet Game State Reconstruction](https://github.com/SoccerNet/sn-gamestate)
e altera quatro dos seus nove módulos, mantendo os restantes como no original:

| Módulo | Alteração | Ficheiros |
|---|---|---|
| Número da camisola | Substituído. Recorte dorsal pela pose (YOLO26m-pose), leitura pelo Qwen2.5-VL-3B a 4 bits, decisão por janelas com confiança ≥ 0.5 | `sn-gamestate/sn_gamestate/jersey/` |
| Reidentificação | Estendida com um descritor de cor do tronco (27 valores), sem alterar o vetor original | `sn-gamestate/sn_gamestate/reid/prtreid_api.py` |
| Equipa | Reescrito. Agrupamento por ReID com auditoria, alternativa pela cor e verificação do agrupamento colapsado | `sn-gamestate/sn_gamestate/team/tracklet_team_clustering_api.py` |
| Lado do campo | Reescrito. Cascata de quatro critérios, o último pelo guarda-redes | `sn-gamestate/sn_gamestate/team/tracklet_team_side_labeling_api.py` |

## Resultados (159 vídeos anotados do SoccerNet-GSR)

| | Baseline | Sistema proposto |
|---|---|---|
| Número da camisola, exatidão por *tracklet* | 15.3% | 42.6% |
| Equipa e lado, exatidão por *tracklet* | 83.5% | 92.8% |
| GS-HOTA, teste | 31.30% | 47.87% |
| GS-HOTA, validação | 23.68% | 36.79% |
| GS-HOTA, treino | 31.52% | 45.37% |

Os resultados por vídeo estão em `resultados/tabela_video_a_video.csv`.

## Instalação

Testado em Ubuntu, Python 3.12, PyTorch 2.6 (CUDA 12.4), numa GPU de 6 GB.

```bash
python3.12 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
pip install -e tracklab -e sn-gamestate
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1   # necessário com torch >= 2.6
```

O `tracklab/` inclui duas correções para Python 3.12 (`tracking_dataset.py` e o *plugin* de procura do Hydra).
As versões de `numpy`, `pandas`, `transformers` e `albumentations` em `requirements.txt` estão fixadas de propósito.

O conjunto de dados e os pesos da *baseline* descarregam-se como indicado no repositório original
[sn-gamestate](https://github.com/SoccerNet/sn-gamestate). O Qwen2.5-VL-3B-Instruct é descarregado do Hugging Face na
primeira execução, e o `yolo26m-pose.pt` pelo Ultralytics.

## Execução

```bash
cd sn-gamestate
tracklab -cn soccernet_final   # sistema proposto (subconjunto em soccernet_final.yaml)
tracklab -cn soccernet       dataset.eval_set=test dataset.nvid=-1   # baseline original
```

## Organização

| Pasta | Conteúdo |
|---|---|
| `sn-gamestate/` | *Pipeline* com os módulos alterados e as configurações (`soccernet_final.yaml`) |
| `tracklab/` | *Framework* TrackLab, com as correções para Python 3.12 |
| `avaliacao/` | Exatidão por *tracklet* e tabela vídeo a vídeo (usa `sn-gamestate/generate_report.py`) |
| `ensaio_modelos/` | Comparação de seis modelos de leitura nos mesmos recortes de 20 vídeos (Secção 4.1.4) |
| `equipa_auditoria/` | Ensaios do agrupamento e verificação da anotação do lado (Secções 4.2.2 e 4.2.4) |
| `calibracao_baseline/` | Correção da calibração da *baseline*, uma homografia por *frame* (Secção 4.3.1) |
| `sn-gamestate/docs/figuras_tese/` | Scripts que geram as figuras da dissertação |

Alguns scripts de análise têm caminhos absolutos para os dados locais, que é preciso ajustar.

## Licença e créditos

GPL-3.0, a mesma do [sn-gamestate](https://github.com/SoccerNet/sn-gamestate) de que este código deriva.
O TrackLab é distribuído sob licença MIT (`tracklab/LICENSE`). O Qwen2.5-VL-3B está sob a Qwen Research License,
que só permite uso em investigação.
