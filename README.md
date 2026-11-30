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

## Requisitos

- Linux (testado em Ubuntu 24.04), Python 3.12.
- GPU NVIDIA com pelo menos 6 GB de memória e CUDA 12.x (testado numa RTX 3060 portátil, driver 570).
- Cerca de 60 GB livres em disco: conjunto de dados (~31 GB, sem o challenge), pesos da baseline (~9 GB), Qwen2.5-VL-3B (~7 GB)
  e resultados.
- Conta no Hugging Face não é necessária. O Qwen2.5-VL-3B-Instruct é público.

Um vídeo de 30 segundos demora cerca de 22 minutos na GPU indicada.

## 1. Instalar o ambiente

```bash
git clone https://github.com/joaofernandes0398/soccernet_Tese.git
cd soccernet_Tese

python3.12 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install --no-deps -e tracklab -e sn-gamestate -e sn-gamestate/plugins/calibration \
    -e tracklab/plugins/track -e tracklab/plugins/eval/PoseTrack21/posetrack21 \
    -e tracklab/plugins/eval/PoseTrack21/posetrack21_mot
```

Em cada sessão nova, antes de correr qualquer script:

```bash
source venv/bin/activate
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1   # o torch >= 2.6 recusa os checkpoints da baseline sem isto
```

Notas sobre o ambiente:
- As versões de `numpy` (1.26.4), `pandas` (2.2.3), `transformers` (4.51.3) e `albumentations` (1.4.18)
  estão fixadas de propósito. Versões mais recentes partem o código da baseline ou do Qwen.
- O `tracklab/` deste repositório já inclui as duas correções necessárias em Python 3.12
  (`tracklab/datastruct/tracking_dataset.py` e o *plugin* de procura do Hydra). Não instalar o TrackLab do PyPI.
- O Qwen2.5-VL-3B é carregado a 4 bits com o `bitsandbytes`, que precisa de uma GPU NVIDIA.

## 2. Descarregar os dados e os modelos

**Conjunto de dados.** Na primeira execução, o TrackLab descarrega automaticamente o SoccerNet-GSR para
`sn-gamestate/data/SoccerNetGS`. Para o descarregar à mão:

```bash
pip install SoccerNet
python -c "from SoccerNet.Downloader import SoccerNetDownloader as D; \
D(LocalDirectory='sn-gamestate/data/SoccerNetGS').downloadDataTask(task='gamestate-2024', split=['train','valid','test'])"
cd sn-gamestate/data/SoccerNetGS && for z in *.zip; do unzip -q "$z" -d "${z%.zip}"; done && cd -
```

A estrutura esperada é `sn-gamestate/data/SoccerNetGS/{train,valid,test}/SNGS-XXX/`.

**Modelos.** Não é preciso descarregar nada à mão:
- os pesos da baseline (YOLOv8, PRTreID, NBJW) são descarregados pelo TrackLab para `sn-gamestate/pretrained_models/`;
- o `yolo26m-pose.pt` é descarregado pelo Ultralytics na primeira utilização;
- o `Qwen/Qwen2.5-VL-3B-Instruct` é descarregado do Hugging Face para `~/.cache/huggingface/`.

Os caminhos `data_dir` e `model_dir` estão em `sn-gamestate/sn_gamestate/configs/soccernet_final.yaml` e
apontam para dentro de `sn-gamestate/`. Se os dados estiverem noutro sítio, basta alterar essas duas linhas
(têm de ser caminhos absolutos).

## 3. Correr os dois sistemas

```bash
cd sn-gamestate
tracklab -cn soccernet_final
```

O subconjunto (`eval_set`: test, valid ou train) e o número de vídeos (`nvid`, -1 para todos) definem-se no
bloco `dataset` do ficheiro de configuração, ou na linha de comandos, por exemplo
`tracklab -cn soccernet_final dataset.eval_set=valid dataset.nvid=2`.
Cada execução grava em `outputs/` os resultados, o estado do *tracker* (`.pklz`) e o GS-HOTA.

**Baseline.** Os módulos da equipa e do lado foram reescritos nos mesmos ficheiros, por isso a baseline não se corre
a partir deste repositório. Corre-se a partir do repositório oficial
[SoccerNet/sn-gamestate](https://github.com/SoccerNet/sn-gamestate), instalado num ambiente à parte, com
`tracklab -cn soccernet`. A comparação da dissertação usa a configuração oficial da baseline, que calibra a câmara *frame* a *frame*
(`modules.calibration.batch_size=1`). Um lote maior aplica a mesma homografia a vários *frames* e prejudica-a (Secção 4.3.1).

## 4. Decisão final do número pela confiança

Na dissertação, a leitura com a confiança de cada janela correu à parte do *pipeline* (Secção 4.4).
Para a reproduzir:

```bash
# 1) correr o sistema proposto a guardar os recortes enviados ao Qwen
tracklab -cn soccernet_final modules.jersey_number_detect.save_debug_crops=true

# 2) reler cada janela com a confiança do modelo (os recortes ficam em <execução>/jnr_v2_debug/SNGS-XXX/)
mkdir -p ensaio && ln -s "$PWD/outputs/<execução>/jnr_v2_debug" ensaio/debug
python sn_gamestate/jersey/releitura_conf.py ensaio SNGS-116 SNGS-117

# 3) decidir o número de cada tracklet (votam as janelas com confiança >= 0.5)
python ../avaliacao/decide_confianca.py ensaio decisoes.json
```

O `decisoes.json` tem o número final de cada *tracklet* e é o que `avaliacao/compara_final_conf.py` usa para
calcular a exatidão por *tracklet*.

## 5. Avaliação por tracklet

O GS-HOTA é calculado pelo próprio TrackLab no fim de cada execução. A exatidão por *tracklet* do número e da
equipa (Tabelas 4.1 e 4.8) é calculada por `sn-gamestate/generate_report.py` a partir dos estados `.pklz`, e
os scripts de `avaliacao/` juntam os resultados dos dois sistemas na tabela vídeo a vídeo
(`resultados/tabela_video_a_video.csv`).

## Organização

| Pasta | Conteúdo |
|---|---|
| `sn-gamestate/` | *Pipeline* com os módulos alterados e a configuração do sistema proposto (`soccernet_final.yaml`) |
| `tracklab/` | *Framework* TrackLab, com as correções para Python 3.12 |
| `avaliacao/` | Decisão final pela confiança, categorias do número por deteção (Tabela 4.3), exatidão por *tracklet* e tabela vídeo a vídeo |
| `ensaio_modelos/` | Comparação de seis modelos de leitura nos mesmos recortes de 20 vídeos (Secção 4.1.4) |
| `equipa_auditoria/` | Ensaios do agrupamento e verificação da anotação do lado (Secções 4.2.2 e 4.2.4) |
| `calibracao_baseline/` | Correção da calibração da *baseline*, uma homografia por *frame* (Secção 4.3.1) |
| `sn-gamestate/docs/figuras_tese/` | Scripts que geram as figuras da dissertação |

Os scripts de análise (`avaliacao/`, `ensaio_modelos/`, `equipa_auditoria/`, `calibracao_baseline/` e das figuras) foram
escritos para a máquina de desenvolvimento e têm caminhos absolutos no início de cada ficheiro, que é preciso ajustar.
O código do *pipeline* (`sn-gamestate/` e `tracklab/`) não tem caminhos absolutos.

## Licença e créditos

GPL-3.0, a mesma do [sn-gamestate](https://github.com/SoccerNet/sn-gamestate) de que este código deriva.
O TrackLab é distribuído sob licença MIT (`tracklab/LICENSE`). O Qwen2.5-VL-3B está sob a Qwen Research License,
que só permite uso em investigação.
