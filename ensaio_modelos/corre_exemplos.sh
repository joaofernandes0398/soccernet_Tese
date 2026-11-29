#!/bin/bash
# Recortes e leitura Qwen2.5 só para a figura de exemplos (não entram no ensaio dos 20 vídeos)
cd /home/joao/soccernet
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
V="SNGS-196 SNGS-121 SNGS-133 SNGS-188"
venv_tl/bin/python vlm_bench/extrai_recortes.py $V > vlm_bench/extrai_exemplos.log 2>&1 || exit 1
venv_tl/bin/python vlm_bench/le_modelo.py qwen25-3b $V > vlm_bench/run_exemplos.log 2>&1 || exit 1
mkdir -p vlm_bench/exemplos/recortes vlm_bench/exemplos/leituras
for v in $V; do mv vlm_bench/recortes/$v vlm_bench/exemplos/recortes/; mv vlm_bench/leituras/qwen25-3b/${v}* vlm_bench/exemplos/leituras/; done
echo FIM >> vlm_bench/run_exemplos.log
