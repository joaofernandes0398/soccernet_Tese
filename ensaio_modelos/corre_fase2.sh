#!/bin/bash
cd /home/joao/soccernet
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
V=$(cat vlm_bench/videos_ensaio.txt)
for m in "easyocr|vlm_bench/pkgs_easy" "qwen2vl-2b|" "qwen3vl-4b|vlm_bench/pkgs_q3" "hunyuanocr-1.0|vlm_bench/pkgs_hy" "internvl25-4b-1bloco|"; do
  n=${m%|*}; pp=${m#*|}
  echo "$(date +%H:%M) início $n" >> vlm_bench/fase2.log
  PYTHONPATH=$pp venv_tl/bin/python vlm_bench/le_modelo.py $n $V > vlm_bench/run20_$n.log 2>&1
  echo "$(date +%H:%M) fim $n (código $?)" >> vlm_bench/fase2.log
done
