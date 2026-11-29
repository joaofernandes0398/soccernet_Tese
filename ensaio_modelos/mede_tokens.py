"""Tokens visuais de um recorte 30x45 (e da mediana real) e divisão dos números pelo tokenizador, para cada modelo."""
import sys, json, numpy as np
from PIL import Image
W, H = 30, 45
img = Image.fromarray(np.zeros((H, W, 3), np.uint8))
modo = sys.argv[1]
if modo == "qwen":
    from transformers import AutoProcessor, AutoTokenizer
    from qwen_vl_utils import process_vision_info
    for r, ps in [("Qwen/Qwen2.5-VL-3B-Instruct", 14), ("Qwen/Qwen2-VL-2B-Instruct", 14)]:
        p = AutoProcessor.from_pretrained(r)
        ii, _ = process_vision_info([{"role": "user", "content": [{"type": "image", "image": img}]}])
        g = p.image_processor(images=ii, return_tensors="pt")["image_grid_thw"][0].tolist()
        t = p.tokenizer
        print(r, "redimensionado", ii[0].size, "tokens", g[1] * g[2] // 4, [t.decode([i]) for i in t("14 23", add_special_tokens=False)["input_ids"]])
    t = AutoTokenizer.from_pretrained("OpenGVLab/InternVL2_5-4B", trust_remote_code=True, use_fast=False)
    print("InternVL2.5-4B", [t.decode([i]) for i in t("14 23", add_special_tokens=False)["input_ids"]])
elif modo == "q3":
    from transformers import AutoProcessor
    from qwen_vl_utils import process_vision_info
    p = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-4B-Instruct")
    ii, _ = process_vision_info([{"role": "user", "content": [{"type": "image", "image": img}]}], image_patch_size=16)
    g = p.image_processor(images=ii, return_tensors="pt", do_resize=False)["image_grid_thw"][0].tolist()
    t = p.tokenizer
    print("Qwen3-VL-4B redimensionado", ii[0].size, "tokens", g[1] * g[2] // 4, [t.decode([i]) for i in t("14 23", add_special_tokens=False)["input_ids"]])
elif modo == "hy":
    from transformers import AutoProcessor
    from huggingface_hub import snapshot_download
    d = snapshot_download("tencent/HunyuanOCR", allow_patterns=["v1.0/*"]) + "/v1.0"
    p = AutoProcessor.from_pretrained(d, use_fast=False)
    out = p.image_processor(images=img, return_tensors="pt")
    g = out["image_grid_thw"][0].tolist()
    t = p.tokenizer
    print("HunyuanOCR", "grelha", g, "tokens", g[1] * g[2] // 4, [t.decode([i]) for i in t("14 23", add_special_tokens=False)["input_ids"]])
