"""Lê as janelas de vlm_bench/recortes/<V>/janelas.json com um modelo e grava, por janela, a resposta,
a confiança (produto das probabilidades dos tokens da resposta, como na Secção 3.2.3), o número de
tokens de entrada e o tempo. No fim grava o tempo total e a memória máxima da GPU.

Mesmo prompt, mesma mensagem de sistema e mesma descodificação determinística (greedy) do módulo
(releitura_conf.py). Só muda o modelo e o pré-processamento próprio de cada um.

Uso: venv_tl/bin/python vlm_bench/le_modelo.py <qwen25-3b|internvl25-4b> SNGS-119 [SNGS-146 ...]
Saída: vlm_bench/leituras/<modelo>/<V>.jsonl e <V>_resumo.json
"""
import sys, os, json, math, re, time
from pathlib import Path
import cv2, torch
from PIL import Image

sys.path.insert(0, "/home/joao/soccernet/sn-gamestate")
from sn_gamestate.jersey.tracklets_jnr_v2 import _clean_qwen_output

BASE = Path("/home/joao/soccernet/vlm_bench")
PROMPT = ("I'm showing you 1 groups of jersey images. Each group shows the BACK of the same sports player from different video frames.\n"
 "Task: for each group, identify the jersey number printed on the back.\n\nOutput format — exactly 1 lines, no other text:\n"
 "group0: <number or none>\n\nRules:\n- Output ONLY 1-2 digits (e.g. 7, 28) or the word 'none'.\n"
 "- Always output the COMPLETE number — never drop a digit. If you see '1' followed by '4', output '14', not '4'.\n"
 "- Jersey numbers are 1–99. A single digit like '4' is valid, but first check if there is a leading digit partially visible at the edge (e.g. '14', '24', '34').\n"
 "- Only output a number if you are CONFIDENT you can read every digit clearly. If the images are too small, blurry, at a bad angle, or you would be guessing, output 'none' instead — a wrong guess is worse than admitting uncertainty.\n"
 "- NO markdown, NO quotes, NO explanations.")
SYS = ("You are a jersey number extractor. Your job is to read the COMPLETE number on the back of a sports jersey. "
       "Always output all visible digits together. Never truncate a number.")
GEN = dict(max_new_tokens=20, do_sample=False, repetition_penalty=1.1, output_scores=True, return_dict_in_generate=True)


def confianca(tok, gen_ids, scores):
    """Igual a releitura_conf.py: produto das probabilidades dos tokens depois de ':' até ao fim da linha."""
    toks = [tok.decode([t]) for t in gen_ids]
    probs = [float(torch.softmax(s[0].float(), -1)[t]) for s, t in zip(scores, gen_ids)]
    reply = tok.decode(gen_ids, skip_special_tokens=True).strip()
    m = re.match(r'group\s*\d+\s*[:\-]\s*(.+)', reply.split("\n")[0].strip(), re.I)
    ans = _clean_qwen_output(m.group(1).strip()) if m else None
    i = next((k for k, s in enumerate(toks) if ":" in s), None); ps = []
    if i is not None:
        for s, p in zip(toks[i + 1:], probs[i + 1:]):
            if "\n" in s or s.strip() == "" and ps: break
            if s.strip(): ps.append(p)
    return ans, (math.prod(ps) if ps else 0.0), reply, toks[i + 1:i + 1 + len(ps)] if i is not None else []


class Qwen25:
    nome = "qwen25-3b"
    def __init__(self):
        from sn_gamestate.jersey.tracklets_jnr_v2 import _load_qwen_model
        from qwen_vl_utils import process_vision_info
        self.pvi = process_vision_info
        self.model, self.proc = _load_qwen_model("Qwen/Qwen2.5-VL-3B-Instruct")
        self.tok = self.proc.tokenizer
    def le(self, crops):
        content = [{"type": "text", "text": f"Group 0 ({len(crops)} frames):"}]
        content += [{"type": "image", "image": Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))} for c in crops]
        content.append({"type": "text", "text": PROMPT})
        msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": content}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ii, vi = self.pvi(msgs)
        inp = self.proc(text=[text], images=ii, videos=vi, padding=True, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inp, **GEN, temperature=None, top_p=None,
                                      pad_token_id=self.tok.eos_token_id, eos_token_id=self.tok.eos_token_id)
        gen = out.sequences[0, inp["input_ids"].shape[1]:]
        return confianca(self.tok, gen.tolist(), out.scores) + (int(inp["input_ids"].shape[1]),)


class InternVL25:
    """Pré-processamento e template do cartão oficial (dynamic_preprocess, 448, max_num=12, miniatura)."""
    nome = "internvl25-4b"
    PATH = "OpenGVLab/InternVL2_5-4B"
    MAX_NUM = 12            # configuração oficial do cartão
    def __init__(self):
        import importlib
        import torchvision.transforms as T
        from torchvision.transforms.functional import InterpolationMode
        from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        self.model = AutoModel.from_pretrained(self.PATH, quantization_config=bnb, torch_dtype=torch.float16,
                                               low_cpu_mem_usage=True, use_flash_attn=False,
                                               trust_remote_code=True, device_map="cuda:0").eval()
        self.tok = AutoTokenizer.from_pretrained(self.PATH, trust_remote_code=True, use_fast=False)
        pkg = type(self.model).__module__.rsplit(".", 1)[0]
        self.conv = importlib.import_module(pkg + ".conversation")
        self.tf = T.Compose([T.Lambda(lambda im: im.convert("RGB")),
                             T.Resize((448, 448), interpolation=InterpolationMode.BICUBIC), T.ToTensor(),
                             T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
        self.model.img_context_token_id = self.tok.convert_tokens_to_ids("<IMG_CONTEXT>")

    @staticmethod
    def _dynamic(image, min_num=1, max_num=12, size=448, thumb=True):
        # cópia literal de dynamic_preprocess do cartão do InternVL2.5
        w, h = image.size; ar = w / h
        ratios = sorted(set((i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1)
                            for j in range(1, n + 1) if min_num <= i * j <= max_num), key=lambda x: x[0] * x[1])
        best, best_diff, area = (1, 1), float("inf"), w * h
        for r in ratios:
            d = abs(ar - r[0] / r[1])
            if d < best_diff: best_diff, best = d, r
            elif d == best_diff and area > 0.5 * size * size * r[0] * r[1]: best = r
        tw, th = size * best[0], size * best[1]; n = best[0] * best[1]
        im = image.resize((tw, th)); out = []
        for i in range(n):
            box = ((i % (tw // size)) * size, (i // (tw // size)) * size,
                   ((i % (tw // size)) + 1) * size, ((i // (tw // size)) + 1) * size)
            out.append(im.crop(box))
        if thumb and len(out) != 1: out.append(image.resize((size, size)))
        return out

    def le(self, crops):
        pv, npl = [], []
        for c in crops:
            tiles = self._dynamic(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)), max_num=self.MAX_NUM)
            pv.append(torch.stack([self.tf(t) for t in tiles])); npl.append(len(tiles))
        pv = torch.cat(pv).to(torch.float16).cuda()
        question = f"Group 0 ({len(crops)} frames):\n" + "".join(f"Image-{i+1}: <image>\n" for i in range(len(crops))) + PROMPT
        tpl = self.conv.get_conv_template(self.model.template); tpl.system_message = SYS
        tpl.append_message(tpl.roles[0], question); tpl.append_message(tpl.roles[1], None)
        query = tpl.get_prompt()
        for n in npl:
            query = query.replace("<image>", "<img>" + "<IMG_CONTEXT>" * self.model.num_image_token * n + "</img>", 1)
        mi = self.tok(query, return_tensors="pt")
        eos = self.tok.convert_tokens_to_ids(tpl.sep.strip())
        with torch.no_grad():
            out = self.model.generate(pixel_values=pv, input_ids=mi["input_ids"].cuda(),
                                      attention_mask=mi["attention_mask"].cuda(), eos_token_id=eos,
                                      pad_token_id=eos, **GEN)
        gen = out.sequences[0]
        return confianca(self.tok, gen.tolist(), out.scores) + (int(mi["input_ids"].shape[1]),)


class InternVL25Bloco1(InternVL25):
    """Configuração mais económica: um só bloco de 448 por recorte (256 tokens)."""
    nome = "internvl25-4b-1bloco"
    MAX_NUM = 1


class _QwenFamilia(Qwen25):
    """Outros modelos da família Qwen-VL: mesmo fluxo e mesma quantização a 4 bits do módulo
    (bitsandbytes, compute fp16, device_map auto). Só mudam a classe e o tamanho do patch."""
    PATH = CLASSE = None
    PATCH = 14
    def __init__(self):
        import transformers
        from transformers import AutoProcessor, BitsAndBytesConfig
        from qwen_vl_utils import process_vision_info
        self.pvi = process_vision_info
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        self.proc = AutoProcessor.from_pretrained(self.PATH)
        self.model = getattr(transformers, self.CLASSE).from_pretrained(
            self.PATH, device_map="auto", quantization_config=bnb).eval()
        self.tok = self.proc.tokenizer
    def le(self, crops):
        content = [{"type": "text", "text": f"Group 0 ({len(crops)} frames):"}]
        content += [{"type": "image", "image": Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))} for c in crops]
        content.append({"type": "text", "text": PROMPT})
        msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": content}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        if self.PATCH == 14:
            ii, vi = self.pvi(msgs); extra = {}
        else:   # Qwen3-VL: patch 16, o redimensionamento já é feito pelo qwen_vl_utils
            ii, vi = self.pvi(msgs, image_patch_size=self.PATCH); extra = dict(do_resize=False)
        inp = self.proc(text=[text], images=ii, videos=vi, padding=True, return_tensors="pt", **extra).to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inp, **GEN, temperature=None, top_p=None, top_k=None,
                                      pad_token_id=self.tok.eos_token_id)
        gen = out.sequences[0, inp["input_ids"].shape[1]:]
        return confianca(self.tok, gen.tolist(), out.scores) + (int(inp["input_ids"].shape[1]),)


class Qwen2VL2B(_QwenFamilia):
    nome = "qwen2vl-2b"; PATH = "Qwen/Qwen2-VL-2B-Instruct"; CLASSE = "Qwen2VLForConditionalGeneration"


class Qwen3VL4B(_QwenFamilia):
    """Exige transformers >= 4.57: correr com PYTHONPATH=vlm_bench/pkgs_q3."""
    nome = "qwen3vl-4b"; PATH = "Qwen/Qwen3-VL-4B-Instruct"; CLASSE = "Qwen3VLForConditionalGeneration"; PATCH = 16


class HunyuanOCR10:
    """HunyuanOCR 1.0 (especializado em OCR, ~1B). Exige o transformers do commit indicado no cartão:
    correr com PYTHONPATH=vlm_bench/pkgs_hy. Carregado como no cartão oficial (bf16, eager), sem 4 bits.
    O cartão não documenta várias imagens por pedido, por isso lê cada recorte sozinho, com um prompt
    de extração de texto, e cada recorte é um voto (por_recorte=True). A confiança é o produto das
    probabilidades dos tokens que formam o número (o tokenizador junta os algarismos num só token)."""
    nome = "hunyuanocr-1.0"
    por_recorte = True
    PROMPT_OCR = "提取图中的文字。"          # «extrai o texto da imagem»
    def __init__(self):
        from transformers import AutoProcessor, HunYuanVLForConditionalGeneration
        from huggingface_hub import snapshot_download
        d = snapshot_download("tencent/HunyuanOCR", allow_patterns=["v1.0/*"]) + "/v1.0"
        self.proc = AutoProcessor.from_pretrained(d, use_fast=False)
        self.model = HunYuanVLForConditionalGeneration.from_pretrained(
            d, attn_implementation="eager", dtype=torch.bfloat16, device_map="cuda:0").eval()
        self.tok = self.proc.tokenizer
    def le(self, crop):
        msgs = [{"role": "system", "content": ""},
                {"role": "user", "content": [{"type": "image", "image": "x"}, {"type": "text", "text": self.PROMPT_OCR}]}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        inp = self.proc(text=[text], images=img, padding=True, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=20, do_sample=False, output_scores=True,
                                      return_dict_in_generate=True)
        gen = out.sequences[0, inp["input_ids"].shape[1]:].tolist()
        toks = [self.tok.decode([t]) for t in gen]
        probs = [float(torch.softmax(s[0].float(), -1)[t]) for s, t in zip(out.scores, gen)]
        reply = self.tok.decode(gen, skip_special_tokens=True).strip()
        nums = re.findall(r"\d+", reply)
        ans, conf, dig = None, 0.0, []
        if len(nums) == 1 and 1 <= len(nums[0]) <= 2 and int(nums[0]) >= 1:
            ans = str(int(nums[0]))
            # tokens que compõem o número, pela ordem em que aparecem
            for t, p in zip(toks, probs):
                if t.strip() and t.strip().isdigit():
                    dig.append(t.strip()); conf = (conf or 1.0) * p
                    if "".join(dig) == nums[0]: break
            if "".join(dig) != nums[0]: conf, dig = 0.0, []
        return ans, conf, reply, dig, int(inp["input_ids"].shape[1])


class EasyOCRDigitos:
    """EasyOCR (OCR clássico, detetor CRAFT + reconhecedor CRNN), só algarismos. Cada recorte é um
    voto, com a confiança que o próprio EasyOCR devolve para o texto lido."""
    nome = "easyocr"
    por_recorte = True
    def __init__(self):
        import easyocr
        self.r = easyocr.Reader(["en"], gpu=True, verbose=False)
    def le(self, crop):
        res = self.r.readtext(crop, allowlist="0123456789", detail=1)
        # os dois algarismos podem vir em caixas separadas: junta-os da esquerda para a direita
        res = sorted(((min(p[0] for p in b), t, c) for b, t, c in res if t.isdigit()), key=lambda x: x[0])
        txt = "".join(t for _, t, _ in res); reply = " ".join(t for _, t, _ in res)
        if res and 1 <= len(txt) <= 2 and int(txt) >= 1:
            return str(int(txt)), float(math.prod(c for _, _, c in res)), reply, [t for _, t, _ in res], 0
        return None, 0.0, reply, [], 0


MODELOS = {c.nome: c for c in (Qwen25, InternVL25, InternVL25Bloco1, Qwen2VL2B, Qwen3VL4B, HunyuanOCR10, EasyOCRDigitos)}


def main():
    nome, vids = sys.argv[1], sys.argv[2:]
    torch.cuda.reset_peak_memory_stats()
    t_load = time.time(); m = MODELOS[nome](); t_load = time.time() - t_load
    lim = int(os.environ.get("LIMITE", 0))          # teste rápido: só as primeiras N janelas
    outd = BASE / ("leituras_teste" if lim else "leituras") / nome; outd.mkdir(parents=True, exist_ok=True)
    for v in vids:
        meta = json.load(open(BASE / "recortes" / v / "janelas.json"))
        torch.cuda.reset_peak_memory_stats(); t0 = time.time(); n_tok = []
        with open(outd / f"{v}.jsonl", "w") as fo:
            for j in (meta["janelas"][:lim] if lim else meta["janelas"]):
                crops = [cv2.imread(str(BASE / "recortes" / v / r)) for r in j["recortes"]]
                # modelos de OCR leem um recorte de cada vez (cada recorte é um voto)
                pedidos = [(k, c) for k, c in enumerate(crops)] if getattr(m, "por_recorte", False) else [(None, crops)]
                for k, entrada in pedidos:
                    tj = time.time()
                    try:
                        ans, conf, reply, dig, ntok = m.le(entrada)
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache(); ans, conf, reply, dig, ntok = None, 0.0, "OOM", [], -1
                    n_tok.append(ntok)
                    fo.write(json.dumps(dict(tid=j["tid"], janela=j["janela"], recorte=k, ans=ans, conf=round(conf, 4),
                                             tokens_resposta=dig, reply=reply, tokens_entrada=ntok,
                                             seg=round(time.time() - tj, 3))) + "\n")
        res = dict(modelo=nome, video=v, janelas=len(meta["janelas"]), seg_total=round(time.time() - t0, 1),
                   seg_carregar=round(t_load, 1), gpu_pico_gb=round(torch.cuda.max_memory_reserved() / 1e9, 2),
                   tokens_entrada_mediana=sorted(n_tok)[len(n_tok) // 2] if n_tok else 0,
                   oom=sum(1 for t in n_tok if t == -1))
        json.dump(res, open(outd / f"{v}_resumo.json", "w"), indent=1)
        print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
