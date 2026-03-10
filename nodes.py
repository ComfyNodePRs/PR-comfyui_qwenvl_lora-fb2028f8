import gc
import os
from enum import Enum

import numpy as np
import torch
from PIL import Image

try:
    from transformers import AutoModelForImageTextToText as AutoModelForVision2Seq
except ImportError:
    from transformers import AutoModelForVision2Seq

from transformers import AutoProcessor, BitsAndBytesConfig
import folder_paths

# ---------------------------------------------------------------------------
# SageAttention availability check
# ---------------------------------------------------------------------------
try:
    from sageattention.core import (
        sageattn_qk_int8_pv_fp16_cuda,
        sageattn_qk_int8_pv_fp8_cuda,
        sageattn_qk_int8_pv_fp8_cuda_sm90,
    )
    SAGE_ATTENTION_AVAILABLE = True
except ImportError:
    SAGE_ATTENTION_AVAILABLE = False

# ---------------------------------------------------------------------------
# Model directories
# ---------------------------------------------------------------------------
LLM_DIR  = os.path.join(folder_paths.models_dir, "LLM", "Qwen-VL")
LORA_DIR = os.path.join(folder_paths.models_dir, "LLM", "Qwen-VL-LoRA")


def _scan_models():
    found = {}
    search_bases = [LLM_DIR] + folder_paths.get_folder_paths("text_encoders")
    for base in search_bases:
        if not os.path.isdir(base):
            continue
        for entry in os.listdir(base):
            full = os.path.join(base, entry)
            if os.path.isdir(full) and os.path.isfile(os.path.join(full, "config.json")):
                found[entry] = full
    return (sorted(found.keys()), found) if found else (["(none)"], {})


def _scan_dirs(base):
    if not os.path.isdir(base):
        return ["(none)"]
    entries = [e for e in os.listdir(base) if os.path.isdir(os.path.join(base, e))]
    return sorted(entries) or ["(none)"]


_MODEL_LABELS, _MODEL_PATHS = _scan_models()

# ---------------------------------------------------------------------------
# Quantization enum  (matches 1038lab display names)
# ---------------------------------------------------------------------------
class Quantization(str, Enum):
    Q4   = "4-bit (VRAM-friendly)"
    Q8   = "8-bit (Balanced)"
    FP16 = "None (FP16)"

    @classmethod
    def get_values(cls):
        return [item.value for item in cls]

    @classmethod
    def from_value(cls, value):
        for item in cls:
            if item.value == value:
                return item
        raise ValueError(f"Unsupported quantization: {value}")


ATTENTION_MODES = ["auto", "sage", "flash_attention_2", "sdpa"]

# ---------------------------------------------------------------------------
# Hardware helpers
# ---------------------------------------------------------------------------
def _get_device_info():
    gpu = {"available": False, "total_memory": 0, "free_memory": 0}
    device_type = "cpu"
    recommended = "cpu"
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        total = props.total_memory / 1024**3
        gpu = {
            "available": True,
            "total_memory": total,
            "free_memory": total - (torch.cuda.memory_allocated(0) / 1024**3),
        }
        device_type = "nvidia_gpu"
        recommended = "cuda"
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device_type = "apple_silicon"
        recommended = "mps"
        gpu = {"available": True, "total_memory": 0, "free_memory": 0}
    try:
        import psutil
        sys_mem = psutil.virtual_memory()
        sys_info = {"total": sys_mem.total / 1024**3, "available": sys_mem.available / 1024**3}
    except ImportError:
        sys_info = {"total": 0, "available": 0}
    return {
        "gpu": gpu,
        "system_memory": sys_info,
        "device_type": device_type,
        "recommended_device": recommended,
    }


def _normalize_device(device: str) -> str:
    device = (device or "auto").strip()
    if device == "auto":
        return "auto"
    if device.isdigit():
        device = f"cuda:{int(device)}"
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            return "cpu"
        if ":" in device:
            try:
                idx = int(device.split(":", 1)[1])
                if idx >= torch.cuda.device_count():
                    return "cuda:0"
            except (ValueError, IndexError):
                return "cuda:0"
        return device
    if device == "mps":
        if not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
            return "cpu"
        return "mps"
    return device


def _flash_attn_available() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    if major < 8:
        return False
    try:
        import flash_attn  # noqa: F401
        import importlib.metadata as _m
        _m.version("flash_attn")
        return True
    except Exception:
        return False


def _sage_attn_available() -> bool:
    if not SAGE_ATTENTION_AVAILABLE:
        return False
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major >= 8


def _resolve_attention_mode(mode: str, force_sdpa: bool = False) -> str:
    if force_sdpa:
        return "sdpa"
    if mode == "sdpa":
        return "sdpa"
    if mode == "sage":
        if _sage_attn_available():
            return "sage"
        print("[QwenVL] SageAttention unavailable, falling back to SDPA")
        return "sdpa"
    if mode == "flash_attention_2":
        if _flash_attn_available():
            return "flash_attention_2"
        print("[QwenVL] Flash-Attn unavailable, falling back to SDPA")
        return "sdpa"
    # auto: sage > flash > sdpa
    if _sage_attn_available():
        print("[QwenVL] Auto mode: SageAttention")
        return "sage"
    if _flash_attn_available():
        print("[QwenVL] Auto mode: Flash Attention 2")
        return "flash_attention_2"
    print("[QwenVL] Auto mode: SDPA")
    return "sdpa"


def _is_fp8_model(model_name: str) -> bool:
    return any(x in model_name for x in ["-fp8", "_fp8", "-FP8", "_FP8"])


def _quantization_config(model_name: str, quantization: Quantization):
    """Returns (quant_config, dtype, is_prequantized_fp8)."""
    if _is_fp8_model(model_name):
        return None, None, True
    if quantization == Quantization.Q4:
        cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        return cfg, None, False
    if quantization == Quantization.Q8:
        return BitsAndBytesConfig(load_in_8bit=True), None, False
    # FP16
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    return None, dtype, False


def _set_sage_attention(model):
    """Delegate SageAttention patching to 1038lab's implementation if available."""
    import sys
    for mod in sys.modules.values():
        if hasattr(mod, "set_sage_attention") and hasattr(mod, "SAGE_ATTENTION_AVAILABLE"):
            mod.set_sage_attention(model)
            return
    raise ImportError("1038lab ComfyUI-QwenVL not loaded; SageAttention patching unavailable")


# ---------------------------------------------------------------------------
# Node 1 — Load base Qwen-VL model  (1038lab-style internals)
# ---------------------------------------------------------------------------
class QwenVLModelLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_name":     (_MODEL_LABELS,),
                "quantization":   (Quantization.get_values(), {"default": Quantization.Q4.value}),
                "attention_mode": (ATTENTION_MODES, {"default": "auto"}),
                "device":         (["auto", "cuda", "cpu", "mps"], {"default": "auto"}),
                "use_compile":    ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES  = ("QWENVL_MODEL",)
    RETURN_NAMES  = ("model",)
    FUNCTION      = "load"
    CATEGORY      = "Qwen-VL"

    def load(self, model_name, quantization, attention_mode, device, use_compile):
        device_info = _get_device_info()
        quant       = Quantization.from_value(quantization)
        is_bnb      = quant in (Quantization.Q4, Quantization.Q8)
        is_fp8      = _is_fp8_model(model_name)
        force_sdpa  = is_fp8 or is_bnb
        attn_impl   = _resolve_attention_mode(attention_mode, force_sdpa=force_sdpa)

        if force_sdpa and attention_mode in ("auto", "sage", "flash_attention_2"):
            label = "FP8" if is_fp8 else "BitsAndBytes"
            print(f"[QwenVL] {label} model — forcing SDPA attention")

        print(f"[QwenVL] Attention backend: {attn_impl}")

        device_str = device_info["recommended_device"] if device == "auto" else device
        device_str = _normalize_device(device_str)

        model_path  = _MODEL_PATHS.get(model_name, os.path.join(LLM_DIR, model_name))
        quant_cfg, dtype, _ = _quantization_config(model_name, quant)

        # SageAttention must load as SDPA first, then patch
        actual_attn = "sdpa" if attn_impl == "sage" else attn_impl
        load_kwargs = {
            "attn_implementation": actual_attn,
            "use_safetensors":     True,
            "trust_remote_code":   True,
        }

        if is_fp8:
            if device_str == "auto":
                if torch.cuda.is_available():
                    target_device = "cuda:0"
                elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                    target_device = "mps"
                else:
                    target_device = "cpu"
            else:
                target_device = device_str

            load_kwargs["device_map"] = None
            load_kwargs["torch_dtype"] = "auto"
            print(f"[QwenVL] Loading FP8 model to {target_device}...")
            model = AutoModelForVision2Seq.from_pretrained(model_path, **load_kwargs)

            has_meta = any(p.device.type == "meta" for p in model.parameters())
            if has_meta:
                print("[QwenVL] Materializing meta tensors...")
                model = model.to_empty(device="cpu")
                index_file = os.path.join(model_path, "model.safetensors.index.json")
                if os.path.exists(index_file):
                    from transformers.modeling_utils import load_sharded_checkpoint
                    load_sharded_checkpoint(model, model_path, strict=True)
                else:
                    from transformers.utils import SAFE_WEIGHTS_NAME
                    from transformers.modeling_utils import load_state_dict
                    state_dict = load_state_dict(os.path.join(model_path, SAFE_WEIGHTS_NAME))
                    model.load_state_dict(state_dict, strict=True)

            model = model.to(target_device).eval()
            print(f"[QwenVL] FP8 model on {target_device}")
        else:
            load_kwargs["device_map"] = device_str if device_str != "auto" else "auto"
            if dtype:
                load_kwargs["torch_dtype"] = dtype
            if quant_cfg:
                load_kwargs["quantization_config"] = quant_cfg
            if attn_impl == "sage":
                print(f"[QwenVL] Loading {model_name} ({quant.value}, base=sdpa, patch=sage)")
            else:
                print(f"[QwenVL] Loading {model_name} ({quant.value}, attn={actual_attn})")
            model = AutoModelForVision2Seq.from_pretrained(model_path, **load_kwargs).eval()

        # SageAttention patching
        if attn_impl == "sage":
            try:
                _set_sage_attention(model)
                print("[QwenVL] SageAttention enabled")
            except Exception as exc:
                print(f"[QwenVL] SageAttention patching failed: {exc}")

        model.config.use_cache = True
        if hasattr(model, "generation_config"):
            model.generation_config.use_cache = True

        if use_compile and torch.cuda.is_available():
            try:
                model = torch.compile(model, mode="reduce-overhead")
                print("[QwenVL] torch.compile enabled")
            except Exception as exc:
                print(f"[QwenVL] torch.compile skipped: {exc}")

        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        print("[QwenVL] Model ready.")
        return ({"model": model, "processor": processor},)


# ---------------------------------------------------------------------------
# Node 2 — Apply LoRA adapter
# ---------------------------------------------------------------------------
class QwenVLLoRALoader:
    @classmethod
    def INPUT_TYPES(cls):
        lora_list = _scan_dirs(LORA_DIR)
        return {
            "required": {
                "model":     ("QWENVL_MODEL",),
                "lora_name": (lora_list,),
                "strength":  ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05
                }),
            }
        }

    RETURN_TYPES  = ("QWENVL_MODEL",)
    RETURN_NAMES  = ("model",)
    FUNCTION      = "load_lora"
    CATEGORY      = "Qwen-VL"

    def load_lora(self, model, lora_name, strength):
        from peft import PeftModel
        from peft.tuners.lora import LoraLayer

        lora_path = os.path.join(LORA_DIR, lora_name)
        print(f"[QwenVL] Applying LoRA from: {lora_path} (strength={strength})")

        base      = model["model"]
        processor = model["processor"]

        peft_model = PeftModel.from_pretrained(base, lora_path, device_map=None)
        peft_model = peft_model.to(next(base.parameters()).device)

        for module in peft_model.modules():
            if isinstance(module, LoraLayer):
                for key in module.scaling:
                    module.scaling[key] = strength

        peft_model.eval()
        print("[QwenVL] LoRA applied.")
        return ({"model": peft_model, "processor": processor},)


# ---------------------------------------------------------------------------
# Node 3 — Caption an image
# ---------------------------------------------------------------------------
class QwenVLCaption:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model":          ("QWENVL_MODEL",),
                "image":          ("IMAGE",),
                "prompt":         ("STRING", {
                    "default": "Describe this image in detail.",
                    "multiline": True,
                }),
                "max_new_tokens": ("INT", {
                    "default": 512, "min": 64, "max": 2048, "step": 64
                }),
            }
        }

    RETURN_TYPES  = ("STRING",)
    RETURN_NAMES  = ("caption",)
    FUNCTION      = "caption"
    CATEGORY      = "Qwen-VL"
    OUTPUT_NODE   = True

    def caption(self, model, image, prompt, max_new_tokens):
        m         = model["model"]
        processor = model["processor"]

        # ComfyUI IMAGE tensor [B, H, W, C] → PIL RGB
        img_np    = (image[0].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        pil_image = Image.fromarray(img_np).convert("RGB")

        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": pil_image},
                {"type": "text",  "text":  prompt},
            ],
        }]

        text   = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(
            text=[text],
            images=[pil_image],
            return_tensors="pt",
        ).to(m.device)

        with torch.no_grad():
            generated_ids = m.generate(**inputs, max_new_tokens=max_new_tokens)

        trimmed = generated_ids[0][inputs["input_ids"].shape[1]:]
        output  = processor.decode(trimmed, skip_special_tokens=True,
                                   clean_up_tokenization_spaces=False)

        print(f"[QwenVL] Caption: {output}")
        return {"ui": {"text": [output]}, "result": (output,)}


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------
NODE_CLASS_MAPPINGS = {
    "QwenVLModelLoader": QwenVLModelLoader,
    "QwenVLLoRALoader":  QwenVLLoRALoader,
    "QwenVLCaption":     QwenVLCaption,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "QwenVLModelLoader": "Qwen-VL Model Loader",
    "QwenVLLoRALoader":  "Qwen-VL LoRA Loader",
    "QwenVLCaption":     "Qwen-VL Caption",
}
