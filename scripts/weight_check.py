"""Compare checkpoint weight names against the vLLM model's parameters, on meta
device (no GPU, no weight download needed beyond config + index).

Catches exactly the two failures the first H200 job hit: InternVL-Flash's extra
'mlp2' module, and Qwen's uninitialised mlp_hyper_connection params.

usage: weight_check.py <dir with config.json + model.safetensors.index.json> <label>
"""
import json
import sys

import torch
from vllm.config import ModelConfig, VllmConfig
from vllm.model_executor.model_loader.utils import get_model_architecture

cfg_dir, label = sys.argv[1], sys.argv[2]
ckpt = set(json.load(open(f"{cfg_dir}/model.safetensors.index.json"))["weight_map"])

mc = ModelConfig(model=cfg_dir, tokenizer=cfg_dir, trust_remote_code=True,
                 dtype="bfloat16", seed=0, enforce_eager=True)
cls, arch = get_model_architecture(mc)
print(f"[{label}] arch={arch} ckpt_tensors={len(ckpt)}")

with torch.device("meta"):
    model = cls(vllm_config=VllmConfig(model_config=mc))
params = set(dict(model.named_parameters())) | set(dict(model.named_buffers()))
print(f"[{label}] model_params={len(params)}")

mapper = getattr(model, "hf_to_vllm_mapper", None)
if mapper is not None:
    mapped = {mapper._map_name(n) for n in ckpt}
    mapped = {m for m in mapped if m}
else:
    mapped = ckpt

# Fused layers (qkv_proj, gate_up_proj, experts.w13) legitimately merge several
# checkpoint tensors into one parameter, so compare at module-prefix level.
def prefixes(names):
    return {n.rsplit(".", 1)[0] for n in names}

missing_mods = sorted(p for p in prefixes(mapped) - prefixes(params))
extra_mods = sorted(p for p in prefixes(params) - prefixes(mapped))
print(f"[{label}] checkpoint modules absent from model: {len(missing_mods)}")
for n in missing_mods[:8]:
    print(f"    CKPT-ONLY {n}")
print(f"[{label}] model modules absent from checkpoint: {len(extra_mods)}")
for n in extra_mods[:8]:
    print(f"    MODEL-ONLY {n}")
print(f"[{label}] VERDICT: {'LOADABLE' if not missing_mods and not extra_mods else 'CHECK ABOVE'}")
