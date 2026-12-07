"""Local hardware and inference benchmark for google/cellgemma-e4b."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import safetensors.torch
import torch
from huggingface_hub import hf_hub_download
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_ID = "google/cellgemma-e4b"

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)


class ExpressionDecoder(nn.Module):
    """Dataset-specific Stage 2 MLP reconstructing continuous residual deltas."""

    def __init__(self, input_dim: int, hidden_dims: list[int], max_exp_arg: float = 88.0):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers: list[nn.Module] = [self.bn0]
        d = input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features: torch.Tensor, control_expression: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        ctrl = control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


def load_hf_json(filename: str) -> dict:
    with open(hf_hub_download(MODEL_ID, filename), encoding="utf-8") as f:
        return json.load(f)


def load_decoder(name: str) -> tuple[ExpressionDecoder, dict[str, float]]:
    cfg = load_hf_json(f"decoders/{name}/config.json")
    dec = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    weights = hf_hub_download(MODEL_ID, f"decoders/{name}/model.safetensors")
    dec.load_state_dict(safetensors.torch.load_file(weights))
    mean_deltas = load_hf_json(f"decoders/{name}/mean_delta_global.json")
    return dec.eval(), mean_deltas


def top_genes(v: np.ndarray, genes: list[str], k: int = 1000) -> str:
    ranked = [genes[i] for i in np.argsort(v)[::-1] if v[i] > 0]
    return " ".join(ranked[:k])


def build_prompt(perturbation_text: str, genes: list[str], ctrl_expr: np.ndarray, baseline: np.ndarray) -> str:
    return (
        f"{PREAMBLE}\n\n{perturbation_text}\n\n"
        f"Source: {top_genes(ctrl_expr, genes)}\n\n"
        f"Mean Global prediction: {top_genes(baseline, genes)}\n"
        "Target: "
    )


def parse_genes(text: str, gene_to_idx: dict[str, int]) -> tuple[list[str], list[str]]:
    tokens = text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+") and t[1:].upper() in gene_to_idx]
    down = [t[1:].upper() for t in tokens if t.startswith("-") and t[1:].upper() in gene_to_idx]
    return up, down


def reconstruct(
    text: str,
    genes: list[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    decoder: ExpressionDecoder,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    g2i = {g: i for i, g in enumerate(genes)}
    up, down = parse_genes(text, g2i)
    residual_vec = np.zeros_like(baseline)
    if up or down:
        task_oh = [0.0] * 7 + [1.0]
        feats, ctrl_vals, idxs = [], [], []
        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(g_list):
                idx = g2i[g]
                feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
                ctrl_vals.append(float(baseline[idx]))
                idxs.append(idx)
        with torch.no_grad():
            deltas = decoder(
                torch.tensor(feats, dtype=torch.float32),
                torch.tensor(ctrl_vals, dtype=torch.float32),
            )
        residual_vec[idxs] = deltas.cpu().numpy().flatten()
    predicted_expr = baseline + residual_vec
    return predicted_expr, predicted_expr - ctrl_expr, up, down


def main() -> None:
    parser = argparse.ArgumentParser(description="Test CellGemma E4B locally")
    parser.add_argument("--placement", choices=["smart-ple", "auto"], default="smart-ple", help="Device placement strategy")
    parser.add_argument("--gpu-mem", default="9.5GiB", help="Max GPU memory budget for device_map='auto'")
    parser.add_argument("--cpu-mem", default="48GiB", help="Max CPU memory budget for offload")
    parser.add_argument("--max-new-tokens", type=int, default=180, help="Tokens to generate (180 for quick test, 8192 for full)")
    parser.add_argument("--temperature", type=float, default=0.0, help="0.0 for greedy, 0.7 for benchmark sampling")
    parser.add_argument("--no-4bit", action="store_true", help="Load full bfloat16 with CPU offload instead of 4-bit")
    args = parser.parse_args()

    print("=== Environment ===")
    print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name} | Total VRAM: {props.total_memory / (1024**3):.2f} GiB")
    else:
        raise SystemExit("CUDA GPU is not available to PyTorch.")

    print("\n=== Downloading Stage 2 assets (controls_sample.json + tahoe decoder) ===")
    t0 = time.perf_counter()
    controls_all = load_hf_json("controls_sample.json")
    decoder, mean_deltas = load_decoder("tahoe")
    genes = [g.upper() for g in controls_all["tahoe"]["genes"]]
    ctrl_expr = np.array(controls_all["tahoe"]["cells"][0]["expression"], dtype=np.float32)
    mean_deltas_up = {k.upper(): float(v) for k, v in mean_deltas.items()}
    mean_vec = np.array([mean_deltas_up[g] for g in genes], dtype=np.float32)
    baseline = np.maximum(0.0, ctrl_expr + mean_vec)
    print(f"Loaded Stage 2 assets in {time.perf_counter() - t0:.1f}s ({len(genes)} genes)")

    print("\n=== Loading Tokenizer & Model ===")
    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    if args.placement == "smart-ple" and not args.no_4bit:
        # Keep all 4-bit Linear layers + embed_tokens on GPU (~3.7 GB VRAM),
        # and place only the 6.07 GB Per-Layer Embedding lookup table on CPU RAM.
        device_map: str | dict[str, int | str] = {
            "model.embed_tokens": 0,
            "model.embed_tokens_per_layer": "cpu",
            "model.per_layer_model_projection": 0,
            "model.per_layer_projection_norm": 0,
            "model.norm": 0,
            "model.rotary_emb": 0,
            "lm_head": 0,
        }
        for i in range(42):
            device_map[f"model.layers.{i}"] = 0
        load_kwargs: dict = {
            "device_map": device_map,
            "low_cpu_mem_usage": True,
            "use_kernels": False,
        }
    else:
        load_kwargs = {
            "device_map": "auto",
            "max_memory": {0: args.gpu_mem, "cpu": args.cpu_mem},
            "low_cpu_mem_usage": True,
            "use_kernels": False,
        }
    if args.no_4bit:
        load_kwargs["dtype"] = torch.bfloat16
        print(f"Mode: bfloat16 with max_memory={load_kwargs['max_memory']}")
    else:
        load_kwargs["dtype"] = torch.bfloat16
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            llm_int8_enable_fp32_cpu_offload=True,
        )
        print(f"Mode: 4-bit NF4 ({args.placement})")

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **load_kwargs).eval()
    load_elapsed = time.perf_counter() - t_load
    print(f"Model loaded in {load_elapsed:.1f}s")

    device_map = getattr(model, "hf_device_map", {})
    gpu_modules = sum(1 for v in device_map.values() if v == 0 or v == "cuda:0")
    cpu_modules = sum(1 for v in device_map.values() if v == "cpu")
    disk_modules = sum(1 for v in device_map.values() if v == "disk")
    print(f"Device map modules -> GPU: {gpu_modules}, CPU: {cpu_modules}, Disk: {disk_modules}")
    if "model.embed_tokens_per_layer" in device_map:
        print(f"  embed_tokens_per_layer -> {device_map['model.embed_tokens_per_layer']}")
    if "model.embed_tokens" in device_map:
        print(f"  embed_tokens -> {device_map['model.embed_tokens']}")
    print(
        f"VRAM allocated: {torch.cuda.memory_allocated(0) / (1024**3):.2f} GiB | "
        f"reserved: {torch.cuda.memory_reserved(0) / (1024**3):.2f} GiB"
    )

    print("\n=== Running Panobinostat (0.5 uM) on Tahoe Cell #0 ===")
    pert_text = (
        "Drug name: Panobinostat\n"
        "Drug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1\n"
        "Concentration: 0.5 uM"
    )
    prompt = build_prompt(pert_text, genes, ctrl_expr, baseline)
    formatted = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
    first_param_device = next(model.parameters()).device
    inputs = tokenizer(formatted, return_tensors="pt", add_special_tokens=False).to(first_param_device)
    prompt_len = int(inputs["input_ids"].shape[1])
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")

    torch.cuda.reset_peak_memory_stats(0)
    t_gen = time.perf_counter()
    gen_kwargs = {
        **inputs,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.temperature > 0.01,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": [tokenizer.eos_token_id, eot_id],
    }
    if args.temperature > 0.01:
        gen_kwargs["temperature"] = args.temperature

    with torch.no_grad():
        outputs = model.generate(**gen_kwargs)
    gen_elapsed = time.perf_counter() - t_gen

    gen_ids = outputs[0, prompt_len:]
    gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    n_gen = int(gen_ids.shape[0])

    pred_expr, pred_lfc, up, down = reconstruct(gen_text, genes, ctrl_expr, baseline, decoder)

    print(f"Prompt tokens: {prompt_len} | Generated tokens: {n_gen}")
    print(f"Generation time: {gen_elapsed:.2f}s ({n_gen / max(gen_elapsed, 1e-6):.2f} tok/s)")
    print(f"Peak VRAM allocated: {torch.cuda.max_memory_allocated(0) / (1024**3):.2f} GiB")
    print(f"Parsed UP genes ({len(up)}):   {up[:15]}")
    print(f"Parsed DOWN genes ({len(down)}): {down[:15]}")
    print(f"Raw output preview: {gen_text[:300]}")
    print(f"Predicted expr shape: {pred_expr.shape} | LFC range: [{pred_lfc.min():.3f}, {pred_lfc.max():.3f}]")


if __name__ == "__main__":
    main()
