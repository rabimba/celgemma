# CellGemma Complete Playground

A full local/remote interactive workbench for Google DeepMind's [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) two-stage single-cell perturbation model.

## Features

- **All 13 Pretrained `ExpressionDecoder`s:**
  - Small Molecules: `tahoe`, `sciplex`, `emeraldbay`, `l1000`
  - CRISPR Screens: `k562`, `hepg2`, `jurkat`, `rpe1`, `norman`, `vcc`
  - Cytokines & Clinical: `parse`, `dong`, `tisch`
- **All Perturbation Modes + Combinatorial Builder:** Small-molecule drugs (SMILES + RDKit 3D conformer), CRISPR knockdowns (STRING KG context), Cytokines, Clinical treatments, raw metadata blocks, and multi-perturbation combinations.
- **Custom Control Cells:** Use bundled `tahoe` / `k562` control cells (or cross-mapped baselines for the other 11 datasets), or upload your own CSV/TSV/JSON expression profile with optional raw-count library-size normalization + `log1p`.
- **Switchable Local or Remote GPU Inference:**
  - `auto` / `smart-ple`: Runs on 12 GB GPUs (e.g., RTX 4080 Laptop GPU) using 4-bit NF4 quantization with `embed_tokens_per_layer` offloaded to system RAM (~3.4 GB idle / ~9.3 GB peak VRAM).
  - `bf16` / Remote Server: Connect the local UI directly to any 24 GB+ VRAM server (`remote_server/`) for unquantized `bfloat16` speed and full `8,192`-token generations.

## Quick Start (Local)

```powershell
.\.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000`.

## Running Tests

```powershell
$env:HF_HUB_OFFLINE="1"
.\.venv\Scripts\python.exe -m pytest -v
```
