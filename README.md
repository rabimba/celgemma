# CellGemma Perturbation Studio

An interactive local and remote workbench for Google DeepMind's [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) two-stage single-cell perturbation model — featuring **3 tailored personas** (`Explorer`, `Biologist`, `Researcher`), an optional contextual **`? Guide` sidearm**, **Mouse MGI $\rightarrow$ HGNC** translation, custom Stage 2 assay calibration, and quantitative benchmark evaluation.

> **Read the Engineering Story (Part 1):** [CellGemma Perturbation Studio: Running a 282K-Vocab Virtual Cell Model on a 12 GB Laptop GPU](https://blog.rabimba.fyi/2026/12/cellgemma-perturbation-studio-running.html) on [blog.rabimba.fyi](https://blog.rabimba.fyi/)  
> **Part 2 (Workflows Draft & Walkthrough Media):** [`blog_drafts/post2_cellgemma_workflows_and_guide.html`](blog_drafts/post2_cellgemma_workflows_and_guide.html) · [Watch Narrated E2E Walkthrough (MP4)](https://github.com/rabimba/celgemma/raw/main/blog_drafts/media/screencast_e2e_voiceover.mp4)

![CellGemma Perturbation Studio Walkthrough](blog_drafts/media/screencast_e2e_voiceover.gif)

---

## Key Capabilities

### Three Persona-Adapted Experiences + Optional `? Guide` Sidearm
- **Explorer:** Plain-English workflow (`1. Pick a Cell` $\rightarrow$ `2. Pick a Treatment` $\rightarrow$ `Simulate Cell`), curated one-click examples, biological pathway/verdict summary, interactive **Cell Map** (Nucleus / Cytoplasm / Surface Membrane), and **3D View**.
- **Biologist:** Unlocks full experimental customization while hiding ML sampling noise:
  - **Mouse (`MGI→HGNC`) Ortholog Translation:** `18,781` strict 1:1 orthologs + `1,399` 1:many paralog groups (`data/mouse_human_orthologs.json`) with selectable `skip` / `first` / `split` strategies and side-by-side `HGNC (Mgi)` labels.
  - **Single-Cell Matrix Pseudobulking:** Upload CSV/TSV/JSON expression profiles or multi-cell matrices, filter dynamically by `cell_type`/`cluster`, normalize raw counts (`10k`, `100k`, or `CPM`) + `log1p`, and aggregate by `sum` or `mean`.
  - **In-Silico Baseline Gene Editor:** Override any gene's baseline expression (`baseline_overrides`, e.g., `TP53 = 0.0` knockout background) prior to Stage 1 prompt ranking and Stage 2 decoding.
  - **Rich Perturbation Context & Calibration:** Curated small molecules (`14` drugs + PubChem lookup + RDKit `ETKDGv3`/`MMFF94` 3D conformers), `nM`/`uM`/`mM` units, CRISPR knockdowns (`19,881`-gene catalog + 3D STRING hubs), cytokines, `+ Combo` builder, optional `custom_kg_text` notes, `Dose Sweep`, `Multi-Cell` population runs, `Compare A/B`, and **Calibrate Assay** (train custom Stage 2 MLPs from $\ge 2$ Control/Perturbed pairs).
- **Researcher:** Surfacing full Stage 1 + Stage 2 internals:
  - Sampling controls (`Temp`, `Seed`, `Top-p`, `Top-k`, `Rep Penalty`) + 1-click **Apply Paper Preset (`T=0.7`, `1000` genes, `8192` tokens)** and `Raw <PERTURBATION>` metadata mode.
  - Full response decomposition columns (`Ctrl`, `MeanShift`, `Residual`, `Predicted Expression`), live token ticker, `prefill`/`decode tok/s`, and `Control vs. Predicted Scatter & Residual Decomposition`.
  - **Researcher Lab:** `282,240`-vocab single-token diagnostics (`inspect_prompt_tokens`) & live `hf_device_map` readout, **Ground-Truth Benchmark Evaluator** (`Pearson Δ` vs. Mean-Shift Baseline, `Top-20`/`Top-50 DEG Pearson Δ`, `Top-20 Sign Match %`, `Jaccard@20`, `RMSE LFC`), **Multi-Cell / Multi-Seed Batch Evaluator** (`/api/batch_evaluate`), **Zero-Shot Raw Backbone Sandbox**, and one-click **Export Python** (`/api/export_python`).
- **Contextual `? Guide` Sidearm:** Closed by default; toggles open to provide persona-specific checklists, 1-click goal recipes, glossary definitions, and deterministic **Analyze Run** summaries grounded directly in the active prediction.

### All 13 Pretrained Stage 2 `ExpressionDecoder`s
- **Small Molecules:** `tahoe` (Tahoe-100M), `sciplex` (SciPlex 3), `emeraldbay`, `l1000` (LINCS L1000)
- **CRISPR Screens:** `k562`, `hepg2`, `jurkat`, `rpe1` (Nadig/Replogle CRISPRi), `norman` (Norman Combinatorial CRISPRa), `vcc` (Virtual Cell Challenge hESC)
- **Cytokines & Clinical:** `parse` (Parse 10M PBMC), `dong` (Dong PBMC), `tisch` (TISCH2 Clinical Cohorts)

### Switchable Local (`smart-ple` 12 GB GPU) or Remote Server Inference
- **`auto` / `smart-ple`:** Runs locally on 12 GB GPUs (verified on NVIDIA RTX 4080 Laptop GPU, 11.99 GiB VRAM) via 4-bit NF4 (`bitsandbytes`) across all 42 transformer layers with `model.embed_tokens_per_layer` offloaded to system RAM (`~3.45 GiB` idle / `~9.13 GiB` peak VRAM).
- **`bf16` / Remote Server:** Switch directly in the header settings modal to any 24 GB+ VRAM remote instance (`remote_server/`) for unquantized `bfloat16` throughput over Bearer-authenticated NDJSON streaming.

---

## Quick Start

```powershell
# 1. Create virtual environment & install dependencies
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Launch the local server
.\.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8000
```

Open **`http://127.0.0.1:8000`** in your browser.

*(Optional: set `HF_HUB_OFFLINE=1` once `google/cellgemma-e4b` and its decoders are cached locally for instant offline startup.)*

---

## Running Tests

Runs unit and FastAPI endpoint tests across all 13 decoders, MGI orthologs & paralog modes, cluster pseudobulking, baseline gene overrides, units, benchmark metrics, custom Stage 2 training, and Python export (no 8B LLM weight load required):

```powershell
$env:HF_HUB_OFFLINE="1"
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Project Structure

- [`cellgemma_core.py`](cellgemma_core.py) — Two-stage CellGemma engine, `ExpressionDecoder` MLPs, MGI ortholog translator, matrix/pseudobulk parser, `smart-ple` hardware loader, benchmark scorer, and Python code generator.
- [`server.py`](server.py) — FastAPI server, NDJSON token streaming, local/remote GPU proxy, PubChem lookup, batch evaluation, and Stage 2 training endpoints.
- [`static/`](static/) — Vanilla HTML/CSS/JS frontend (`index.html`, `styles.css`, `app.js`) implementing `Explorer` / `Biologist` / `Researcher` personas, `? Guide` sidearm, interactive canvases (`Cell Map`, `3D Molecule / STRING Hub`, `Scatter`), and WCAG accessibility controls.
- [`data/`](data/) — `gene_catalog.json` (`19,881` genes) and `mouse_human_orthologs.json` (`18,781` 1:1 + `1,399` 1:many MGI orthologs).
- [`remote_server/`](remote_server/) — Standalone remote 24 GB+ `bfloat16` GPU inference server.
- [`tests/test_core.py`](tests/test_core.py) — Pytest suite for core engine and API endpoints.
- [`blog_drafts/`](blog_drafts/) — Blogger HTML posts, screenshots, animated workflow GIFs, and the narrated E2E walkthrough MP4.
