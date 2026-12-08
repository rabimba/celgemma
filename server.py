"""FastAPI server for CellGemma Complete Playground & Remote GPU Inference Proxy."""

from __future__ import annotations

import hmac
import json
import os
import urllib.parse
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from cellgemma_core import (
    CURATED_DRUGS,
    CURATED_PRESETS,
    CellGemmaPlaygroundEngine,
    parse_custom_expression_text,
    parse_smiles_2d,
    translate_mouse_gene_to_human,
)

ROOT_DIR = Path(__file__).resolve().parent
STATIC_DIR = ROOT_DIR / "static"

API_ONLY = os.environ.get("CELLGEMMA_API_ONLY", "0") == "1"
SERVER_API_KEY = os.environ.get("CELLGEMMA_API_KEY", "").strip()

backend_config: dict[str, str] = {
    "mode": "remote" if os.environ.get("CELLGEMMA_REMOTE_URL", "").strip() else "local",
    "remote_url": os.environ.get("CELLGEMMA_REMOTE_URL", "").strip().rstrip("/"),
    "remote_api_key": os.environ.get("CELLGEMMA_REMOTE_API_KEY", "").strip(),
}

engine = CellGemmaPlaygroundEngine()
if os.environ.get("CELLGEMMA_PRELOAD", "0") == "1" and backend_config["mode"] == "local":
    engine.start_background_preload()

app = FastAPI(title="CellGemma Complete Playground", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

if STATIC_DIR.is_dir() and not API_ONLY:
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _verify_server_api_key(request: Request) -> None:
    if not SERVER_API_KEY:
        return
    auth = request.headers.get("authorization", "")
    token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    if not token or not hmac.compare_digest(token, SERVER_API_KEY):
        raise HTTPException(status_code=401, detail="Invalid or missing Bearer API key.")


class PerturbationItem(BaseModel):
    kind: Literal["drug", "crispr", "cytokine", "clinical", "raw"]
    drug_name: str = Field(default="Custom Compound", max_length=80)
    smiles: str = Field(default="", max_length=250)
    concentration_um: float = Field(default=0.5, ge=0.0001, le=100000.0)
    unit: Literal["uM", "nM", "mM"] = "uM"
    gene: str = Field(default="", max_length=24)
    custom_kg_text: str = Field(default="", max_length=4000)
    treatment: str = Field(default="", max_length=500)
    raw_text: str = Field(default="", max_length=4000)


class PredictRequest(BaseModel):
    dataset: str = Field(default="tahoe")
    cell_idx: int = Field(default=0, ge=0, le=99)
    items: list[PerturbationItem] = Field(min_length=1, max_length=6)
    max_new_tokens: int = Field(default=180, ge=32, le=8192)
    temperature: float = Field(default=0.0, ge=0.0, le=1.5)
    top_p: float = Field(default=1.0, ge=0.05, le=1.0)
    top_k: int = Field(default=50, ge=1, le=500)
    repetition_penalty: float = Field(default=1.0, ge=1.0, le=2.0)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)
    custom_expression_text: str | None = Field(default=None, max_length=5_000_000)
    custom_is_raw_counts: bool = False
    custom_species: Literal["human", "mouse"] = "human"
    custom_aggregate: Literal["sum", "mean"] = "sum"
    custom_paralog_mode: Literal["skip", "first", "split"] = "skip"
    custom_target_sum: float = Field(default=10000.0, ge=100.0, le=10_000_000.0)
    custom_cluster_value: str | None = Field(default=None, max_length=120)
    baseline_overrides: dict[str, float] | None = None
    source_top_k: int = Field(default=1000, ge=50, le=1000)


class CustomCellPreviewRequest(BaseModel):
    dataset: str = Field(default="tahoe")
    custom_expression_text: str = Field(..., min_length=1, max_length=5_000_000)
    custom_is_raw_counts: bool = False
    custom_species: Literal["human", "mouse"] = "human"
    custom_aggregate: Literal["sum", "mean"] = "sum"
    custom_paralog_mode: Literal["skip", "first", "split"] = "skip"
    custom_target_sum: float = Field(default=10000.0, ge=100.0, le=10_000_000.0)
    custom_cluster_value: str | None = Field(default=None, max_length=120)
    source_top_k: int = Field(default=1000, ge=50, le=1000)


class GroundTruthScoreRequest(BaseModel):
    dataset: str = Field(default="tahoe")
    cell_idx: int = Field(default=0, ge=0, le=99)
    custom_expression_text: str | None = Field(default=None, max_length=5_000_000)
    custom_is_raw_counts: bool = False
    custom_species: Literal["human", "mouse"] = "human"
    custom_aggregate: Literal["sum", "mean"] = "sum"
    custom_paralog_mode: Literal["skip", "first", "split"] = "skip"
    custom_target_sum: float = Field(default=10000.0, ge=100.0, le=10_000_000.0)
    custom_cluster_value: str | None = Field(default=None, max_length=120)
    baseline_overrides: dict[str, float] | None = None
    source_top_k: int = Field(default=1000, ge=50, le=1000)
    ground_truth_text: str = Field(..., min_length=1, max_length=5_000_000)
    gt_is_raw_counts: bool = False
    pred_entries: list[dict[str, Any]] = Field(default_factory=list)


class BatchEvaluateRequest(BaseModel):
    dataset: str = Field(default="tahoe")
    items: list[PerturbationItem] = Field(min_length=1, max_length=6)
    cell_indices: list[int] = Field(default=[0, 1, 2], min_length=1, max_length=10)
    seeds: list[int | None] = Field(default=[42], min_length=1, max_length=5)
    max_new_tokens: int = Field(default=180, ge=32, le=8192)
    temperature: float = Field(default=0.7, ge=0.0, le=1.5)
    top_p: float = Field(default=1.0, ge=0.05, le=1.0)
    top_k: int = Field(default=50, ge=1, le=500)
    repetition_penalty: float = Field(default=1.0, ge=1.0, le=2.0)
    source_top_k: int = Field(default=1000, ge=50, le=1000)
    custom_species: Literal["human", "mouse"] = "human"
    baseline_overrides: dict[str, float] | None = None


class DecoderPairInput(BaseModel):
    control_text: str = Field(..., min_length=1, max_length=2_000_000)
    perturbed_text: str = Field(..., min_length=1, max_length=2_000_000)


class TrainDecoderRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=40)
    label: str = Field(default="", max_length=80)
    cell_context: str = Field(default="", max_length=120)
    species: Literal["human", "mouse"] = "human"
    is_raw_counts: bool = False
    epochs: int = Field(default=80, ge=10, le=300)
    pairs: list[DecoderPairInput] = Field(..., min_length=2, max_length=50)


class RawGenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=20_000)
    max_new_tokens: int = Field(default=128, ge=8, le=2048)
    temperature: float = Field(default=0.0, ge=0.0, le=1.5)
    top_p: float = Field(default=1.0, ge=0.05, le=1.0)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)


class BackendConfigRequest(BaseModel):
    mode: Literal["local", "remote"]
    remote_url: str = Field(default="", max_length=500)
    remote_api_key: str = Field(default="", max_length=500)


@app.get("/favicon.ico")
async def favicon():
    return Response(status_code=204)


@app.get("/", response_model=None)
async def root_index():
    if API_ONLY or not (STATIC_DIR / "index.html").is_file():
        return JSONResponse({
            "service": "CellGemma Inference Server",
            "api_only": API_ONLY,
            "model_status": engine.get_model_status(),
        })
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/health")
async def health():
    return await model_status()


@app.get("/api/model_status")
async def model_status():
    local_status = engine.get_model_status()
    if backend_config["mode"] == "remote" and backend_config["remote_url"]:
        headers = {}
        if backend_config["remote_api_key"]:
            headers["Authorization"] = f"Bearer {backend_config['remote_api_key']}"
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                r = await client.get(f"{backend_config['remote_url']}/api/model_status", headers=headers)
                r.raise_for_status()
                remote_data = r.json()
                remote_data["backend"] = "remote"
                remote_data["remote_url"] = backend_config["remote_url"]
                return JSONResponse(remote_data)
        except Exception as exc:
            return JSONResponse({
                "backend": "remote",
                "remote_url": backend_config["remote_url"],
                "state": "error",
                "error": f"Remote unreachable: {exc}",
                "local_fallback": local_status,
            })
    return JSONResponse(local_status)


@app.post("/api/config/backend")
async def update_backend_config(req: BackendConfigRequest, request: Request):
    _verify_server_api_key(request)
    if req.mode == "remote":
        url = req.remote_url.strip().rstrip("/")
        if not url.startswith(("http://", "https://")):
            raise HTTPException(status_code=400, detail="Remote URL must start with http:// or https://")
        backend_config["mode"] = "remote"
        backend_config["remote_url"] = url
        backend_config["remote_api_key"] = req.remote_api_key.strip()
    else:
        backend_config["mode"] = "local"
    return await model_status()


@app.get("/api/bootstrap")
async def bootstrap():
    featured_genes = [
        "MYC", "DNMT1", "TP53", "KRAS", "EGFR", "GATA1",
        "BRCA1", "EZH2", "HDAC1", "STAT3", "BCL2", "CDK4",
        "IFNG", "TNF", "IL6", "IL2",
    ]
    return JSONResponse({
        "datasets": engine.list_datasets(),
        "presets": CURATED_PRESETS,
        "curated_drugs": CURATED_DRUGS,
        "featured_genes": [g for g in featured_genes if g in engine.kg],
        "total_kg_genes": len(engine.kg),
        "backend_config": {
            "mode": backend_config["mode"],
            "remote_url": backend_config["remote_url"],
            "has_api_key": bool(backend_config["remote_api_key"]),
        },
        "model_status": engine.get_model_status(),
    })


@app.get("/api/drugs/search")
async def search_drugs(q: str = Query(..., min_length=1, max_length=100)):
    ql = q.strip().lower()
    matches = [d for d in CURATED_DRUGS if ql in d["name"].lower() or ql in d["moa"].lower()]
    if matches:
        return JSONResponse({"source": "curated", "results": matches})
    # Optional PubChem lookup if user types a custom compound name while online
    try:
        encoded = urllib.parse.quote(q.strip())
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{encoded}/property/CanonicalSMILES,IsomericSMILES/JSON"
        async with httpx.AsyncClient(timeout=4.0) as client:
            r = await client.get(url)
            if r.status_code == 200:
                props = r.json().get("PropertyTable", {}).get("Properties", [])
                if props:
                    smi = props[0].get("IsomericSMILES") or props[0].get("CanonicalSMILES") or ""
                    if smi:
                        return JSONResponse({
                            "source": "pubchem",
                            "results": [{"name": q.strip(), "moa": "PubChem lookup", "smiles": smi, "default_um": 0.5}],
                        })
    except Exception:
        pass
    return JSONResponse({"source": "none", "results": []})


@app.get("/api/cell_summary")
async def get_cell_summary(
    dataset: str = Query(default="tahoe"),
    cell_idx: int = Query(default=0, ge=0, le=99),
):
    try:
        _, _, _, meta = engine.resolve_control_cell(dataset=dataset, cell_idx=cell_idx)
        return JSONResponse(meta)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/parse_custom_cell")
async def parse_custom_cell(req: CustomCellPreviewRequest):
    try:
        _, _, genes = engine.get_decoder(req.dataset)
        vec, stats = parse_custom_expression_text(
            req.custom_expression_text,
            genes,
            is_raw_counts=req.custom_is_raw_counts,
            target_sum=req.custom_target_sum,
            species=req.custom_species,
            aggregate=req.custom_aggregate,
            paralog_mode=req.custom_paralog_mode,
            cluster_value=req.custom_cluster_value,
        )
        top_idx = vec.argsort()[::-1][:10]
        top_genes = [
            {"gene": genes[int(i)], "expr": round(float(vec[int(i)]), 2)}
            for i in top_idx
            if vec[int(i)] > 0
        ]
        return JSONResponse({**stats, "top_genes": top_genes, "dataset": req.dataset})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/molecule")
async def get_molecule(smiles: str = Query(..., min_length=1, max_length=250)):
    try:
        return JSONResponse(parse_smiles_2d(smiles))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/gene_graph")
async def get_gene_graph(
    gene: str = Query(..., min_length=1, max_length=24),
    species: Literal["human", "mouse"] = Query(default="human"),
):
    try:
        return JSONResponse(engine.get_gene_graph(gene, species=species))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/genes/search")
async def search_genes(
    q: str = Query(..., min_length=1, max_length=24),
    species: Literal["human", "mouse"] = Query(default="human"),
):
    return JSONResponse({"results": engine.search_genes(q, species=species)})


@app.get("/api/genes/translate")
async def translate_gene(gene: str = Query(..., min_length=1, max_length=24)):
    return JSONResponse(translate_mouse_gene_to_human(gene))


@app.get("/api/sample_mouse_cell")
async def sample_mouse_cell(dataset: str = Query(default="tahoe")):
    return JSONResponse({"dataset": dataset, "csv_text": engine.get_sample_mouse_cell_csv(dataset)})


@app.post("/api/preload")
async def preload_model(request: Request):
    _verify_server_api_key(request)
    if backend_config["mode"] == "local":
        engine.start_background_preload()
    return await model_status()


@app.get("/api/example_preview")
async def example_preview():
    """Returns a fast Stage 2 example preview grounded in real Panobinostat Cell #0 reconstruction."""
    genes, ctrl, base, meta = engine.resolve_control_cell("tahoe", cell_idx=0)
    sample_tokens = (
        "+HSP90B1 -MDM2 +HSPA5 -SMAD3 +PDIA4 -PTPRJ +CALR -CA12 +H1-0 -FNDC3B "
        "+H3-3B -GRB10 +MYH9 -GBE1 +SAT1 -SOD2 +AREG -NDRG1 +ARL6IP1 -SPTBN1 "
        "+JPT1 -NRIP1 +CALM1 -KANSL1 +PABPC1 -USP34 +CALM2 -ITSN2 +ALDOA -PTK2"
    )
    state_out = engine.reconstruct_and_summarize(
        dataset="tahoe",
        genes=genes,
        cell_meta=meta,
        raw_text=sample_tokens,
        ctrl_expr=ctrl,
        baseline=base,
        is_truncated=True,
        include_all_genes=True,
    )
    return JSONResponse({"is_preview": True, "label": "Panobinostat · 0.5 uM", "state": state_out})


@app.post("/api/preview_prompt")
async def preview_prompt(req: PredictRequest):
    try:
        _, _, _, prompt, viz, cell_meta = engine.prepare_cell_and_prompt(
            dataset=req.dataset,
            cell_idx=req.cell_idx,
            items=[item.model_dump() for item in req.items],
            custom_expression_text=req.custom_expression_text,
            custom_is_raw_counts=req.custom_is_raw_counts,
            custom_species=req.custom_species,
            custom_aggregate=req.custom_aggregate,
            custom_paralog_mode=req.custom_paralog_mode,
            custom_target_sum=req.custom_target_sum,
            custom_cluster_value=req.custom_cluster_value,
            baseline_overrides=req.baseline_overrides,
            source_top_k=req.source_top_k,
        )
        return JSONResponse({"prompt": prompt, "input_viz": viz, "cell_meta": cell_meta})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/tokenize_inspect")
async def tokenize_inspect(req: PredictRequest):
    try:
        _, _, _, prompt, _, _ = engine.prepare_cell_and_prompt(
            dataset=req.dataset,
            cell_idx=req.cell_idx,
            items=[item.model_dump() for item in req.items],
            custom_expression_text=req.custom_expression_text,
            custom_is_raw_counts=req.custom_is_raw_counts,
            custom_species=req.custom_species,
            custom_aggregate=req.custom_aggregate,
            custom_paralog_mode=req.custom_paralog_mode,
            custom_target_sum=req.custom_target_sum,
            custom_cluster_value=req.custom_cluster_value,
            baseline_overrides=req.baseline_overrides,
            source_top_k=req.source_top_k,
        )
        return JSONResponse(engine.inspect_prompt_tokens(prompt))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/score_ground_truth")
async def score_ground_truth(req: GroundTruthScoreRequest):
    try:
        _, ctrl_expr, baseline, _ = engine.resolve_control_cell(
            dataset=req.dataset,
            cell_idx=req.cell_idx,
            custom_expression_text=req.custom_expression_text,
            custom_is_raw_counts=req.custom_is_raw_counts,
            custom_species=req.custom_species,
            custom_aggregate=req.custom_aggregate,
            custom_paralog_mode=req.custom_paralog_mode,
            custom_target_sum=req.custom_target_sum,
            custom_cluster_value=req.custom_cluster_value,
            baseline_overrides=req.baseline_overrides,
        )
        scores = engine.score_against_ground_truth(
            dataset=req.dataset,
            ctrl_expr=ctrl_expr,
            baseline=baseline,
            pred_entries=req.pred_entries,
            ground_truth_text=req.ground_truth_text,
            gt_is_raw_counts=req.gt_is_raw_counts,
            species=req.custom_species,
        )
        return JSONResponse(scores)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/train_decoder")
async def train_decoder(req: TrainDecoderRequest, request: Request):
    _verify_server_api_key(request)
    try:
        res = engine.train_custom_decoder(
            name=req.name,
            label=req.label,
            cell_context=req.cell_context,
            pairs=[(p.control_text, p.perturbed_text) for p in req.pairs],
            is_raw_counts=req.is_raw_counts,
            species=req.species,
            epochs=req.epochs,
        )
        return JSONResponse({**res, "datasets": engine.list_datasets()})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/raw_generate")
async def raw_generate(req: RawGenerateRequest, request: Request):
    _verify_server_api_key(request)
    try:
        return JSONResponse(
            engine.raw_generate(
                prompt=req.prompt,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
                seed=req.seed,
            )
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/export_python")
async def export_python(req: PredictRequest):
    try:
        code = engine.generate_python_snippet(
            dataset=req.dataset,
            cell_idx=req.cell_idx,
            items=[item.model_dump() for item in req.items],
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            repetition_penalty=req.repetition_penalty,
            seed=req.seed,
            source_top_k=req.source_top_k,
            species=req.custom_species,
            baseline_overrides=req.baseline_overrides,
        )
        return JSONResponse({"code": code})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/batch_evaluate")
async def batch_evaluate(req: BatchEvaluateRequest, request: Request):
    _verify_server_api_key(request)
    try:
        res = engine.batch_evaluate(
            dataset=req.dataset,
            items=[item.model_dump() for item in req.items],
            cell_indices=req.cell_indices,
            seeds=req.seeds,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            repetition_penalty=req.repetition_penalty,
            source_top_k=req.source_top_k,
            custom_species=req.custom_species,
            baseline_overrides=req.baseline_overrides,
        )
        return JSONResponse(res)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/predict_stream")
async def predict_stream(req: PredictRequest, request: Request):
    _verify_server_api_key(request)

    if backend_config["mode"] == "remote" and backend_config["remote_url"]:
        remote_url = f"{backend_config['remote_url']}/api/predict_stream"
        headers = {"Content-Type": "application/json"}
        if backend_config["remote_api_key"]:
            headers["Authorization"] = f"Bearer {backend_config['remote_api_key']}"

        async def _proxy_stream():
            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream(
                    "POST", remote_url, json=req.model_dump(), headers=headers
                ) as resp:
                    if resp.status_code >= 400:
                        err_body = await resp.aread()
                        yield json.dumps({
                            "type": "error",
                            "message": f"Remote GPU server error ({resp.status_code}): {err_body.decode('utf-8', 'ignore')}",
                        }) + "\n"
                        return
                    async for line in resp.aiter_lines():
                        if line.strip():
                            yield line + "\n"

        return StreamingResponse(
            _proxy_stream(),
            media_type="application/x-ndjson",
            headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"},
        )

    items_dicts = [item.model_dump() for item in req.items]
    try:
        engine.prepare_cell_and_prompt(
            dataset=req.dataset,
            cell_idx=req.cell_idx,
            items=items_dicts,
            custom_expression_text=req.custom_expression_text,
            custom_is_raw_counts=req.custom_is_raw_counts,
            custom_species=req.custom_species,
            custom_aggregate=req.custom_aggregate,
            custom_paralog_mode=req.custom_paralog_mode,
            custom_target_sum=req.custom_target_sum,
            custom_cluster_value=req.custom_cluster_value,
            baseline_overrides=req.baseline_overrides,
            source_top_k=req.source_top_k,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _local_ndjson():
        seq = 0
        try:
            for event in engine.stream_predict(
                dataset=req.dataset,
                cell_idx=req.cell_idx,
                items=items_dicts,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
                top_k=req.top_k,
                repetition_penalty=req.repetition_penalty,
                seed=req.seed,
                custom_expression_text=req.custom_expression_text,
                custom_is_raw_counts=req.custom_is_raw_counts,
                custom_species=req.custom_species,
                custom_aggregate=req.custom_aggregate,
                custom_paralog_mode=req.custom_paralog_mode,
                custom_target_sum=req.custom_target_sum,
                custom_cluster_value=req.custom_cluster_value,
                baseline_overrides=req.baseline_overrides,
                source_top_k=req.source_top_k,
            ):
                seq += 1
                payload = dict(event)
                payload["seq"] = seq
                yield json.dumps(payload) + "\n"
        except Exception as exc:
            seq += 1
            yield json.dumps({"seq": seq, "type": "error", "message": str(exc)}) + "\n"

    return StreamingResponse(
        _local_ndjson(),
        media_type="application/x-ndjson",
        headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"},
    )
