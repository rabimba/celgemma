"""Unit and API tests for CellGemma Playground v2 (no 8B LLM weight load required)."""

from __future__ import annotations

import shutil
import numpy as np
from fastapi.testclient import TestClient

from cellgemma_core import (
    CUSTOM_DECODERS_DIR,
    DATASET_CATALOG,
    PREAMBLE,
    CellGemmaPlaygroundEngine,
    parse_custom_expression_text,
    parse_smiles_2d,
    translate_mouse_gene_to_human,
)
from server import app


def test_all_13_decoders_and_baseline_resolution():
    eng = CellGemmaPlaygroundEngine(load_mode="cpu")
    assert len(DATASET_CATALOG) == 13
    for ds_id in DATASET_CATALOG:
        dec, mean_deltas, genes = eng.get_decoder(ds_id)
        assert len(genes) > 10000
        assert len(mean_deltas) >= len(genes) - 100
        resolved_genes, ctrl, base, meta = eng.resolve_control_cell(ds_id, cell_idx=0)
        assert len(resolved_genes) == len(ctrl) == len(base)
        assert np.all(base >= 0.0)
        assert meta["dataset"] == ds_id
        sample_toks = f"+{resolved_genes[0]} -{resolved_genes[1]}"
        out = eng.reconstruct_and_summarize(
            dataset=ds_id,
            genes=resolved_genes,
            cell_meta=meta,
            raw_text=sample_toks,
            ctrl_expr=ctrl,
            baseline=base,
            include_all_genes=True,
        )
        assert out["count_up"] == 1
        assert out["count_down"] == 1
        assert len(out["all_genes"]) == 2
        assert out["all_genes"][0]["pred_expr"] >= 0.0
        assert "verdict" in out and "pathways" in out and "scatter_points" in out


def test_mouse_ortholog_translation_and_matrix_pseudobulk():
    tr = translate_mouse_gene_to_human("Trp53")
    assert tr["human_symbol"] == "TP53"
    assert tr["status"] == "1to1"

    genes = ["TP53", "MYC", "CDKN1A", "GAPDH"]
    matrix_csv = (
        "cell_id,Trp53,Myc,Cdkn1a,Gapdh\n"
        "cell_1,10,20,5,100\n"
        "cell_2,30,40,15,100\n"
    )
    vec, stats = parse_custom_expression_text(
        matrix_csv, genes, is_raw_counts=True, species="mouse", aggregate="sum"
    )
    assert stats["cells_aggregated"] == 2
    assert stats["matched_genes"] == 4
    assert stats["ortholog_report"]["species"] == "mouse"
    assert np.all(vec > 0)


def test_combinatorial_cytokine_and_mouse_prompt():
    eng = CellGemmaPlaygroundEngine(load_mode="cpu")
    _, _, _, prompt, viz, meta = eng.prepare_cell_and_prompt(
        dataset="norman",
        cell_idx=0,
        items=[
            {"kind": "crispr", "gene": "Trp53"},
            {"kind": "cytokine", "gene": "Ifng"},
        ],
        custom_species="mouse",
    )
    assert prompt.startswith(PREAMBLE)
    assert "Gene knockdown: TP53" in prompt
    assert "\nIFNG\n" in prompt
    assert prompt.endswith("Target: ")
    assert viz["mode"] == "crispr"
    assert len(meta["target_translations"]) == 2


def test_tokenizer_diagnostics_and_ground_truth_scoring():
    eng = CellGemmaPlaygroundEngine(load_mode="cpu")
    genes, ctrl, base, prompt, _, meta = eng.prepare_cell_and_prompt(
        dataset="tahoe",
        cell_idx=0,
        items=[{"kind": "drug", "drug_name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "concentration_um": 1.0}],
    )
    tok_info = eng.inspect_prompt_tokens(prompt)
    assert tok_info["vocab_size"] >= 280000
    assert tok_info["total_prompt_tokens"] > 100
    assert tok_info["sections"]["source"]["single_token_pct"] > 90.0

    # Score against synthetic ground truth
    gt_lines = "\n".join(f"{g},{float(base[i]) + (0.4 if i == 0 else 0.0)}" for i, g in enumerate(genes[:100]))
    out = eng.reconstruct_and_summarize("tahoe", genes, meta, f"+{genes[0]}", ctrl, base, include_all_genes=True)
    scores = eng.score_against_ground_truth("tahoe", ctrl, base, out["all_genes"], gt_lines)
    assert "pearson_delta_cellgemma" in scores
    assert "pearson_delta_mean_shift" in scores


def test_custom_decoder_training_and_cleanup():
    eng = CellGemmaPlaygroundEngine(load_mode="cpu")
    genes_subset = ["TP53", "MYC", "CDKN1A", "GAPDH", "ACTB", "B2M", "CALR", "MDM2", "HSP90B1", "HSPA5"] * 6
    # Use 60 real HGNC genes from catalog
    from cellgemma_core import GENE_CATALOG
    sample_genes = sorted(GENE_CATALOG.keys())[:60]
    p1_ctrl = "\n".join(f"{g},{1.0 + (i % 5) * 0.2}" for i, g in enumerate(sample_genes))
    p1_pert = "\n".join(f"{g},{1.0 + (i % 5) * 0.2 + (0.6 if i < 15 else -0.4 if i < 30 else 0.0)}" for i, g in enumerate(sample_genes))
    p2_ctrl = "\n".join(f"{g},{1.5 + (i % 4) * 0.2}" for i, g in enumerate(sample_genes))
    p2_pert = "\n".join(f"{g},{1.5 + (i % 4) * 0.2 + (0.5 if i < 15 else -0.3 if i < 30 else 0.0)}" for i, g in enumerate(sample_genes))
    try:
        res = eng.train_custom_decoder(
            name="pytest_tmp_dec",
            label="Pytest Temp",
            cell_context="Test",
            pairs=[(p1_ctrl, p1_pert), (p2_ctrl, p2_pert)],
            epochs=15,
        )
        assert res["id"] == "pytest_tmp_dec"
        assert res["genes"] == 60
        dec, _, dec_genes = eng.get_decoder("pytest_tmp_dec")
        assert len(dec_genes) == 60
    finally:
        shutil.rmtree(CUSTOM_DECODERS_DIR / "pytest_tmp_dec", ignore_errors=True)


def test_smiles_and_fastapi_endpoints():
    mol = parse_smiles_2d("CC(=O)Oc1ccccc1C(=O)O")
    assert mol["canonical_smiles"] == "CC(=O)Oc1ccccc1C(=O)O"
    assert mol["num_atoms"] == 13

    client = TestClient(app)
    r = client.get("/api/bootstrap")
    assert r.status_code == 200
    data = r.json()
    assert len(data["datasets"]) >= 13
    assert len(data["curated_drugs"]) >= 10

    assert client.get("/favicon.ico").status_code == 204
    assert client.get("/api/drugs/search", params={"q": "aspirin"}).json()["results"][0]["name"] == "Aspirin"
    assert client.get("/api/genes/translate", params={"gene": "Trp53"}).json()["human_symbol"] == "TP53"
    r_mouse = client.get("/api/sample_mouse_cell", params={"dataset": "tahoe"})
    assert r_mouse.status_code == 200
    assert "gene,expression" in r_mouse.json()["csv_text"]

    r_ex = client.get("/api/example_preview")
    assert r_ex.status_code == 200
    assert r_ex.json()["is_preview"] is True
    assert r_ex.json()["state"]["count_up"] > 0

    r_tok = client.post(
        "/api/tokenize_inspect",
        json={"dataset": "tisch", "cell_idx": 0, "source_top_k": 100, "items": [{"kind": "clinical", "treatment": "anti-PD-1 immunotherapy"}]},
    )
    assert r_tok.status_code == 200
    assert r_tok.json()["total_prompt_tokens"] > 100
