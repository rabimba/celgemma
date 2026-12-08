"""Core CellGemma Two-Stage Engine: 13 decoders, mouse orthologs, pseudobulk, tokenizer diagnostics & custom decoder training."""

from __future__ import annotations

import csv
import io
import json
import math
import os
import queue
import re
import threading
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import safetensors.torch
import torch
from huggingface_hub import hf_hub_download
from torch import nn
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TextIteratorStreamer,
)

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors, rdDepictor, rdMolDescriptors

    HAS_RDKIT = True
except ImportError:  # pragma: no cover
    HAS_RDKIT = False

DEFAULT_MODEL_ID = os.environ.get("CELLGEMMA_MODEL_ID", "google/cellgemma-e4b")
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
CUSTOM_DECODERS_DIR = ROOT_DIR / "custom_decoders"

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

SMILES_ALLOW_RE = re.compile(r"^[A-Za-z0-9@+\-\[\]\(\)=#$%/\\.,]{1,250}$")
GENE_ALLOW_RE = re.compile(r"^[A-Z0-9\-.]{1,24}$")

DATASET_CATALOG: dict[str, dict[str, Any]] = {
    "tahoe": {
        "id": "tahoe",
        "label": "Tahoe-100M (Small Molecules)",
        "category": "Small Molecules",
        "cell_context": "Human cancer cell lines (sample: A549 Lung Carcinoma)",
        "assay": "Single-cell combinatorial drug screen",
        "has_native_samples": True,
        "default_sample_source": "tahoe",
        "recommended_kind": "drug",
    },
    "sciplex": {
        "id": "sciplex",
        "label": "SciPlex 3 (Small Molecules)",
        "category": "Small Molecules",
        "cell_context": "A549 / K562 / MCF7 cancer lines",
        "assay": "Single-cell chemical screen",
        "has_native_samples": False,
        "default_sample_source": "tahoe",
        "recommended_kind": "drug",
    },
    "emeraldbay": {
        "id": "emeraldbay",
        "label": "EmeraldBay (Targeted Pharmacology)",
        "category": "Small Molecules",
        "cell_context": "Cancer cell lines",
        "assay": "Single-cell targeted & combo pharmacology",
        "has_native_samples": False,
        "default_sample_source": "tahoe",
        "recommended_kind": "drug",
    },
    "l1000": {
        "id": "l1000",
        "label": "LINCS L1000 (Bulk Chemical)",
        "category": "Small Molecules",
        "cell_context": "Broad human cancer line panel",
        "assay": "High-throughput bulk transcriptomics",
        "has_native_samples": False,
        "default_sample_source": "tahoe",
        "recommended_kind": "drug",
    },
    "k562": {
        "id": "k562",
        "label": "Nadig/Replogle K562 (CRISPRi)",
        "category": "CRISPR Screens",
        "cell_context": "K562 Chronic Myeloid Leukemia",
        "assay": "Genome-scale single-cell CRISPRi",
        "has_native_samples": True,
        "default_sample_source": "k562",
        "recommended_kind": "crispr",
    },
    "hepg2": {
        "id": "hepg2",
        "label": "Nadig/Replogle HepG2 (CRISPRi)",
        "category": "CRISPR Screens",
        "cell_context": "HepG2 Hepatocellular Carcinoma",
        "assay": "Single-cell CRISPRi Perturb-seq",
        "has_native_samples": False,
        "default_sample_source": "k562",
        "recommended_kind": "crispr",
    },
    "jurkat": {
        "id": "jurkat",
        "label": "Nadig/Replogle Jurkat (CRISPRi)",
        "category": "CRISPR Screens",
        "cell_context": "Jurkat T-cell Leukemia",
        "assay": "Single-cell CRISPRi Perturb-seq",
        "has_native_samples": False,
        "default_sample_source": "k562",
        "recommended_kind": "crispr",
    },
    "rpe1": {
        "id": "rpe1",
        "label": "Nadig/Replogle RPE1 (CRISPRi)",
        "category": "CRISPR Screens",
        "cell_context": "RPE1 Retinal Pigment Epithelial",
        "assay": "Single-cell CRISPRi Perturb-seq",
        "has_native_samples": False,
        "default_sample_source": "k562",
        "recommended_kind": "crispr",
    },
    "norman": {
        "id": "norman",
        "label": "Norman Combinatorial CRISPRa",
        "category": "CRISPR Screens",
        "cell_context": "K562 (single & pairwise Perturb-seq)",
        "assay": "Single-cell combinatorial Perturb-seq",
        "has_native_samples": False,
        "default_sample_source": "k562",
        "recommended_kind": "crispr",
    },
    "vcc": {
        "id": "vcc",
        "label": "Virtual Cell Challenge (hESC CRISPR)",
        "category": "CRISPR Screens",
        "cell_context": "Human embryonic stem cells",
        "assay": "Single-cell CRISPR knockdown",
        "has_native_samples": False,
        "default_sample_source": "k562",
        "recommended_kind": "crispr",
    },
    "parse": {
        "id": "parse",
        "label": "Parse 10M PBMC (Cytokines)",
        "category": "Cytokines & Clinical",
        "cell_context": "Human peripheral blood mononuclear cells",
        "assay": "Combinatorial cytokine scRNA-seq",
        "has_native_samples": False,
        "default_sample_source": "k562",
        "recommended_kind": "cytokine",
    },
    "dong": {
        "id": "dong",
        "label": "Dong PBMC (Cytokines)",
        "category": "Cytokines & Clinical",
        "cell_context": "Human PBMC subpopulations",
        "assay": "Single & combo cytokine scRNA-seq",
        "has_native_samples": False,
        "default_sample_source": "k562",
        "recommended_kind": "cytokine",
    },
    "tisch": {
        "id": "tisch",
        "label": "TISCH2 Clinical Cohorts",
        "category": "Cytokines & Clinical",
        "cell_context": "Patient tumor microenvironment",
        "assay": "Clinical cohort single-cell profiles",
        "has_native_samples": False,
        "default_sample_source": "tahoe",
        "recommended_kind": "clinical",
    },
}

CURATED_DRUGS: list[dict[str, Any]] = [
    {"name": "Panobinostat", "moa": "HDAC inhibitor", "smiles": "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1", "default_um": 0.5},
    {"name": "Vorinostat", "moa": "HDAC inhibitor", "smiles": "O=C(CCCCCCC(=O)Nc1ccccc1)NO", "default_um": 1.0},
    {"name": "Dasatinib", "moa": "SRC/ABL kinase inhibitor", "smiles": "Cc1nc(Nc2ncc(C(=O)Nc3c(C)cccc3Cl)s2)cc(N2CCN(CCO)CC2)n1", "default_um": 0.5},
    {"name": "Trametinib", "moa": "MEK1/2 inhibitor", "smiles": "CC(=O)Nc1cccc(-n2c(=O)n(C3CC3)c(=O)c3c(Nc4ccc(I)cc4F)n(C)c(=O)c(C)c32)c1", "default_um": 0.5},
    {"name": "Imatinib", "moa": "BCR-ABL / KIT inhibitor", "smiles": "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1", "default_um": 1.0},
    {"name": "Gefitinib", "moa": "EGFR tyrosine kinase inhibitor", "smiles": "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1", "default_um": 1.0},
    {"name": "Bortezomib", "moa": "26S proteasome inhibitor", "smiles": "B(O)(O)[C@H](CC(C)C)NC(=O)[C@H](Cc1ccccc1)NC(=O)c1cnccn1", "default_um": 0.1},
    {"name": "Doxorubicin", "moa": "Topoisomerase II / DNA intercalator", "smiles": "COc1cccc2c1C(=O)c1c(O)c3c(c(O)c1C2=O)C[C@@](O)(C(=O)CO)C[C@@H]3O[C@H]1C[C@H](N)[C@H](O)[C@H](C)O1", "default_um": 0.5},
    {"name": "Olaparib", "moa": "PARP1/2 inhibitor", "smiles": "O=C(c1cc(Cc2n[nH]c(=O)c3ccccc23)ccc1F)N1CCN(C(=O)C2CC2)CC1", "default_um": 1.0},
    {"name": "Venetoclax", "moa": "BCL-2 inhibitor", "smiles": "CC1(C)CCC(CN2CCN(c3ccc(C(=O)NS(=O)(=O)c4ccc(NCC5CCOCC5)c([N+](=O)[O-])c4)c(Oc4cnc5[nH]ccc5c4)c3)CC2)=C(c2ccc(Cl)cc2)C1", "default_um": 0.5},
    {"name": "Dexamethasone", "moa": "Glucocorticoid receptor agonist", "smiles": "C[C@@H]1C[C@H]2[C@@H]3CCC4=CC(=O)C=C[C@]4(C)[C@@]3(F)[C@@H](O)C[C@]2(C)[C@@]1(O)C(=O)CO", "default_um": 1.0},
    {"name": "Rapamycin (Sirolimus)", "moa": "mTORC1 inhibitor", "smiles": r"CO[C@H]1C[C@@H]2CC[C@@H](C)[C@@](O)(O2)C(=O)C(=O)N2CCCC[C@H]2C(=O)O[C@H]([C@H](C)C[C@@H]2CC[C@@H](O)[C@H](OC)C2)CC(=O)[C@H](C)/C=C(\C)[C@@H](O)[C@@H](OC)C(=O)[C@H](C)C[C@H](C)/C=C/C=C/C=C/1C", "default_um": 0.1},
    {"name": "Metformin", "moa": "AMPK / mitochondrial Complex I", "smiles": "CN(C)C(=N)NC(=N)N", "default_um": 10.0},
    {"name": "Aspirin", "moa": "COX-1/2 inhibitor", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "default_um": 10.0},
]

CURATED_PRESETS: list[dict[str, Any]] = [
    {
        "id": "panobinostat",
        "dataset": "tahoe",
        "label": "Panobinostat",
        "group": "Drugs",
        "role": "HDAC Inhibitor · A549 (Tahoe)",
        "cell_idx": 0,
        "items": [
            {
                "kind": "drug",
                "drug_name": "Panobinostat",
                "smiles": "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
                "concentration_um": 0.5,
            }
        ],
    },
    {
        "id": "dasatinib",
        "dataset": "tahoe",
        "label": "Dasatinib",
        "group": "Drugs",
        "role": "SRC/ABL Inhibitor · A549 (Tahoe)",
        "cell_idx": 0,
        "items": [
            {
                "kind": "drug",
                "drug_name": "Dasatinib",
                "smiles": "Cc1nc(Nc2ncc(C(=O)Nc3c(C)cccc3Cl)s2)cc(N2CCN(CCO)CC2)n1",
                "concentration_um": 0.5,
            }
        ],
    },
    {
        "id": "trametinib",
        "dataset": "tahoe",
        "label": "Trametinib",
        "group": "Drugs",
        "role": "MEK1/2 Inhibitor · A549 (Tahoe)",
        "cell_idx": 0,
        "items": [
            {
                "kind": "drug",
                "drug_name": "Trametinib",
                "smiles": "CC(=O)Nc1cccc(-n2c(=O)n(C3CC3)c(=O)c3c(Nc4ccc(I)cc4F)n(C)c(=O)c(C)c32)c1",
                "concentration_um": 0.5,
            }
        ],
    },
    {
        "id": "myc_kd",
        "dataset": "k562",
        "label": "Mute MYC",
        "group": "CRISPR",
        "role": "CRISPRi Knockdown · K562",
        "cell_idx": 0,
        "items": [{"kind": "crispr", "gene": "MYC"}],
    },
    {
        "id": "dnmt1_kd",
        "dataset": "k562",
        "label": "Mute DNMT1",
        "group": "CRISPR",
        "role": "CRISPRi Knockdown · K562",
        "cell_idx": 0,
        "items": [{"kind": "crispr", "gene": "DNMT1"}],
    },
    {
        "id": "ifng_parse",
        "dataset": "parse",
        "label": "IFN-γ (Parse)",
        "group": "Cytokines",
        "role": "Cytokine Stimulation · Parse PBMC",
        "cell_idx": 0,
        "items": [{"kind": "cytokine", "gene": "IFNG"}],
    },
    {
        "id": "clinical_tisch",
        "dataset": "tisch",
        "label": "Anti-PD-1 (TISCH)",
        "group": "Clinical",
        "role": "Clinical Cohort Therapy · TISCH2",
        "cell_idx": 0,
        "items": [{"kind": "clinical", "treatment": "anti-PD-1 immunotherapy"}],
    },
    {
        "id": "dual_myc_tp53",
        "dataset": "norman",
        "label": "MYC + TP53",
        "group": "Combinatorial",
        "role": "Dual Genetic Perturbation · Norman",
        "cell_idx": 0,
        "items": [
            {"kind": "crispr", "gene": "MYC"},
            {"kind": "crispr", "gene": "TP53"},
        ],
    },
]

_LOC_CODE_MAP = {"n": "nucleus", "s": "surface", "c": "cytoplasm"}

_PATHWAY_RULES: list[tuple[str, tuple[str, ...], set[str]]] = [
    ("Chromatin & Epigenetics", ("H1-", "H2A", "H2B", "H3-", "H4", "HIST", "HDAC", "DNMT", "EZH"), {"NAP1L1", "HMGA1", "HMGA2", "ARID1A", "SMARCA4"}),
    ("Ribosome & Translation", ("RPL", "RPS", "EIF", "MRPL", "MRPS", "NOP", "RRP"), {"NCL", "NPM1", "NOLC1", "MRTO4", "WDR43", "TSR1", "PABPC1", "PABPC4"}),
    ("Mitochondria & Metabolism", ("MT-", "ATP5", "NDUF", "COX", "SLC25"), {"ALDOA", "GAPDH", "GPI", "C1QBP", "SRM", "ODC1", "PAICS", "TXNRD1", "SOD2"}),
    ("Stress & Chaperones", ("HSP", "DNAJ", "BAG", "PDIA", "ERO1"), {"CALR", "DDIT3", "PPP1R15A", "NFE2L1", "GADD45A"}),
    ("Cell Cycle & p53 Checkpoint", ("CDK", "CCN", "CDKN", "BUB", "AURK"), {"TP53", "MDM2", "BTG1", "BTG2", "MYC", "RB1", "E2F1"}),
    ("Immune & Cytokine Signaling", ("HLA-", "ISG", "IRF", "STAT", "JAK", "CXCL", "CCL", "IL", "IFN"), {"B2M", "ICAM1", "TAP1", "GBP1", "MIF"}),
    ("Cytoskeleton & Adhesion", ("ACT", "MYH", "MYL", "MYO", "TUB", "ITG", "ARHGAP", "KRT"), {"VIM", "PLOD2", "RND3", "LRP1", "PTK2", "SPTBN1"}),
]


def _load_json_safe(path: Path) -> dict[str, Any]:
    if path.is_file():
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


GENE_CATALOG: dict[str, list[str]] = _load_json_safe(DATA_DIR / "gene_catalog.json")
MOUSE_ORTHOLOGS: dict[str, Any] = _load_json_safe(DATA_DIR / "mouse_human_orthologs.json")
H2M_1TO1: dict[str, str] = {
    h: m.capitalize() for m, h in MOUSE_ORTHOLOGS.get("m2h_1to1", {}).items()
}


def translate_human_gene_to_mouse(symbol: str) -> str | None:
    """Returns TitleCase MGI mouse ortholog symbol for an HGNC human gene, if 1:1 exists."""
    return H2M_1TO1.get(symbol.strip().upper())


def translate_mouse_gene_to_human(symbol: str) -> dict[str, Any]:
    """Translates a mouse MGI gene symbol to human HGNC using the official MGI ortholog table."""
    raw = symbol.strip()
    up = raw.upper()
    m2h_1to1: dict[str, str] = MOUSE_ORTHOLOGS.get("m2h_1to1", {})
    m2h_many: dict[str, list[str]] = MOUSE_ORTHOLOGS.get("m2h_many", {})

    if up in m2h_1to1:
        return {"input": raw, "human_symbol": m2h_1to1[up], "status": "1to1", "candidates": [m2h_1to1[up]]}
    if up in m2h_many:
        cands = m2h_many[up]
        return {"input": raw, "human_symbol": cands[0], "status": "1toMany", "candidates": cands}
    if up in GENE_CATALOG:
        return {"input": raw, "human_symbol": up, "status": "exact_hgnc", "candidates": [up]}
    return {"input": raw, "human_symbol": None, "status": "unmapped", "candidates": []}


def _infer_annotation(gene: str, partners: list[str]) -> tuple[str, str, str]:
    partner_str = f" Interacts with {', '.join(partners[:4])}." if partners else ""
    cat = GENE_CATALOG.get(gene)
    if cat and len(cat) >= 2:
        loc = _LOC_CODE_MAP.get(cat[0], "cytoplasm")
        short_name = cat[1]
        return (loc, short_name, f"{short_name} ({gene}).{partner_str}")
    if gene.startswith(("RPL", "RPS")):
        return ("cytoplasm", f"Ribosomal Subunit ({gene})", f"Cytoplasmic ribosome component.{partner_str}")
    if gene.startswith(("MRPL", "MRPS", "MT-")):
        return ("cytoplasm", f"Mitochondrial Subunit ({gene})", f"Mitochondrial respiratory/translation factor.{partner_str}")
    if gene.startswith(("H1-", "H2A", "H2B", "H3-", "H4", "HIST", "ZNF", "POLR", "SNRP", "SF3", "SRSF", "HNRNP")):
        return ("nucleus", f"Nuclear Regulator ({gene})", f"Nuclear RNA processing or chromatin factor.{partner_str}")
    if gene.startswith(("SLC", "CD", "HLA-", "ITG", "EPH", "FZD", "GPR", "TMEM", "ATP1", "AQP")):
        return ("surface", f"Membrane Protein ({gene})", f"Cell-surface receptor or transporter.{partner_str}")
    return ("cytoplasm", f"{gene}", f"Protein-coding gene ({gene}).{partner_str}")


def _classify_pathway(gene: str) -> str:
    for theme, prefixes, exact_set in _PATHWAY_RULES:
        if gene in exact_set or gene.startswith(prefixes):
            return theme
    return "Other Cellular Processes"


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


def parse_smiles_2d(smiles: str) -> dict[str, Any]:
    """Validates SMILES, canonicalizes via RDKit, and computes 3D ETKDGv3/MMFF94 coordinates."""
    cleaned = smiles.strip()
    if not SMILES_ALLOW_RE.match(cleaned):
        raise ValueError("Invalid characters or length in SMILES string.")
    if not HAS_RDKIT:
        return {
            "mode": "drug",
            "canonical_smiles": cleaned,
            "num_atoms": 0,
            "mol_weight": 0.0,
            "num_rings": 0,
            "nodes": [],
            "edges": [],
        }

    mol = Chem.MolFromSmiles(cleaned)
    if mol is None or mol.GetNumAtoms() == 0 or mol.GetNumAtoms() > 160:
        raise ValueError("Could not parse chemical SMILES into a valid molecule.")

    canonical = Chem.MolToSmiles(mol, canonical=True)
    mol_base = Chem.MolFromSmiles(canonical)
    assert mol_base is not None

    rdDepictor.Compute2DCoords(mol_base)
    conf_2d = mol_base.GetConformer()
    coords_3d: list[tuple[float, float, float]] = []
    try:
        mol_h = Chem.AddHs(Chem.MolFromSmiles(canonical))
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        if AllChem.EmbedMolecule(mol_h, params) == 0:
            AllChem.MMFFOptimizeMolecule(mol_h, maxIters=100)
            mol_3d = Chem.RemoveHs(mol_h)
            conf_3d = mol_3d.GetConformer()
            for idx in range(mol_3d.GetNumAtoms()):
                p = conf_3d.GetAtomPosition(idx)
                coords_3d.append((float(p.x), float(p.y), float(p.z)))
    except Exception:
        coords_3d = []

    if len(coords_3d) != mol_base.GetNumAtoms():
        coords_3d = []
        for idx in range(mol_base.GetNumAtoms()):
            p = conf_2d.GetAtomPosition(idx)
            coords_3d.append((float(p.x), float(-p.y), math.sin(idx * 0.9) * 0.25))

    arr = np.array(coords_3d, dtype=np.float64)
    arr -= arr.mean(axis=0, keepdims=True)
    max_r = float(np.max(np.linalg.norm(arr, axis=1))) if len(arr) > 1 else 1.0
    arr *= 1.85 / max(1.0, max_r)

    nodes = []
    for idx, atom in enumerate(mol_base.GetAtoms()):
        p2 = conf_2d.GetAtomPosition(idx)
        nodes.append({
            "id": idx,
            "elem": atom.GetSymbol(),
            "x": round(float(arr[idx, 0]), 4),
            "y": round(float(arr[idx, 1]), 4),
            "z": round(float(arr[idx, 2]), 4),
            "x2d": round(float(p2.x), 4),
            "y2d": round(float(-p2.y), 4),
            "aromatic": bool(atom.GetIsAromatic()),
        })

    edges = []
    for bond in mol_base.GetBonds():
        btype = bond.GetBondTypeAsDouble()
        edges.append({
            "a": bond.GetBeginAtomIdx(),
            "b": bond.GetEndAtomIdx(),
            "order": 2 if btype == 2.0 else (3 if btype == 3.0 else 1),
            "aromatic": bool(bond.GetIsAromatic()),
        })

    return {
        "mode": "drug",
        "canonical_smiles": canonical,
        "num_atoms": mol_base.GetNumHeavyAtoms(),
        "mol_weight": round(float(Descriptors.MolWt(mol_base)), 1),
        "num_rings": int(rdMolDescriptors.CalcNumRings(mol_base)),
        "nodes": nodes,
        "edges": edges,
    }


def _apply_species_mapping(
    raw_map: dict[str, float],
    species: str,
    paralog_mode: str = "skip",
) -> tuple[dict[str, float], dict[str, Any]]:
    """Normalizes keys to HGNC uppercase; translates mouse MGI symbols when species='mouse'."""
    if species != "mouse":
        return {k.upper(): v for k, v in raw_map.items()}, {
            "species": "human",
            "input_genes": len(raw_map),
            "mapped_1to1": len(raw_map),
            "mapped_1toMany": 0,
            "unmapped": 0,
            "examples": [],
        }

    m2h_1to1: dict[str, str] = MOUSE_ORTHOLOGS.get("m2h_1to1", {})
    m2h_many: dict[str, list[str]] = MOUSE_ORTHOLOGS.get("m2h_many", {})
    mapped: dict[str, list[float]] = {}
    n_1to1 = 0
    n_many_skipped = 0
    n_many_mapped = 0
    unmapped_syms: list[str] = []
    examples: list[str] = []

    for sym, val in raw_map.items():
        up = sym.strip().upper()
        if up in m2h_1to1:
            hs = m2h_1to1[up]
            mapped.setdefault(hs, []).append(val)
            n_1to1 += 1
            if len(examples) < 6 and sym != hs:
                examples.append(f"{sym}->{hs}")
        elif up in m2h_many:
            cands = m2h_many[up]
            if paralog_mode == "first" and cands:
                mapped.setdefault(cands[0], []).append(val)
                n_many_mapped += 1
            elif paralog_mode == "split" and cands:
                share = val / len(cands)
                for c in cands:
                    mapped.setdefault(c, []).append(share)
                n_many_mapped += 1
            else:
                n_many_skipped += 1
        elif up in GENE_CATALOG:
            mapped.setdefault(up, []).append(val)
            n_1to1 += 1
        else:
            unmapped_syms.append(sym)

    averaged = {hs: float(np.mean(vals)) for hs, vals in mapped.items()}
    return averaged, {
        "species": "mouse",
        "paralog_mode": paralog_mode,
        "input_genes": len(raw_map),
        "mapped_1to1": n_1to1,
        "mapped_1toMany_mapped": n_many_mapped,
        "mapped_1toMany_skipped": n_many_skipped,
        "unmapped": len(unmapped_syms),
        "unmapped_sample": unmapped_syms[:8],
        "examples": examples,
    }


_CLUSTER_COL_NAMES = {"cluster", "cell_type", "celltype", "leiden", "louvain", "group", "annotation"}


def parse_custom_expression_text(
    raw_text: str,
    target_genes: list[str],
    is_raw_counts: bool = False,
    target_sum: float = 10000.0,
    species: str = "human",
    aggregate: str = "sum",
    paralog_mode: str = "skip",
    cluster_value: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Parses 2-col vector, JSON dict, or multi-cell CSV/TSV matrix (with optional cluster filter)."""
    raw_stripped = raw_text.strip()
    if not raw_stripped:
        raise ValueError("Custom expression input is empty.")

    parsed_map: dict[str, float] = {}
    cells_aggregated = 1
    available_clusters: list[str] = []

    if raw_stripped.startswith("{"):
        obj = json.loads(raw_stripped)
        if not isinstance(obj, dict):
            raise ValueError("JSON custom expression must be an object mapping GENE -> number.")
        for k, v in obj.items():
            parsed_map[str(k).strip()] = max(0.0, float(v))
    else:
        lines = [ln for ln in raw_stripped.splitlines() if ln.strip()]
        delimiter = "\t" if "\t" in lines[0] else ","
        rows = list(csv.reader(io.StringIO("\n".join(lines)), delimiter=delimiter))
        if not rows:
            raise ValueError("No rows found in uploaded table.")

        header = [c.strip() for c in rows[0]]
        if len(header) > 2 and len(rows) >= 2:
            target_set = set(target_genes)
            m2h_keys = MOUSE_ORTHOLOGS.get("m2h_1to1", {})
            header_gene_hits = sum(
                1 for h in header[1:]
                if h.upper() in target_set or h.upper() in m2h_keys
            )
            if header_gene_hits >= max(2, len(header[1:]) // 4):
                # Cells x Genes matrix; check if column 1 (or any early col) is cluster/cell_type
                cluster_col_idx = None
                for ci, col_name in enumerate(header):
                    if col_name.lower() in _CLUSTER_COL_NAMES:
                        cluster_col_idx = ci
                        break
                gene_indices = [
                    ci for ci in range(1, len(header))
                    if ci != cluster_col_idx
                ]
                gene_cols = [header[ci] for ci in gene_indices]
                if cluster_col_idx is not None:
                    available_clusters = sorted(
                        {r[cluster_col_idx].strip() for r in rows[1:] if len(r) > cluster_col_idx and r[cluster_col_idx].strip()}
                    )

                accum = np.zeros(len(gene_cols), dtype=np.float64)
                valid_rows = 0
                for row in rows[1:]:
                    if len(row) < 2:
                        continue
                    if cluster_col_idx is not None and cluster_value and cluster_value != "__all__":
                        if len(row) <= cluster_col_idx or row[cluster_col_idx].strip() != cluster_value:
                            continue
                    vals = []
                    for ci in gene_indices:
                        v = row[ci] if ci < len(row) else "0"
                        try:
                            vals.append(max(0.0, float(v)))
                        except ValueError:
                            vals.append(0.0)
                    if len(vals) == len(gene_cols):
                        accum += np.array(vals, dtype=np.float64)
                        valid_rows += 1
                if valid_rows == 0:
                    raise ValueError("No matching numeric cell rows found in matrix.")
                if aggregate == "mean":
                    accum /= valid_rows
                cells_aggregated = valid_rows
                for g, val in zip(gene_cols, accum):
                    parsed_map[g] = float(val)
            else:
                cells_aggregated = len(header) - 1
                for row in rows[1:]:
                    if len(row) < 2:
                        continue
                    g = row[0].strip()
                    vals = []
                    for v in row[1:]:
                        try:
                            vals.append(max(0.0, float(v)))
                        except ValueError:
                            pass
                    if vals:
                        parsed_map[g] = float(np.mean(vals) if aggregate == "mean" else np.sum(vals))
        else:
            for row in rows:
                if len(row) < 2:
                    continue
                g = row[0].strip()
                if g.upper() in ("GENE", "SYMBOL", "GENE_SYMBOL", ""):
                    continue
                try:
                    parsed_map[g] = max(0.0, float(row[1].strip()))
                except ValueError:
                    continue

    if not parsed_map:
        raise ValueError("Could not parse any numeric gene expression entries.")

    hgnc_map, ortho_report = _apply_species_mapping(parsed_map, species=species, paralog_mode=paralog_mode)
    vec = np.array([hgnc_map.get(g, 0.0) for g in target_genes], dtype=np.float32)
    matched = int(sum(1 for g in target_genes if g in hgnc_map))
    if matched == 0:
        raise ValueError(
            "None of the uploaded gene symbols matched the decoder vocabulary. "
            "If uploading mouse symbols (e.g., Trp53), enable Mouse (MGI -> HGNC) translation."
        )

    if is_raw_counts:
        total = float(np.sum(vec))
        if total > 0:
            vec = (vec / total) * float(target_sum)
        vec = np.log1p(vec)

    stats = {
        "uploaded_genes": len(parsed_map),
        "matched_genes": matched,
        "expressed_genes": int(np.sum(vec > 0)),
        "cells_aggregated": cells_aggregated,
        "available_clusters": available_clusters,
        "selected_cluster": cluster_value or "__all__",
        "preprocessed_log1p": is_raw_counts,
        "target_sum": float(target_sum),
        "ortholog_report": ortho_report,
    }
    return vec, stats


class CellGemmaPlaygroundEngine:
    """Manages all 13 pretrained decoders + custom trained decoders, ortholog mapping & GPU inference."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        load_mode: str | None = None,
    ):
        self.model_id = model_id
        self.hf_token = os.environ.get("HF_TOKEN") or None
        self.requested_load_mode = (load_mode or os.environ.get("CELLGEMMA_LOAD_MODE", "auto")).lower()
        self.device, self.effective_load_mode, self.dtype, self.gpu_name, self.gpu_vram_gb = (
            self._detect_hardware(self.requested_load_mode)
        )

        self._model: AutoModelForCausalLM | None = None
        self._tokenizer: AutoTokenizer | None = None
        self._model_lock = threading.Lock()
        self._load_lock = threading.Lock()
        self._tok_lock = threading.Lock()
        self.model_load_state: str = "not_loaded"
        self.model_load_started_at: float = 0.0
        self.model_load_error: str = ""

        self.controls_all: dict[str, Any] = {}
        self.kg: dict[str, str] = {}
        self.decoders: dict[str, tuple[ExpressionDecoder, dict[str, float], list[str]]] = {}
        self.decoder_lock = threading.Lock()
        self.custom_datasets: dict[str, dict[str, Any]] = {}

        self._load_core_assets()
        self._discover_custom_decoders()

    @staticmethod
    def _detect_hardware(requested_mode: str) -> tuple[str, str, torch.dtype, str, float]:
        if requested_mode == "cpu" or not torch.cuda.is_available():
            if torch.backends.mps.is_available() and requested_mode != "cpu":
                return "mps", "mps", torch.bfloat16, "Apple Metal (MPS)", 0.0
            return "cpu", "cpu", torch.float32, "CPU", 0.0

        props = torch.cuda.get_device_properties(0)
        vram_gb = round(props.total_memory / (1024**3), 2)
        gpu_name = props.name
        if requested_mode in ("bf16", "smart-ple"):
            return "cuda", requested_mode, torch.bfloat16, gpu_name, vram_gb
        effective = "bf16" if vram_gb >= 18.0 else "smart-ple"
        return "cuda", effective, torch.bfloat16, gpu_name, vram_gb

    def _download_file(self, filename: str) -> str:
        try:
            return hf_hub_download(
                self.model_id,
                filename,
                token=self.hf_token,
                local_files_only=True,
            )
        except Exception:
            return hf_hub_download(self.model_id, filename, token=self.hf_token)

    def _download_json(self, filename: str) -> Any:
        with open(self._download_file(filename), encoding="utf-8") as f:
            return json.load(f)

    def _load_core_assets(self) -> None:
        self.controls_all = self._download_json("controls_sample.json")
        self.kg = self._download_json("kg_sentences.json")
        self.get_decoder("tahoe")
        self.get_decoder("k562")

    def _discover_custom_decoders(self) -> None:
        if not CUSTOM_DECODERS_DIR.is_dir():
            return
        for cfg_path in CUSTOM_DECODERS_DIR.glob("*/config.json"):
            ds_id = cfg_path.parent.name
            meta = _load_json_safe(cfg_path.parent / "meta.json")
            self.custom_datasets[ds_id] = {
                "id": ds_id,
                "label": meta.get("label", f"Custom: {ds_id}"),
                "category": "Custom Trained Decoders",
                "cell_context": meta.get("cell_context", "User-calibrated assay / species"),
                "assay": meta.get("assay", "Custom Stage 2 ExpressionDecoder"),
                "has_native_samples": False,
                "default_sample_source": meta.get("default_sample_source", "tahoe"),
                "recommended_kind": "drug",
                "is_custom": True,
            }

    def list_datasets(self) -> list[dict[str, Any]]:
        return list(DATASET_CATALOG.values()) + list(self.custom_datasets.values())

    def get_tokenizer(self) -> AutoTokenizer:
        if self._tokenizer is not None:
            return self._tokenizer
        with self._tok_lock:
            if self._tokenizer is not None:
                return self._tokenizer
            try:
                self._tokenizer = AutoTokenizer.from_pretrained(
                    self.model_id, token=self.hf_token, local_files_only=True
                )
            except Exception:
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, token=self.hf_token)
            return self._tokenizer

    def get_decoder(self, dataset: str) -> tuple[ExpressionDecoder, dict[str, float], list[str]]:
        if dataset not in DATASET_CATALOG and dataset not in self.custom_datasets:
            raise ValueError(f"Unsupported dataset '{dataset}'.")
        if dataset in self.decoders:
            return self.decoders[dataset]
        with self.decoder_lock:
            if dataset in self.decoders:
                return self.decoders[dataset]
            if dataset in self.custom_datasets:
                d_dir = CUSTOM_DECODERS_DIR / dataset
                cfg = json.loads((d_dir / "config.json").read_text(encoding="utf-8"))
                dec = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
                dec.load_state_dict(safetensors.torch.load_file(str(d_dir / "model.safetensors")))
                dec.eval()
                raw_deltas = json.loads((d_dir / "mean_delta_global.json").read_text(encoding="utf-8"))
                mean_deltas = {k.upper(): float(v) for k, v in raw_deltas.items()}
                genes = list(mean_deltas.keys())
            else:
                cfg = self._download_json(f"decoders/{dataset}/config.json")
                dec = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
                weights_path = self._download_file(f"decoders/{dataset}/model.safetensors")
                dec.load_state_dict(safetensors.torch.load_file(weights_path))
                dec.eval()
                raw_deltas = self._download_json(f"decoders/{dataset}/mean_delta_global.json")
                mean_deltas = {k.upper(): float(v) for k, v in raw_deltas.items()}
                genes = (
                    [g.upper() for g in self.controls_all[dataset]["genes"]]
                    if dataset in self.controls_all
                    else list(mean_deltas.keys())
                )
            self.decoders[dataset] = (dec, mean_deltas, genes)
            return self.decoders[dataset]

    def resolve_control_cell(
        self,
        dataset: str,
        cell_idx: int = 0,
        custom_expression_text: str | None = None,
        custom_is_raw_counts: bool = False,
        custom_species: str = "human",
        custom_aggregate: str = "sum",
        custom_paralog_mode: str = "skip",
        custom_target_sum: float = 10000.0,
        custom_cluster_value: str | None = None,
        baseline_overrides: dict[str, float] | None = None,
    ) -> tuple[list[str], np.ndarray, np.ndarray, dict[str, Any]]:
        _, mean_deltas, genes = self.get_decoder(dataset)
        ds_info = DATASET_CATALOG.get(dataset) or self.custom_datasets[dataset]
        ortholog_report = None

        if custom_expression_text and custom_expression_text.strip():
            ctrl_expr, upload_stats = parse_custom_expression_text(
                custom_expression_text,
                genes,
                is_raw_counts=custom_is_raw_counts,
                target_sum=custom_target_sum,
                species=custom_species,
                aggregate=custom_aggregate,
                paralog_mode=custom_paralog_mode,
                cluster_value=custom_cluster_value,
            )
            ortholog_report = upload_stats["ortholog_report"]
            species_tag = "Mouse->Human HGNC" if custom_species == "mouse" else "Human HGNC"
            cells_note = f", {upload_stats['cells_aggregated']} cells pseudobulked" if upload_stats["cells_aggregated"] > 1 else ""
            source_note = (
                f"Uploaded Cell ({species_tag}: {upload_stats['matched_genes']:,}/{len(genes):,} genes matched{cells_note})"
            )
            cell_id = f"custom_{custom_species}_cell"
            is_mapped = custom_species == "mouse"
        elif dataset in self.controls_all:
            cells = self.controls_all[dataset]["cells"]
            idx = max(0, min(len(cells) - 1, int(cell_idx)))
            ctrl_expr = np.array(cells[idx]["expression"], dtype=np.float32)
            cell_id = cells[idx]["cell_id"]
            source_note = f"Native {dataset} sample cell #{idx}"
            is_mapped = False
        else:
            src_ds = ds_info["default_sample_source"]
            src_genes = [g.upper() for g in self.controls_all[src_ds]["genes"]]
            cells = self.controls_all[src_ds]["cells"]
            idx = max(0, min(len(cells) - 1, int(cell_idx)))
            src_expr = cells[idx]["expression"]
            src_map = {g: float(v) for g, v in zip(src_genes, src_expr)}
            ctrl_expr = np.array([src_map.get(g, 0.0) for g in genes], dtype=np.float32)
            cell_id = f"{cells[idx]['cell_id']} (mapped->{dataset})"
            source_note = (
                f"Cross-mapped from {src_ds} sample cell #{idx} (upload matched CSV for assay-exact baseline)"
            )
            is_mapped = True

        applied_overrides: dict[str, float] = {}
        if baseline_overrides:
            g2i = {g: i for i, g in enumerate(genes)}
            for raw_sym, val in baseline_overrides.items():
                sym = raw_sym.strip().upper()
                if custom_species == "mouse":
                    tr = translate_mouse_gene_to_human(raw_sym)
                    if tr["human_symbol"]:
                        sym = tr["human_symbol"]
                if sym in g2i:
                    clamped = max(0.0, float(val))
                    ctrl_expr[g2i[sym]] = clamped
                    applied_overrides[sym] = clamped

        mean_vec = np.array([mean_deltas.get(g, 0.0) for g in genes], dtype=np.float32)
        baseline = np.maximum(0.0, ctrl_expr + mean_vec)
        top_order = np.argsort(-ctrl_expr)[:10]
        top_list = [
            {"gene": genes[int(i)], "expr": round(float(ctrl_expr[int(i)]), 2)}
            for i in top_order
            if ctrl_expr[int(i)] > 0
        ]
        meta = {
            "dataset": dataset,
            "dataset_label": ds_info["label"],
            "cell_idx": cell_idx,
            "cell_id": cell_id,
            "cell_context": ds_info["cell_context"],
            "source_note": source_note,
            "is_mapped_sample": is_mapped,
            "species": custom_species,
            "ortholog_report": ortholog_report,
            "applied_overrides": applied_overrides,
            "total_genes": len(genes),
            "expressed_genes": int(np.sum(ctrl_expr > 0)),
            "top_baseline_genes": top_list,
        }
        return genes, ctrl_expr, baseline, meta

    def get_gene_graph(self, gene: str, max_spokes: int = 12, species: str = "human") -> dict[str, Any]:
        raw = gene.strip()
        translation = translate_mouse_gene_to_human(raw) if species == "mouse" else None
        sym = (translation["human_symbol"] if translation and translation["human_symbol"] else raw.upper())
        if not GENE_ALLOW_RE.match(sym) or sym not in self.kg:
            raise ValueError(f"Unknown gene symbol '{raw}' in CellGemma knowledge graph (19,881 human genes).")
        lines = self.kg[sym].strip().splitlines()
        partners: list[str] = []
        for line in lines[1:]:
            parts = line.split()
            if len(parts) >= 3 and parts[1] == "functional":
                other = parts[2].upper()
                if other != sym and other not in partners:
                    partners.append(other)
            if len(partners) >= max_spokes:
                break

        nodes = [{"id": 0, "elem": sym, "x": 0.0, "y": 0.0, "z": 0.0, "isHub": True}]
        edges = []
        n = max(1, len(partners))
        golden = math.pi * (3.0 - math.sqrt(5.0))
        for idx, p_sym in enumerate(partners):
            y_norm = 1.0 - (2.0 * (idx + 0.5) / n)
            rad_xy = math.sqrt(max(0.0, 1.0 - y_norm * y_norm))
            theta = golden * idx
            r = 1.65
            nodes.append({
                "id": idx + 1,
                "elem": p_sym,
                "x": round(math.cos(theta) * rad_xy * r, 4),
                "y": round(y_norm * r * 0.85, 4),
                "z": round(math.sin(theta) * rad_xy * r, 4),
                "isSpoke": True,
            })
            edges.append({"a": 0, "b": idx + 1, "order": 1, "dashed": True})

        return {
            "mode": "crispr",
            "gene": sym,
            "translated_from": translation,
            "total_edges": max(0, len(lines) - 1),
            "partners": partners,
            "nodes": nodes,
            "edges": edges,
        }

    def search_genes(self, query: str, limit: int = 20, species: str = "human") -> list[dict[str, Any]]:
        q = query.strip().upper()
        if not q:
            return []
        exact, prefix, substr = [], [], []
        if species == "mouse":
            tr = translate_mouse_gene_to_human(query)
            if tr["human_symbol"] and tr["human_symbol"] in self.kg:
                exact.append(tr["human_symbol"])
        for sym in self.kg:
            if sym in exact:
                continue
            if sym == q:
                exact.append(sym)
            elif sym.startswith(q):
                prefix.append(sym)
            elif q in sym:
                substr.append(sym)
        ordered = (exact + sorted(prefix) + sorted(substr))[:limit]
        out = []
        for sym in ordered:
            cat = GENE_CATALOG.get(sym)
            out.append({
                "symbol": sym,
                "name": cat[1] if cat and len(cat) >= 2 else "",
                "loc": _LOC_CODE_MAP.get(cat[0], "cytoplasm") if cat else "cytoplasm",
            })
        return out

    def inspect_prompt_tokens(self, prompt: str) -> dict[str, Any]:
        """Analyzes exact token counts and gene-level single-token coverage without loading the 8B LLM."""
        tok = self.get_tokenizer()
        formatted = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
        full_ids = tok.encode(formatted, add_special_tokens=False)

        sections = {}
        for key, marker in (("source", "Source: "), ("mean_global", "Mean Global prediction: ")):
            idx = prompt.find(marker)
            if idx != -1:
                line = prompt[idx + len(marker) :].splitlines()[0].strip()
                genes = line.split()
                single_tok = 0
                split_genes: list[str] = []
                for g in genes:
                    ids = tok.encode(g, add_special_tokens=False)
                    if len(ids) == 1:
                        single_tok += 1
                    elif len(split_genes) < 12:
                        split_genes.append(f"{g} ({len(ids)} subwords)")
                sections[key] = {
                    "gene_count": len(genes),
                    "single_token_genes": single_tok,
                    "single_token_pct": round(100.0 * single_tok / max(1, len(genes)), 1),
                    "split_examples": split_genes,
                }

        return {
            "vocab_size": len(tok),
            "total_prompt_tokens": len(full_ids),
            "preview_ids": full_ids[:30],
            "sections": sections,
        }

    def start_background_preload(self) -> None:
        if self.model_load_state in ("loading", "ready"):
            return
        threading.Thread(target=self.ensure_model_loaded, daemon=True).start()

    def get_model_status(self) -> dict[str, Any]:
        elapsed = (
            round(max(0.0, time.perf_counter() - self.model_load_started_at), 1)
            if self.model_load_state == "loading" and self.model_load_started_at > 0
            else 0.0
        )
        vram_alloc = (
            round(torch.cuda.memory_allocated(0) / (1024**3), 2)
            if torch.cuda.is_available()
            else 0.0
        )
        device_map = getattr(self._model, "hf_device_map", None) or {}
        gpu_mods = sum(1 for v in device_map.values() if v == 0 or v == "cuda:0")
        cpu_mods = sum(1 for v in device_map.values() if v == "cpu")
        return {
            "backend": "local",
            "model_id": self.model_id,
            "device": self.device,
            "gpu_name": self.gpu_name,
            "gpu_vram_gb": self.gpu_vram_gb,
            "vram_allocated_gb": vram_alloc,
            "load_mode": self.effective_load_mode,
            "dtype": str(self.dtype).replace("torch.", ""),
            "state": self.model_load_state,
            "elapsed_s": elapsed,
            "error": self.model_load_error,
            "device_map_summary": {
                "gpu_modules": gpu_mods,
                "cpu_modules": cpu_mods,
                "embed_tokens_per_layer": str(device_map.get("model.embed_tokens_per_layer", self.device)),
            }
            if device_map
            else None,
        }

    def get_sample_mouse_cell_csv(self, source_dataset: str = "tahoe", limit: int = 1200) -> str:
        """Builds a realistic MGI-symbol mouse control CSV for instant mouse-mode testing."""
        src = "k562" if source_dataset in ("k562", "hepg2", "jurkat", "rpe1", "norman", "vcc", "parse", "dong") else "tahoe"
        genes = [g.upper() for g in self.controls_all[src]["genes"]]
        expr = self.controls_all[src]["cells"][0]["expression"]
        ranked = sorted(
            ((g, float(v)) for g, v in zip(genes, expr) if v > 0 and g in H2M_1TO1),
            key=lambda x: -x[1],
        )[:limit]
        lines = ["gene,expression"] + [f"{H2M_1TO1[g]},{v:.4f}" for g, v in ranked]
        return "\n".join(lines)

    def ensure_model_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            self.model_load_state = "ready"
            return
        with self._load_lock:
            if self._model is not None and self._tokenizer is not None:
                self.model_load_state = "ready"
                return
            self.model_load_state = "loading"
            self.model_load_started_at = time.perf_counter()
            self.model_load_error = ""
            try:
                tok = self.get_tokenizer()
                common_kwargs: dict[str, Any] = {
                    "token": self.hf_token,
                    "low_cpu_mem_usage": True,
                    "use_kernels": False,
                }
                try:
                    # Prefer local cache if already downloaded
                    hf_hub_download(self.model_id, "config.json", token=self.hf_token, local_files_only=True)
                    common_kwargs["local_files_only"] = True
                except Exception:
                    pass

                if self.effective_load_mode == "smart-ple":
                    device_map: dict[str, int | str] = {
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
                    model = AutoModelForCausalLM.from_pretrained(
                        self.model_id,
                        device_map=device_map,
                        dtype=torch.bfloat16,
                        quantization_config=BitsAndBytesConfig(
                            load_in_4bit=True,
                            bnb_4bit_compute_dtype=torch.bfloat16,
                            bnb_4bit_quant_type="nf4",
                            llm_int8_enable_fp32_cpu_offload=True,
                        ),
                        **common_kwargs,
                    )
                elif self.effective_load_mode == "bf16":
                    model = AutoModelForCausalLM.from_pretrained(
                        self.model_id,
                        dtype=torch.bfloat16,
                        **common_kwargs,
                    ).to("cuda")
                elif self.effective_load_mode == "mps":
                    model = AutoModelForCausalLM.from_pretrained(
                        self.model_id,
                        dtype=torch.bfloat16,
                        attn_implementation="eager",
                        **common_kwargs,
                    ).to("mps")
                else:
                    model = AutoModelForCausalLM.from_pretrained(
                        self.model_id,
                        dtype=torch.float32,
                        **common_kwargs,
                    )

                self._tokenizer = tok
                self._model = model.eval()
                self.model_load_state = "ready"
            except Exception as exc:
                self.model_load_state = "error"
                self.model_load_error = str(exc)
                raise

    def format_perturbation_items(
        self, items: list[dict[str, Any]], species: str = "human"
    ) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
        if not items:
            raise ValueError("Provide at least one perturbation item.")

        blocks: list[str] = []
        primary_viz: dict[str, Any] = {"mode": "none", "nodes": [], "edges": []}
        translations: list[dict[str, Any]] = []

        for idx, item in enumerate(items):
            kind = (item.get("kind") or "").lower()
            if kind == "drug":
                mol_info = parse_smiles_2d(item.get("smiles") or "")
                raw_name = item.get("drug_name") or "Custom Compound"
                safe_name = re.sub(r"[^A-Za-z0-9 \-()_/+.]", "", raw_name)[:80].strip() or "Custom Compound"
                conc = float(item.get("concentration_um", 0.5))
                unit = (item.get("unit") or "uM").strip()
                if unit == "nM":
                    conc /= 1000.0
                elif unit == "mM":
                    conc *= 1000.0
                block = (
                    f"Drug name: {safe_name}\n"
                    f"Drug SMILES: {mol_info['canonical_smiles']}\n"
                    f"Concentration: {conc:g} uM"
                )
                custom_kg = (item.get("custom_kg_text") or "").strip()
                if custom_kg:
                    block += f"\nTarget: {custom_kg}"
                blocks.append(block)
                if idx == 0:
                    primary_viz = mol_info
            elif kind in ("crispr", "cytokine"):
                custom_kg = (item.get("custom_kg_text") or "").strip()
                raw_gene = (item.get("gene") or "").strip()
                graph = None
                if raw_gene:
                    try:
                        graph = self.get_gene_graph(raw_gene, species=species)
                    except ValueError:
                        if not custom_kg:
                            raise
                if graph is not None:
                    sym = graph["gene"]
                    if graph.get("translated_from"):
                        translations.append(graph["translated_from"])
                    if idx == 0:
                        primary_viz = dict(graph)
                        if kind == "cytokine":
                            primary_viz["mode"] = "cytokine"
                    kg_body = custom_kg or self.kg[sym].strip()
                else:
                    sym = (raw_gene or ("CYTOKINE" if kind == "cytokine" else "GENE")).upper()
                    kg_body = custom_kg
                blocks.append(f"Gene knockdown: {kg_body}" if kind == "crispr" else f"{sym}\n{kg_body}")
            elif kind == "clinical":
                treatment = (item.get("treatment") or "").strip()
                if not treatment:
                    raise ValueError("Clinical treatment description cannot be empty.")
                blocks.append(treatment)
            elif kind == "raw":
                raw_block = (item.get("raw_text") or "").strip()
                if not raw_block:
                    raise ValueError("Raw perturbation block cannot be empty.")
                blocks.append(raw_block)
            else:
                raise ValueError(f"Unsupported perturbation kind: {kind}")

        return "\n\n".join(blocks), primary_viz, translations

    def prepare_cell_and_prompt(
        self,
        dataset: str,
        cell_idx: int,
        items: list[dict[str, Any]],
        custom_expression_text: str | None = None,
        custom_is_raw_counts: bool = False,
        custom_species: str = "human",
        custom_aggregate: str = "sum",
        source_top_k: int = 1000,
        custom_paralog_mode: str = "skip",
        custom_target_sum: float = 10000.0,
        custom_cluster_value: str | None = None,
        baseline_overrides: dict[str, float] | None = None,
    ) -> tuple[list[str], np.ndarray, np.ndarray, str, dict[str, Any], dict[str, Any]]:
        genes, ctrl_expr, baseline, cell_meta = self.resolve_control_cell(
            dataset=dataset,
            cell_idx=cell_idx,
            custom_expression_text=custom_expression_text,
            custom_is_raw_counts=custom_is_raw_counts,
            custom_species=custom_species,
            custom_aggregate=custom_aggregate,
            custom_paralog_mode=custom_paralog_mode,
            custom_target_sum=custom_target_sum,
            custom_cluster_value=custom_cluster_value,
            baseline_overrides=baseline_overrides,
        )
        pert_text, primary_viz, target_translations = self.format_perturbation_items(items, species=custom_species)
        cell_meta["target_translations"] = target_translations
        k_genes = max(50, min(1000, int(source_top_k)))

        def top_k_genes(vec: np.ndarray, k: int = k_genes) -> str:
            order = np.argsort(vec)[::-1]
            ranked = [genes[i] for i in order if vec[i] > 0][:k]
            return " ".join(ranked)

        prompt = (
            f"{PREAMBLE}\n\n{pert_text}\n\n"
            f"Source: {top_k_genes(ctrl_expr)}\n\n"
            f"Mean Global prediction: {top_k_genes(baseline)}\n"
            "Target: "
        )
        return genes, ctrl_expr, baseline, prompt, primary_viz, cell_meta

    def _synthesize_verdict(
        self,
        dataset: str,
        up_entries: list[dict[str, Any]],
        down_entries: list[dict[str, Any]],
        pathways: list[dict[str, Any]],
        cell_meta: dict[str, Any],
    ) -> dict[str, Any]:
        lead_up = ", ".join(f"{e['sym']} ({e['nick']})" for e in up_entries[:2]) or "none"
        lead_dn = ", ".join(f"{e['sym']} ({e['nick']})" for e in down_entries[:2]) or "none"
        top_theme = pathways[0]["name"] if pathways else "Transcriptional Remodeling"
        caveat = ""
        if cell_meta.get("species") == "mouse":
            caveat = " Exploratory mouse->human ortholog projection via human decoder."
        elif cell_meta.get("is_mapped_sample"):
            caveat = f" Cross-mapped baseline cell onto {dataset} decoder."

        return {
            "badge": f"{top_theme} · {len(up_entries)}↑ / {len(down_entries)}↓",
            "headline": f"CellGemma Predicted {len(up_entries)} Upregulated and {len(down_entries)} Downregulated Residual Genes",
            "summary": f"Top increases: {lead_up}. Top decreases: {lead_dn}.{caveat}",
        }

    def reconstruct_and_summarize(
        self,
        dataset: str,
        genes: list[str],
        cell_meta: dict[str, Any],
        raw_text: str,
        ctrl_expr: np.ndarray,
        baseline: np.ndarray,
        is_truncated: bool = False,
        include_all_genes: bool = False,
    ) -> dict[str, Any]:
        decoder, _, _ = self.get_decoder(dataset)
        g2i = {g: i for i, g in enumerate(genes)}

        up: list[str] = []
        down: list[str] = []
        interleaved: list[tuple[str, str, int]] = []
        seen: set[str] = set()
        for tok in raw_text.split():
            if len(tok) < 2 or tok[0] not in ("+", "-"):
                continue
            sym = tok[1:].upper()
            if sym in g2i and sym not in seen:
                seen.add(sym)
                if tok[0] == "+":
                    up.append(sym)
                    interleaved.append(("+" + sym, sym, len(up)))
                else:
                    down.append(sym)
                    interleaved.append(("-" + sym, sym, len(down)))

        residual_vec = np.zeros_like(baseline)
        if up or down:
            task_oh = [0.0] * 7 + [1.0]
            eff_up = float(max(len(up), 550) if is_truncated else len(up))
            eff_dn = float(max(len(down), 550) if is_truncated else len(down))
            feats, ctrl_vals, idxs = [], [], []
            for is_up, g_list in ((1.0, up), (0.0, down)):
                for rank, g in enumerate(g_list):
                    idx = g2i[g]
                    feats.append([is_up, float(rank), eff_up, eff_dn] + task_oh)
                    ctrl_vals.append(float(baseline[idx]))
                    idxs.append(idx)
            with torch.no_grad():
                deltas = decoder(
                    torch.tensor(feats, dtype=torch.float32),
                    torch.tensor(ctrl_vals, dtype=torch.float32),
                )
            residual_vec[idxs] = deltas.cpu().numpy().flatten()

        predicted_expr = baseline + residual_vec
        predicted_lfc = predicted_expr - ctrl_expr

        entries: list[dict[str, Any]] = []
        compartment_counts = {"nucleus": 0, "cytoplasm": 0, "surface": 0}
        pathway_bins: dict[str, dict[str, int]] = {}

        for emit_idx, (signed_sym, g, dir_rank) in enumerate(interleaved):
            idx = g2i[g]
            partners: list[str] = []
            if g in self.kg:
                for ln in self.kg[g].splitlines()[1:6]:
                    ps = ln.split()
                    if len(ps) >= 3:
                        partners.append(ps[2])
            loc, nick, desc = _infer_annotation(g, partners)
            compartment_counts[loc] = compartment_counts.get(loc, 0) + 1
            theme = _classify_pathway(g)
            pb = pathway_bins.setdefault(theme, {"up": 0, "down": 0})
            pb["up" if signed_sym.startswith("+") else "down"] += 1

            entries.append({
                "rank": emit_idx + 1,
                "dir_rank": dir_rank,
                "sym": signed_sym,
                "gene": g,
                "mouse_gene": translate_human_gene_to_mouse(g),
                "loc": loc,
                "pathway": theme,
                "ctrl_expr": round(float(ctrl_expr[idx]), 4),
                "base_expr": round(float(baseline[idx]), 4),
                "pred_expr": round(float(predicted_expr[idx]), 4),
                "lfc": round(float(predicted_lfc[idx]), 4),
                "residual": round(float(residual_vec[idx]), 4),
                "mean_shift": round(float(baseline[idx] - ctrl_expr[idx]), 4),
                "nick": nick,
                "desc": desc,
                "partners": partners[:4],
            })

        up_entries = sorted(
            [e for e in entries if e["sym"].startswith("+")],
            key=lambda e: (-abs(e["residual"]), e["dir_rank"]),
        )
        down_entries = sorted(
            [e for e in entries if e["sym"].startswith("-")],
            key=lambda e: (-abs(e["residual"]), e["dir_rank"]),
        )
        pathways = sorted(
            [{"name": k, "up": v["up"], "down": v["down"], "total": v["up"] + v["down"]} for k, v in pathway_bins.items()],
            key=lambda x: -x["total"],
        )
        verdict = self._synthesize_verdict(dataset, up_entries, down_entries, pathways, cell_meta)

        # Sample points for Control vs Predicted scatter plot (top shifted + 120 evenly sampled background)
        bg_step = max(1, len(genes) // 120)
        scatter_points = [
            {
                "gene": genes[i],
                "ctrl": round(float(ctrl_expr[i]), 3),
                "base": round(float(baseline[i]), 3),
                "pred": round(float(predicted_expr[i]), 3),
                "shifted": False,
            }
            for i in range(0, len(genes), bg_step)
        ]
        for e in (up_entries[:25] + down_entries[:25]):
            scatter_points.append({
                "gene": e["sym"],
                "ctrl": e["ctrl_expr"],
                "base": e["base_expr"],
                "pred": e["pred_expr"],
                "shifted": True,
            })

        out: dict[str, Any] = {
            **cell_meta,
            "count_up": len(up),
            "count_down": len(down),
            "compartments": compartment_counts,
            "pathways": pathways[:8],
            "verdict": verdict,
            "top_up": up_entries[:15],
            "top_down": down_entries[:15],
            "scatter_points": scatter_points,
        }
        if include_all_genes or not is_truncated:
            out["all_genes"] = sorted(entries, key=lambda e: -abs(e["lfc"]))
        return out

    def score_against_ground_truth(
        self,
        dataset: str,
        ctrl_expr: np.ndarray,
        baseline: np.ndarray,
        pred_entries: list[dict[str, Any]],
        ground_truth_text: str,
        gt_is_raw_counts: bool = False,
        species: str = "human",
    ) -> dict[str, Any]:
        """Computes Pearson Delta (LFC correlation) for CellGemma vs Mean-Shift Baseline."""
        _, _, genes = self.get_decoder(dataset)
        gt_expr, stats = parse_custom_expression_text(
            ground_truth_text, genes, is_raw_counts=gt_is_raw_counts, species=species
        )
        g2i = {g: i for i, g in enumerate(genes)}
        pred_expr = baseline.copy()
        for e in pred_entries:
            idx = g2i.get(e["gene"])
            if idx is not None:
                pred_expr[idx] = float(e["pred_expr"])

        gt_delta = gt_expr - ctrl_expr
        pred_delta = pred_expr - ctrl_expr
        mean_delta = baseline - ctrl_expr

        def _pearson(a: np.ndarray, b: np.ndarray) -> float:
            if len(a) < 2 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
                return 0.0
            return round(float(np.corrcoef(a, b)[0, 1]), 4)

        top_order = np.argsort(-np.abs(gt_delta))
        top20_idx = top_order[: min(20, len(top_order))]
        top50_idx = top_order[: min(50, len(top_order))]
        sign_matches = np.sum(np.sign(gt_delta[top20_idx]) == np.sign(pred_delta[top20_idx]))
        sign_acc_20 = round(100.0 * float(sign_matches) / max(1, len(top20_idx)), 1)

        pred_top20 = set(np.argsort(-np.abs(pred_delta))[:20].tolist())
        gt_top20 = set(top20_idx.tolist())
        jaccard20 = round(len(pred_top20 & gt_top20) / max(1, len(pred_top20 | gt_top20)), 4)

        return {
            "pearson_delta_cellgemma": _pearson(gt_delta, pred_delta),
            "pearson_delta_mean_shift": _pearson(gt_delta, mean_delta),
            "top20_pearson_delta_cellgemma": _pearson(gt_delta[top20_idx], pred_delta[top20_idx]),
            "top20_pearson_delta_mean_shift": _pearson(gt_delta[top20_idx], mean_delta[top20_idx]),
            "top50_pearson_delta_cellgemma": _pearson(gt_delta[top50_idx], pred_delta[top50_idx]),
            "sign_accuracy_top20_pct": sign_acc_20,
            "jaccard_top20": jaccard20,
            "pearson_expr_cellgemma": _pearson(gt_expr, pred_expr),
            "rmse_lfc_cellgemma": round(float(np.sqrt(np.mean((gt_delta - pred_delta) ** 2))), 4),
            "rmse_lfc_mean_shift": round(float(np.sqrt(np.mean((gt_delta - mean_delta) ** 2))), 4),
            "matched_gt_genes": stats["matched_genes"],
        }

    def train_custom_decoder(
        self,
        name: str,
        label: str,
        cell_context: str,
        pairs: list[tuple[str, str]],
        is_raw_counts: bool = False,
        species: str = "human",
        epochs: int = 80,
    ) -> dict[str, Any]:
        """Trains a new Stage 2 ExpressionDecoder MLP on paired (control, perturbed) samples."""
        safe_id = re.sub(r"[^a-z0-9_]", "_", name.strip().lower()).strip("_")
        if not safe_id:
            raise ValueError("Decoder ID must contain alphanumeric characters.")
        if len(pairs) < 2:
            raise ValueError("Provide at least 2 (control, perturbed) paired samples to calibrate a decoder.")

        # Use union of matched HGNC genes from first pair as the decoder's gene universe
        all_hgnc = sorted(GENE_CATALOG.keys())
        ctrl_vecs, pert_vecs = [], []
        for c_txt, p_txt in pairs:
            cv, _ = parse_custom_expression_text(c_txt, all_hgnc, is_raw_counts=is_raw_counts, species=species)
            pv, _ = parse_custom_expression_text(p_txt, all_hgnc, is_raw_counts=is_raw_counts, species=species)
            ctrl_vecs.append(cv)
            pert_vecs.append(pv)

        ctrl_mat = np.stack(ctrl_vecs)
        pert_mat = np.stack(pert_vecs)
        active_mask = (np.sum(ctrl_mat, axis=0) + np.sum(pert_mat, axis=0)) > 0
        genes = [g for g, keep in zip(all_hgnc, active_mask) if keep]
        if len(genes) < 50:
            raise ValueError("Need at least 50 active genes across paired samples.")

        ctrl_mat = ctrl_mat[:, active_mask]
        pert_mat = pert_mat[:, active_mask]
        mean_delta = np.mean(pert_mat - ctrl_mat, axis=0)
        mean_delta_dict = {g: round(float(v), 6) for g, v in zip(genes, mean_delta)}

        # Build training examples from true residual ranks relative to baseline
        task_oh = [0.0] * 7 + [1.0]
        feats, base_vals, targets = [], [], []
        for i in range(len(pairs)):
            base = np.maximum(0.0, ctrl_mat[i] + mean_delta)
            res = pert_mat[i] - base
            up_idx = np.argsort(-res)
            up_idx = [j for j in up_idx if res[j] > 0.05][:400]
            dn_idx = np.argsort(res)
            dn_idx = [j for j in dn_idx if res[j] < -0.05][:400]
            for is_up, idx_list in ((1.0, up_idx), (0.0, dn_idx)):
                for rank, j in enumerate(idx_list):
                    feats.append([is_up, float(rank), float(len(up_idx)), float(len(dn_idx))] + task_oh)
                    base_vals.append(float(base[j]))
                    targets.append(float(res[j]))

        if len(feats) < 16:
            raise ValueError("Paired samples did not contain enough residual shifts (>0.05) to train.")

        x_feat = torch.tensor(feats, dtype=torch.float32)
        x_ctrl = torch.tensor(base_vals, dtype=torch.float32)
        y_tgt = torch.tensor(targets, dtype=torch.float32).unsqueeze(1)

        dec = ExpressionDecoder(12, [32, 32, 32])
        opt = torch.optim.Adam(dec.parameters(), lr=5e-3)
        loss_fn = nn.MSELoss()
        dec.train()
        final_loss = 0.0
        for _ in range(max(10, min(300, epochs))):
            opt.zero_grad()
            pred = dec(x_feat, x_ctrl)
            loss = loss_fn(pred, y_tgt)
            loss.backward()
            opt.step()
            final_loss = float(loss.item())
        dec.eval()

        out_dir = CUSTOM_DECODERS_DIR / safe_id
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text(json.dumps({"input_dim": 12, "hidden_dims": [32, 32, 32]}), encoding="utf-8")
        (out_dir / "mean_delta_global.json").write_text(json.dumps(mean_delta_dict), encoding="utf-8")
        safetensors.torch.save_file(
            {k: v.detach().clone() for k, v in dec.state_dict().items()},
            str(out_dir / "model.safetensors"),
        )
        (out_dir / "meta.json").write_text(
            json.dumps({
                "label": label or f"Custom: {safe_id}",
                "cell_context": cell_context or f"User-calibrated ({species})",
                "assay": f"Trained on {len(pairs)} paired samples",
                "default_sample_source": "tahoe",
            }),
            encoding="utf-8",
        )
        self.decoders.pop(safe_id, None)
        self._discover_custom_decoders()
        return {
            "id": safe_id,
            "genes": len(genes),
            "training_examples": len(feats),
            "final_mse": round(final_loss, 5),
        }

    def raw_generate(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Direct backbone inference for zero-shot / pre-trained prompt experimentation."""
        self.ensure_model_loaded()
        assert self._model is not None and self._tokenizer is not None
        with self._model_lock:
            if seed is not None:
                torch.manual_seed(int(seed))
            formatted = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
            dev = next(self._model.parameters()).device
            inputs = self._tokenizer(formatted, return_tensors="pt", add_special_tokens=False).to(dev)
            eot_id = self._tokenizer.convert_tokens_to_ids("<turn|>")
            t0 = time.perf_counter()
            gen_kwargs: dict[str, Any] = dict(
                **inputs,
                max_new_tokens=max(8, min(2048, int(max_new_tokens))),
                do_sample=temperature > 0.01,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=[self._tokenizer.eos_token_id, eot_id],
            )
            if temperature > 0.01:
                gen_kwargs["temperature"] = float(temperature)
                gen_kwargs["top_p"] = float(top_p)
            with torch.no_grad():
                out = self._model.generate(**gen_kwargs)
            elapsed = round(time.perf_counter() - t0, 2)
            gen_ids = out[0, inputs["input_ids"].shape[1] :]
            text = self._tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            return {
                "prompt_tokens": int(inputs["input_ids"].shape[1]),
                "generated_tokens": int(gen_ids.shape[0]),
                "elapsed_s": elapsed,
                "output": text,
            }

    def generate_python_snippet(
        self,
        dataset: str,
        cell_idx: int,
        items: list[dict[str, Any]],
        max_new_tokens: int = 8192,
        temperature: float = 0.7,
        top_p: float = 1.0,
        top_k: int = 50,
        repetition_penalty: float = 1.0,
        seed: int | None = None,
        source_top_k: int = 1000,
        species: str = "human",
        baseline_overrides: dict[str, float] | None = None,
    ) -> str:
        """Generates a self-contained reproducible Python script for the current setup."""
        pert_text, _, _ = self.format_perturbation_items(items, species=species)
        overrides_repr = repr(baseline_overrides or {})
        seed_block = f"torch.manual_seed({int(seed)})\n" if seed is not None else ""
        return (
            "import json, numpy as np, safetensors.torch, torch\n"
            "from torch import nn\n"
            "from huggingface_hub import hf_hub_download\n"
            "from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig\n\n"
            f"MODEL_ID = {self.model_id!r}\n"
            f"DATASET = {dataset!r}\n"
            f"CELL_IDX = {int(cell_idx)}\n"
            f"SOURCE_TOP_K = {int(source_top_k)}\n"
            f"BASELINE_OVERRIDES = {overrides_repr}\n"
            f"PERTURBATION_TEXT = {pert_text!r}\n\n"
            "PREAMBLE = (\n"
            '    "Examine how the single-cell sample, captured in \'Source:\', responds "\n'
            '    "transcriptionally to the perturbation under the stated experimental "\n'
            '    "conditions. You are given the dataset-wide average prediction in \'Mean "\n'
            '    "Global prediction:\' and you need to predict the residual from that mean "\n'
            '    "to the true final expression."\n'
            ")\n\n"
            "tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)\n"
            "# Use smart-ple 4-bit placement on <=16GB GPUs; swap to dtype=torch.bfloat16 on >=24GB GPUs\n"
            "device_map = {'model.embed_tokens': 0, 'model.embed_tokens_per_layer': 'cpu',\n"
            "              'model.per_layer_model_projection': 0, 'model.per_layer_projection_norm': 0,\n"
            "              'model.norm': 0, 'model.rotary_emb': 0, 'lm_head': 0,\n"
            "              **{f'model.layers.{i}': 0 for i in range(42)}}\n"
            "model = AutoModelForCausalLM.from_pretrained(\n"
            "    MODEL_ID, device_map=device_map, dtype=torch.bfloat16, use_kernels=False,\n"
            "    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,\n"
            "                                           bnb_4bit_quant_type='nf4', llm_int8_enable_fp32_cpu_offload=True),\n"
            ").eval()\n\n"
            "controls = json.load(open(hf_hub_download(MODEL_ID, 'controls_sample.json'), encoding='utf-8'))\n"
            "mean_deltas = {k.upper(): float(v) for k, v in json.load(open(hf_hub_download(MODEL_ID, f'decoders/{DATASET}/mean_delta_global.json'), encoding='utf-8')).items()}\n"
            "src_ds = DATASET if DATASET in controls else ('k562' if DATASET in ('hepg2','jurkat','rpe1','norman','vcc','parse','dong') else 'tahoe')\n"
            "genes = [g.upper() for g in mean_deltas.keys()]\n"
            "src_map = dict(zip([g.upper() for g in controls[src_ds]['genes']], controls[src_ds]['cells'][CELL_IDX]['expression']))\n"
            "ctrl_expr = np.array([float(src_map.get(g, 0.0)) for g in genes], dtype=np.float32)\n"
            "for g, v in BASELINE_OVERRIDES.items():\n"
            "    if g in genes: ctrl_expr[genes.index(g)] = float(v)\n"
            "baseline = np.maximum(0.0, ctrl_expr + np.array([mean_deltas[g] for g in genes], dtype=np.float32))\n\n"
            "top_k = lambda v: ' '.join([genes[i] for i in np.argsort(v)[::-1] if v[i] > 0][:SOURCE_TOP_K])\n"
            "prompt = f\"{PREAMBLE}\\n\\n{PERTURBATION_TEXT}\\n\\nSource: {top_k(ctrl_expr)}\\n\\nMean Global prediction: {top_k(baseline)}\\nTarget: \"\n"
            "inputs = tokenizer(f'<bos><|turn>user\\n{prompt}<turn|>\\n<|turn>model\\n', return_tensors='pt', add_special_tokens=False).to(0)\n"
            f"{seed_block}"
            "with torch.no_grad():\n"
            f"    out = model.generate(**inputs, max_new_tokens={int(max_new_tokens)}, do_sample={temperature > 0.01},\n"
            f"                         temperature={float(temperature)}, top_p={float(top_p)}, top_k={int(top_k)}, repetition_penalty={float(repetition_penalty)},\n"
            "                         pad_token_id=tokenizer.pad_token_id, eos_token_id=[tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids('<turn|>')])\n"
            "print(tokenizer.decode(out[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True))\n"
        )

    def stream_predict(
        self,
        dataset: str,
        cell_idx: int,
        items: list[dict[str, Any]],
        max_new_tokens: int = 180,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 50,
        repetition_penalty: float = 1.0,
        seed: int | None = None,
        custom_expression_text: str | None = None,
        custom_is_raw_counts: bool = False,
        custom_species: str = "human",
        custom_aggregate: str = "sum",
        source_top_k: int = 1000,
        custom_paralog_mode: str = "skip",
        custom_target_sum: float = 10000.0,
        custom_cluster_value: str | None = None,
        baseline_overrides: dict[str, float] | None = None,
    ) -> Iterator[dict[str, Any]]:
        genes, ctrl_expr, baseline, prompt, input_viz, cell_meta = self.prepare_cell_and_prompt(
            dataset=dataset,
            cell_idx=cell_idx,
            items=items,
            custom_expression_text=custom_expression_text,
            custom_is_raw_counts=custom_is_raw_counts,
            custom_species=custom_species,
            custom_aggregate=custom_aggregate,
            source_top_k=source_top_k,
            custom_paralog_mode=custom_paralog_mode,
            custom_target_sum=custom_target_sum,
            custom_cluster_value=custom_cluster_value,
            baseline_overrides=baseline_overrides,
        )

        if self._model is None or self._tokenizer is None:
            load_t0 = time.perf_counter()
            self.start_background_preload()
            while self.model_load_state == "loading" or (
                self.model_load_state == "not_loaded" and self._model is None
            ):
                elapsed_load = round(time.perf_counter() - load_t0, 1)
                yield {
                    "type": "heartbeat",
                    "phase": "loading_model",
                    "elapsed_s": elapsed_load,
                    "input_viz": input_viz,
                    "cell_meta": cell_meta,
                    "message": f"Loading CellGemma E4B ({self.effective_load_mode}) onto {self.gpu_name}... {elapsed_load:.1f}s",
                }
                time.sleep(0.4)
            if self.model_load_state == "error" or self._model is None:
                raise RuntimeError(self.model_load_error or "Failed to load CellGemma E4B.")

        assert self._model is not None and self._tokenizer is not None

        with self._model_lock:
            if seed is not None:
                torch.manual_seed(int(seed))
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(int(seed))

            formatted = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
            input_device = next(self._model.parameters()).device
            inputs = self._tokenizer(
                formatted, return_tensors="pt", add_special_tokens=False
            ).to(input_device)
            prompt_tok_len = int(inputs["input_ids"].shape[1])
            eot_id = self._tokenizer.convert_tokens_to_ids("<turn|>")

            streamer = TextIteratorStreamer(
                self._tokenizer, skip_prompt=True, skip_special_tokens=True
            )
            capped_max = max(32, min(8192, int(max_new_tokens)))
            temp_val = max(0.0, min(1.5, float(temperature)))
            gen_kwargs: dict[str, Any] = {
                **inputs,
                "streamer": streamer,
                "max_new_tokens": capped_max,
                "do_sample": temp_val > 0.01,
                "repetition_penalty": float(repetition_penalty),
                "pad_token_id": self._tokenizer.pad_token_id,
                "eos_token_id": [self._tokenizer.eos_token_id, eot_id],
            }
            if temp_val > 0.01:
                gen_kwargs["temperature"] = temp_val
                gen_kwargs["top_p"] = float(top_p)
                gen_kwargs["top_k"] = int(top_k)

            chunk_q: queue.Queue[str | None] = queue.Queue()
            gen_error: list[Exception] = []

            def _run_gen() -> None:
                try:
                    with torch.no_grad():
                        self._model.generate(**gen_kwargs)
                except Exception as exc:  # pragma: no cover
                    gen_error.append(exc)
                finally:
                    try:
                        streamer.end()
                    except Exception:
                        pass

            def _pump_streamer() -> None:
                try:
                    for piece in streamer:
                        if piece:
                            chunk_q.put(piece)
                finally:
                    chunk_q.put(None)

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(0)
            start_t = time.perf_counter()
            first_token_t: float | None = None
            worker = threading.Thread(target=_run_gen, daemon=True)
            pumper = threading.Thread(target=_pump_streamer, daemon=True)
            worker.start()
            pumper.start()

            yield {
                "type": "started",
                "phase": "encoding_cell",
                "prompt_tokens": prompt_tok_len,
                "max_new_tokens": capped_max,
                "input_viz": input_viz,
                "cell_meta": cell_meta,
                "load_mode": self.effective_load_mode,
                "message": f"Prefilling {prompt_tok_len:,} tokens on {self.gpu_name} ({self.effective_load_mode})...",
            }

            accumulated_chunks: list[str] = []
            last_reconstruct_tokens = 0
            first_token_seen = False

            while True:
                try:
                    piece = chunk_q.get(timeout=0.4)
                except queue.Empty:
                    elapsed = round(time.perf_counter() - start_t, 1)
                    if not first_token_seen:
                        yield {
                            "type": "heartbeat",
                            "phase": "encoding_cell",
                            "prompt_tokens": prompt_tok_len,
                            "elapsed_s": elapsed,
                            "message": f"Prefilling {prompt_tok_len:,} tokens on {self.gpu_name}... {elapsed:.1f}s",
                        }
                    continue

                if piece is None:
                    break

                if not first_token_seen:
                    first_token_seen = True
                    first_token_t = time.perf_counter()
                accumulated_chunks.append(piece)
                full_text = "".join(accumulated_chunks)
                words = full_text.split()
                complete_words = words[:-1] if (not full_text.endswith((" ", "\n")) and words) else words
                toks = [t for t in complete_words if len(t) >= 2 and t[0] in ("+", "-")]
                elapsed = max(1e-3, time.perf_counter() - start_t)

                if len(toks) >= 1 and (last_reconstruct_tokens == 0 or len(toks) - last_reconstruct_tokens >= 2):
                    last_reconstruct_tokens = len(toks)
                    partial_state = self.reconstruct_and_summarize(
                        dataset=dataset,
                        genes=genes,
                        cell_meta=cell_meta,
                        raw_text=" ".join(toks),
                        ctrl_expr=ctrl_expr,
                        baseline=baseline,
                        is_truncated=True,
                    )
                    yield {
                        "type": "partial",
                        "phase": "streaming_genes",
                        "elapsed_s": round(elapsed, 2),
                        "tok_per_s": round(len(toks) / elapsed, 1),
                        "gene_count": len(toks),
                        "recent_tokens": toks[-10:],
                        "state": partial_state,
                    }

            worker.join()
            pumper.join()
            if gen_error:
                raise RuntimeError(f"Model generation failed: {gen_error[0]}") from gen_error[0]

            end_t = time.perf_counter()
            total_elapsed = max(1e-3, end_t - start_t)
            prefill_s = round((first_token_t - start_t), 2) if first_token_t else round(total_elapsed, 2)
            decode_s = round(max(1e-3, end_t - (first_token_t or start_t)), 2)

            final_text = "".join(accumulated_chunks).strip()
            gen_subword_count = len(self._tokenizer.encode(final_text, add_special_tokens=False))
            hit_cap = gen_subword_count >= int(capped_max * 0.85) and int(capped_max) < 2048
            final_state = self.reconstruct_and_summarize(
                dataset=dataset,
                genes=genes,
                cell_meta=cell_meta,
                raw_text=final_text,
                ctrl_expr=ctrl_expr,
                baseline=baseline,
                is_truncated=hit_cap,
                include_all_genes=True,
            )
            peak_vram_gb = (
                round(torch.cuda.max_memory_allocated(0) / (1024**3), 2)
                if torch.cuda.is_available()
                else 0.0
            )
            yield {
                "type": "complete",
                "phase": "complete",
                "elapsed_s": round(total_elapsed, 2),
                "prefill_s": prefill_s,
                "decode_s": decode_s,
                "tok_per_s": round(max(1, gen_subword_count) / total_elapsed, 2),
                "decode_tok_per_s": round(max(1, gen_subword_count) / decode_s, 2),
                "generated_tokens": gen_subword_count,
                "prompt_tokens": prompt_tok_len,
                "peak_vram_gb": peak_vram_gb,
                "load_mode": self.effective_load_mode,
                "prompt": prompt,
                "raw_text": final_text,
                "input_viz": input_viz,
                "state": final_state,
            }

    def batch_evaluate(
        self,
        dataset: str,
        items: list[dict[str, Any]],
        cell_indices: list[int],
        seeds: list[int | None],
        max_new_tokens: int = 180,
        temperature: float = 0.7,
        top_p: float = 1.0,
        top_k: int = 50,
        repetition_penalty: float = 1.0,
        source_top_k: int = 1000,
        custom_species: str = "human",
        baseline_overrides: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Runs multi-cell / multi-seed evaluation and computes consensus stability metrics."""
        runs: list[dict[str, Any]] = []
        deg_sets: list[set[str]] = []
        gene_lfc_acc: dict[str, list[float]] = {}

        for c_idx in cell_indices:
            for sd in seeds:
                complete_ev = None
                for ev in self.stream_predict(
                    dataset=dataset,
                    cell_idx=c_idx,
                    items=items,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repetition_penalty=repetition_penalty,
                    seed=sd,
                    source_top_k=source_top_k,
                    custom_species=custom_species,
                    baseline_overrides=baseline_overrides,
                ):
                    if ev["type"] == "complete":
                        complete_ev = ev
                if not complete_ev:
                    continue
                st = complete_ev["state"]
                all_g = st.get("all_genes", [])
                top_syms = {g["sym"] for g in all_g[:20]}
                deg_sets.append(top_syms)
                for g in all_g:
                    gene_lfc_acc.setdefault(g["sym"], []).append(float(g["lfc"]))
                runs.append({
                    "cell_idx": c_idx,
                    "seed": sd,
                    "count_up": st["count_up"],
                    "count_down": st["count_down"],
                    "elapsed_s": complete_ev["elapsed_s"],
                    "top_up": [g["sym"] for g in st.get("top_up", [])[:5]],
                    "top_down": [g["sym"] for g in st.get("top_down", [])[:5]],
                })

        pair_jaccards: list[float] = []
        for i in range(len(deg_sets)):
            for j in range(i + 1, len(deg_sets)):
                u = len(deg_sets[i] | deg_sets[j])
                pair_jaccards.append(len(deg_sets[i] & deg_sets[j]) / max(1, u))

        consensus = sorted(
            [
                {
                    "sym": sym,
                    "freq": len(vals),
                    "mean_lfc": round(float(np.mean(vals)), 4),
                    "std_lfc": round(float(np.std(vals)), 4),
                }
                for sym, vals in gene_lfc_acc.items()
            ],
            key=lambda x: (-x["freq"], -abs(x["mean_lfc"])),
        )[:30]

        return {
            "total_runs": len(runs),
            "mean_up": round(float(np.mean([r["count_up"] for r in runs])), 2) if runs else 0.0,
            "mean_down": round(float(np.mean([r["count_down"] for r in runs])), 2) if runs else 0.0,
            "mean_top20_jaccard": round(float(np.mean(pair_jaccards)), 4) if pair_jaccards else 1.0,
            "runs": runs,
            "consensus_genes": consensus,
        }
