(() => {
  "use strict";

  const EXPLORER_DATASET_LABELS = {
    tahoe: "Tahoe-100M (Cancer Drug Screen)",
    sciplex: "SciPlex 3 (Cancer Drug Screen)",
    emeraldbay: "EmeraldBay (Targeted Drugs)",
    l1000: "LINCS L1000 (Bulk Chemical)",
    k562: "K562 Leukemia (CRISPRi)",
    hepg2: "HepG2 Liver (CRISPRi)",
    jurkat: "Jurkat T-Cell (CRISPRi)",
    rpe1: "RPE1 Retinal (CRISPRi)",
    norman: "Norman K562 (Dual CRISPR)",
    vcc: "VCC Stem Cells (CRISPR)",
    parse: "Parse PBMC (Cytokines)",
    dong: "Dong PBMC (Cytokines)",
    tisch: "TISCH2 Clinical Cohorts",
  };

  const PERSONA_META = {
    explorer: {
      heroSub: "See how a living cell reacts when exposed to a drug, gene edit, or immune signal.",
      card1Title: "1. Pick a Cell",
      card2Title: "2. Pick a Treatment",
      runLabel: "▶ Simulate Cell",
      structureTab: "3D View",
      labTab: "Calibrate Assay",
      gtTitle: "Check Against Real Data",
      trainTitle: "Calibrate Custom Assay",
      guideTag: "Explorer Mode · Plain-English Simulation",
      guideBullets: [
        "Pick one of the example buttons above or choose a sample human/mouse cell.",
        "Switch between Small Molecule, Gene Knockdown, Cytokine, or Clinical treatments.",
        "Click Simulate Cell to watch gene activity changes unfold in the table and Cell Map.",
      ],
    },
    biologist: {
      heroSub: "Customize species orthologs, single-cell matrix filters, baseline gene knockouts, drug doses, and assay decoders.",
      card1Title: "1. Baseline Cell & Species",
      card2Title: "2. Perturbation & Context",
      runLabel: "▶ Run Perturbation",
      structureTab: "3D & Scatter",
      labTab: "Calibrate Assay",
      gtTitle: "Validate Against Experimental Data",
      trainTitle: "Calibrate Custom Assay / Mouse Model",
      guideTag: "Biologist Mode · Full Wet-Lab Customization",
      guideBullets: [
        "Upload single-cell CSV/TSV/JSON or filter multi-cell matrices by cluster/cell-type with custom target_sum.",
        "Use In-Silico Baseline Gene Editor to knock out (0.0) or overexpress genes in the starting cell.",
        "Toggle Mouse (MGI→HGNC) with strict/first/split paralog mapping, adjust dose units (nM/uM/mM), and add custom gene or compound notes.",
        "Use Dose Sweep, Multi-Cell run, Compare A/B, or Calibrate Assay to adapt Stage 2 to your own lab protocol.",
      ],
    },
    researcher: {
      heroSub: "Inspect 282K gene tokens, prompt assembly, Mean-Shift vs Residual decomposition, ground-truth Pearson Δ benchmarks, and multi-seed stability.",
      card1Title: "1. Source Expression Context",
      card2Title: "2. <PERTURBATION> Protocol",
      runLabel: "▶ Run Stage 1 + Stage 2",
      structureTab: "3D & Scatter",
      labTab: "Researcher Lab",
      gtTitle: "2. Benchmark Pearson Δ Evaluator",
      trainTitle: "4. Train Custom Stage 2 MLP",
      guideTag: "Researcher Mode · Benchmark & Internals",
      guideBullets: [
        "Inspect the exact Stage 1 Gemma 4 prompt and emitted +GENE/-GENE residual tokens.",
        "Use Apply Paper Preset (T=0.7, Full 8192) or vary Seed/Top-p/Top-k/Rep Penalty in Advanced.",
        "Table shows full decomposition: Pred = Ctrl + MeanShift + Residual (decoded via Stage 2 MLP).",
        "Benchmark with Pearson Δ, Top-20/50 DEG Pearson Δ, Sign Match %, Jaccard@20, Batch Multi-Seed Eval, or Export Python.",
      ],
    },
  };

  const state = {
    persona: localStorage.getItem("cg_persona") || "explorer",
    cbSafe: localStorage.getItem("cg_cb_safe") === "1",
    guideOpen: false,
    datasets: [],
    presets: [],
    curatedDrugs: [],
    featuredGenes: [],
    dataset: "tahoe",
    species: "human",
    cellSource: "sample",
    cellIdx: 0,
    customExprText: "",
    customRawCounts: false,
    customAggregate: "sum",
    customParalogMode: "skip",
    customTargetSum: 10000,
    customClusterValue: "",
    availableClusters: [],
    baselineOverrides: {},
    items: [
      {
        kind: "drug",
        drug_name: "Panobinostat",
        resolved_drug_name: "Panobinostat",
        smiles: "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
        concentration_um: 0.5,
        unit: "uM",
        custom_kg_text: "",
      },
    ],
    sourceTopK: 1000,
    maxNewTokens: 180,
    temperature: 0.0,
    viewTab: "table",
    dirFilter: "+",
    vizData: null,
    cellmapHits: [],
    scatterHits: [],
    rot: { yaw: 0.5, pitch: 0.25, dragging: false, lastX: 0, lastY: 0 },
    lastResult: null,
    isPreviewResult: true,
    pinnedResultA: null,
    selectedGene: null,
    lastPrompt: "",
    lastRawOutput: "",
    abortController: null,
    lastFocusEl: null,
    backendConfig: { mode: "local", remote_url: "", has_api_key: false },
    trainPairs: [
      { ctrl: "", pert: "" },
      { ctrl: "", pert: "" },
    ],
  };

  const $ = (id) => document.getElementById(id);

  function showToast(msg, isError = false) {
    const region = $("toast-region");
    const el = document.createElement("div");
    el.className = `toast-msg${isError ? " error" : ""}`;
    el.textContent = msg;
    region.appendChild(el);
    setTimeout(() => el.remove(), 4200);
  }

  function paletteColors() {
    if (state.cbSafe) {
      return { up: "#38bdf8", upRgba: "rgba(56, 189, 248, 0.9)", down: "#fb923c", downRgba: "rgba(251, 146, 60, 0.9)" };
    }
    return { up: "#4ade80", upRgba: "rgba(74, 222, 128, 0.9)", down: "#f87171", downRgba: "rgba(248, 113, 113, 0.9)" };
  }

  async function apiJson(url, opts = {}) {
    const res = await fetch(url, opts);
    if (!res.ok) {
      let msg = `HTTP ${res.status}`;
      try {
        const j = await res.json();
        msg = j.detail || j.error || msg;
      } catch (_) {}
      throw new Error(msg);
    }
    return res.json();
  }

  /* Subtle ambient polyhedral wireframe mesh (AI Studio visual cue) */
  function initBackgroundMesh() {
    const canvas = $("bg-mesh-canvas");
    const ctx = canvas.getContext("2d");
    const polys = Array.from({ length: 18 }, (_, i) => ({
      x: ((i * 0.618) % 1) * window.innerWidth,
      y: ((i * 0.381 + 0.2) % 1) * window.innerHeight,
      r: 36 + (i % 4) * 18,
      rot: i * 0.7,
      speed: 0.0012 + (i % 3) * 0.0006,
      sides: i % 2 === 0 ? 6 : 5,
    }));

    function draw() {
      const w = (canvas.width = window.innerWidth);
      const h = (canvas.height = window.innerHeight);
      ctx.clearRect(0, 0, w, h);
      ctx.strokeStyle = "rgba(104, 148, 246, 0.08)";
      ctx.lineWidth = 1;

      polys.forEach((p) => {
        p.rot += p.speed;
        const pts = [];
        for (let k = 0; k < p.sides; k++) {
          const a = p.rot + (k / p.sides) * Math.PI * 2;
          pts.push([p.x + Math.cos(a) * p.r, p.y + Math.sin(a) * p.r]);
        }
        ctx.beginPath();
        pts.forEach(([x, y], idx) => (idx === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
        ctx.closePath();
        ctx.stroke();

        ctx.beginPath();
        pts.forEach(([x, y], idx) => {
          if (idx % 2 === 0) {
            ctx.moveTo(p.x + Math.cos(p.rot * 1.4) * 8, p.y + Math.sin(p.rot * 1.4) * 8);
            ctx.lineTo(x, y);
          }
        });
        ctx.stroke();
      });
      requestAnimationFrame(draw);
    }
    draw();
  }

  function setAdvDrawerOpen(open) {
    $("adv-drawer").classList.toggle("hidden", !open);
    $("adv-toggle-btn").setAttribute("aria-expanded", String(open));
    $("adv-toggle-btn").textContent = open ? "▾ Advanced & Prompt" : "▸ Advanced & Prompt";
  }

  function setPersona(persona) {
    if (!PERSONA_META[persona]) persona = "explorer";
    state.persona = persona;
    localStorage.setItem("cg_persona", persona);
    document.body.setAttribute("data-persona", persona);
    document.querySelectorAll(".persona-btn").forEach((b) => {
      const active = b.dataset.persona === persona;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
    });

    const m = PERSONA_META[persona];
    $("hero-sub").textContent = m.heroSub;
    $("card1-title").textContent = m.card1Title;
    $("card2-title").textContent = m.card2Title;
    $("run-btn").textContent = m.runLabel;
    $("tab-structure-btn").textContent = m.structureTab;
    $("tab-lab-btn").textContent = m.labTab;
    $("gt-card-title").textContent = m.gtTitle;
    $("train-dec-title").textContent = m.trainTitle;

    // Raw metadata mode is Researcher-only
    if (persona !== "researcher") {
      state.items = state.items.map((it) =>
        it.kind === "raw"
          ? {
              kind: "drug",
              drug_name: "Panobinostat",
              resolved_drug_name: "Panobinostat",
              smiles: "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
              concentration_um: 0.5,
              unit: "uM",
              custom_kg_text: "",
            }
          : it
      );
      if (state.cellSource === "custom" && persona === "explorer") {
        // Keep uploaded cell if loaded via sample mouse button, just don't break Explorer
      }
    }

    // Auto-expand Advanced & Prompt for Researcher; collapse for Biologist/Explorer
    setAdvDrawerOpen(persona === "researcher");

    populateDatasets();
    if (persona === "explorer" && (state.viewTab === "compare" || state.viewTab === "lab")) {
      setViewTab("table");
    }
    renderPerturbationList();
    renderGeneTable();
    renderGuideContent();
  }

  function setColorblindMode(safe) {
    state.cbSafe = safe;
    localStorage.setItem("cg_cb_safe", safe ? "1" : "0");
    document.body.setAttribute("data-cb", safe ? "safe" : "default");
    const btn = $("cb-toggle-btn");
    btn.setAttribute("aria-pressed", String(safe));
    btn.textContent = safe ? "CB: Blue/Orange" : "CB: Off";
    drawCellMap();
    drawScatter();
  }

  function setViewTab(tab) {
    state.viewTab = tab;
    document.querySelectorAll("#view-tab-switch .seg-btn").forEach((b) => {
      const active = b.dataset.vtab === tab;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
    });
    ["table", "cellmap", "structure", "compare", "lab"].forEach((t) => {
      $(`vtab-${t}`).classList.toggle("hidden", t !== tab);
    });
    if (tab === "cellmap") drawCellMap();
    if (tab === "structure") {
      drawStructure();
      drawScatter();
    }
  }

  function renderPresets() {
    const bar = $("preset-bar");
    bar.innerHTML = "";
    state.presets.forEach((p, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `preset-pill${idx === 0 ? " active" : ""}`;
      btn.textContent = `Example: ${p.label}`;
      btn.title = p.role;
      btn.addEventListener("click", () => applyPreset(p, btn));
      bar.appendChild(btn);
    });
  }

  function applyPreset(p, activeBtn) {
    document.querySelectorAll(".preset-pill").forEach((b) => b.classList.remove("active"));
    if (activeBtn) activeBtn.classList.add("active");
    state.dataset = p.dataset;
    state.cellIdx = p.cell_idx ?? 0;
    state.cellSource = "sample";
    state.species = "human";
    state.baselineOverrides = {};
    state.items = JSON.parse(JSON.stringify(p.items)).map((it) => ({
      unit: "uM",
      custom_kg_text: "",
      ...it,
      ...(it.kind === "drug" ? { resolved_drug_name: it.drug_name } : {}),
    }));
    $("dataset-select").value = state.dataset;
    $("cell-idx-slider").value = String(state.cellIdx);
    renderBaselineOverrides();
    updateCellSourceToggle();
    updateSpeciesUI();
    updateCompatibilityBanner();
    renderPerturbationList();
    refreshCellSummary();
    refreshVizFromPrimary();
  }

  function populateDatasets() {
    const sel = $("dataset-select");
    if (!state.datasets.length) return;
    sel.innerHTML = "";
    state.datasets.forEach((d) => {
      const opt = document.createElement("option");
      opt.value = d.id;
      opt.textContent =
        state.persona === "explorer" && EXPLORER_DATASET_LABELS[d.id]
          ? EXPLORER_DATASET_LABELS[d.id]
          : d.label;
      sel.appendChild(opt);
    });
    sel.value = state.dataset;
  }

  function updateCompatibilityBanner() {
    const d = state.datasets.find((x) => x.id === state.dataset);
    const primary = state.items[0];
    const banner = $("compat-banner");
    const hasDrug = state.items.some((x) => x.kind === "drug");
    $("dose-sweep-btn").classList.toggle("hidden", !hasDrug);
    if (!d || !primary) {
      banner.classList.add("hidden");
      return;
    }
    if (d.recommended_kind && primary.kind !== "raw" && primary.kind !== d.recommended_kind) {
      banner.textContent = `Tip: '${d.id}' decoder was trained on ${d.recommended_kind} screens; you selected '${primary.kind}'.`;
      banner.classList.remove("hidden");
    } else {
      banner.classList.add("hidden");
    }
  }

  async function resolveDrugForItem(item, queryName, idx) {
    const q = (queryName || "").trim();
    if (!q) return false;
    try {
      const res = await apiJson(`/api/drugs/search?q=${encodeURIComponent(q)}`);
      if (res.results && res.results.length) {
        const hit = res.results[0];
        item.drug_name = hit.name;
        item.resolved_drug_name = hit.name;
        item.smiles = hit.smiles;
        item.concentration_um = hit.default_um || item.concentration_um || 0.5;
        item.unit = item.unit || "uM";
        renderPerturbationList();
        if (idx === 0) refreshVizFromPrimary();
        showToast(`Selected ${hit.name} (${hit.moa})`);
        return true;
      }
      showToast(`"${q}" not found — paste SMILES directly in the perturbation card.`, true);
      return false;
    } catch (e) {
      showToast(e.message, true);
      return false;
    }
  }

  function renderPerturbationList() {
    const list = $("pert-list");
    list.innerHTML = "";
    const allowRaw = state.persona === "researcher";
    const isRich = state.persona !== "explorer";

    const kindOptions = [
      ["drug", "Small Molecule"],
      ["crispr", "Gene Knockdown"],
      ["cytokine", "Cytokine"],
      ["clinical", "Clinical"],
    ];
    if (allowRaw) kindOptions.push(["raw", "Raw Metadata"]);

    state.items.forEach((item, idx) => {
      const block = document.createElement("div");
      block.className = `pert-block${idx > 0 ? " pert-divider" : ""}`;

      const topRow = document.createElement("div");
      topRow.className = "row-between";

      if (idx === 0) {
        const seg = document.createElement("div");
        seg.className = "segmented";
        kindOptions.forEach(([k, lbl]) => {
          const b = document.createElement("button");
          b.type = "button";
          b.className = `seg-btn${item.kind === k ? " active" : ""}`;
          b.textContent = lbl;
          b.addEventListener("click", () => switchPertKind(idx, k));
          seg.appendChild(b);
        });
        topRow.appendChild(seg);
      } else {
        const kindSel = document.createElement("select");
        kindSel.className = "select-compact";
        kindOptions.forEach(([k, lbl]) => {
          const o = document.createElement("option");
          o.value = k;
          o.textContent = lbl;
          kindSel.appendChild(o);
        });
        kindSel.value = item.kind;
        kindSel.addEventListener("change", () => switchPertKind(idx, kindSel.value));

        const rm = document.createElement("button");
        rm.type = "button";
        rm.className = "link-btn";
        rm.textContent = "Remove";
        rm.addEventListener("click", () => {
          state.items.splice(idx, 1);
          updateCompatibilityBanner();
          renderPerturbationList();
          refreshVizFromPrimary();
        });
        topRow.append(kindSel, rm);
      }
      block.appendChild(topRow);

      if (item.kind === "drug") {
        const grid = document.createElement("div");
        grid.className = "grid-2";

        const compCol = document.createElement("div");
        const compLbl = document.createElement("label");
        compLbl.className = "field-lbl";
        compLbl.textContent = "Compound";
        const compSel = document.createElement("select");
        compSel.className = "input input-sm";
        compSel.setAttribute("aria-label", "Select compound");
        state.curatedDrugs.forEach((d) => {
          const o = document.createElement("option");
          o.value = d.name;
          o.textContent = d.name;
          compSel.appendChild(o);
        });
        const customOpt = document.createElement("option");
        customOpt.value = "__custom__";
        customOpt.textContent = "Custom compound / SMILES...";
        compSel.appendChild(customOpt);

        const match = state.curatedDrugs.find((d) => d.name.toLowerCase() === (item.drug_name || "").toLowerCase());
        compSel.value = match ? match.name : "__custom__";

        const customRow = document.createElement("div");
        customRow.className = `row-gap mt-4${match ? " hidden" : ""}`;
        const customNameIn = document.createElement("input");
        customNameIn.className = "input input-sm";
        customNameIn.placeholder = "Compound name + Enter";
        customNameIn.value = item.drug_name || "";
        customNameIn.addEventListener("input", () => (item.drug_name = customNameIn.value));
        customNameIn.addEventListener("keydown", (e) => {
          if (e.key === "Enter") {
            e.preventDefault();
            resolveDrugForItem(item, customNameIn.value, idx);
          }
        });
        const findBtn = document.createElement("button");
        findBtn.type = "button";
        findBtn.className = "pill-mini";
        findBtn.textContent = "Find";
        findBtn.addEventListener("click", () => resolveDrugForItem(item, customNameIn.value, idx));
        customRow.append(customNameIn, findBtn);

        const moaLine = document.createElement("div");
        moaLine.className = "well-meta";
        moaLine.textContent = match ? `Mechanism: ${match.moa}` : "Custom compound / SMILES";

        compSel.addEventListener("change", () => {
          if (compSel.value === "__custom__") {
            customRow.classList.remove("hidden");
            moaLine.textContent = "Type a drug name & click Find, or paste SMILES below.";
          } else {
            const d = state.curatedDrugs.find((x) => x.name === compSel.value);
            if (d) {
              item.drug_name = d.name;
              item.resolved_drug_name = d.name;
              item.smiles = d.smiles;
              item.concentration_um = d.default_um;
              item.unit = item.unit || "uM";
              renderPerturbationList();
              if (idx === 0) refreshVizFromPrimary();
            }
          }
        });

        compCol.append(compLbl, compSel);

        const doseCol = document.createElement("div");
        const doseLbl = document.createElement("label");
        doseLbl.className = "field-lbl";
        doseLbl.textContent = isRich ? "Dose & Unit" : "Dose";

        if (isRich) {
          const doseRow = document.createElement("div");
          doseRow.className = "row-gap";
          const doseNum = document.createElement("input");
          doseNum.type = "number";
          doseNum.step = "any";
          doseNum.min = "0.0001";
          doseNum.className = "input input-sm mono-sm";
          doseNum.style.flex = "1";
          doseNum.value = String(item.concentration_um ?? 0.5);
          doseNum.setAttribute("aria-label", "Compound concentration value");
          doseNum.addEventListener("change", () => {
            item.concentration_um = parseFloat(doseNum.value) || 0.5;
          });

          const unitSel = document.createElement("select");
          unitSel.className = "select-compact";
          unitSel.setAttribute("aria-label", "Concentration unit");
          ["uM", "nM", "mM"].forEach((u) => {
            const o = document.createElement("option");
            o.value = u;
            o.textContent = u;
            unitSel.appendChild(o);
          });
          unitSel.value = item.unit || "uM";
          unitSel.addEventListener("change", () => {
            item.unit = unitSel.value;
          });
          doseRow.append(doseNum, unitSel);
          doseCol.append(doseLbl, doseRow);
        } else {
          const doseSel = document.createElement("select");
          doseSel.className = "input input-sm";
          doseSel.setAttribute("aria-label", "Compound dose");
          [0.05, 0.1, 0.5, 1.0, 5.0, 10.0].forEach((v) => {
            const o = document.createElement("option");
            o.value = String(v);
            o.textContent = `${v} uM`;
            doseSel.appendChild(o);
          });
          doseSel.value = String(item.concentration_um ?? 0.5);
          doseSel.addEventListener("change", () => {
            item.concentration_um = parseFloat(doseSel.value) || 0.5;
          });
          doseCol.append(doseLbl, doseSel);
        }

        grid.append(compCol, doseCol);
        block.append(grid, customRow, moaLine);

        if (isRich) {
          const smilesIn = document.createElement("input");
          smilesIn.className = "input input-sm mono-sm";
          smilesIn.placeholder = "SMILES";
          smilesIn.value = item.smiles || "";
          smilesIn.setAttribute("aria-label", "SMILES structure");
          smilesIn.addEventListener("change", () => {
            item.smiles = smilesIn.value;
            if (idx === 0) refreshVizFromPrimary();
          });
          block.appendChild(smilesIn);
          block.appendChild(buildCustomKgDetails(item, "Optional custom compound description / target note"));
        }
      } else if (item.kind === "crispr" || item.kind === "cytokine") {
        const wrap = document.createElement("div");
        wrap.className = "autocomplete-wrap";
        const lbl = document.createElement("label");
        lbl.className = "field-lbl";
        lbl.textContent = item.kind === "cytokine" ? "Cytokine Gene Symbol" : "Target Gene Symbol";
        const geneIn = document.createElement("input");
        geneIn.className = "input input-sm mono-sm";
        geneIn.placeholder = state.species === "mouse" ? "e.g., Trp53, Myc, Ifng" : "e.g., MYC, DNMT1, IFNG";
        geneIn.value = item.gene || "";
        const menu = document.createElement("div");
        menu.className = "autocomplete-menu hidden";
        const note = document.createElement("div");
        note.className = "well-meta";

        let acTimer = null;
        geneIn.addEventListener("input", () => {
          item.gene = geneIn.value.trim();
          clearTimeout(acTimer);
          const q = geneIn.value.trim();
          if (q.length < 2) {
            menu.classList.add("hidden");
            return;
          }
          acTimer = setTimeout(async () => {
            try {
              const res = await apiJson(
                `/api/genes/search?q=${encodeURIComponent(q)}&species=${encodeURIComponent(state.species)}`
              );
              menu.innerHTML = "";
              if (!res.results?.length) {
                menu.classList.add("hidden");
                return;
              }
              res.results.slice(0, 8).forEach((g) => {
                const opt = document.createElement("button");
                opt.type = "button";
                opt.className = "autocomplete-item";
                opt.innerHTML = `<strong>${g.symbol}</strong><span class="muted">${g.name || g.loc}</span>`;
                opt.addEventListener("click", () => {
                  item.gene = g.symbol;
                  geneIn.value = g.symbol;
                  menu.classList.add("hidden");
                  if (idx === 0) refreshVizFromPrimary();
                });
                menu.appendChild(opt);
              });
              menu.classList.remove("hidden");
            } catch (_) {}
          }, 180);
        });
        geneIn.addEventListener("change", async () => {
          setTimeout(() => menu.classList.add("hidden"), 200);
          item.gene = geneIn.value.trim();
          if (state.species === "mouse" && item.gene) {
            const tr = await apiJson(`/api/genes/translate?gene=${encodeURIComponent(item.gene)}`);
            note.textContent = tr.human_symbol
              ? `MGI map: ${item.gene} → ${tr.human_symbol}`
              : `No 1:1 human ortholog for ${item.gene}`;
          } else {
            item.gene = item.gene.toUpperCase();
            geneIn.value = item.gene;
            note.textContent = "";
          }
          if (idx === 0) refreshVizFromPrimary();
        });
        wrap.append(lbl, geneIn, menu);

        const chips = document.createElement("div");
        chips.className = "row-gap";
        const subset = item.kind === "cytokine" ? ["IFNG", "TNF", "IL6", "IL2"] : state.featuredGenes.slice(0, 6);
        subset.forEach((g) => {
          const c = document.createElement("button");
          c.type = "button";
          c.className = "pill-mini";
          c.textContent = g;
          c.addEventListener("click", () => {
            item.gene = g;
            geneIn.value = g;
            if (idx === 0) refreshVizFromPrimary();
          });
          chips.appendChild(c);
        });
        block.append(wrap, note, chips);

        if (isRich) {
          block.appendChild(buildCustomKgDetails(item, "Override / custom functional gene description (optional)"));
        }
      } else if (item.kind === "raw") {
        const lbl = document.createElement("label");
        lbl.className = "field-lbl";
        lbl.textContent = "Raw <PERTURBATION> Metadata Block";
        const ta = document.createElement("textarea");
        ta.className = "textarea";
        ta.rows = 4;
        ta.value = item.raw_text || "";
        ta.placeholder = "Type arbitrary perturbation metadata lines sent inside <PERTURBATION>...</PERTURBATION>";
        ta.addEventListener("input", () => (item.raw_text = ta.value));
        block.append(lbl, ta);
      } else {
        const lbl = document.createElement("label");
        lbl.className = "field-lbl";
        lbl.textContent = "Clinical Treatment";
        const trIn = document.createElement("input");
        trIn.className = "input input-sm";
        trIn.value = item.treatment || "";
        trIn.placeholder = "e.g., anti-PD-1 immunotherapy";
        trIn.addEventListener("input", () => (item.treatment = trIn.value));
        block.append(lbl, trIn);
      }

      list.appendChild(block);
    });
  }

  function buildCustomKgDetails(item, label) {
    const det = document.createElement("details");
    det.className = "custom-kg-details";
    if (item.custom_kg_text) det.open = true;
    const sum = document.createElement("summary");
    sum.textContent = `+ ${label}`;
    const ta = document.createElement("textarea");
    ta.className = "textarea mt-4";
    ta.rows = 2;
    ta.placeholder = "Inject pathway/function context into the <PERTURBATION> block...";
    ta.value = item.custom_kg_text || "";
    ta.addEventListener("input", () => (item.custom_kg_text = ta.value));
    det.append(sum, ta);
    return det;
  }

  function switchPertKind(idx, k) {
    if (k === "drug") {
      state.items[idx] = {
        kind: "drug",
        drug_name: "Panobinostat",
        resolved_drug_name: "Panobinostat",
        smiles: "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
        concentration_um: 0.5,
        unit: "uM",
        custom_kg_text: "",
      };
    } else if (k === "crispr") {
      state.items[idx] = {
        kind: "crispr",
        gene: state.species === "mouse" ? "Trp53" : "MYC",
        custom_kg_text: "",
      };
    } else if (k === "cytokine") {
      state.items[idx] = {
        kind: "cytokine",
        gene: state.species === "mouse" ? "Ifng" : "IFNG",
        custom_kg_text: "",
      };
    } else if (k === "raw") {
      state.items[idx] = {
        kind: "raw",
        raw_text: "Perturbation_type: Drug\nCompound: Custom\nConcentration: 1.0 uM\nTarget: HDAC inhibition",
      };
    } else {
      state.items[idx] = { kind: "clinical", treatment: "anti-PD-1 immunotherapy" };
    }
    updateCompatibilityBanner();
    renderPerturbationList();
    if (idx === 0) refreshVizFromPrimary();
  }

  function updateCellSourceToggle() {
    document.querySelectorAll("#cell-source-toggle .seg-btn").forEach((b) => {
      const active = b.dataset.source === state.cellSource;
      b.classList.toggle("active", active);
      b.setAttribute("aria-pressed", String(active));
    });
    $("sample-cell-box").classList.toggle("hidden", state.cellSource !== "sample");
    $("custom-cell-box").classList.toggle("hidden", state.cellSource !== "custom");
  }

  function updateSpeciesUI() {
    const isMouse = state.species === "mouse";
    const btn = $("species-toggle-btn");
    btn.setAttribute("aria-pressed", String(isMouse));
    btn.textContent = isMouse ? "Mouse (MGI→HGNC)" : "Human";
    $("mouse-caveat-banner").classList.toggle("hidden", !isMouse);
    $("paralog-mode-row").classList.toggle("hidden", !isMouse);
  }

  function renderBaselineOverrides() {
    const wrap = $("override-chips");
    const keys = Object.keys(state.baselineOverrides);
    $("clear-overrides-btn").classList.toggle("hidden", keys.length === 0);
    wrap.innerHTML = "";
    keys.forEach((g) => {
      const chip = document.createElement("span");
      chip.className = "pathway-chip";
      chip.innerHTML = `<code>${g}=${Number(state.baselineOverrides[g]).toFixed(2)}</code> `;
      const xBtn = document.createElement("button");
      xBtn.type = "button";
      xBtn.className = "link-btn";
      xBtn.style.padding = "0 2px";
      xBtn.setAttribute("aria-label", `Remove baseline override for ${g}`);
      xBtn.textContent = "×";
      xBtn.addEventListener("click", () => {
        delete state.baselineOverrides[g];
        renderBaselineOverrides();
      });
      chip.appendChild(xBtn);
      wrap.appendChild(chip);
    });
  }

  async function refreshCellSummary() {
    try {
      const data = await apiJson(
        `/api/cell_summary?dataset=${encodeURIComponent(state.dataset)}&cell_idx=${state.cellIdx}`
      );
      $("cell-title-display").textContent = `Control Cell #${data.cell_idx} (${data.cell_context.split("(")[0].trim()})`;
      $("cell-meta-display").textContent = `${data.expressed_genes.toLocaleString()} expressed genes · Top ${state.sourceTopK} ranked`;
    } catch (err) {
      $("cell-meta-display").textContent = err.message;
    }
  }

  async function refreshVizFromPrimary() {
    const primary = state.items[0];
    if (!primary) return;
    try {
      if (primary.kind === "drug" && primary.smiles) {
        const data = await apiJson(`/api/molecule?smiles=${encodeURIComponent(primary.smiles)}`);
        state.vizData = data;
        $("viz-stats").textContent = `${primary.drug_name}: ${data.num_atoms} atoms · MW ${data.mol_weight} · ${data.num_rings} rings`;
      } else if ((primary.kind === "crispr" || primary.kind === "cytokine") && primary.gene) {
        const data = await apiJson(
          `/api/gene_graph?gene=${encodeURIComponent(primary.gene)}&species=${encodeURIComponent(state.species)}`
        );
        state.vizData = data;
        $("viz-stats").textContent = `${data.gene} STRING hub (${data.total_edges} edges)`;
      } else {
        state.vizData = { mode: "none", nodes: [], edges: [] };
        $("viz-stats").textContent = "Clinical / raw perturbation";
      }
      if (state.viewTab === "structure") drawStructure();
    } catch (_) {}
  }

  function formatGeneDisplay(g) {
    if (state.species === "mouse" && g.mouse_gene) {
      return `${g.gene} (${g.mouse_gene})`;
    }
    return g.gene;
  }

  function renderResults(resState, isPreview = false) {
    state.lastResult = resState;
    state.isPreviewResult = isPreview;
    const badge = $("result-mode-badge");
    badge.textContent = isPreview ? "Example Preview" : "Live Prediction";
    badge.classList.toggle("live", !isPreview);

    $("count-up-lbl").textContent = String(resState.count_up ?? 0);
    $("count-down-lbl").textContent = String(resState.count_down ?? 0);

    const primary = state.items[0];
    $("active-pert-label").textContent = isPreview
      ? "Panobinostat · 0.5 uM"
      : primary?.kind === "drug"
      ? `${primary.drug_name} · ${primary.concentration_um} ${primary.unit || "uM"}`
      : primary?.gene || primary?.treatment || (primary?.kind === "raw" ? "Raw Block" : state.dataset);

    if (resState.verdict) {
      $("verdict-headline").textContent = resState.verdict.headline;
      $("verdict-summary").textContent = resState.verdict.summary;
    }
    const pStrip = $("pathway-strip");
    pStrip.innerHTML = "";
    (resState.pathways || []).slice(0, 5).forEach((pw) => {
      const chip = document.createElement("span");
      chip.className = "pathway-chip";
      chip.textContent = `${pw.name} (+${pw.up}/-${pw.down})`;
      pStrip.appendChild(chip);
    });

    renderGeneTable();
    $("gt-trunc-warn").classList.toggle("hidden", state.maxNewTokens >= 2048);
    if (state.viewTab === "cellmap") drawCellMap();
    if (state.viewTab === "structure") drawScatter();
  }

  function renderGeneTable() {
    const tbody = $("gene-table-body");
    const genes =
      (state.lastResult && (state.lastResult.all_genes || [...(state.lastResult.top_up || []), ...(state.lastResult.top_down || [])])) ||
      [];
    const q = $("gene-filter-input").value.trim().toUpperCase();
    const loc = $("loc-filter").value;

    const filtered = genes.filter((g) => {
      if (state.dirFilter !== "all" && !g.sym.startsWith(state.dirFilter)) return false;
      if (state.persona !== "explorer" && loc !== "all" && g.loc !== loc) return false;
      const mMatch = (g.mouse_gene || "").toUpperCase().includes(q);
      if (q && !g.gene.includes(q) && !mMatch && !g.nick.toUpperCase().includes(q) && !(g.pathway || "").toUpperCase().includes(q)) {
        return false;
      }
      return true;
    });

    if (!filtered.length) {
      tbody.innerHTML = `<tr><td colspan="7" class="empty-cell">No matching genes in this filter.</td></tr>`;
      return;
    }

    const maxAbs = Math.max(0.05, ...filtered.slice(0, 60).map((x) => Math.abs(x.lfc)));
    tbody.innerHTML = "";
    filtered.slice(0, 200).forEach((g) => {
      const tr = document.createElement("tr");
      tr.setAttribute("tabindex", "0");
      const isUp = g.sym.startsWith("+");
      const pct = Math.min(100, Math.round((Math.abs(g.lfc) / maxAbs) * 100));
      const signStr = g.lfc >= 0 ? `+${g.lfc.toFixed(2)}` : g.lfc.toFixed(2);
      const msStr = g.mean_shift >= 0 ? `+${g.mean_shift.toFixed(2)}` : g.mean_shift.toFixed(2);
      const resStr = g.residual >= 0 ? `+${g.residual.toFixed(2)}` : g.residual.toFixed(2);
      tr.innerHTML = `
        <td><strong>${formatGeneDisplay(g)}</strong><div class="well-meta">${g.nick}</div></td>
        <td>
          <div class="lfc-cell">
            <span class="lfc-val ${isUp ? "up" : "down"}">${signStr}</span>
            <div class="lfc-bar-track"><div class="${isUp ? "lfc-bar-fill-up" : "lfc-bar-fill-down"}" style="width:${pct}%"></div></div>
          </div>
        </td>
        <td class="only-bio-res muted">${g.loc}</td>
        <td class="num-col only-res muted">${g.ctrl_expr.toFixed(2)}</td>
        <td class="num-col only-res muted">${msStr}</td>
        <td class="num-col only-res ${g.residual >= 0 ? "up" : "down"}">${resStr}</td>
        <td class="num-col">${g.pred_expr.toFixed(2)}</td>
      `;
      tr.addEventListener("click", () => selectGene(g));
      tr.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          selectGene(g);
        }
      });
      tbody.appendChild(tr);
    });
  }

  function selectGene(g) {
    state.selectedGene = g;
    const card = $("gene-detail-card");
    card.classList.remove("hidden");
    const mouseTag = g.mouse_gene ? ` · Mouse: <strong>${g.mouse_gene}</strong>` : "";
    const partners = g.partners?.length ? ` | Partners: ${g.partners.join(", ")}` : "";
    const decomp =
      state.persona === "explorer"
        ? `Baseline ${g.ctrl_expr.toFixed(2)} → Predicted ${g.pred_expr.toFixed(2)} (${g.lfc >= 0 ? "+" : ""}${g.lfc.toFixed(2)} LFC)`
        : `Ctrl ${g.ctrl_expr.toFixed(3)} → MeanShift ${g.mean_shift >= 0 ? "+" : ""}${g.mean_shift.toFixed(3)} → Residual ${g.residual >= 0 ? "+" : ""}${g.residual.toFixed(3)} → Pred ${g.pred_expr.toFixed(3)}`;
    card.innerHTML = `
      <strong>${g.sym}</strong>${mouseTag} · <em>${g.nick}</em> (${g.loc}, ${g.pathway})<br/>
      <span class="muted">${g.desc}${partners}</span><br/>
      <span class="mono-sm">${decomp}</span>
    `;
    if (state.viewTab === "cellmap") drawCellMap();
    if (state.viewTab === "structure") drawScatter();
  }

  function drawCellMap() {
    const canvas = $("cellmap-canvas");
    const rect = canvas.parentElement.getBoundingClientRect();
    if (!rect.width) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.floor(rect.width * dpr);
    canvas.height = Math.floor(rect.height * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const w = rect.width, h = rect.height;
    const cx = w / 2, cy = h / 2;
    const rMem = Math.min(w, h) * 0.42;
    const rNuc = rMem * 0.43;
    const pal = paletteColors();
    state.cellmapHits = [];

    ctx.beginPath();
    ctx.arc(cx, cy, rMem, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(15, 34, 66, 0.55)";
    ctx.fill();
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = "rgba(104, 148, 246, 0.55)";
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(cx, cy, rNuc, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(30, 41, 82, 0.85)";
    ctx.fill();
    ctx.lineWidth = 1.8;
    ctx.strokeStyle = "rgba(148, 163, 184, 0.5)";
    ctx.stroke();

    ctx.fillStyle = "rgba(148, 163, 184, 0.72)";
    ctx.font = "10px monospace";
    ctx.textAlign = "center";
    ctx.fillText("NUCLEUS", cx, cy - rNuc + 14);
    ctx.fillText("CYTOPLASM", cx, cy - rMem + 16);
    ctx.fillText("SURFACE MEMBRANE", cx, cy + rMem + 14);

    if (!state.lastResult) return;
    const pool = [...(state.lastResult.top_up || []).slice(0, 10), ...(state.lastResult.top_down || []).slice(0, 10)];
    const byLoc = { nucleus: [], cytoplasm: [], surface: [] };
    pool.forEach((g) => (byLoc[g.loc] || byLoc.cytoplasm).push(g));

    const placeRing = (items, rMin, rMax) => {
      items.forEach((g, idx) => {
        const angle = (idx / Math.max(1, items.length)) * Math.PI * 2 - Math.PI / 2;
        const rad = rMin + ((idx % 2) * 0.45 + 0.25) * (rMax - rMin);
        const x = cx + Math.cos(angle) * rad;
        const y = cy + Math.sin(angle) * rad;
        const isUp = g.sym.startsWith("+");
        const isSel = state.selectedGene?.gene === g.gene;
        ctx.beginPath();
        ctx.arc(x, y, isSel ? 9 : 6.5, 0, Math.PI * 2);
        ctx.fillStyle = isUp ? pal.upRgba : pal.downRgba;
        ctx.fill();
        if (isSel) {
          ctx.lineWidth = 2;
          ctx.strokeStyle = "#fff";
          ctx.stroke();
        }
        ctx.fillStyle = "#f8fafc";
        ctx.font = "bold 10px monospace";
        ctx.textAlign = "center";
        ctx.fillText(state.species === "mouse" && g.mouse_gene ? `${g.sym}/${g.mouse_gene}` : g.sym, x, y - 10);
        state.cellmapHits.push({ x, y, r: 14, geneObj: g });
      });
    };
    placeRing(byLoc.nucleus, 18, rNuc - 15);
    placeRing(byLoc.cytoplasm, rNuc + 16, rMem - 16);
    placeRing(byLoc.surface, rMem - 4, rMem + 4);
  }

  function drawStructure() {
    const canvas = $("structure-canvas");
    const rect = canvas.parentElement.getBoundingClientRect();
    if (!rect.width) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.floor(rect.width * dpr);
    canvas.height = Math.floor(rect.height * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const w = rect.width, h = rect.height;
    ctx.clearRect(0, 0, w, h);

    const data = state.vizData;
    if (!data?.nodes?.length) {
      ctx.fillStyle = "#64748b";
      ctx.font = "12px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("No 3D molecular or gene network for this perturbation", w / 2, h / 2);
      return;
    }
    const cy = Math.cos(state.rot.yaw), sy = Math.sin(state.rot.yaw);
    const cp = Math.cos(state.rot.pitch), sp = Math.sin(state.rot.pitch);
    const proj = data.nodes.map((n) => {
      const x1 = n.x * cy - n.z * sy;
      const z1 = n.x * sy + n.z * cy;
      const y2 = n.y * cp - z1 * sp;
      const z2 = n.y * sp + z1 * cp;
      const scale = Math.min(w, h) * 0.22 * (4.2 / (4.2 - z2 * 0.55));
      return { ...n, sx: w / 2 + x1 * scale, sy: h / 2 - y2 * scale, z: z2 };
    });
    const byId = Object.fromEntries(proj.map((n) => [n.id, n]));
    data.edges.forEach((e) => {
      const a = byId[e.a], b = byId[e.b];
      if (!a || !b) return;
      ctx.save();
      ctx.strokeStyle = e.aromatic ? "rgba(104, 148, 246, 0.75)" : "rgba(148, 163, 184, 0.5)";
      ctx.lineWidth = e.order === 2 ? 2.5 : 1.4;
      if (e.dashed) ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(a.sx, a.sy);
      ctx.lineTo(b.sx, b.sy);
      ctx.stroke();
      ctx.restore();
    });
    const elemColor = { C: "#94a3b8", N: "#60a5fa", O: "#f87171", S: "#fbbf24", Cl: "#34d399", F: "#a7f3d0", I: "#c084fc" };
    proj.sort((a, b) => a.z - b.z).forEach((n) => {
      const r = n.isHub ? 18 : n.isSpoke ? 12 : n.elem === "C" ? 6.5 : 9.5;
      ctx.beginPath();
      ctx.arc(n.sx, n.sy, r, 0, Math.PI * 2);
      ctx.fillStyle = n.isHub ? "#0284c7" : n.isSpoke ? "#1e293b" : elemColor[n.elem] || "#6894f6";
      ctx.fill();
      ctx.strokeStyle = "#cbd5e1";
      ctx.lineWidth = 1;
      ctx.stroke();
      if (n.isHub || n.isSpoke || n.elem !== "C") {
        ctx.fillStyle = "#f8fafc";
        ctx.font = "bold 9.5px monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(n.elem, n.sx, n.sy);
      }
    });
  }

  function drawScatter() {
    const canvas = $("scatter-canvas");
    if (!canvas) return;
    const rect = canvas.parentElement.getBoundingClientRect();
    if (!rect.width) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.floor(rect.width * dpr);
    canvas.height = Math.floor(rect.height * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const w = rect.width, h = rect.height;
    const pal = paletteColors();
    state.scatterHits = [];
    ctx.clearRect(0, 0, w, h);

    if (!state.lastResult?.scatter_points) return;
    const splitX = Math.floor(w * 0.54);
    const pad = 32;
    const plotW = splitX - pad * 1.4;
    const plotH = h - pad * 2.1;
    const pts = state.lastResult.scatter_points;
    const maxVal = Math.max(3, ...pts.map((p) => Math.max(p.ctrl, p.pred)));

    ctx.strokeStyle = "rgba(148, 163, 184, 0.3)";
    ctx.strokeRect(pad, pad, plotW, plotH);
    ctx.beginPath();
    ctx.moveTo(pad, pad + plotH);
    ctx.lineTo(pad + plotW, pad);
    ctx.setLineDash([4, 4]);
    ctx.stroke();
    ctx.setLineDash([]);

    const allMap = Object.fromEntries((state.lastResult.all_genes || []).map((g) => [g.sym, g]));
    pts.forEach((p) => {
      const px = pad + (p.ctrl / maxVal) * plotW;
      const py = pad + plotH - (p.pred / maxVal) * plotH;
      if (!p.shifted) {
        ctx.beginPath();
        ctx.arc(px, py, 2, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(148, 163, 184, 0.25)";
        ctx.fill();
      } else {
        const isUp = p.pred >= p.ctrl;
        ctx.fillStyle = isUp ? pal.upRgba : pal.downRgba;
        ctx.beginPath();
        if (isUp) {
          ctx.moveTo(px, py - 4.5);
          ctx.lineTo(px + 4, py + 3);
          ctx.lineTo(px - 4, py + 3);
        } else {
          ctx.moveTo(px, py + 4.5);
          ctx.lineTo(px + 4, py - 3);
          ctx.lineTo(px - 4, py - 3);
        }
        ctx.closePath();
        ctx.fill();
        if (allMap[p.gene]) state.scatterHits.push({ x: px, y: py, r: 9, geneObj: allMap[p.gene] });
      }
    });

    const g = state.selectedGene || state.lastResult.top_up?.[0] || state.lastResult.top_down?.[0];
    if (!g) return;
    const rx = splitX + 14;
    const rw = w - rx - 14;
    ctx.fillStyle = "#e2e8f0";
    ctx.font = "bold 11.5px monospace";
    ctx.textAlign = "left";
    ctx.fillText(`Decomp: ${formatGeneDisplay(g)}`, rx, pad + 6);
    const bars = [
      ["Control", g.ctrl_expr, "#64748b"],
      ["Mean Shift", g.mean_shift, "#6894f6"],
      ["Baseline", g.base_expr, "#818cf8"],
      ["Residual", g.residual, g.residual >= 0 ? pal.up : pal.down],
      ["Predicted", g.pred_expr, "#fbbf24"],
    ];
    const scaleMax = Math.max(1, ...bars.map((b) => Math.abs(b[1])));
    bars.forEach(([lbl, val, col], idx) => {
      const y = pad + 26 + idx * 34;
      ctx.fillStyle = "#94a3b8";
      ctx.font = "10px sans-serif";
      ctx.fillText(`${lbl}: ${val >= 0 ? "+" : ""}${val.toFixed(3)}`, rx, y);
      const bw = Math.max(4, (Math.abs(val) / scaleMax) * (rw - 10));
      ctx.fillStyle = col;
      ctx.fillRect(rx, y + 5, bw, 9);
    });
  }

  function buildPredictPayload(overrideConc = null, overrideCellIdx = null) {
    const seedRaw = $("seed-input").value.trim();
    const itemsCopy = JSON.parse(JSON.stringify(state.items));
    if (overrideConc !== null && itemsCopy[0]?.kind === "drug") {
      itemsCopy[0].concentration_um = overrideConc;
    }
    const overridesObj = Object.keys(state.baselineOverrides).length ? { ...state.baselineOverrides } : null;
    return {
      dataset: state.dataset,
      cell_idx: overrideCellIdx !== null ? overrideCellIdx : state.cellIdx,
      items: itemsCopy,
      max_new_tokens: state.maxNewTokens,
      temperature: state.persona === "researcher" ? state.temperature : 0.0,
      top_p: state.persona === "researcher" ? parseFloat($("top-p-input").value) || 1.0 : 1.0,
      top_k: state.persona === "researcher" ? parseInt($("top-k-input").value, 10) || 50 : 50,
      repetition_penalty: state.persona === "researcher" ? parseFloat($("rep-pen-input").value) || 1.0 : 1.0,
      seed: state.persona === "researcher" && seedRaw ? parseInt(seedRaw, 10) : null,
      custom_expression_text: state.cellSource === "custom" ? state.customExprText : null,
      custom_is_raw_counts: state.customRawCounts,
      custom_species: state.species,
      custom_aggregate: state.customAggregate,
      custom_paralog_mode: state.customParalogMode,
      custom_target_sum: state.customTargetSum,
      custom_cluster_value: state.customClusterValue || null,
      baseline_overrides: overridesObj,
      source_top_k: state.sourceTopK,
    };
  }

  async function runSingleStream(payload) {
    const controller = new AbortController();
    state.abortController = controller;
    $("run-btn").classList.add("hidden");
    $("stop-btn").classList.remove("hidden");
    $("stream-status-text").textContent = "Preparing baseline cell and perturbation prompt...";
    $("token-stream-wrap").classList.remove("hidden");
    $("token-stream").textContent = "Waiting for tokens...";
    $("verdict-timing").textContent = "";

    let finalEv = null;
    try {
      const res = await fetch("/api/predict_stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split("\n");
        buf = lines.pop() || "";

        for (const ln of lines) {
          if (!ln.trim()) continue;
          const ev = JSON.parse(ln);
          if (ev.type === "heartbeat" || ev.type === "started") {
            $("stream-status-text").textContent = ev.message || "Running...";
            if (ev.input_viz) {
              state.vizData = ev.input_viz;
              if (state.viewTab === "structure") drawStructure();
            }
          } else if (ev.type === "partial") {
            $("stream-status-text").textContent = `Streaming predicted genes: ${ev.gene_count} emitted (${ev.elapsed_s}s)...`;
            $("metric-speed").textContent = `${ev.tok_per_s} tok/s`;
            $("token-stream").textContent = (ev.recent_tokens || []).join(" ");
            if (ev.state) renderResults(ev.state, false);
          } else if (ev.type === "complete") {
            $("stream-status-text").textContent = `Complete in ${ev.elapsed_s}s (${ev.generated_tokens} tokens · peak VRAM ${ev.peak_vram_gb} GiB · ${ev.load_mode})`;
            $("verdict-timing").textContent = `Prefill ${ev.prefill_s}s · Decode ${ev.decode_tok_per_s} t/s`;
            $("metric-speed").textContent = `${ev.decode_tok_per_s} tok/s`;
            $("token-stream").textContent = ev.raw_text || "(empty)";
            state.lastPrompt = ev.prompt || "";
            state.lastRawOutput = ev.raw_text || "";
            if (ev.state) renderResults(ev.state, false);
            finalEv = ev;
          } else if (ev.type === "error") {
            throw new Error(ev.message || "Inference error");
          }
        }
      }
      refreshStatus();
      return finalEv;
    } catch (err) {
      if (err.name === "AbortError") {
        $("stream-status-text").textContent = "Prediction stopped by user.";
      } else {
        $("stream-status-text").textContent = `Error: ${err.message}`;
        showToast(err.message, true);
      }
      return null;
    } finally {
      state.abortController = null;
      $("run-btn").classList.remove("hidden");
      $("stop-btn").classList.add("hidden");
    }
  }

  async function runDoseSweep() {
    if (state.abortController) return;
    const doses = [0.05, 0.1, 0.5, 1.0, 5.0];
    const unit = state.items[0]?.unit || "uM";
    setViewTab("compare");
    $("sweep-results-box").classList.remove("hidden");
    $("sweep-results-title").textContent = "Dose-Response Sweep Summary";
    $("sweep-results-body").textContent = "Starting 5-dose sweep...";
    const rows = [];
    for (const d of doses) {
      const ev = await runSingleStream(buildPredictPayload(d));
      if (!ev?.state) break;
      const topUp = (ev.state.top_up || []).slice(0, 3).map((g) => g.sym).join(", ");
      const topDn = (ev.state.top_down || []).slice(0, 3).map((g) => g.sym).join(", ");
      rows.push(`<div><strong>${d} ${unit}:</strong> ${ev.state.count_up}↑ / ${ev.state.count_down}↓ · ${topUp} | ${topDn}</div>`);
      $("sweep-results-body").innerHTML = rows.join("");
    }
  }

  async function runMultiCellPopulation() {
    if (state.abortController) return;
    const cells = [0, 1, 2, 3, 4];
    setViewTab("compare");
    $("sweep-results-box").classList.remove("hidden");
    $("sweep-results-title").textContent = "Multi-Cell Population Summary (Cells #0–#4)";
    $("sweep-results-body").textContent = "Running perturbation across 5 sample control cells...";
    const rows = [];
    for (const cIdx of cells) {
      const ev = await runSingleStream(buildPredictPayload(null, cIdx));
      if (!ev?.state) break;
      const topUp = (ev.state.top_up || []).slice(0, 3).map((g) => g.sym).join(", ");
      const topDn = (ev.state.top_down || []).slice(0, 3).map((g) => g.sym).join(", ");
      rows.push(`<div><strong>Cell #${cIdx}:</strong> ${ev.state.count_up}↑ / ${ev.state.count_down}↓ · ${topUp} | ${topDn}</div>`);
      $("sweep-results-body").innerHTML = rows.join("");
    }
  }

  function renderComparison() {
    if (!state.pinnedResultA || !state.lastResult) return;
    const aMap = Object.fromEntries((state.pinnedResultA.all_genes || []).map((g) => [g.gene, g]));
    const bMap = Object.fromEntries((state.lastResult.all_genes || []).map((g) => [g.gene, g]));
    const union = Array.from(new Set([...Object.keys(aMap), ...Object.keys(bMap)]));
    const inter = union.filter((g) => aMap[g] && bMap[g]).length;
    const jaccard = union.length ? inter / union.length : 0;
    const rows = union
      .map((g) => {
        const la = aMap[g]?.lfc ?? 0;
        const lb = bMap[g]?.lfc ?? 0;
        return { gene: g, la, lb, diff: lb - la };
      })
      .sort((x, y) => Math.abs(y.diff) - Math.abs(x.diff));

    $("compare-metrics").textContent = `Jaccard overlap: ${(jaccard * 100).toFixed(1)}% (${inter}/${union.length})`;
    const tbody = $("compare-table-body");
    tbody.innerHTML = "";
    rows.slice(0, 200).forEach((r) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${r.gene}</td>
        <td class="num-col ${r.la >= 0 ? "up" : "down"}">${r.la >= 0 ? "+" : ""}${r.la.toFixed(3)}</td>
        <td class="num-col ${r.lb >= 0 ? "up" : "down"}">${r.lb >= 0 ? "+" : ""}${r.lb.toFixed(3)}</td>
        <td class="num-col">${r.diff >= 0 ? "+" : ""}${r.diff.toFixed(3)}</td>
      `;
      tbody.appendChild(tr);
    });
  }

  async function validateCustomCell() {
    try {
      const res = await apiJson("/api/parse_custom_cell", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset: state.dataset,
          custom_expression_text: state.customExprText,
          custom_is_raw_counts: state.customRawCounts,
          custom_species: state.species,
          custom_aggregate: state.customAggregate,
          custom_paralog_mode: state.customParalogMode,
          custom_target_sum: state.customTargetSum,
          custom_cluster_value: state.customClusterValue || null,
        }),
      });

      const clusters = res.available_clusters || [];
      state.availableClusters = clusters;
      const clusterRow = $("cluster-filter-row");
      const clusterSel = $("custom-cluster-select");
      clusterRow.classList.toggle("hidden", clusters.length === 0);
      if (clusters.length) {
        const prev = state.customClusterValue;
        clusterSel.innerHTML = `<option value="">All cells combined (${res.cells_aggregated} cells)</option>`;
        clusters.forEach((c) => {
          const o = document.createElement("option");
          o.value = c;
          o.textContent = c;
          clusterSel.appendChild(o);
        });
        clusterSel.value = clusters.includes(prev) ? prev : "";
        state.customClusterValue = clusterSel.value;
      }

      const o = res.ortholog_report;
      const orthoNote =
        o?.species === "mouse"
          ? ` · Orthologs 1:1=${o.mapped_1to1}, paralogs=${o.paralog_count || 0} (${state.customParalogMode})`
          : "";
      const cellNote = res.cells_aggregated > 1 ? ` · Pseudobulked ${res.cells_aggregated} cells` : "";
      $("custom-cell-status").textContent = `Matched ${res.matched_genes.toLocaleString()} genes (${res.expressed_genes.toLocaleString()} expressed${res.preprocessed_log1p ? ", log1p" : ""})${cellNote}${orthoNote}.`;
    } catch (err) {
      $("custom-cell-status").textContent = `Error: ${err.message}`;
    }
  }

  async function refreshStatus() {
    try {
      const st = await apiJson("/api/model_status");
      const dot = $("status-dot");
      dot.classList.remove("ready", "error");
      if (st.state === "ready") dot.classList.add("ready");
      if (st.state === "error") dot.classList.add("error");

      if (st.device_map_summary) {
        const dm = st.device_map_summary;
        $("device-map-readout").textContent = `GPU modules: ${dm.gpu_modules} · CPU modules: ${dm.cpu_modules} · embed_tokens_per_layer → ${dm.embed_tokens_per_layer} · VRAM: ${st.vram_allocated_gb} GiB`;
      }

      if (st.backend === "remote") {
        $("backend-label").textContent = st.state === "ready" ? "Remote Ready" : "Remote GPU";
        $("backend-modal-info").textContent = `Connected to ${st.remote_url} · GPU: ${st.gpu_name || "?"} (${st.load_mode || "bf16"})`;
      } else {
        $("backend-label").textContent =
          st.state === "ready"
            ? `Model Ready (${st.vram_allocated_gb} GiB)`
            : st.state === "loading"
            ? "Loading Model..."
            : "Load Model";
        $("backend-modal-info").textContent = `Device: ${st.gpu_name} (${st.gpu_vram_gb} GiB) · Mode: ${st.load_mode} · State: ${st.state} · VRAM: ${st.vram_allocated_gb} GiB`;
      }
    } catch (_) {
      $("backend-label").textContent = "Server Offline";
    }
  }

  /* Dynamic Stage 2 Trainer Pairs */
  function renderTrainPairs() {
    const container = $("train-pairs-container");
    container.innerHTML = "";
    state.trainPairs.forEach((pair, idx) => {
      const card = document.createElement("div");
      card.className = "train-pair-card";
      const header = document.createElement("div");
      header.className = "row-between";
      const lbl = document.createElement("span");
      lbl.className = "well-meta";
      lbl.innerHTML = `<strong>Pair #${idx + 1}</strong> (Control ↔ Perturbed)`;
      header.appendChild(lbl);
      if (state.trainPairs.length > 2) {
        const rm = document.createElement("button");
        rm.type = "button";
        rm.className = "link-btn";
        rm.textContent = "Remove";
        rm.addEventListener("click", () => {
          state.trainPairs.splice(idx, 1);
          renderTrainPairs();
        });
        header.appendChild(rm);
      }

      const grid = document.createElement("div");
      grid.className = "grid-2";

      ["ctrl", "pert"].forEach((side) => {
        const col = document.createElement("div");
        const fileIn = document.createElement("input");
        fileIn.type = "file";
        fileIn.accept = ".csv,.tsv,.txt,.json";
        fileIn.className = "file-input";
        fileIn.setAttribute("aria-label", `Pair ${idx + 1} ${side === "ctrl" ? "control" : "perturbed"} file`);

        const ta = document.createElement("textarea");
        ta.className = "textarea";
        ta.rows = 2;
        ta.placeholder = side === "ctrl" ? `Pair ${idx + 1} Control CSV` : `Pair ${idx + 1} Perturbed CSV`;
        ta.value = pair[side];
        ta.addEventListener("input", () => (pair[side] = ta.value));
        fileIn.addEventListener("change", async (e) => {
          const f = e.target.files?.[0];
          if (!f) return;
          const txt = await f.text();
          pair[side] = txt;
          ta.value = txt;
        });
        col.append(fileIn, ta);
        grid.appendChild(col);
      });

      card.append(header, grid);
      container.appendChild(card);
    });
  }

  /* Optional ? Guide Sidearm Drawer */
  function toggleGuide(open) {
    state.guideOpen = open !== undefined ? open : !state.guideOpen;
    $("guide-drawer").classList.toggle("hidden", !state.guideOpen);
    $("guide-toggle-btn").setAttribute("aria-expanded", String(state.guideOpen));
    document.body.setAttribute("data-guide", state.guideOpen ? "open" : "closed");
    if (state.guideOpen) renderGuideContent();
  }

  function renderGuideContent() {
    const m = PERSONA_META[state.persona] || PERSONA_META.explorer;
    $("guide-persona-tag").textContent = m.guideTag;
    $("guide-persona-copy").innerHTML = `<ul>${m.guideBullets.map((b) => `<li>${b}</li>`).join("")}</ul>`;

    const recipes = {
      explorer: [
        {
          title: "Cancer Drug Response (Panobinostat)",
          sub: "Watch how an HDAC inhibitor shuts down oncogenes in A549 cells.",
          run: () => applyPresetByKind("drug"),
        },
        {
          title: "Try a Mouse (MGI) Immune Cell",
          sub: "Load a mouse control profile automatically mapped to human orthologs.",
          run: () => $("load-mouse-sample-btn").click(),
        },
      ],
      biologist: [
        {
          title: "Mouse Trp53 KO + Panobinostat",
          sub: "Switches to Mouse (MGI→HGNC), adds baseline TP53=0.0 override, and loads mouse sample.",
          run: async () => {
            await $("load-mouse-sample-btn").click();
            state.baselineOverrides = { TP53: 0.0 };
            renderBaselineOverrides();
            $("baseline-ed-panel").classList.remove("hidden");
            showToast("Recipe ready: Mouse baseline with TP53=0.0 knockout background");
          },
        },
        {
          title: "Cytokine IFNG Response on PBMC",
          sub: "Switch to Parse PBMC assay with IFNG cytokine stimulation.",
          run: () => {
            state.dataset = "parse";
            $("dataset-select").value = "parse";
            state.items = [{ kind: "cytokine", gene: state.species === "mouse" ? "Ifng" : "IFNG", custom_kg_text: "" }];
            updateCompatibilityBanner();
            renderPerturbationList();
            refreshCellSummary();
            refreshVizFromPrimary();
            showToast("Recipe ready: Parse PBMC + IFNG cytokine");
          },
        },
        {
          title: "5-Point Dose-Response Sweep",
          sub: "Jump to Dose Sweep across 0.05 to 5.0 uM (requires model run).",
          run: () => {
            if (state.items[0]?.kind !== "drug") switchPertKind(0, "drug");
            showToast("Ready — click Dose Sweep in Card 2 to start the 5-dose run");
          },
        },
      ],
      researcher: [
        {
          title: "Apply Model Card Preset (T=0.7, 8192 toks)",
          sub: "Match CellGemma E4B reference sampling parameters.",
          run: () => $("paper-preset-btn").click(),
        },
        {
          title: "Verify 282K Single-Token Genes",
          sub: "Jump to Researcher Lab and run Tokenizer Diagnostics (instant).",
          run: () => {
            setViewTab("lab");
            $("run-tok-inspect-btn").click();
          },
        },
        {
          title: "Export Reproducible Python Script",
          sub: "Generate standalone Hugging Face + Stage 2 inference code.",
          run: () => $("export-py-btn").click(),
        },
      ],
    }[state.persona] || [];

    const rList = $("guide-recipes-list");
    rList.innerHTML = "";
    recipes.forEach((rec) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "guide-recipe-btn";
      btn.innerHTML = `<strong>${rec.title}</strong><span class="guide-recipe-sub">${rec.sub}</span>`;
      btn.addEventListener("click", rec.run);
      rList.appendChild(btn);
    });
  }

  function explainCurrentResult() {
    const out = $("guide-explain-out");
    const r = state.lastResult;
    if (!r) {
      out.textContent = "No prediction or preview is loaded yet. Click Simulate Cell or pick an Example above.";
      return;
    }

    const p0 = state.items[0];
    const pertDesc = state.isPreviewResult
      ? "Panobinostat (0.5 uM)"
      : p0?.kind === "drug"
      ? `${p0.drug_name} (${p0.concentration_um} ${p0.unit || "uM"})`
      : p0?.kind === "crispr" || p0?.kind === "cytokine"
      ? `${p0.gene} (${p0.kind})`
      : p0?.treatment || state.dataset;

    const topUp = (r.top_up || []).slice(0, 3).map((g) => `${formatGeneDisplay(g)} (+${g.lfc.toFixed(2)})`).join(", ");
    const topDn = (r.top_down || []).slice(0, 3).map((g) => `${formatGeneDisplay(g)} (${g.lfc.toFixed(2)})`).join(", ");
    const topPw = (r.pathways || []).slice(0, 2).map((pw) => `${pw.name} (+${pw.up}/-${pw.down})`).join(", ");
    const ovKeys = Object.keys(state.baselineOverrides);

    const lines = [
      `<div><strong>Source:</strong> ${state.isPreviewResult ? "Bundled Example Preview" : "Live CellGemma E4B Run"} for <em>${pertDesc}</em> on decoder <code>${state.dataset}</code>.</div>`,
      `<div><strong>Response Breadth:</strong> ${r.count_up} upregulated and ${r.count_down} downregulated genes reconstructed.</div>`,
    ];
    if (topUp) lines.push(`<div><strong>Top Induced:</strong> ${topUp}.</div>`);
    if (topDn) lines.push(`<div><strong>Top Repressed:</strong> ${topDn}.</div>`);
    if (topPw) lines.push(`<div><strong>Leading Pathways:</strong> ${topPw}.</div>`);
    if (state.persona === "researcher" && r.top_up?.[0]) {
      const g0 = r.top_up[0];
      lines.push(
        `<div><strong>Stage 1 + 2 Split (${g0.gene}):</strong> Ctrl=${g0.ctrl_expr.toFixed(2)}, MeanShift=${g0.mean_shift.toFixed(2)}, Stage-1 Residual=+${g0.residual.toFixed(2)} → Pred=${g0.pred_expr.toFixed(2)}.</div>`
      );
    }
    if (ovKeys.length) {
      lines.push(`<div><strong>Baseline Overrides Active:</strong> ${ovKeys.map((k) => `${k}=${state.baselineOverrides[k]}`).join(", ")}.</div>`);
    }
    if (state.species === "mouse") {
      lines.push(`<div><strong>Mouse Ortholog Caveat:</strong> Mouse genes were projected via MGI→HGNC (${state.customParalogMode}) into a human Stage 2 decoder.</div>`);
    }
    if (!state.isPreviewResult && state.maxNewTokens < 2048) {
      lines.push(`<div><strong>Token Budget Note:</strong> Run capped at ${state.maxNewTokens} tokens; unemitted tail genes stay at the Mean-Shift baseline.</div>`);
    }
    out.innerHTML = lines.join("");
  }

  function applyPresetByKind(kind) {
    const match = state.presets.find((p) => p.items?.[0]?.kind === kind) || state.presets[0];
    if (match) applyPreset(match, null);
  }

  function openModal(id) {
    state.lastFocusEl = document.activeElement;
    $(id).classList.remove("hidden");
    $(id).querySelector("button, input, select")?.focus();
  }

  function closeModals() {
    let closedModal = false;
    ["prompt-modal", "backend-modal"].forEach((id) => {
      if (!$(id).classList.contains("hidden")) {
        $(id).classList.add("hidden");
        closedModal = true;
      }
    });
    if (closedModal) {
      state.lastFocusEl?.focus?.();
      return true;
    }
    return false;
  }

  function downloadFile(filename, content, mime) {
    const blob = new Blob([content], { type: mime });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    a.click();
    URL.revokeObjectURL(a.href);
  }

  function bindFileToTextarea(fileId, taId, onAfter = null) {
    $(fileId).addEventListener("change", async (e) => {
      const f = e.target.files?.[0];
      if (!f) return;
      const txt = await f.text();
      $(taId).value = txt;
      if (onAfter) await onAfter(txt);
    });
  }

  function wireEvents() {
    document.querySelectorAll(".persona-btn").forEach((b) =>
      b.addEventListener("click", () => setPersona(b.dataset.persona))
    );
    $("cb-toggle-btn").addEventListener("click", () => setColorblindMode(!state.cbSafe));
    $("guide-toggle-btn").addEventListener("click", () => toggleGuide());
    $("close-guide-btn").addEventListener("click", () => toggleGuide(false));
    $("explain-result-btn").addEventListener("click", explainCurrentResult);

    document.querySelectorAll("#view-tab-switch .seg-btn").forEach((b) =>
      b.addEventListener("click", () => setViewTab(b.dataset.vtab))
    );

    document.querySelectorAll("#dir-pill-switch .seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        state.dirFilter = b.dataset.dir;
        document.querySelectorAll("#dir-pill-switch .seg-btn").forEach((x) => {
          const active = x === b;
          x.classList.toggle("active", active);
          x.setAttribute("aria-pressed", String(active));
        });
        renderGeneTable();
      });
    });

    $("dataset-select").addEventListener("change", () => {
      state.dataset = $("dataset-select").value;
      updateCompatibilityBanner();
      refreshCellSummary();
      if (state.cellSource === "custom" && state.customExprText.trim()) validateCustomCell();
    });
    $("source-topk-select").addEventListener("change", () => {
      state.sourceTopK = parseInt($("source-topk-select").value, 10) || 1000;
      refreshCellSummary();
    });
    $("max-tokens-select").addEventListener("change", () => {
      state.maxNewTokens = parseInt($("max-tokens-select").value, 10) || 180;
    });

    $("adv-toggle-btn").addEventListener("click", () => {
      const currentlyHidden = $("adv-drawer").classList.contains("hidden");
      setAdvDrawerOpen(currentlyHidden);
    });
    $("temp-slider").addEventListener("input", () => {
      state.temperature = parseFloat($("temp-slider").value);
      $("temp-val").textContent = state.temperature <= 0.01 ? "0.0" : state.temperature.toFixed(1);
    });

    $("paper-preset-btn").addEventListener("click", () => {
      state.temperature = 0.7;
      $("temp-slider").value = "0.7";
      $("temp-val").textContent = "0.7";
      state.sourceTopK = 1000;
      $("source-topk-select").value = "1000";
      state.maxNewTokens = 8192;
      $("max-tokens-select").value = "8192";
      $("top-p-input").value = "1.0";
      $("top-k-input").value = "50";
      $("rep-pen-input").value = "1.0";
      refreshCellSummary();
      showToast("Applied Model Card preset: Temp 0.7, 1000 source genes, 8192 max tokens");
    });

    document.querySelectorAll("#cell-source-toggle .seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        state.cellSource = b.dataset.source;
        updateCellSourceToggle();
      });
    });
    $("cell-prev-btn").addEventListener("click", () => {
      state.cellIdx = Math.max(0, state.cellIdx - 1);
      $("cell-idx-slider").value = String(state.cellIdx);
      refreshCellSummary();
    });
    $("cell-next-btn").addEventListener("click", () => {
      state.cellIdx = Math.min(99, state.cellIdx + 1);
      $("cell-idx-slider").value = String(state.cellIdx);
      refreshCellSummary();
    });
    $("cell-idx-slider").addEventListener("change", () => {
      state.cellIdx = parseInt($("cell-idx-slider").value, 10);
      refreshCellSummary();
    });

    $("species-toggle-btn").addEventListener("click", () => {
      state.species = state.species === "human" ? "mouse" : "human";
      updateSpeciesUI();
      renderPerturbationList();
      renderGeneTable();
      if (state.cellSource === "custom" && state.customExprText.trim()) validateCustomCell();
    });

    bindFileToTextarea("custom-cell-file", "custom-cell-text", async (txt) => {
      state.cellSource = "custom";
      state.customExprText = txt;
      updateCellSourceToggle();
      await validateCustomCell();
    });
    $("load-mouse-sample-btn").addEventListener("click", async () => {
      try {
        state.species = "mouse";
        state.cellSource = "custom";
        updateSpeciesUI();
        updateCellSourceToggle();
        renderPerturbationList();
        const res = await apiJson(`/api/sample_mouse_cell?dataset=${encodeURIComponent(state.dataset)}`);
        $("custom-cell-text").value = res.csv_text;
        state.customExprText = res.csv_text;
        $("custom-raw-counts").checked = false;
        state.customRawCounts = false;
        await validateCustomCell();
        showToast("Loaded sample Mouse (MGI) control cell");
      } catch (e) {
        showToast(e.message, true);
      }
    });
    $("custom-cell-text").addEventListener("change", async () => {
      state.customExprText = $("custom-cell-text").value;
      await validateCustomCell();
    });
    $("custom-raw-counts").addEventListener("change", async () => {
      state.customRawCounts = $("custom-raw-counts").checked;
      if (state.customExprText.trim()) await validateCustomCell();
    });
    $("custom-agg-select").addEventListener("change", async () => {
      state.customAggregate = $("custom-agg-select").value;
      if (state.customExprText.trim()) await validateCustomCell();
    });
    $("custom-target-sum").addEventListener("change", async () => {
      state.customTargetSum = parseFloat($("custom-target-sum").value) || 10000;
      if (state.customExprText.trim()) await validateCustomCell();
    });
    $("custom-cluster-select").addEventListener("change", async () => {
      state.customClusterValue = $("custom-cluster-select").value;
      if (state.customExprText.trim()) await validateCustomCell();
    });
    $("paralog-mode-select").addEventListener("change", async () => {
      state.customParalogMode = $("paralog-mode-select").value;
      if (state.customExprText.trim()) await validateCustomCell();
    });

    // Baseline Gene Editor
    $("toggle-baseline-ed-btn").addEventListener("click", () => {
      $("baseline-ed-panel").classList.toggle("hidden");
    });
    $("add-override-btn").addEventListener("click", async () => {
      let g = $("override-gene-in").value.trim();
      const val = parseFloat($("override-val-in").value);
      if (!g || Number.isNaN(val)) return;
      if (state.species === "mouse") {
        try {
          const tr = await apiJson(`/api/genes/translate?gene=${encodeURIComponent(g)}`);
          if (tr.human_symbol) g = tr.human_symbol;
        } catch (_) {}
      }
      g = g.toUpperCase();
      state.baselineOverrides[g] = val;
      $("override-gene-in").value = "";
      renderBaselineOverrides();
      showToast(`Baseline override set: ${g} = ${val}`);
    });
    $("clear-overrides-btn").addEventListener("click", () => {
      state.baselineOverrides = {};
      renderBaselineOverrides();
    });

    $("add-pert-btn").addEventListener("click", () => {
      state.items.push({ kind: "crispr", gene: state.species === "mouse" ? "Trp53" : "TP53", custom_kg_text: "" });
      updateCompatibilityBanner();
      renderPerturbationList();
    });
    $("dose-sweep-btn").addEventListener("click", runDoseSweep);
    $("multicell-run-btn").addEventListener("click", runMultiCellPopulation);

    $("run-btn").addEventListener("click", () => runSingleStream(buildPredictPayload()));
    $("stop-btn").addEventListener("click", () => state.abortController?.abort());

    $("gene-filter-input").addEventListener("input", renderGeneTable);
    $("loc-filter").addEventListener("change", renderGeneTable);

    $("pin-a-btn").addEventListener("click", () => {
      if (!state.lastResult) return;
      state.pinnedResultA = JSON.parse(JSON.stringify(state.lastResult));
      $("compare-summary").textContent = `Pinned Condition A (${state.lastResult.count_up}↑/${state.lastResult.count_down}↓). Run a second condition to compare.`;
      $("run-compare-btn").disabled = false;
      setViewTab("compare");
    });
    $("run-compare-btn").addEventListener("click", renderComparison);

    $("run-tok-inspect-btn").addEventListener("click", async () => {
      $("tok-inspect-out").textContent = "Tokenizing prompt...";
      try {
        const res = await apiJson("/api/tokenize_inspect", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(buildPredictPayload()),
        });
        $("tok-inspect-out").textContent = JSON.stringify(res, null, 2);
      } catch (err) {
        $("tok-inspect-out").textContent = `Error: ${err.message}`;
      }
    });

    bindFileToTextarea("gt-file-input", "gt-expr-text");
    $("score-gt-btn").addEventListener("click", async () => {
      const gt = $("gt-expr-text").value.trim();
      if (!gt || !state.lastResult) {
        $("gt-score-out").textContent = "Run a prediction first and upload/paste ground-truth CSV/JSON.";
        return;
      }
      try {
        const res = await apiJson("/api/score_ground_truth", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            dataset: state.dataset,
            cell_idx: state.cellIdx,
            custom_expression_text: state.cellSource === "custom" ? state.customExprText : null,
            custom_is_raw_counts: state.customRawCounts,
            custom_species: state.species,
            custom_aggregate: state.customAggregate,
            custom_paralog_mode: state.customParalogMode,
            custom_target_sum: state.customTargetSum,
            custom_cluster_value: state.customClusterValue || null,
            baseline_overrides: Object.keys(state.baselineOverrides).length ? state.baselineOverrides : null,
            ground_truth_text: gt,
            gt_is_raw_counts: state.customRawCounts,
            pred_entries: state.lastResult.all_genes || [],
          }),
        });
        $("gt-score-out").innerHTML =
          `<strong>Pearson Δ:</strong> CellGemma <code>${res.pearson_delta_cellgemma}</code> vs Mean-Shift <code>${res.pearson_delta_mean_shift}</code> · ` +
          `<strong>Top-20 DEG r:</strong> <code>${res.top20_pearson_delta_cellgemma}</code> (MS: ${res.top20_pearson_delta_mean_shift}) · ` +
          `<strong>Top-50 r:</strong> <code>${res.top50_pearson_delta_cellgemma}</code><br/>` +
          `<strong>Top-20 Sign Match:</strong> <code>${res.sign_accuracy_top20_pct}%</code> · ` +
          `<strong>Jaccard@20:</strong> <code>${res.jaccard_top20}</code> · ` +
          `<strong>RMSE LFC:</strong> <code>${res.rmse_lfc_cellgemma}</code> (${res.matched_gt_genes} genes)`;
      } catch (err) {
        $("gt-score-out").textContent = `Error: ${err.message}`;
      }
    });

    $("run-batch-eval-btn").addEventListener("click", async () => {
      const cells = $("batch-cells-in")
        .value.split(",")
        .map((s) => parseInt(s.trim(), 10))
        .filter((n) => !Number.isNaN(n) && n >= 0 && n <= 99);
      const seeds = $("batch-seeds-in")
        .value.split(",")
        .map((s) => parseInt(s.trim(), 10))
        .filter((n) => !Number.isNaN(n));
      if (!cells.length || !seeds.length) {
        $("batch-eval-out").textContent = "Enter valid comma-separated cell indices (0-99) and integer seeds.";
        return;
      }
      $("batch-eval-out").textContent = `Running ${cells.length * seeds.length} batch evaluations (this uses the LLM)...`;
      try {
        const p = buildPredictPayload();
        const res = await apiJson("/api/batch_evaluate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            dataset: p.dataset,
            items: p.items,
            cell_indices: cells,
            seeds,
            max_new_tokens: p.max_new_tokens,
            temperature: p.temperature || 0.7,
            top_p: p.top_p,
            top_k: p.top_k,
            repetition_penalty: p.repetition_penalty,
            source_top_k: p.source_top_k,
            custom_species: p.custom_species,
            baseline_overrides: p.baseline_overrides,
          }),
        });
        $("batch-eval-out").textContent = JSON.stringify(res, null, 2);
      } catch (err) {
        $("batch-eval-out").textContent = `Error: ${err.message}`;
      }
    });

    $("add-train-pair-btn").addEventListener("click", () => {
      state.trainPairs.push({ ctrl: "", pert: "" });
      renderTrainPairs();
    });
    $("dl-decoder-template-btn").addEventListener("click", () => {
      downloadFile(
        "decoder_training_template.csv",
        "gene,expression\nACTB,5.20\nGAPDH,5.05\nMYC,3.10\nTP53,2.40\n",
        "text/csv"
      );
    });
    $("train-dec-btn").addEventListener("click", async () => {
      $("train-dec-status").textContent = "Training Stage 2 MLP...";
      try {
        const pairsPayload = state.trainPairs
          .filter((p) => p.ctrl.trim() && p.pert.trim())
          .map((p) => ({ control_text: p.ctrl, perturbed_text: p.pert }));
        const res = await apiJson("/api/train_decoder", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            name: $("train-dec-id").value,
            label: $("train-dec-label").value,
            species: state.species,
            is_raw_counts: state.customRawCounts,
            pairs: pairsPayload,
          }),
        });
        state.datasets = res.datasets;
        populateDatasets();
        $("dataset-select").value = res.id;
        state.dataset = res.id;
        $("train-dec-status").textContent = `Registered '${res.id}' (${res.genes} genes, MSE=${res.final_mse}).`;
        showToast(`Registered custom assay '${res.id}'`);
      } catch (err) {
        $("train-dec-status").textContent = `Error: ${err.message}`;
      }
    });

    $("raw-ex-annot").addEventListener("click", () => {
      $("raw-prompt-in").value = "Predict the cell type from the top expressed genes: CD3D CD3E IL7R CCR7 LTB MAL TRAC B2M";
    });
    $("raw-ex-pert").addEventListener("click", () => {
      $("raw-prompt-in").value =
        "Examine how the single-cell sample, captured in 'Source:', responds transcriptionally to the perturbation under the stated experimental conditions.";
    });
    $("run-raw-btn").addEventListener("click", async () => {
      $("raw-prompt-out").textContent = "Generating on backbone...";
      try {
        const seedRaw = $("seed-input").value.trim();
        const res = await apiJson("/api/raw_generate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            prompt: $("raw-prompt-in").value,
            max_new_tokens: Math.min(512, state.maxNewTokens),
            temperature: state.temperature,
            top_p: parseFloat($("top-p-input").value) || 1.0,
            seed: seedRaw ? parseInt(seedRaw, 10) : null,
          }),
        });
        $("raw-prompt-out").textContent = `[${res.generated_tokens} toks in ${res.elapsed_s}s]\n${res.output}`;
      } catch (err) {
        $("raw-prompt-out").textContent = `Error: ${err.message}`;
      }
    });

    $("preview-prompt-btn").addEventListener("click", async () => {
      try {
        const res = await apiJson("/api/preview_prompt", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(buildPredictPayload()),
        });
        $("prompt-modal-title").textContent = "Stage 1 Prompt & Raw Residual Output";
        $("prompt-modal-subtitle").textContent = "Exact Prompt Sent to CellGemma";
        $("copy-prompt-btn").textContent = "Copy Prompt";
        $("modal-raw-wrap").classList.remove("hidden");
        $("modal-prompt-text").textContent = res.prompt;
        $("modal-raw-output").textContent = state.lastRawOutput || "(run a live prediction to populate Stage 1 output)";
        openModal("prompt-modal");
      } catch (err) {
        showToast(err.message, true);
      }
    });

    $("export-py-btn").addEventListener("click", async () => {
      try {
        const res = await apiJson("/api/export_python", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(buildPredictPayload()),
        });
        $("prompt-modal-title").textContent = "Reproducible Python Inference Script";
        $("prompt-modal-subtitle").textContent = "Standalone Hugging Face + Stage 2 Script";
        $("copy-prompt-btn").textContent = "Copy Code";
        $("modal-raw-wrap").classList.add("hidden");
        $("modal-prompt-text").textContent = res.code;
        openModal("prompt-modal");
      } catch (err) {
        showToast(err.message, true);
      }
    });

    $("close-prompt-modal").addEventListener("click", closeModals);
    $("copy-prompt-btn").addEventListener("click", async () => {
      await navigator.clipboard?.writeText($("modal-prompt-text").textContent || "");
      const prev = $("copy-prompt-btn").textContent;
      $("copy-prompt-btn").textContent = "Copied!";
      setTimeout(() => ($("copy-prompt-btn").textContent = prev), 1500);
    });

    $("backend-pill").addEventListener("click", () => {
      $("backend-mode-select").value = state.backendConfig.mode;
      $("remote-url-input").value = state.backendConfig.remote_url || "";
      $("remote-fields").classList.toggle("hidden", state.backendConfig.mode !== "remote");
      openModal("backend-modal");
      refreshStatus();
    });
    $("close-backend-modal").addEventListener("click", closeModals);
    $("backend-mode-select").addEventListener("change", () => {
      $("remote-fields").classList.toggle("hidden", $("backend-mode-select").value !== "remote");
    });
    $("preload-model-btn").addEventListener("click", async () => {
      await apiJson("/api/preload", { method: "POST" });
      showToast("Preloading CellGemma E4B onto GPU in background (~20s)");
      setTimeout(refreshStatus, 1500);
    });
    $("save-backend-btn").addEventListener("click", async () => {
      try {
        const mode = $("backend-mode-select").value;
        const remote_url = $("remote-url-input").value.trim();
        const remote_api_key = $("remote-key-input").value.trim();
        await apiJson("/api/config/backend", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ mode, remote_url, remote_api_key }),
        });
        state.backendConfig.mode = mode;
        state.backendConfig.remote_url = remote_url;
        await refreshStatus();
        showToast("Backend configuration updated");
      } catch (err) {
        $("backend-modal-info").textContent = `Error: ${err.message}`;
      }
    });

    ["prompt-modal", "backend-modal"].forEach((id) => {
      $(id).addEventListener("click", (e) => {
        if (e.target === $(id)) closeModals();
      });
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        if (!closeModals() && state.guideOpen) {
          toggleGuide(false);
        }
      }
    });

    $("export-csv-btn").addEventListener("click", () => {
      const genes = state.lastResult?.all_genes || [];
      const header = "rank,token,gene,mouse_gene,compartment,pathway,ctrl_expr,mean_shift,base_expr,pred_expr,residual,lfc\n";
      const rows = genes
        .map(
          (g) =>
            `${g.rank},${g.sym},${g.gene},${g.mouse_gene || ""},${g.loc},"${g.pathway}",${g.ctrl_expr},${g.mean_shift},${g.base_expr},${g.pred_expr},${g.residual},${g.lfc}`
        )
        .join("\n");
      downloadFile(`cellgemma_${state.dataset}_predictions.csv`, header + rows, "text/csv");
    });

    $("cellmap-canvas").addEventListener("mousedown", (e) => {
      const rect = $("cellmap-canvas").getBoundingClientRect();
      const hit = state.cellmapHits.find(
        (t) => Math.hypot(e.clientX - rect.left - t.x, e.clientY - rect.top - t.y) <= t.r
      );
      if (hit) selectGene(hit.geneObj);
    });
    $("scatter-canvas").addEventListener("mousedown", (e) => {
      const rect = $("scatter-canvas").getBoundingClientRect();
      const hit = state.scatterHits.find(
        (t) => Math.hypot(e.clientX - rect.left - t.x, e.clientY - rect.top - t.y) <= t.r
      );
      if (hit) selectGene(hit.geneObj);
    });
    $("structure-canvas").addEventListener("mousedown", (e) => {
      state.rot.dragging = true;
      state.rot.lastX = e.clientX;
      state.rot.lastY = e.clientY;
    });
    window.addEventListener("mouseup", () => (state.rot.dragging = false));
    window.addEventListener("mousemove", (e) => {
      if (!state.rot.dragging) return;
      state.rot.yaw += (e.clientX - state.rot.lastX) * 0.01;
      state.rot.pitch += (e.clientY - state.rot.lastY) * 0.01;
      state.rot.lastX = e.clientX;
      state.rot.lastY = e.clientY;
      if (state.viewTab === "structure") drawStructure();
    });
    window.addEventListener("resize", () => {
      if (state.viewTab === "cellmap") drawCellMap();
      if (state.viewTab === "structure") {
        drawStructure();
        drawScatter();
      }
    });
  }

  async function init() {
    initBackgroundMesh();
    renderTrainPairs();
    wireEvents();
    setColorblindMode(state.cbSafe);
    const boot = await apiJson("/api/bootstrap");
    state.datasets = boot.datasets;
    state.presets = boot.presets;
    state.curatedDrugs = boot.curated_drugs || [];
    state.featuredGenes = boot.featured_genes;
    state.backendConfig = boot.backend_config;
    setPersona(state.persona);
    renderPresets();
    renderPerturbationList();
    updateCompatibilityBanner();
    refreshCellSummary();
    refreshVizFromPrimary();
    refreshStatus();

    try {
      const ex = await apiJson("/api/example_preview");
      if (ex?.state) renderResults(ex.state, true);
    } catch (_) {}
  }

  init();
})();
