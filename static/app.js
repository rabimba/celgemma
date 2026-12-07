(() => {
  "use strict";

  const EXPLORER_DATASET_LABELS = {
    tahoe: "Cancer Lung Cells · Drug Screen (Tahoe)",
    sciplex: "Cancer Cell Panel · Drug Screen (SciPlex 3)",
    emeraldbay: "Cancer Cells · Targeted Pharmacology (EmeraldBay)",
    l1000: "Cancer Panel · Bulk Drug Screen (L1000)",
    k562: "Leukemia Cells · Gene Knockdown (K562)",
    hepg2: "Liver Cancer Cells · Gene Knockdown (HepG2)",
    jurkat: "Immune T-Cells · Gene Knockdown (Jurkat)",
    rpe1: "Retinal Cells · Gene Knockdown (RPE1)",
    norman: "Leukemia Cells · Dual Gene Activation (Norman)",
    vcc: "Stem Cells · Gene Knockdown (VCC)",
    parse: "Blood Immune Cells · Cytokines (Parse PBMC)",
    dong: "Blood Immune Subsets · Cytokines (Dong PBMC)",
    tisch: "Patient Tumor Microenvironment · Clinical (TISCH2)",
  };

  const state = {
    persona: localStorage.getItem("cg_persona") || "explorer",
    cbSafe: localStorage.getItem("cg_cb_safe") === "1",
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
    items: [
      {
        kind: "drug",
        drug_name: "Panobinostat",
        smiles: "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
        resolved_drug_name: "Panobinostat",
        concentration_um: 0.5,
      },
    ],
    maxNewTokens: 180,
    temperature: 0.0,
    canvasTab: "cellmap",
    rightTab: "predictions",
    vizData: null,
    canvasHitTargets: [],
    rot: { yaw: 0.5, pitch: 0.25, dragging: false, lastX: 0, lastY: 0 },
    lastResult: null,
    pinnedResultA: null,
    pinnedLabelA: "",
    selectedGene: null,
    lastPrompt: "",
    lastRawOutput: "",
    abortController: null,
    lastFocusEl: null,
    backendConfig: { mode: "local", remote_url: "", has_api_key: false },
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
    return { up: "#34d399", upRgba: "rgba(52, 211, 153, 0.9)", down: "#f87171", downRgba: "rgba(248, 113, 113, 0.9)" };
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

  function setPersona(persona) {
    state.persona = persona;
    localStorage.setItem("cg_persona", persona);
    document.body.setAttribute("data-persona", persona);
    document.querySelectorAll(".persona-btn").forEach((b) => {
      const active = b.dataset.persona === persona;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
    });
    $("dataset-label").textContent = persona === "explorer" ? "Cell Type & Experiment" : "Assay & ExpressionDecoder";
    $("output-length-label").textContent = persona === "explorer" ? "Prediction Detail" : "Output Length (Tokens)";
    populateDatasets();
    updateTableHeaders();
    if (persona === "explorer" && state.canvasTab === "scatter") setCanvasTab("cellmap");
    if (persona === "explorer" && state.rightTab !== "predictions") setRightTab("predictions");
    renderGeneTable();
    drawVizCanvas();
  }

  function setColorblindMode(safe) {
    state.cbSafe = safe;
    localStorage.setItem("cg_cb_safe", safe ? "1" : "0");
    document.body.setAttribute("data-cb", safe ? "safe" : "default");
    const btn = $("cb-toggle-btn");
    btn.setAttribute("aria-pressed", String(safe));
    btn.textContent = safe ? "CB Palette: Blue/Orange" : "CB Palette: Off";
    drawVizCanvas();
  }

  function setCanvasTab(tab) {
    state.canvasTab = tab;
    document.querySelectorAll("#canvas-tab-switch .seg-btn").forEach((b) => {
      const active = b.dataset.ctab === tab;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
    });
    drawVizCanvas();
  }

  function setRightTab(tab) {
    state.rightTab = tab;
    document.querySelectorAll("#right-tab-switch .seg-btn").forEach((b) => {
      const active = b.dataset.rtab === tab;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
    });
    ["predictions", "compare", "lab"].forEach((t) => {
      $(`rtab-${t}`).classList.toggle("hidden", t !== tab);
    });
  }

  function updateTableHeaders() {
    const row = $("gene-table-head-row");
    if (state.persona === "explorer") {
      row.innerHTML = "<th>#</th><th>Gene</th><th>Where</th><th>Function</th><th>Shift</th>";
    } else {
      row.innerHTML = "<th>Rank</th><th>Token</th><th>Loc</th><th>Ctrl</th><th>Base</th><th>Pred</th><th>LFC</th>";
    }
  }

  function renderPresets() {
    const bar = $("preset-bar");
    bar.innerHTML = "";
    state.presets.forEach((p) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-pill";
      btn.textContent = p.label;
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
    state.items = JSON.parse(JSON.stringify(p.items)).map((it) =>
      it.kind === "drug" ? { ...it, resolved_drug_name: it.drug_name } : it
    );
    $("dataset-select").value = state.dataset;
    $("cell-idx-slider").value = String(state.cellIdx);
    updateCellSourceToggle();
    updateDatasetMeta();
    updateCompatibilityBanner();
    renderPerturbationList();
    refreshCellSummary();
    refreshVizFromPrimary();
  }

  function populateDatasets() {
    const sel = $("dataset-select");
    if (!state.datasets.length) return;
    sel.innerHTML = "";
    const groups = {};
    state.datasets.forEach((d) => {
      groups[d.category] = groups[d.category] || [];
      groups[d.category].push(d);
    });
    Object.entries(groups).forEach(([cat, list]) => {
      const og = document.createElement("optgroup");
      og.label = cat;
      list.forEach((d) => {
        const opt = document.createElement("option");
        opt.value = d.id;
        const baseLabel = state.persona === "explorer" && EXPLORER_DATASET_LABELS[d.id]
          ? EXPLORER_DATASET_LABELS[d.id]
          : d.label;
        opt.textContent = d.has_native_samples ? `${baseLabel} ★` : baseLabel;
        og.appendChild(opt);
      });
      sel.appendChild(og);
    });
    sel.value = state.dataset;
    updateDatasetMeta();
  }

  function updateDatasetMeta() {
    const d = state.datasets.find((x) => x.id === state.dataset);
    if (!d) return;
    $("dataset-meta").textContent = `${d.cell_context} · ${d.assay}`;
  }

  function updateCompatibilityBanner() {
    const d = state.datasets.find((x) => x.id === state.dataset);
    const primary = state.items[0];
    const banner = $("compat-banner");
    if (!d || !primary) {
      banner.classList.add("hidden");
      return;
    }
    const rec = d.recommended_kind;
    let msg = "";
    if (rec && primary.kind !== "raw" && primary.kind !== rec) {
      msg = `Tip: '${d.id}' decoder was calibrated for ${rec} perturbations; you selected '${primary.kind}'.`;
    }
    const hasDrug = state.items.some((x) => x.kind === "drug");
    $("dose-sweep-btn").classList.toggle("hidden", !hasDrug);
    if (msg) {
      banner.textContent = msg;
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
        item.concentration_um = hit.default_um || item.concentration_um;
        renderPerturbationList();
        if (idx === 0) refreshVizFromPrimary();
        showToast(`Resolved ${hit.name} (${hit.moa})`);
        return true;
      }
      showToast(`"${q}" not found in curated library or PubChem — paste SMILES manually.`, true);
      return false;
    } catch (e) {
      showToast(e.message, true);
      return false;
    }
  }

  function renderPerturbationList() {
    const list = $("pert-list");
    list.innerHTML = "";
    state.items.forEach((item, idx) => {
      const card = document.createElement("div");
      card.className = "pert-card";

      const header = document.createElement("div");
      header.className = "row-between";

      const kindSel = document.createElement("select");
      kindSel.className = "input input-sm";
      kindSel.setAttribute("aria-label", `Perturbation ${idx + 1} type`);
      [
        ["drug", "Small Molecule"],
        ["crispr", "CRISPR Perturbation"],
        ["cytokine", "Cytokine Stimulation"],
        ["clinical", "Clinical Treatment"],
        ["raw", "Raw Metadata Block"],
      ].forEach(([val, lbl]) => {
        const o = document.createElement("option");
        o.value = val;
        o.textContent = lbl;
        kindSel.appendChild(o);
      });
      kindSel.value = item.kind;
      kindSel.addEventListener("change", () => {
        const k = kindSel.value;
        if (k === "drug") {
          state.items[idx] = {
            kind: "drug",
            drug_name: "Panobinostat",
            resolved_drug_name: "Panobinostat",
            smiles: "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
            concentration_um: 0.5,
          };
        } else if (k === "crispr") {
          state.items[idx] = { kind: "crispr", gene: state.species === "mouse" ? "Trp53" : "MYC" };
        } else if (k === "cytokine") {
          state.items[idx] = { kind: "cytokine", gene: state.species === "mouse" ? "Ifng" : "IFNG" };
        } else if (k === "clinical") {
          state.items[idx] = { kind: "clinical", treatment: "anti-PD-1 immunotherapy" };
        } else {
          state.items[idx] = { kind: "raw", raw_text: "Treatment: Custom condition" };
        }
        updateCompatibilityBanner();
        renderPerturbationList();
        if (idx === 0) refreshVizFromPrimary();
      });
      header.appendChild(kindSel);

      if (state.items.length > 1) {
        const rm = document.createElement("button");
        rm.type = "button";
        rm.className = "btn-mini";
        rm.textContent = "Remove";
        rm.addEventListener("click", () => {
          state.items.splice(idx, 1);
          updateCompatibilityBanner();
          renderPerturbationList();
          refreshVizFromPrimary();
        });
        header.appendChild(rm);
      }
      card.appendChild(header);

      if (item.kind === "drug") {
        const searchRow = document.createElement("div");
        searchRow.className = "row-gap";
        const nameIn = document.createElement("input");
        nameIn.className = "input input-sm";
        nameIn.placeholder = "Type drug name (e.g., Vorinostat, Aspirin)...";
        nameIn.value = item.drug_name || "";
        nameIn.setAttribute("aria-label", "Drug name");

        const mismatchNote = document.createElement("div");
        mismatchNote.className = "caveat-banner hidden";

        const checkMismatch = () => {
          const cur = (nameIn.value || "").trim().toLowerCase();
          const res = (item.resolved_drug_name || "").trim().toLowerCase();
          if (cur && res && cur !== res) {
            mismatchNote.textContent = `Name "${nameIn.value}" differs from resolved structure (${item.resolved_drug_name}). Click Find to update SMILES.`;
            mismatchNote.classList.remove("hidden");
          } else {
            mismatchNote.classList.add("hidden");
          }
        };

        nameIn.addEventListener("input", () => {
          item.drug_name = nameIn.value;
          checkMismatch();
        });
        nameIn.addEventListener("keydown", (e) => {
          if (e.key === "Enter") {
            e.preventDefault();
            resolveDrugForItem(item, nameIn.value, idx);
          }
        });

        const lookupBtn = document.createElement("button");
        lookupBtn.type = "button";
        lookupBtn.className = "btn-mini";
        lookupBtn.textContent = "Find";
        lookupBtn.addEventListener("click", () => resolveDrugForItem(item, nameIn.value, idx));
        searchRow.append(nameIn, lookupBtn);

        const drugChips = document.createElement("div");
        drugChips.className = "quick-pills";
        state.curatedDrugs.slice(0, 6).forEach((d) => {
          const c = document.createElement("button");
          c.type = "button";
          c.className = "pill-xs";
          c.textContent = d.name;
          c.title = d.moa;
          c.addEventListener("click", () => {
            item.drug_name = d.name;
            item.resolved_drug_name = d.name;
            item.smiles = d.smiles;
            item.concentration_um = d.default_um;
            renderPerturbationList();
            if (idx === 0) refreshVizFromPrimary();
          });
          drugChips.appendChild(c);
        });

        const smilesIn = document.createElement("input");
        smilesIn.className = "input input-sm mono-sm only-bio-res";
        smilesIn.placeholder = "SMILES";
        smilesIn.value = item.smiles || "";
        smilesIn.setAttribute("aria-label", "Drug SMILES structure");
        smilesIn.addEventListener("change", () => {
          item.smiles = smilesIn.value;
          item.resolved_drug_name = item.drug_name;
          checkMismatch();
          if (idx === 0) refreshVizFromPrimary();
        });

        const concRow = document.createElement("div");
        concRow.className = "row-between";
        const concLbl = document.createElement("span");
        concLbl.className = "helper-text";
        concLbl.textContent = "Concentration (uM):";
        const concIn = document.createElement("input");
        concIn.type = "number";
        concIn.step = "0.05";
        concIn.min = "0.001";
        concIn.className = "input input-sm";
        concIn.style.width = "100px";
        concIn.value = String(item.concentration_um ?? 0.5);
        concIn.setAttribute("aria-label", "Concentration in micromolar");
        concIn.addEventListener("input", () => (item.concentration_um = parseFloat(concIn.value) || 0.5));
        concRow.append(concLbl, concIn);

        card.append(searchRow, mismatchNote, drugChips, smilesIn, concRow);
        checkMismatch();
      } else if (item.kind === "crispr" || item.kind === "cytokine") {
        const wrap = document.createElement("div");
        wrap.className = "autocomplete-wrap";
        const geneIn = document.createElement("input");
        geneIn.className = "input input-sm mono-sm";
        geneIn.setAttribute("aria-label", "Target gene symbol");
        geneIn.placeholder = state.species === "mouse"
          ? "Search mouse/human gene (e.g., Trp53, Myc)..."
          : "Search human HGNC gene (e.g., MYC, IFNG)...";
        geneIn.value = item.gene || "";

        const menu = document.createElement("div");
        menu.className = "autocomplete-menu hidden";
        const trNote = document.createElement("div");
        trNote.className = "helper-text";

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
              const res = await apiJson(`/api/genes/search?q=${encodeURIComponent(q)}&species=${encodeURIComponent(state.species)}`);
              menu.innerHTML = "";
              if (!res.results || !res.results.length) {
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
            trNote.textContent = tr.human_symbol
              ? `MGI map: ${item.gene} → ${tr.human_symbol} (${tr.status})`
              : `No 1:1 human ortholog found for ${item.gene}`;
          } else {
            item.gene = item.gene.toUpperCase();
            geneIn.value = item.gene;
            trNote.textContent = "";
          }
          if (idx === 0) refreshVizFromPrimary();
        });

        wrap.append(geneIn, menu);

        const chips = document.createElement("div");
        chips.className = "quick-pills";
        const subset = item.kind === "cytokine" ? ["IFNG", "TNF", "IL6", "IL2"] : state.featuredGenes.slice(0, 8);
        subset.forEach((g) => {
          const c = document.createElement("button");
          c.type = "button";
          c.className = "pill-xs";
          c.textContent = g;
          c.addEventListener("click", () => {
            item.gene = g;
            geneIn.value = g;
            if (idx === 0) refreshVizFromPrimary();
          });
          chips.appendChild(c);
        });
        card.append(wrap, trNote, chips);
      } else if (item.kind === "clinical") {
        const trIn = document.createElement("input");
        trIn.className = "input input-sm";
        trIn.placeholder = "Plain-text clinical treatment";
        trIn.value = item.treatment || "";
        trIn.setAttribute("aria-label", "Clinical treatment text");
        trIn.addEventListener("input", () => (item.treatment = trIn.value));
        card.appendChild(trIn);
      } else {
        const rawIn = document.createElement("textarea");
        rawIn.className = "textarea";
        rawIn.rows = 3;
        rawIn.value = item.raw_text || "";
        rawIn.setAttribute("aria-label", "Raw perturbation metadata block");
        rawIn.addEventListener("input", () => (item.raw_text = rawIn.value));
        card.appendChild(rawIn);
      }

      list.appendChild(card);
    });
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

  function updateSpeciesToggle() {
    document.querySelectorAll("#species-toggle .seg-btn").forEach((b) => {
      const active = b.dataset.species === state.species;
      b.classList.toggle("active", active);
      b.setAttribute("aria-pressed", String(active));
    });
    $("mouse-caveat-banner").classList.toggle("hidden", state.species !== "mouse");
  }

  async function refreshCellSummary() {
    try {
      const data = await apiJson(
        `/api/cell_summary?dataset=${encodeURIComponent(state.dataset)}&cell_idx=${state.cellIdx}`
      );
      $("cell-idx-label").textContent = `Cell #${data.cell_idx}`;
      $("cell-expressed-label").textContent = `${data.expressed_genes.toLocaleString()} / ${data.total_genes.toLocaleString()} genes`;
      $("cell-source-note").textContent = data.source_note;
    } catch (err) {
      $("cell-source-note").textContent = err.message;
    }
  }

  async function refreshVizFromPrimary() {
    const primary = state.items[0];
    if (!primary) return;
    try {
      if (primary.kind === "drug" && primary.smiles) {
        const data = await apiJson(`/api/molecule?smiles=${encodeURIComponent(primary.smiles)}`);
        state.vizData = data;
        $("viz-stats").textContent = `${data.num_atoms} atoms · MW ${data.mol_weight} · ${data.num_rings} rings`;
      } else if ((primary.kind === "crispr" || primary.kind === "cytokine") && primary.gene) {
        const data = await apiJson(
          `/api/gene_graph?gene=${encodeURIComponent(primary.gene)}&species=${encodeURIComponent(state.species)}`
        );
        if (primary.kind === "cytokine") data.mode = "cytokine";
        state.vizData = data;
        $("viz-stats").textContent = `${data.gene} STRING hub (${data.total_edges} edges)`;
      } else {
        state.vizData = { mode: "none", nodes: [], edges: [] };
        $("viz-stats").textContent = "";
      }
      drawVizCanvas();
    } catch (err) {
      $("viz-stats").textContent = err.message;
    }
  }

  function project3D(x, y, z, w, h) {
    const cy = Math.cos(state.rot.yaw), sy = Math.sin(state.rot.yaw);
    const cp = Math.cos(state.rot.pitch), sp = Math.sin(state.rot.pitch);
    const x1 = x * cy - z * sy;
    const z1 = x * sy + z * cy;
    const y2 = y * cp - z1 * sp;
    const z2 = y * sp + z1 * cp;
    const scale = Math.min(w, h) * 0.22 * (4.2 / (4.2 - z2 * 0.55));
    return { sx: w / 2 + x1 * scale, sy: h / 2 - y2 * scale, z: z2 };
  }

  function formatGeneDisplay(g) {
    if (state.species === "mouse" && g.mouse_gene) {
      return `${g.sym} (${g.mouse_gene})`;
    }
    return g.sym;
  }

  function drawCellCompartmentMap(ctx, w, h) {
    const pal = paletteColors();
    const cx = w / 2, cy = h / 2;
    const rMembrane = Math.min(w, h) * 0.42;
    const rNucleus = rMembrane * 0.43;
    state.canvasHitTargets = [];

    ctx.beginPath();
    ctx.arc(cx, cy, rMembrane, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(15, 34, 66, 0.55)";
    ctx.fill();
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = "rgba(56, 189, 248, 0.55)";
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(cx, cy, rNucleus, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(30, 41, 82, 0.85)";
    ctx.fill();
    ctx.lineWidth = 1.8;
    ctx.strokeStyle = "rgba(148, 163, 184, 0.55)";
    ctx.stroke();

    ctx.fillStyle = "rgba(148, 163, 184, 0.72)";
    ctx.font = "10px monospace";
    ctx.textAlign = "center";
    ctx.fillText("NUCLEUS", cx, cy - rNucleus + 14);
    ctx.fillText("CYTOPLASM", cx, cy - rMembrane + 16);
    ctx.fillText("SURFACE MEMBRANE", cx, cy + rMembrane + 14);

    if (!state.lastResult) {
      ctx.fillStyle = "#64748b";
      ctx.font = "12px Inter, sans-serif";
      ctx.fillText("Run CellGemma to see perturbed genes inside the cell", cx, cy);
      return;
    }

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
        const isSel = state.selectedGene && state.selectedGene.gene === g.gene;

        ctx.beginPath();
        ctx.arc(x, y, isSel ? 9.5 : 7, 0, Math.PI * 2);
        ctx.fillStyle = isUp ? pal.upRgba : pal.downRgba;
        ctx.fill();
        if (isSel) {
          ctx.lineWidth = 2;
          ctx.strokeStyle = "#ffffff";
          ctx.stroke();
        }
        ctx.fillStyle = "#f8fafc";
        ctx.font = "bold 10px monospace";
        ctx.textAlign = "center";
        ctx.fillText(state.species === "mouse" && g.mouse_gene ? `${g.sym}/${g.mouse_gene}` : g.sym, x, y - 10);
        state.canvasHitTargets.push({ x, y, r: 14, geneObj: g });
      });
    };

    placeRing(byLoc.nucleus, 18, rNucleus - 16);
    placeRing(byLoc.cytoplasm, rNucleus + 16, rMembrane - 18);
    placeRing(byLoc.surface, rMembrane - 4, rMembrane + 4);
  }

  function drawScatterAndDecomp(ctx, w, h) {
    const pal = paletteColors();
    state.canvasHitTargets = [];
    if (!state.lastResult || !state.lastResult.scatter_points) {
      ctx.fillStyle = "#64748b";
      ctx.font = "12px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Run a prediction to view Control vs. Predicted scatter & residual decomposition", w / 2, h / 2);
      return;
    }

    const splitX = Math.floor(w * 0.56);
    const pad = 34;
    const plotW = splitX - pad * 1.5;
    const plotH = h - pad * 2.2;
    const pts = state.lastResult.scatter_points;
    const maxVal = Math.max(3, ...pts.map((p) => Math.max(p.ctrl, p.pred)));

    ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
    ctx.strokeRect(pad, pad, plotW, plotH);
    ctx.beginPath();
    ctx.moveTo(pad, pad + plotH);
    ctx.lineTo(pad + plotW, pad);
    ctx.setLineDash([4, 4]);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = "#94a3b8";
    ctx.font = "10px monospace";
    ctx.textAlign = "center";
    ctx.fillText("Control Expr (log1p)", pad + plotW / 2, pad + plotH + 16);

    const allMap = Object.fromEntries((state.lastResult.all_genes || []).map((g) => [g.sym, g]));
    pts.forEach((p) => {
      const px = pad + (p.ctrl / maxVal) * plotW;
      const py = pad + plotH - (p.pred / maxVal) * plotH;
      if (!p.shifted) {
        ctx.beginPath();
        ctx.arc(px, py, 2, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(148, 163, 184, 0.28)";
        ctx.fill();
      } else {
        const isUp = p.pred >= p.ctrl;
        ctx.fillStyle = isUp ? pal.upRgba : pal.downRgba;
        // Distinct shapes (triangle up vs triangle down) for colorblind accessibility
        ctx.beginPath();
        if (isUp) {
          ctx.moveTo(px, py - 4.5);
          ctx.lineTo(px + 4.2, py + 3.5);
          ctx.lineTo(px - 4.2, py + 3.5);
        } else {
          ctx.moveTo(px, py + 4.5);
          ctx.lineTo(px + 4.2, py - 3.5);
          ctx.lineTo(px - 4.2, py - 3.5);
        }
        ctx.closePath();
        ctx.fill();
        if (allMap[p.gene]) {
          state.canvasHitTargets.push({ x: px, y: py, r: 9, geneObj: allMap[p.gene] });
        }
      }
    });

    const g = state.selectedGene || state.lastResult.top_up?.[0] || state.lastResult.top_down?.[0];
    if (!g) return;
    const rx = splitX + 16;
    const rw = w - rx - 16;
    ctx.fillStyle = "#e2e8f0";
    ctx.font = "bold 12px monospace";
    ctx.textAlign = "left";
    ctx.fillText(`Decomposition: ${formatGeneDisplay(g)}`, rx, pad + 6);

    const bars = [
      ["Control (Source)", g.ctrl_expr, "#64748b"],
      ["Mean Global Shift", g.mean_shift, "#38bdf8"],
      ["Baseline (max 0)", g.base_expr, "#818cf8"],
      ["CellGemma Residual", g.residual, g.residual >= 0 ? pal.up : pal.down],
      ["Predicted Final", g.pred_expr, "#fbbf24"],
    ];
    const scaleMax = Math.max(1, ...bars.map((b) => Math.abs(b[1])));
    bars.forEach(([label, val, color], idx) => {
      const y = pad + 26 + idx * 34;
      ctx.fillStyle = "#94a3b8";
      ctx.font = "10px sans-serif";
      ctx.fillText(`${label}: ${val >= 0 ? "+" : ""}${val.toFixed(3)}`, rx, y);
      const bw = Math.max(4, (Math.abs(val) / scaleMax) * (rw - 10));
      ctx.fillStyle = color;
      ctx.fillRect(rx, y + 5, bw, 10);
    });
  }

  function drawVizCanvas() {
    const canvas = $("viz-canvas");
    const rect = canvas.parentElement.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.max(300, Math.floor(rect.width * dpr));
    canvas.height = Math.max(220, Math.floor(rect.height * dpr));
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const w = rect.width;
    const h = rect.height;
    ctx.clearRect(0, 0, w, h);

    if (state.canvasTab === "cellmap") {
      drawCellCompartmentMap(ctx, w, h);
      canvas.setAttribute("aria-label", state.lastResult
        ? `Cell compartment map showing ${state.lastResult.count_up} upregulated and ${state.lastResult.count_down} downregulated genes.`
        : "Empty cell compartment map.");
      return;
    }
    if (state.canvasTab === "scatter") {
      drawScatterAndDecomp(ctx, w, h);
      canvas.setAttribute("aria-label", "Control versus predicted gene expression scatter plot and residual decomposition.");
      return;
    }

    state.canvasHitTargets = [];
    const data = state.vizData;
    if (!data || !data.nodes || data.nodes.length === 0) {
      ctx.fillStyle = "#64748b";
      ctx.font = "12px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Configure a Drug SMILES or CRISPR/Cytokine gene to inspect 3D structure", w / 2, h / 2);
      return;
    }

    const projected = data.nodes.map((n) => ({ ...n, ...project3D(n.x, n.y, n.z, w, h) }));
    const byId = Object.fromEntries(projected.map((n) => [n.id, n]));

    data.edges.forEach((e) => {
      const a = byId[e.a], b = byId[e.b];
      if (!a || !b) return;
      ctx.save();
      ctx.strokeStyle = e.aromatic ? "rgba(56, 189, 248, 0.75)" : "rgba(148, 163, 184, 0.55)";
      ctx.lineWidth = e.order === 2 ? 2.6 : 1.5;
      if (e.dashed) ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(a.sx, a.sy);
      ctx.lineTo(b.sx, b.sy);
      ctx.stroke();
      ctx.restore();
    });

    const elemColor = { C: "#94a3b8", N: "#60a5fa", O: "#f87171", S: "#fbbf24", Cl: "#34d399", F: "#a7f3d0", I: "#c084fc" };
    projected.sort((a, b) => a.z - b.z).forEach((n) => {
      const radius = n.isHub ? 20 : n.isSpoke ? 13 : n.elem === "C" ? 7 : 10;
      ctx.beginPath();
      ctx.arc(n.sx, n.sy, radius, 0, Math.PI * 2);
      ctx.fillStyle = n.isHub ? "#0284c7" : n.isSpoke ? "#1e293b" : elemColor[n.elem] || "#38bdf8";
      ctx.fill();
      ctx.strokeStyle = n.isHub ? "#7dd3fc" : "#cbd5e1";
      ctx.lineWidth = n.isHub ? 2 : 1;
      ctx.stroke();
      if (n.isHub || n.isSpoke || n.elem !== "C") {
        ctx.fillStyle = "#f8fafc";
        ctx.font = n.isHub ? "bold 11px monospace" : "10px monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(n.elem, n.sx, n.sy);
      }
    });
  }

  function buildPredictPayload(overrideConc = null) {
    const seedRaw = $("seed-input").value.trim();
    const itemsCopy = JSON.parse(JSON.stringify(state.items));
    if (overrideConc !== null && itemsCopy[0]?.kind === "drug") {
      itemsCopy[0].concentration_um = overrideConc;
    }
    return {
      dataset: state.dataset,
      cell_idx: state.cellIdx,
      items: itemsCopy,
      max_new_tokens: state.maxNewTokens,
      temperature: state.temperature,
      top_p: parseFloat($("top-p-input").value) || 1.0,
      top_k: parseInt($("top-k-input").value, 10) || 50,
      repetition_penalty: parseFloat($("rep-pen-input").value) || 1.0,
      seed: seedRaw ? parseInt(seedRaw, 10) : null,
      custom_expression_text: state.cellSource === "custom" ? state.customExprText : null,
      custom_is_raw_counts: state.customRawCounts,
      custom_species: state.species,
      custom_aggregate: state.customAggregate,
    };
  }

  function selectGene(g) {
    state.selectedGene = g;
    const card = $("gene-detail-card");
    card.classList.remove("hidden");
    const mouseTag = g.mouse_gene ? ` · Mouse: <strong>${g.mouse_gene}</strong>` : "";
    const partners = (g.partners && g.partners.length) ? ` | Partners: ${g.partners.join(", ")}` : "";
    card.innerHTML = `
      <strong>${g.sym}</strong>${mouseTag} · <em>${g.nick}</em> (${g.loc}, ${g.pathway})<br/>
      <span class="muted">${g.desc}${partners}</span><br/>
      <span class="mono-sm">Ctrl ${g.ctrl_expr.toFixed(3)} → MeanShift ${g.mean_shift >= 0 ? "+" : ""}${g.mean_shift.toFixed(3)} → Residual ${g.residual >= 0 ? "+" : ""}${g.residual.toFixed(3)} → Pred ${g.pred_expr.toFixed(3)} (LFC ${g.lfc >= 0 ? "+" : ""}${g.lfc.toFixed(3)})</span>
    `;
    drawVizCanvas();
  }

  function renderResults(resState) {
    state.lastResult = resState;
    $("metric-up").textContent = String(resState.count_up ?? 0);
    $("metric-down").textContent = String(resState.count_down ?? 0);
    const c = resState.compartments || {};
    $("metric-comp").textContent = `${c.nucleus || 0} / ${c.cytoplasm || 0} / ${c.surface || 0}`;

    if (resState.verdict) {
      $("verdict-badge").textContent = resState.verdict.badge;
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

    renderBars("bars-up", resState.top_up || [], true);
    renderBars("bars-down", resState.top_down || [], false);
    renderGeneTable();

    const hasAll = Array.isArray(resState.all_genes) && resState.all_genes.length > 0;
    $("export-csv-btn").disabled = !hasAll;
    $("export-json-btn").disabled = !hasAll;
    $("pin-a-btn").disabled = !hasAll;
    if (state.pinnedResultA && hasAll) $("run-compare-btn").disabled = false;
    $("gt-trunc-warn").classList.toggle("hidden", state.maxNewTokens >= 2048);
    drawVizCanvas();
  }

  function renderBars(containerId, items, isUp) {
    const el = $(containerId);
    el.innerHTML = "";
    const top = items.slice(0, 10);
    const maxAbs = Math.max(0.05, ...top.map((x) => Math.abs(x.lfc)));
    top.forEach((g) => {
      const row = document.createElement("div");
      row.className = "bar-item";
      row.setAttribute("tabindex", "0");
      row.setAttribute("role", "button");
      row.setAttribute("aria-label", `${g.sym} ${g.nick} shift ${g.lfc.toFixed(2)}`);
      const pct = Math.min(100, Math.round((Math.abs(g.lfc) / maxAbs) * 100));
      row.innerHTML = `
        <span class="${isUp ? "up" : "down"}">${formatGeneDisplay(g)}</span>
        <div class="bar-track"><div class="${isUp ? "bar-fill-up" : "bar-fill-down"}" style="width:${pct}%"></div></div>
        <span>${g.lfc >= 0 ? "+" : ""}${g.lfc.toFixed(2)}</span>
      `;
      row.addEventListener("click", () => selectGene(g));
      row.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          selectGene(g);
        }
      });
      el.appendChild(row);
    });
  }

  function renderGeneTable() {
    const tbody = $("gene-table-body");
    const genes = (state.lastResult && (state.lastResult.all_genes || [...(state.lastResult.top_up || []), ...(state.lastResult.top_down || [])])) || [];
    const q = $("gene-filter-input").value.trim().toUpperCase();
    const dir = $("dir-filter").value;
    const loc = $("loc-filter").value;

    const filtered = genes.filter((g) => {
      const mMatch = (g.mouse_gene || "").toUpperCase().includes(q);
      if (q && !g.gene.includes(q) && !mMatch && !g.nick.toUpperCase().includes(q) && !(g.pathway || "").toUpperCase().includes(q)) return false;
      if (dir !== "all" && !g.sym.startsWith(dir)) return false;
      if (loc !== "all" && g.loc !== loc) return false;
      return true;
    });

    if (!filtered.length) {
      const span = state.persona === "explorer" ? 5 : 7;
      tbody.innerHTML = `<tr><td colspan="${span}" class="empty-cell">No matching genes.</td></tr>`;
      return;
    }

    tbody.innerHTML = "";
    filtered.slice(0, 300).forEach((g) => {
      const tr = document.createElement("tr");
      tr.setAttribute("tabindex", "0");
      const cls = g.sym.startsWith("+") ? "up" : "down";
      if (state.persona === "explorer") {
        tr.innerHTML = `
          <td>${g.rank}</td>
          <td class="${cls}">${formatGeneDisplay(g)}</td>
          <td>${g.loc}</td>
          <td>${g.nick}</td>
          <td class="${cls}">${g.lfc >= 0 ? "▲ +" : "▼ "}${g.lfc.toFixed(2)}</td>
        `;
      } else {
        tr.innerHTML = `
          <td>${g.rank}</td>
          <td class="${cls}">${formatGeneDisplay(g)}</td>
          <td>${g.loc[0].toUpperCase()}</td>
          <td>${g.ctrl_expr.toFixed(2)}</td>
          <td>${g.base_expr.toFixed(2)}</td>
          <td>${g.pred_expr.toFixed(2)}</td>
          <td class="${cls}">${g.lfc >= 0 ? "+" : ""}${g.lfc.toFixed(3)}</td>
        `;
      }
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

  function renderComparison() {
    if (!state.pinnedResultA || !state.lastResult) return;
    const aMap = Object.fromEntries((state.pinnedResultA.all_genes || []).map((g) => [g.gene, g]));
    const bMap = Object.fromEntries((state.lastResult.all_genes || []).map((g) => [g.gene, g]));
    const union = Array.from(new Set([...Object.keys(aMap), ...Object.keys(bMap)]));
    const inter = union.filter((g) => aMap[g] && bMap[g]).length;
    const jaccard = union.length ? (inter / union.length) : 0;

    const rows = union.map((g) => {
      const la = aMap[g]?.lfc ?? 0;
      const lb = bMap[g]?.lfc ?? 0;
      return { gene: g, la, lb, diff: lb - la };
    }).sort((x, y) => Math.abs(y.diff) - Math.abs(x.diff));

    $("compare-metrics").textContent = `Jaccard overlap: ${(jaccard * 100).toFixed(1)}% (${inter}/${union.length})`;
    const tbody = $("compare-table-body");
    tbody.innerHTML = "";
    rows.slice(0, 200).forEach((r) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${r.gene}</td>
        <td class="${r.la >= 0 ? "up" : "down"}">${r.la >= 0 ? "+" : ""}${r.la.toFixed(3)}</td>
        <td class="${r.lb >= 0 ? "up" : "down"}">${r.lb >= 0 ? "+" : ""}${r.lb.toFixed(3)}</td>
        <td>${r.diff >= 0 ? "+" : ""}${r.diff.toFixed(3)}</td>
      `;
      tbody.appendChild(tr);
    });
  }

  async function runSingleStream(payload) {
    const controller = new AbortController();
    state.abortController = controller;
    $("run-btn").classList.add("hidden");
    $("stop-btn").classList.remove("hidden");
    $("phase-badge").textContent = "STARTING";
    $("stream-status-text").textContent = "Preparing prompt and baseline cell...";
    $("token-stream").textContent = "Waiting for Stage 1 tokens...";
    $("metric-speed").textContent = "—";
    $("verdict-timing").textContent = "";

    let finalPayload = null;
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
            $("phase-badge").textContent = (ev.phase || "running").toUpperCase();
            $("stream-status-text").textContent = ev.message || "Running...";
            if (ev.input_viz) {
              state.vizData = ev.input_viz;
              drawVizCanvas();
            }
          } else if (ev.type === "partial") {
            $("phase-badge").textContent = "STREAMING";
            $("stream-status-text").textContent = `Generated ${ev.gene_count} genes (${ev.elapsed_s}s)`;
            $("metric-speed").textContent = `${ev.tok_per_s} tok/s`;
            $("token-stream").textContent = (ev.recent_tokens || []).join(" ");
            if (ev.state) renderResults(ev.state);
          } else if (ev.type === "complete") {
            $("phase-badge").textContent = "COMPLETE";
            $("stream-status-text").textContent = `Done in ${ev.elapsed_s}s (${ev.generated_tokens} tok · peak VRAM ${ev.peak_vram_gb} GiB)`;
            $("verdict-timing").textContent = `Prefill ${ev.prefill_s}s · Decode ${ev.decode_tok_per_s} tok/s · ${ev.load_mode}`;
            $("metric-speed").textContent = `${ev.decode_tok_per_s} t/s (${ev.elapsed_s}s)`;
            $("token-stream").textContent = ev.raw_text || "(empty)";
            state.lastPrompt = ev.prompt || "";
            state.lastRawOutput = ev.raw_text || "";
            if (ev.state) renderResults(ev.state);
            finalPayload = ev;
          } else if (ev.type === "error") {
            throw new Error(ev.message || "Inference error");
          }
        }
      }
      refreshStatus();
      return finalPayload;
    } catch (err) {
      if (err.name === "AbortError") {
        $("phase-badge").textContent = "STOPPED";
        $("stream-status-text").textContent = "Stream stopped by user.";
      } else {
        $("phase-badge").textContent = "ERROR";
        $("stream-status-text").textContent = err.message;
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
    setRightTab("compare");
    $("sweep-results-box").classList.remove("hidden");
    $("sweep-results-body").innerHTML = "Starting 5-dose sweep...";
    const rows = [];
    for (const d of doses) {
      $("sweep-results-body").textContent = `Running ${d} uM (${rows.length + 1}/${doses.length})...`;
      const ev = await runSingleStream(buildPredictPayload(d));
      if (!ev || !ev.state) break;
      const topUp = (ev.state.top_up || []).slice(0, 3).map((g) => g.sym).join(", ");
      const topDn = (ev.state.top_down || []).slice(0, 3).map((g) => g.sym).join(", ");
      rows.push(`<div><strong>${d} uM:</strong> ${ev.state.count_up}↑ / ${ev.state.count_down}↓ · Top: ${topUp} | ${topDn}</div>`);
      $("sweep-results-body").innerHTML = rows.join("");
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
        $("backend-label").textContent = `Remote (${st.state || "connected"})`;
        $("backend-modal-info").textContent = `Connected to ${st.remote_url} · GPU: ${st.gpu_name || "?"} (${st.load_mode || "bf16"})`;
      } else {
        const hw = st.gpu_name && st.gpu_name !== "CPU" ? `${st.gpu_name} · ${st.load_mode}` : st.device;
        $("backend-label").textContent = `Local (${hw})`;
        $("backend-modal-info").textContent = `Device: ${st.gpu_name} (${st.gpu_vram_gb} GiB) · Mode: ${st.load_mode} · State: ${st.state} · VRAM: ${st.vram_allocated_gb} GiB`;
      }
    } catch (_) {
      $("backend-label").textContent = "Backend Error";
    }
  }

  function downloadFile(filename, content, mime) {
    const blob = new Blob([content], { type: mime });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    a.click();
    URL.revokeObjectURL(a.href);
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
        }),
      });
      const o = res.ortholog_report;
      const orthoNote = o && o.species === "mouse"
        ? ` · Orthologs 1:1=${o.mapped_1to1}, skipped 1:many=${o.mapped_1toMany_skipped} (${(o.examples || []).slice(0, 3).join(", ")})`
        : "";
      const cellNote = res.cells_aggregated > 1 ? ` · Pseudobulked ${res.cells_aggregated} cells` : "";
      $("custom-cell-status").textContent = `Matched ${res.matched_genes.toLocaleString()} genes (${res.expressed_genes.toLocaleString()} expressed${res.preprocessed_log1p ? ", log1p" : ""})${cellNote}${orthoNote}.`;
    } catch (err) {
      $("custom-cell-status").textContent = `Parse error: ${err.message}`;
    }
  }

  function openModal(modalId) {
    state.lastFocusEl = document.activeElement;
    $(modalId).classList.remove("hidden");
    const firstBtn = $(modalId).querySelector("button, input, select");
    firstBtn?.focus();
  }

  function closeModals() {
    ["prompt-modal", "backend-modal"].forEach((id) => $(id).classList.add("hidden"));
    state.lastFocusEl?.focus?.();
  }

  function bindFileToTextarea(fileInputId, textareaId, onAfter = null) {
    $(fileInputId).addEventListener("change", async (e) => {
      const f = e.target.files?.[0];
      if (!f) return;
      const txt = await f.text();
      $(textareaId).value = txt;
      if (onAfter) await onAfter(txt);
    });
  }

  function wireEvents() {
    document.querySelectorAll(".persona-btn").forEach((b) => {
      b.addEventListener("click", () => setPersona(b.dataset.persona));
    });
    $("cb-toggle-btn").addEventListener("click", () => setColorblindMode(!state.cbSafe));
    document.querySelectorAll("#canvas-tab-switch .seg-btn").forEach((b) => {
      b.addEventListener("click", () => setCanvasTab(b.dataset.ctab));
    });
    document.querySelectorAll("#right-tab-switch .seg-btn").forEach((b) => {
      b.addEventListener("click", () => setRightTab(b.dataset.rtab));
    });

    $("dataset-select").addEventListener("change", () => {
      state.dataset = $("dataset-select").value;
      updateDatasetMeta();
      updateCompatibilityBanner();
      refreshCellSummary();
      if (state.cellSource === "custom" && state.customExprText.trim()) validateCustomCell();
    });

    document.querySelectorAll("#species-toggle .seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        state.species = b.dataset.species;
        updateSpeciesToggle();
        renderPerturbationList();
        renderGeneTable();
        if (state.cellSource === "custom" && state.customExprText.trim()) validateCustomCell();
      });
    });

    $("add-pert-btn").addEventListener("click", () => {
      state.items.push({ kind: "crispr", gene: state.species === "mouse" ? "Trp53" : "TP53" });
      updateCompatibilityBanner();
      renderPerturbationList();
    });
    $("dose-sweep-btn").addEventListener("click", runDoseSweep);

    document.querySelectorAll("#cell-source-toggle .seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        state.cellSource = b.dataset.source;
        updateCellSourceToggle();
      });
    });

    $("cell-idx-slider").addEventListener("input", () => {
      state.cellIdx = parseInt($("cell-idx-slider").value, 10);
      $("cell-idx-label").textContent = `Cell #${state.cellIdx}`;
    });
    $("cell-idx-slider").addEventListener("change", refreshCellSummary);

    bindFileToTextarea("custom-cell-file", "custom-cell-text", async (txt) => {
      state.customExprText = txt;
      await validateCustomCell();
    });
    $("load-mouse-sample-btn").addEventListener("click", async () => {
      try {
        state.species = "mouse";
        state.cellSource = "custom";
        updateSpeciesToggle();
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

    $("max-tokens-slider").addEventListener("input", () => {
      state.maxNewTokens = parseInt($("max-tokens-slider").value, 10);
      $("max-tokens-val").textContent = String(state.maxNewTokens);
    });
    document.querySelectorAll(".pill-xs[data-tokens]").forEach((b) => {
      b.addEventListener("click", () => {
        state.maxNewTokens = parseInt(b.dataset.tokens, 10);
        $("max-tokens-slider").value = String(state.maxNewTokens);
        $("max-tokens-val").textContent = String(state.maxNewTokens);
      });
    });

    $("temp-slider").addEventListener("input", () => {
      state.temperature = parseFloat($("temp-slider").value);
      $("temp-val").textContent = state.temperature <= 0.01 ? "0.0 (Greedy)" : state.temperature.toFixed(1);
    });

    $("run-btn").addEventListener("click", () => runSingleStream(buildPredictPayload()));
    $("stop-btn").addEventListener("click", () => state.abortController?.abort());

    $("gene-filter-input").addEventListener("input", renderGeneTable);
    $("dir-filter").addEventListener("change", renderGeneTable);
    $("loc-filter").addEventListener("change", renderGeneTable);

    $("pin-a-btn").addEventListener("click", () => {
      if (!state.lastResult) return;
      state.pinnedResultA = JSON.parse(JSON.stringify(state.lastResult));
      state.pinnedLabelA = `${state.dataset} (${state.lastResult.count_up}↑/${state.lastResult.count_down}↓)`;
      $("compare-summary").textContent = `Pinned Condition A: ${state.pinnedLabelA}. Run another condition to compare.`;
      $("run-compare-btn").disabled = false;
      setRightTab("compare");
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
            ground_truth_text: gt,
            gt_is_raw_counts: state.customRawCounts,
            pred_entries: state.lastResult.all_genes || [],
          }),
        });
        $("gt-score-out").textContent = `CellGemma Pearson Δ: ${res.pearson_delta_cellgemma} vs Mean-Shift Baseline Pearson Δ: ${res.pearson_delta_mean_shift} | RMSE LFC: ${res.rmse_lfc_cellgemma} (baseline ${res.rmse_lfc_mean_shift}) across ${res.matched_gt_genes} genes.`;
      } catch (err) {
        $("gt-score-out").textContent = `Error: ${err.message}`;
      }
    });

    bindFileToTextarea("train-p1c-file", "train-pair1-ctrl");
    bindFileToTextarea("train-p1p-file", "train-pair1-pert");
    bindFileToTextarea("train-p2c-file", "train-pair2-ctrl");
    bindFileToTextarea("train-p2p-file", "train-pair2-pert");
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
        const res = await apiJson("/api/train_decoder", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            name: $("train-dec-id").value,
            label: $("train-dec-label").value,
            species: state.species,
            is_raw_counts: state.customRawCounts,
            pairs: [
              { control_text: $("train-pair1-ctrl").value, perturbed_text: $("train-pair1-pert").value },
              { control_text: $("train-pair2-ctrl").value, perturbed_text: $("train-pair2-pert").value },
            ],
          }),
        });
        state.datasets = res.datasets;
        populateDatasets();
        $("dataset-select").value = res.id;
        state.dataset = res.id;
        updateDatasetMeta();
        $("train-dec-status").textContent = `Saved '${res.id}' (${res.genes} genes, MSE=${res.final_mse}).`;
        showToast(`Registered custom decoder '${res.id}'`);
      } catch (err) {
        $("train-dec-status").textContent = `Error: ${err.message}`;
      }
    });

    $("raw-ex-annot").addEventListener("click", () => {
      $("raw-prompt-in").value = "Predict the cell type from the top expressed genes: CD3D CD3E IL7R CCR7 LTB MAL TRAC B2M";
    });
    $("raw-ex-pert").addEventListener("click", () => {
      $("raw-prompt-in").value = "Examine how the single-cell sample, captured in 'Source:', responds transcriptionally to the perturbation under the stated experimental conditions.";
    });
    $("run-raw-btn").addEventListener("click", async () => {
      $("raw-prompt-out").textContent = "Generating on backbone (loading model if needed)...";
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
        $("modal-prompt-text").textContent = res.prompt;
        $("modal-raw-output").textContent = state.lastRawOutput || "(not run yet)";
        openModal("prompt-modal");
      } catch (err) {
        showToast(err.message, true);
      }
    });

    $("view-prompt-btn").addEventListener("click", () => {
      if (state.lastPrompt) {
        $("modal-prompt-text").textContent = state.lastPrompt;
        $("modal-raw-output").textContent = state.lastRawOutput || "(empty)";
        openModal("prompt-modal");
      } else {
        $("preview-prompt-btn").click();
      }
    });
    $("close-prompt-modal").addEventListener("click", closeModals);
    $("copy-prompt-btn").addEventListener("click", async () => {
      await navigator.clipboard?.writeText($("modal-prompt-text").textContent || "");
      $("copy-prompt-btn").textContent = "Copied!";
      setTimeout(() => ($("copy-prompt-btn").textContent = "Copy Prompt"), 1500);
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
      if (e.key === "Escape") closeModals();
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
    $("export-json-btn").addEventListener("click", () => {
      downloadFile(
        `cellgemma_${state.dataset}_predictions.json`,
        JSON.stringify(state.lastResult, null, 2),
        "application/json"
      );
    });

    const canvas = $("viz-canvas");
    canvas.addEventListener("mousedown", (e) => {
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const hit = state.canvasHitTargets.find((t) => Math.hypot(mx - t.x, my - t.y) <= t.r);
      if (hit) {
        selectGene(hit.geneObj);
        return;
      }
      if (state.canvasTab === "structure") {
        state.rot.dragging = true;
        state.rot.lastX = e.clientX;
        state.rot.lastY = e.clientY;
      }
    });
    window.addEventListener("mouseup", () => (state.rot.dragging = false));
    window.addEventListener("mousemove", (e) => {
      if (!state.rot.dragging) return;
      state.rot.yaw += (e.clientX - state.rot.lastX) * 0.01;
      state.rot.pitch += (e.clientY - state.rot.lastY) * 0.01;
      state.rot.lastX = e.clientX;
      state.rot.lastY = e.clientY;
      drawVizCanvas();
    });
    window.addEventListener("resize", drawVizCanvas);
  }

  async function init() {
    wireEvents();
    setColorblindMode(state.cbSafe);
    setPersona(state.persona);
    const boot = await apiJson("/api/bootstrap");
    state.datasets = boot.datasets;
    state.presets = boot.presets;
    state.curatedDrugs = boot.curated_drugs || [];
    state.featuredGenes = boot.featured_genes;
    state.backendConfig = boot.backend_config;
    populateDatasets();
    renderPresets();
    renderPerturbationList();
    updateCompatibilityBanner();
    refreshCellSummary();
    refreshVizFromPrimary();
    refreshStatus();
  }

  init();
})();
