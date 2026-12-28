/**
 * Interactive Bilingual (English + 中文) Jelly Classifier Showcase UI.
 *
 * Drives the 28x28 brush canvas, 60fps real-time `JellySim` inference, feature
 * heatmap grid, progressive stroke reveal animation, syntax-highlighted SBCS
 * byte inspector with bidirectional feature hover linking, and live `jelly f`
 * CLI verification via `/api/predict`.
 */
(function () {
  "use strict";

  const Sim = window.JellySim;
  if (!Sim) {
    throw new Error("JellySim failed to load before app.js");
  }

  // Bilingual UI string dictionary
  const I18N = {
    en: {
      brand_title: "Jelly Bilingual Golf",
      brand_sub: "Sub-1KB Standalone Neural Classifiers in Jelly SBCS",
      engine_pill: "JS BigInt · 60fps",
      btn_rescan: "Rescan Models",
      test_accuracy: "test accuracy",
      headline_in: "in",
      bytes_unit: "bytes",
      pending_bytes: "pending",
      canvas_hint: "Draw here or pick a sample below",
      stage_pixels: "28 × 28 pixels",
      draw_hint: "draw · right-click erase",
      features_unit: "features",
      stage_prediction: "Prediction",
      view_auto: "Auto",
      view_glyph: "Glyph",
      view_bars: "Bars",
      btn_animate: "Animate Sample",
      btn_animating: "Animating…",
      btn_center: "Auto-Center (MNIST COM)",
      btn_clear: "Clear",
      btn_verify_cli: "Verify in Real Jelly CLI",
      btn_copy: "Copy UTF-8",
      btn_copied: "Copied!",
      btn_download: "Download .jelly",
      code_bytes_unit: "code bytes",
      weight_bytes_unit: "weight bytes",
      legend_grad: "Gradient & Structure",
      legend_chain: "Chains & Delimiters",
      legend_proj: "Sine Basis & Codebook",
      legend_weight: "Learned Weight Bytes (0..249)",
      legend_tip: "Hover any byte for hex, atom semantics, or class weights",
      dissection_title: "Chain-by-chain mathematical breakdown",
      filter_all: "All",
      filter_en: "English",
      filter_zh: "中文",
      correct_suffix: "correct",
      pending_score: "Training in progress — previewing real dataset samples",
      pending_code: "No compiled .jelly weights yet for this task. Click Rescan Models once training finishes.",
      cli_checking: "Running jelly f…",
      cli_match: "CLI Verified",
      cli_mismatch: "CLI Mismatch",
      cli_unavailable: "CLI Unavailable",
      tt_code_atom: "Code Atom",
      tt_weight_byte: "Weight Byte",
      tt_pair_byte2: "Pair Weight Byte #2",
      tt_feature: "Feature",
      tt_boosts: "Boosts",
      tt_suppresses: "Suppresses",
      tt_space_hint: "ASCII space (0x20)",
      tt_newline_hint: "Jelly newline glyph ¶ (0x7F, safe inside “...‘)",
      status_ready: "Ready",
      status_pending: "Pending",
    },
    zh: {
      brand_title: "Jelly 双语极简分类器",
      brand_sub: "亚 1KB 独立 Jelly SBCS 手写中英字符神经网络",
      engine_pill: "JS BigInt · 60fps 实时推理",
      btn_rescan: "重新扫描模型",
      test_accuracy: "测试集准确率",
      headline_in: "仅需",
      bytes_unit: "字节",
      pending_bytes: "待训练",
      canvas_hint: "在此手写或点击下方真实样本",
      stage_pixels: "28 × 28 像素",
      draw_hint: "左键书写 · 右键擦除",
      features_unit: "维特征",
      stage_prediction: "模型预测",
      view_auto: "自动",
      view_glyph: "大字",
      view_bars: "概率条",
      btn_animate: "动态演示",
      btn_animating: "演示中…",
      btn_center: "质心居中 (MNIST)",
      btn_clear: "清空画布",
      btn_verify_cli: "真实 Jelly CLI 验证",
      btn_copy: "复制 UTF-8",
      btn_copied: "已复制!",
      btn_download: "下载 .jelly",
      code_bytes_unit: "代码字节",
      weight_bytes_unit: "权重字节",
      legend_grad: "梯度与结构张量",
      legend_chain: "链分隔与字面量定界符",
      legend_proj: "正弦基与混沌码本",
      legend_weight: "学习权重字节 (0..249)",
      legend_tip: "悬停任意字节查看十六进制、原子含义或类别权重贡献",
      dissection_title: "逐链数学拆解",
      filter_all: "全部",
      filter_en: "英文",
      filter_zh: "中文",
      correct_suffix: "预测正确",
      pending_score: "模型训练中 — 当前可预览真实双语测试样本",
      pending_code: "该任务尚未生成编译后的 .jelly 模型。训练完成后点击「重新扫描模型」即可自动加载。",
      cli_checking: "正在执行 jelly f…",
      cli_match: "CLI 比特精确一致",
      cli_mismatch: "CLI 结果不一致",
      cli_unavailable: "CLI 不可用",
      tt_code_atom: "代码原子",
      tt_weight_byte: "权重字节",
      tt_pair_byte2: "双字节权重 #2",
      tt_feature: "特征维度",
      tt_boosts: "正向增强",
      tt_suppresses: "负向抑制",
      tt_space_hint: "ASCII 空格 (0x20)",
      tt_newline_hint: "Jelly 换行符 ¶ (0x7F，在 “...‘ 内安全)",
      status_ready: "就绪",
      status_pending: "待训练",
    },
  };

  // Curated bilingual Jelly atom glossary covering all template atoms
  const ATOM_GLOSSARY = {
    ",": { en: "Pair [x, y]", zh: "配对 [x, y]" },
    "Z": { en: "Transpose 2D matrix", zh: "二维矩阵转置" },
    "µ": { en: "Start new monadic chain", zh: "开启新的一元链" },
    "+": { en: "Addition (elementwise)", zh: "加法（逐元素）" },
    "Ɲ": { en: "Map over overlapping adjacent pairs", zh: "对相邻重叠二元组映射" },
    "I": { en: "Adjacent increments (differences)", zh: "相邻差分" },
    "Ḋ": { en: "Dequeue: drop first element/row", zh: "去首：丢弃第 0 行/元素" },
    "¹": { en: "Identity atom", zh: "恒等原子" },
    "ƭ": { en: "Tie: alternate between two links", zh: "交替执行两个链接" },
    ")": { en: "Map previous chain over each element", zh: "将前链映射到每个元素" },
    "Œ": { en: "Digraph prefix (Œċ = combinations w/ replacement)", zh: "双字符前缀（Œċ = 可重复组合）" },
    "ċ": { en: "Combinations with replacement (with Œ)", zh: "可重复二元组合（与 Œ 组合）" },
    "P": { en: "Product (elementwise / ragged)", zh: "乘积（逐元素 / 保留锯齿尾）" },
    "€": { en: "Map link over each item", zh: "逐项映射" },
    "¶": { en: "Newline / chain separator (top-level)", zh: "换行 / 顶层链分隔" },
    "²": { en: "Square (x²)", zh: "平方 (x²)" },
    "ṭ": { en: "Tack: append right arg onto list", zh: "追加元素到列表尾部" },
    "Ç": { en: "Call previous helper link", zh: "调用上一辅助链" },
    "⁹": { en: "Constant 256 (default right arg)", zh: "常量 256（隐式右参）" },
    "⁸": { en: "Chain's left input argument", zh: "当前链的左输入参数" },
    "×": { en: "Multiply", zh: "乘法" },
    "þ": { en: "Outer product table over 1..y", zh: "对 1..y 构建外积表" },
    "÷": { en: "Float division", zh: "浮点除法" },
    "Æ": { en: "Math digraph prefix (ÆS = math.sin)", zh: "数学前缀（ÆS = 正弦 sin）" },
    "S": { en: "Sine (with Æ) / Sum (standalone)", zh: "正弦（配合 Æ）/ 求和（单独）" },
    "ḋ": { en: "Truncated dot product", zh: "截断向量内积" },
    "⁺": { en: "Duplicate/repeat previous link", zh: "重复执行上一完整链" },
    "F": { en: "Flatten nested tensor to 1D", zh: "展平嵌套张量为一维" },
    "ḣ": { en: "Head: take first N elements", zh: "截取前 N 个元素" },
    "»": { en: "Maximum (»0 implements ReLU)", zh: "取最大值（»0 即 ReLU）" },
    ";": { en: "Concatenate two lists", zh: "拼接两个列表" },
    "A": { en: "Absolute value |x|", zh: "绝对值 |x|" },
    "N": { en: "Negate (-x)", zh: "取反 (-x)" },
    "H": { en: "Halve (0.5 · x)", zh: "折半 (0.5 · x)" },
    "“": { en: "Begin code-page string literal", zh: "开启代码页字面量" },
    "‘": { en: "End literal as code-page byte indices (0..249)", zh: "结束字面量并解码为 0..249 字节索引" },
    "*": { en: "Exponentiation (exact big-int w^c)", zh: "乘方（精确大整数 w^c）" },
    "⁵": { en: "Constant 10 (1-byte shortcut)", zh: "常量 10（单字节缩写）" },
    "⁴": { en: "Constant 16 (1-byte shortcut)", zh: "常量 16（单字节缩写）" },
    "M": { en: "1-indexed maximal indices (argmax)", zh: "返回最大值位置（1 起始）" },
    "’": { en: "Decrement by 1 (to 0-indexed class)", zh: "减 1（转为 0 起始类别索引）" },
  };

  // Application state
  const state = {
    lang: "en",
    modelsPayload: null,
    activeTaskId: "mnist96",
    activeTier: "baseline",
    sampleFilter: "all",
    activeSampleIdx: 0,
    predViewMode: "auto", // "auto" | "glyph" | "bars"
    isDrawing: false,
    isErasing: false,
    lastPt: null,
    isAnimating: false,
    animRafId: null,
    autoShowBars: false,
    settleTimer: null,
    pixels: new Uint8Array(784),
    lastEval: null,
    cliAvailable: false,
  };

  // Cached DOM references
  const dom = {
    taskTabs: document.getElementById("task-tabs"),
    tierBar: document.getElementById("tier-bar"),
    pendingBanner: document.getElementById("pending-banner"),
    pendingBannerText: document.getElementById("pending-banner-text"),
    headlinePrefix: document.getElementById("headline-prefix"),
    headlineConnector: document.getElementById("headline-connector"),
    headlineBytes: document.getElementById("headline-bytes"),
    heroSubtitle: document.getElementById("hero-subtitle"),
    heroAccuracy: document.getElementById("hero-accuracy"),
    heroAccuracyLabel: document.getElementById("hero-accuracy-label"),
    heroSplitBadges: document.getElementById("hero-split-badges"),
    drawCanvas: document.getElementById("draw-canvas"),
    canvasEmptyHint: document.getElementById("canvas-empty-hint"),
    featureGrid: document.getElementById("feature-grid"),
    featureCountLabel: document.getElementById("feature-count-label"),
    featureArchHint: document.getElementById("feature-arch-hint"),
    predictionFrame: document.getElementById("prediction-frame"),
    barsView: document.getElementById("bars-view"),
    probBars: document.getElementById("prob-bars"),
    glyphView: document.getElementById("glyph-view"),
    giantGlyph: document.getElementById("giant-glyph"),
    glyphMeta: document.getElementById("glyph-meta"),
    glyphLangBadge: document.getElementById("glyph-lang-badge"),
    glyphConf: document.getElementById("glyph-conf"),
    glyphLatency: document.getElementById("glyph-latency"),
    topkStrip: document.getElementById("topk-strip"),
    btnAnimate: document.getElementById("btn-animate"),
    btnCenter: document.getElementById("btn-center"),
    btnClear: document.getElementById("btn-clear"),
    btnVerifyCli: document.getElementById("btn-verify-cli"),
    btnRescan: document.getElementById("btn-rescan"),
    btnPendingRescan: document.getElementById("btn-pending-rescan"),
    btnCopyCode: document.getElementById("btn-copy-code"),
    btnDownloadJelly: document.getElementById("btn-download-jelly"),
    cliBadge: document.getElementById("cli-badge"),
    jellyFilename: document.getElementById("jelly-filename"),
    archTags: document.getElementById("arch-tags"),
    byteBreakdown: document.getElementById("byte-breakdown"),
    jellyCodeGrid: document.getElementById("jelly-code-grid"),
    dissectionBox: document.getElementById("dissection-box"),
    dissectionList: document.getElementById("dissection-list"),
    scoreSummary: document.getElementById("score-summary"),
    sampleFilters: document.getElementById("sample-filters"),
    sampleStrip: document.getElementById("sample-strip"),
    hoverTooltip: document.getElementById("hover-tooltip"),
  };

  const drawCtx = dom.drawCanvas.getContext("2d");

  function t(key) {
    return (I18N[state.lang] && I18N[state.lang][key]) || I18N.en[key] || key;
  }

  function activeTask() {
    if (!state.modelsPayload) return null;
    return state.modelsPayload.tasks.find((item) => item.id === state.activeTaskId) || null;
  }

  function activeCheckpoint() {
    const task = activeTask();
    if (!task || !task.tiers || task.tiers.length === 0) return null;
    return task.tiers.find((item) => item.tier === state.activeTier) || task.tiers[0];
  }

  function formatPct(rate, digits = 2) {
    if (rate == null || !Number.isFinite(rate)) return "—";
    return `${(rate * 100).toFixed(digits)}%`;
  }

  function isCjkChar(ch) {
    return /[\u3400-\u9fff]/.test(String(ch || ""));
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function applyStaticI18n() {
    document.documentElement.lang = state.lang === "zh" ? "zh-CN" : "en";
    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const key = el.getAttribute("data-i18n");
      if (key) el.textContent = t(key);
    });
    document.querySelectorAll(".lang-btn").forEach((btn) => {
      const active = btn.dataset.lang === state.lang;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", String(active));
    });
  }

  // ---------------------------------------------------------------------------
  // Canvas Rendering & Drawing
  // ---------------------------------------------------------------------------

  function renderCanvas(tracerCoord = null) {
    const W = dom.drawCanvas.width;
    const H = dom.drawCanvas.height;
    const cell = W / 28;
    drawCtx.fillStyle = "#ffffff";
    drawCtx.fillRect(0, 0, W, H);

    let inkSum = 0;
    for (let r = 0; r < 28; r++) {
      for (let c = 0; c < 28; c++) {
        const v = state.pixels[r * 28 + c];
        if (v > 0) {
          inkSum += v;
          const g = 255 - v;
          drawCtx.fillStyle = `rgb(${g},${g},${g})`;
          drawCtx.fillRect(c * cell, r * cell, Math.ceil(cell), Math.ceil(cell));
        }
      }
    }

    if (tracerCoord) {
      const cx = (tracerCoord.c + 0.5) * cell;
      const cy = (tracerCoord.r + 0.5) * cell;
      drawCtx.save();
      drawCtx.beginPath();
      drawCtx.arc(cx, cy, cell * 0.72, 0, Math.PI * 2);
      drawCtx.fillStyle = "#ffffff";
      drawCtx.fill();
      drawCtx.lineWidth = 2.8;
      drawCtx.strokeStyle = "#1a4cff";
      drawCtx.stroke();
      drawCtx.restore();
    }

    dom.canvasEmptyHint.hidden = inkSum > 0;
  }

  function paintBrushAt(gx, gy, erase = false) {
    const radius = erase ? 2.1 : 1.45;
    const rMin = Math.max(0, Math.floor(gy - radius - 1));
    const rMax = Math.min(27, Math.ceil(gy + radius + 1));
    const cMin = Math.max(0, Math.floor(gx - radius - 1));
    const cMax = Math.min(27, Math.ceil(gx + radius + 1));

    for (let r = rMin; r <= rMax; r++) {
      for (let c = cMin; c <= cMax; c++) {
        const d = Math.hypot(r + 0.5 - gy, c + 0.5 - gx);
        if (d <= radius + 0.65) {
          const idx = r * 28 + c;
          if (erase) {
            state.pixels[idx] = 0;
          } else {
            const strength = Math.max(0, Math.min(1, (radius + 0.65 - d) / 1.25));
            const val = Math.round(strength * 255);
            if (val > state.pixels[idx]) state.pixels[idx] = val;
          }
        }
      }
    }
  }

  function paintStrokeSegment(p0, p1, erase = false) {
    const dist = Math.hypot(p1.x - p0.x, p1.y - p0.y);
    const steps = Math.max(1, Math.ceil(dist * 3));
    for (let i = 0; i <= steps; i++) {
      const f = i / steps;
      paintBrushAt(p0.x + (p1.x - p0.x) * f, p0.y + (p1.y - p0.y) * f, erase);
    }
  }

  function eventToGridCoord(evt) {
    const rect = dom.drawCanvas.getBoundingClientRect();
    const x = ((evt.clientX - rect.left) / rect.width) * 28;
    const y = ((evt.clientY - rect.top) / rect.height) * 28;
    return { x, y };
  }

  function clearCliBadge() {
    dom.cliBadge.hidden = true;
    dom.cliBadge.className = "cli-badge";
    dom.cliBadge.textContent = "";
  }

  function stopAnimation() {
    if (state.animRafId !== null) {
      cancelAnimationFrame(state.animRafId);
      state.animRafId = null;
    }
    if (state.isAnimating) {
      state.isAnimating = false;
      dom.btnAnimate.querySelector("[data-i18n]").textContent = t("btn_animate");
    }
  }

  // ---------------------------------------------------------------------------
  // Live 60fps Inference & Pipeline Rendering
  // ---------------------------------------------------------------------------

  function featureCellColor(value, maxAbs) {
    if (maxAbs <= 1e-12) return "#e2e8f0";
    const norm = Math.max(-1, Math.min(1, value / maxAbs));
    // Cool editorial slate-indigo diverging ramp matching MNIST-96.jelly aesthetic
    if (norm >= 0) {
      const s = Math.pow(norm, 0.72);
      const r = Math.round(241 - s * (241 - 43));
      const g = Math.round(245 - s * (245 - 88));
      const b = Math.round(252 - s * (252 - 236));
      return `rgb(${r},${g},${b})`;
    }
    const s = Math.pow(-norm, 0.72);
    const r = Math.round(238 - s * (238 - 96));
    const g = Math.round(241 - s * (241 - 110));
    const b = Math.round(246 - s * (246 - 134));
    return `rgb(${r},${g},${b})`;
  }

  function computeFeatureGridDims(count) {
    if (count === 54) return { cols: 9, rows: 6 }; // Exact MNIST-96 6x9 card proportions!
    if (count <= 0) return { cols: 1, rows: 1 };
    const cols = Math.ceil(Math.sqrt(count * 1.35));
    const rows = Math.ceil(count / cols);
    return { cols, rows };
  }

  function buildFeatureGridDom(featureDim) {
    const { cols, rows } = computeFeatureGridDims(featureDim);
    dom.featureGrid.style.gridTemplateColumns = `repeat(${cols}, 1fr)`;
    dom.featureGrid.style.gridTemplateRows = `repeat(${rows}, 1fr)`;
    dom.featureGrid.innerHTML = "";
    const frag = document.createDocumentFragment();
    for (let f = 0; f < featureDim; f++) {
      const cell = document.createElement("div");
      cell.className = "feature-cell";
      cell.dataset.featureIdx = String(f);
      cell.style.backgroundColor = "#e2e8f0";
      cell.addEventListener("mouseenter", (evt) => onFeatureHover(f, evt));
      cell.addEventListener("mousemove", (evt) => positionTooltip(evt));
      cell.addEventListener("mouseleave", onFeatureLeave);
      frag.appendChild(cell);
    }
    dom.featureGrid.appendChild(frag);
  }

  function isCanvasBlank() {
    for (let i = 0; i < 784; i++) {
      if (state.pixels[i] > 0) return false;
    }
    return true;
  }

  function renderPredictionPanel(evalRes, task, ckpt) {
    if (!ckpt || !evalRes || isCanvasBlank()) {
      dom.barsView.hidden = true;
      dom.glyphView.hidden = false;
      dom.predictionFrame.classList.remove("is-bars-active");
      dom.giantGlyph.textContent = !ckpt ? "—" : "·";
      dom.giantGlyph.className = "giant-glyph is-pending";
      dom.glyphMeta.hidden = true;
      dom.topkStrip.innerHTML = "";
      return;
    }

    const showBars =
      state.predViewMode === "bars" ||
      (state.predViewMode === "auto" && state.autoShowBars);

    dom.barsView.hidden = !showBars;
    dom.glyphView.hidden = showBars;
    dom.predictionFrame.classList.toggle("is-bars-active", showBars);

    const names = task.class_names;
    const langs = task.class_languages;
    const predIdx = evalRes.predictedIndex;
    const predLabel = names[predIdx] || String(predIdx);
    const predLang = langs[predIdx] || "en";

    // Update giant glyph
    if (dom.giantGlyph.textContent !== predLabel) {
      dom.giantGlyph.textContent = predLabel;
      // Retrigger subtle pop animation when prediction changes
      dom.glyphView.style.animation = "none";
      void dom.glyphView.offsetWidth;
      dom.glyphView.style.animation = "";
    }
    dom.giantGlyph.className = `giant-glyph${isCjkChar(predLabel) ? " is-cjk" : ""}`;
    dom.glyphMeta.hidden = false;
    dom.glyphLangBadge.textContent = predLang === "zh" ? "中文" : "EN";
    dom.glyphLangBadge.className = `lang-chip${predLang === "zh" ? " lang-chip--zh" : ""}`;
    dom.glyphConf.textContent = formatPct(evalRes.confidence, 1);
    dom.glyphLatency.textContent = `${evalRes.elapsedMs.toFixed(2)} ms`;

    // Rank classes for Top-K & bar chart
    const ranked = evalRes.probabilities
      .map((p, idx) => ({
        idx,
        p,
        logit: evalRes.logits[idx],
        label: names[idx] || String(idx),
        lang: langs[idx] || "en",
      }))
      .sort((a, b) => b.logit - a.logit);

    // Choose bars to display: all 10 for C=10 (preserving 0..9 order like tweet_video.mp4!),
    // or top-10 ranked for C > 10 so every bar & Chinese glyph stays crisp and readable.
    let barItems;
    if (names.length <= 12) {
      barItems = names.map((label, idx) => ({
        idx,
        p: evalRes.probabilities[idx],
        label,
      }));
    } else {
      barItems = ranked.slice(0, 10);
    }

    const maxP = Math.max(0.05, ...barItems.map((b) => b.p));
    dom.probBars.innerHTML = "";
    const barFrag = document.createDocumentFragment();
    for (const item of barItems) {
      const col = document.createElement("div");
      col.className = `prob-col${item.idx === predIdx ? " is-top" : ""}`;
      const track = document.createElement("div");
      track.className = "prob-track";
      const bar = document.createElement("div");
      bar.className = "prob-bar";
      const pct = Math.max(4, Math.round((item.p / maxP) * 100));
      bar.style.height = `${pct}%`;
      track.appendChild(bar);
      const lbl = document.createElement("div");
      lbl.className = "prob-label";
      lbl.textContent = item.label;
      col.appendChild(track);
      col.appendChild(lbl);
      barFrag.appendChild(col);
    }
    dom.probBars.appendChild(barFrag);

    // Top-5 candidate strip
    dom.topkStrip.innerHTML = "";
    const topFrag = document.createDocumentFragment();
    for (let i = 0; i < Math.min(5, ranked.length); i++) {
      const item = ranked[i];
      const pill = document.createElement("span");
      pill.className = `topk-pill${i === 0 ? " is-top" : ""}`;
      pill.innerHTML = `<span class="topk-glyph">${escapeHtml(item.label)}</span><span>${formatPct(
        item.p,
        0
      )}</span>`;
      topFrag.appendChild(pill);
    }
    dom.topkStrip.appendChild(topFrag);
  }

  function runLiveInference() {
    const task = activeTask();
    const ckpt = activeCheckpoint();
    if (!task || !ckpt) {
      state.lastEval = null;
      renderPredictionPanel(null, task, null);
      return;
    }

    const t0 = performance.now();
    const res = Sim.evaluateJelly(state.pixels, ckpt.weights_idx, ckpt.template_cfg);
    res.elapsedMs = performance.now() - t0;
    state.lastEval = res;

    // Update feature heatmap colors in-place (60fps zero DOM churn)
    const cells = dom.featureGrid.children;
    const feats = res.features;
    let maxAbs = 0;
    for (let i = 0; i < feats.length; i++) {
      const a = Math.abs(feats[i]);
      if (a > maxAbs) maxAbs = a;
    }
    const n = Math.min(cells.length, feats.length);
    for (let i = 0; i < n; i++) {
      cells[i].style.backgroundColor = featureCellColor(feats[i], maxAbs);
    }

    renderPredictionPanel(res, task, ckpt);
  }

  // ---------------------------------------------------------------------------
  // Progressive Stroke Reveal Animation (`Animate Sample`)
  // ---------------------------------------------------------------------------

  function orderPixelsAsStrokes(pixels784) {
    const pts = [];
    for (let r = 0; r < 28; r++) {
      for (let c = 0; c < 28; c++) {
        const v = pixels784[r * 28 + c];
        if (v > 10) pts.push({ r, c, v, used: false });
      }
    }
    if (pts.length <= 1) return pts;

    // Start from the topmost-leftmost bright pixel
    let startIdx = 0;
    let bestScore = Infinity;
    for (let i = 0; i < pts.length; i++) {
      const sc = pts[i].r * 1.4 + pts[i].c;
      if (sc < bestScore) {
        bestScore = sc;
        startIdx = i;
      }
    }

    const ordered = [];
    let cur = pts[startIdx];
    cur.used = true;
    ordered.push(cur);

    for (let step = 1; step < pts.length; step++) {
      let nextIdx = -1;
      let bestDist = Infinity;
      for (let i = 0; i < pts.length; i++) {
        if (pts[i].used) continue;
        const dr = pts[i].r - cur.r;
        const dc = pts[i].c - cur.c;
        const d2 = dr * dr + dc * dc;
        if (d2 < bestDist) {
          bestDist = d2;
          nextIdx = i;
          if (d2 <= 1) break;
        }
      }
      if (nextIdx < 0) break;
      cur = pts[nextIdx];
      cur.used = true;
      ordered.push(cur);
    }
    return ordered;
  }

  function animateCurrentPixels(targetPixels784) {
    stopAnimation();
    clearCliBadge();
    const snapshot = Uint8Array.from(targetPixels784);
    const strokes = orderPixelsAsStrokes(snapshot);
    if (strokes.length === 0) {
      state.pixels.set(snapshot);
      renderCanvas();
      runLiveInference();
      return;
    }

    state.isAnimating = true;
    state.autoShowBars = true;
    dom.btnAnimate.querySelector("[data-i18n]").textContent = t("btn_animating");

    const revealMs = 1100;
    const startTs = performance.now();
    let revealedCount = 0;
    state.pixels.fill(0);

    function frame(now) {
      const progress = Math.min(1, (now - startTs) / revealMs);
      const targetCount = Math.max(1, Math.floor(progress * strokes.length));
      while (revealedCount < targetCount) {
        const pt = strokes[revealedCount];
        state.pixels[pt.r * 28 + pt.c] = pt.v;
        revealedCount++;
      }

      const frontier = progress < 1 ? strokes[Math.min(revealedCount - 1, strokes.length - 1)] : null;
      renderCanvas(frontier);
      runLiveInference();

      if (progress < 1) {
        state.animRafId = requestAnimationFrame(frame);
      } else {
        state.pixels.set(snapshot);
        state.isAnimating = false;
        state.animRafId = null;
        state.autoShowBars = false;
        dom.btnAnimate.querySelector("[data-i18n]").textContent = t("btn_animate");
        renderCanvas(null);
        runLiveInference();
      }
    }

    state.animRafId = requestAnimationFrame(frame);
  }

  // ---------------------------------------------------------------------------
  // Jelly SBCS Byte Inspector & Bidirectional Hover Linking
  // ---------------------------------------------------------------------------

  function classifyCodeToken(pos, ch, ckpt) {
    const wStart = ckpt.weight_start_index;
    const wEnd = ckpt.weight_end_index;
    if (pos >= wStart && pos < wEnd) {
      const wIdx = pos - wStart;
      const effDim = ckpt.effective_feature_dim;
      if (ckpt.template_cfg.pair_mode !== "single" && wIdx >= effDim) {
        return { kind: "weight2", cls: "jelly-byte--weight-pair2", wIdx, featIdx: wIdx - effDim };
      }
      return { kind: "weight", cls: "jelly-byte--weight", wIdx, featIdx: wIdx };
    }
    if (ch === "µ" || ch === "“" || ch === "‘") {
      return { kind: "chain", cls: "jelly-byte--chain", wIdx: null, featIdx: null };
    }
    // Stage 1 gradient & structure tensor ends before first `µ⁹` projection block
    const projIdx = ckpt.prefix_utf8.indexOf("µ⁹");
    if (projIdx >= 0 && pos < projIdx) {
      return { kind: "grad", cls: "jelly-byte--grad", wIdx: null, featIdx: null };
    }
    return { kind: "proj", cls: "jelly-byte--proj", wIdx: null, featIdx: null };
  }

  function setLinkedFeatureHighlight(featIdx) {
    dom.featureGrid.querySelectorAll(".is-linked").forEach((el) => el.classList.remove("is-linked"));
    dom.jellyCodeGrid.querySelectorAll(".is-linked").forEach((el) => el.classList.remove("is-linked"));
    if (featIdx == null) return;
    const fCell = dom.featureGrid.querySelector(`[data-feature-idx="${featIdx}"]`);
    if (fCell) fCell.classList.add("is-linked");
    dom.jellyCodeGrid
      .querySelectorAll(`[data-feat-idx="${featIdx}"]`)
      .forEach((el) => el.classList.add("is-linked"));
  }

  function positionTooltip(evt) {
    const tt = dom.hoverTooltip;
    if (tt.hidden) return;
    const pad = 14;
    const rect = tt.getBoundingClientRect();
    let x = evt.clientX + pad;
    let y = evt.clientY + pad;
    if (x + rect.width > window.innerWidth - 10) {
      x = Math.max(10, evt.clientX - rect.width - pad);
    }
    if (y + rect.height > window.innerHeight - 10) {
      y = Math.max(10, evt.clientY - rect.height - pad);
    }
    tt.style.left = `${x}px`;
    tt.style.top = `${y}px`;
  }

  function hideTooltip() {
    dom.hoverTooltip.hidden = true;
    setLinkedFeatureHighlight(null);
  }

  function describeWeightFormula(wByte, cfg) {
    if (cfg.weight_mode === "pow") return `sin(${wByte}^c)`;
    if (cfg.weight_mode === "mul") return `sin(${wByte}·c)`;
    if (cfg.weight_mode === "mul_sq") return `sin((${wByte}·c)²)`;
    return `sin((${wByte}+c)³)`;
  }

  function getWeightClassContributions(wByte, ckpt, task, signMult = 1.0) {
    const C = ckpt.template_cfg.C;
    const D = Sim.getDictionary(C, ckpt.template_cfg.weight_mode);
    const base = wByte * C;
    const items = [];
    for (let c = 0; c < C; c++) {
      items.push({
        label: task.class_names[c] || String(c),
        val: D[base + c] * signMult,
      });
    }
    items.sort((a, b) => b.val - a.val);
    return {
      topPos: items.slice(0, 3),
      topNeg: items.slice(-3).reverse(),
    };
  }

  function onByteHover(pos, ch, byteVal, tok, evt) {
    const task = activeTask();
    const ckpt = activeCheckpoint();
    if (!task || !ckpt) return;

    const hex = `0x${byteVal.toString(16).toUpperCase().padStart(2, "0")}`;
    const uHex = `U+${ch.codePointAt(0).toString(16).toUpperCase().padStart(4, "0")}`;
    const dispGlyph = ch === " " ? "␠" : ch;

    let html = "";
    if (tok.kind === "weight" || tok.kind === "weight2") {
      setLinkedFeatureHighlight(tok.featIdx);
      const isSecond = tok.kind === "weight2";
      const pm = ckpt.template_cfg.pair_mode;
      const mult = isSecond ? (pm === "signed" ? -1.0 : pm === "half" ? 0.5 : 1.0) : 1.0;
      const { topPos, topNeg } = getWeightClassContributions(byteVal, ckpt, task, mult);
      const featVal =
        state.lastEval && state.lastEval.features[tok.featIdx] != null
          ? state.lastEval.features[tok.featIdx].toExponential(2)
          : "—";
      const formula = describeWeightFormula(byteVal, ckpt.template_cfg);
      const multTag = isSecond ? (pm === "signed" ? " (−1×)" : pm === "half" ? " (+0.5×)" : " (+1×)") : "";
      const specialNote =
        byteVal === 32
          ? `<div class="tt-meta">${escapeHtml(t("tt_space_hint"))}</div>`
          : byteVal === 127
          ? `<div class="tt-meta">${escapeHtml(t("tt_newline_hint"))}</div>`
          : "";

      html = `
        <div class="tt-head">
          <span class="tt-glyph tt-glyph--weight">${escapeHtml(dispGlyph)}</span>
          <div>
            <div class="tt-title">${escapeHtml(
              isSecond ? t("tt_pair_byte2") : t("tt_weight_byte")
            )} #${tok.wIdx} → f[${tok.featIdx}]${multTag}</div>
            <div class="tt-meta">Byte #${pos} / ${ckpt.total_bytes} · SBCS ${hex} (${byteVal}) · ${uHex}</div>
          </div>
        </div>
        <div class="tt-desc">Codebook: <code>${escapeHtml(formula)}</code> · f[${tok.featIdx}] = ${featVal}</div>
        ${specialNote}
        <div class="tt-weights">
          <div class="tt-pos">+ ${escapeHtml(t("tt_boosts"))}: ${topPos
        .map((x) => `${escapeHtml(x.label)} (${x.val >= 0 ? "+" : ""}${x.val.toFixed(2)})`)
        .join("  ")}</div>
          <div class="tt-neg">− ${escapeHtml(t("tt_suppresses"))}: ${topNeg
        .map((x) => `${escapeHtml(x.label)} (${x.val >= 0 ? "+" : ""}${x.val.toFixed(2)})`)
        .join("  ")}</div>
        </div>
      `;
    } else {
      const gloss = ATOM_GLOSSARY[ch];
      const desc = gloss
        ? gloss[state.lang] || gloss.en
        : /^\d$/.test(ch)
        ? state.lang === "zh"
          ? `十进制数字字面量 (${ch})`
          : `Numeric literal digit (${ch})`
        : state.lang === "zh"
        ? `Jelly SBCS 原子 (${uHex})`
        : `Jelly SBCS atom (${uHex})`;

      html = `
        <div class="tt-head">
          <span class="tt-glyph">${escapeHtml(dispGlyph)}</span>
          <div>
            <div class="tt-title">${escapeHtml(t("tt_code_atom"))}</div>
            <div class="tt-meta">Byte #${pos} / ${ckpt.total_bytes} · SBCS ${hex} (${byteVal}) · ${uHex}</div>
          </div>
        </div>
        <div class="tt-desc">${escapeHtml(desc)}</div>
      `;
    }

    dom.hoverTooltip.innerHTML = html;
    dom.hoverTooltip.hidden = false;
    positionTooltip(evt);
  }

  function onFeatureHover(featIdx, evt) {
    const ckpt = activeCheckpoint();
    if (!ckpt) return;
    setLinkedFeatureHighlight(featIdx);
    const val =
      state.lastEval && state.lastEval.features[featIdx] != null
        ? state.lastEval.features[featIdx]
        : 0;
    const w1 = ckpt.weights_idx[featIdx];
    const g1 = Sim.CODE_PAGE[w1] === " " ? "␠" : Sim.CODE_PAGE[w1];
    let pairHtml = "";
    if (ckpt.template_cfg.pair_mode !== "single") {
      const w2 = ckpt.weights_idx[ckpt.effective_feature_dim + featIdx];
      const g2 = Sim.CODE_PAGE[w2] === " " ? "␠" : Sim.CODE_PAGE[w2];
      pairHtml = ` + <code>${escapeHtml(g2)}</code> (${w2}, ${ckpt.template_cfg.pair_mode})`;
    }
    dom.hoverTooltip.innerHTML = `
      <div class="tt-head">
        <span class="tt-glyph tt-glyph--weight">f${featIdx}</span>
        <div>
          <div class="tt-title">${escapeHtml(t("tt_feature"))} #${featIdx}</div>
          <div class="tt-meta">val = ${val.toExponential(3)}</div>
        </div>
      </div>
      <div class="tt-desc">${escapeHtml(t("tt_weight_byte"))}: <code>${escapeHtml(
      g1
    )}</code> (${w1})${pairHtml}</div>
    `;
    dom.hoverTooltip.hidden = false;
    positionTooltip(evt);
  }

  function onFeatureLeave() {
    hideTooltip();
  }

  function buildDynamicDissection(ckpt) {
    if (ckpt.dissection && ckpt.dissection.length > 0) {
      return ckpt.dissection;
    }
    const cfg = ckpt.template_cfg;
    const rows = [
      {
        code: cfg.channels === "4ch" ? ",Zµ+ƝZIḊ¹Zƭ)ŒċP€¶²ṭÇ" : ",Zµ+ƝZIḊ¹Zƭ)ŒċP€",
        role:
          state.lang === "zh"
            ? `提取中心差分梯度 (gy, gx) 与 ${cfg.channels === "4ch" ? "4 通道 [gy², gy·gx, gx², I²]" : "3 通道 [gy², gy·gx, gx²]"} 结构张量。`
            : `Compute central-difference gradients (gy, gx) and ${cfg.channels} oriented structure tensor.`,
      },
      {
        code: `µ⁹×þ${cfg.K}÷${cfg.div}ÆSḋ€µ⁺`,
        role:
          state.lang === "zh"
            ? `零参数 ${cfg.K}×${cfg.K} 维正弦空间频率双轴投影（分母 ${cfg.div}）。`
            : `Parameter-free 2D ${cfg.K}×${cfg.K} sinusoidal spatial-frequency projection (divisor ${cfg.div}).`,
      },
    ];
    if (cfg.elm_hidden > 0) {
      rows.push({
        code: `µ⁹+þ${cfg.elm_hidden}*3ÆSḋ¹»0${cfg.elm_mode === "skip" ? ";⁸" : ""}`,
        role:
          state.lang === "zh"
            ? `零权重字节固定混沌 ReLU ELM 隐藏层（${cfg.elm_hidden} 维，模式 ${cfg.elm_mode}）。`
            : `Zero-weight-byte chaotic ReLU ELM expansion (${cfg.elm_hidden} hidden units, mode=${cfg.elm_mode}).`,
      });
    }
    if (cfg.bias) {
      rows.push({
        code: "µASṭ",
        role:
          state.lang === "zh"
            ? "追加尺度匹配的 L1 偏置项 sum(|x|)。"
            : "Append scale-matched strictly-positive L1 bias sum(|x|).",
      });
    }
    rows.push({
      code: `“<${ckpt.weight_bytes}B>‘ … ḋFM’`,
      role:
        state.lang === "zh"
          ? `${ckpt.weight_bytes} 个离散权重字节（模式 ${cfg.weight_mode}/${cfg.pair_mode}）生成 ${cfg.C} 类混沌码本并执行截断内积与 argmax。`
          : `${ckpt.weight_bytes} discrete weight bytes (${cfg.weight_mode}/${cfg.pair_mode}) expand into ${cfg.C}-class chaotic vectors for truncated dot-product readout.`,
    });
    return rows;
  }

  function renderJellyInspector(ckpt) {
    if (!ckpt) {
      dom.jellyFilename.textContent = "—";
      dom.archTags.innerHTML = "";
      dom.byteBreakdown.innerHTML = "";
      dom.btnCopyCode.disabled = true;
      dom.btnDownloadJelly.style.pointerEvents = "none";
      dom.btnDownloadJelly.style.opacity = "0.45";
      dom.jellyCodeGrid.innerHTML = `<div class="jelly-code-empty">${escapeHtml(
        t("pending_code")
      )}</div>`;
      dom.dissectionBox.hidden = true;
      return;
    }

    const cfg = ckpt.template_cfg;
    dom.jellyFilename.textContent = ckpt.filename;
    dom.btnCopyCode.disabled = false;
    dom.btnDownloadJelly.style.pointerEvents = "";
    dom.btnDownloadJelly.style.opacity = "";
    dom.btnDownloadJelly.href = `/api/models/${ckpt.task_id}/${ckpt.tier}/download`;
    dom.btnDownloadJelly.setAttribute("download", ckpt.filename);

    // Architecture tags
    const tags = [
      `C=${cfg.C}`,
      cfg.channels,
      `K=${cfg.K}/${cfg.div}`,
      cfg.weight_mode,
      cfg.pair_mode === "single" ? "1B/feat" : `2B ${cfg.pair_mode}`,
    ];
    if (cfg.elm_hidden > 0) tags.push(`ELM ${cfg.elm_hidden} (${cfg.elm_mode})`);
    if (cfg.bias) tags.push("L1 bias");
    dom.archTags.innerHTML = tags.map((x) => `<span class="arch-tag">${escapeHtml(x)}</span>`).join("");

    dom.byteBreakdown.innerHTML = `
      <span class="bb-code">${ckpt.code_bytes} ${escapeHtml(t("code_bytes_unit"))}</span>
      <span class="bb-plus">+</span>
      <span class="bb-weight">${ckpt.weight_bytes} ${escapeHtml(t("weight_bytes_unit"))}</span>
    `;

    // Render syntax-colored byte cells
    dom.jellyCodeGrid.innerHTML = "";
    dom.jellyCodeGrid.classList.toggle("is-dense", ckpt.total_bytes > 180);
    const frag = document.createDocumentFragment();
    const chars = Array.from(ckpt.utf8_code);
    const sbcs = ckpt.sbcs_bytes;

    for (let pos = 0; pos < chars.length; pos++) {
      const ch = chars[pos];
      const byteVal = sbcs[pos];
      const tok = classifyCodeToken(pos, ch, ckpt);
      const span = document.createElement("span");
      span.className = `jelly-byte ${tok.cls}${ch === " " ? " jelly-byte--space" : ""}`;
      span.textContent = ch === " " ? "\u00a0" : ch;
      if (tok.featIdx !== null) {
        span.dataset.featIdx = String(tok.featIdx);
      }
      span.addEventListener("mouseenter", (evt) => onByteHover(pos, ch, byteVal, tok, evt));
      span.addEventListener("mousemove", (evt) => positionTooltip(evt));
      span.addEventListener("mouseleave", hideTooltip);
      frag.appendChild(span);
    }
    dom.jellyCodeGrid.appendChild(frag);

    // Dissection accordion
    const dissection = buildDynamicDissection(ckpt);
    dom.dissectionBox.hidden = false;
    dom.dissectionList.innerHTML = dissection
      .map(
        (row) => `
      <div class="dissection-row">
        <code class="dissection-code">${escapeHtml(row.code)}</code>
        <div class="dissection-role">${escapeHtml(row.role)}</div>
      </div>
    `
      )
      .join("");
  }

  // ---------------------------------------------------------------------------
  // Sample Selector Strip & Thumbnails
  // ---------------------------------------------------------------------------

  function drawSampleThumb(canvasEl, pixels28x28) {
    const ctx = canvasEl.getContext("2d");
    const imgData = ctx.createImageData(28, 28);
    const data = imgData.data;
    for (let r = 0; r < 28; r++) {
      const row = pixels28x28[r];
      for (let c = 0; c < 28; c++) {
        const v = row[c] || 0;
        const g = 255 - v;
        const off = (r * 28 + c) * 4;
        data[off] = g;
        data[off + 1] = g;
        data[off + 2] = g;
        data[off + 3] = 255;
      }
    }
    ctx.putImageData(imgData, 0, 0);
  }

  function flatten28x28ToUint8(pixels28x28) {
    const out = new Uint8Array(784);
    for (let r = 0; r < 28; r++) {
      const row = pixels28x28[r];
      const off = r * 28;
      for (let c = 0; c < 28; c++) {
        out[off + c] = row[c] || 0;
      }
    }
    return out;
  }

  function loadSample(sampleIdx, { animate = false } = {}) {
    const task = activeTask();
    if (!task || !task.samples || !task.samples[sampleIdx]) return;
    state.activeSampleIdx = sampleIdx;
    const flat = flatten28x28ToUint8(task.samples[sampleIdx].pixels);

    dom.sampleStrip.querySelectorAll(".sample-tile").forEach((tile) => {
      tile.classList.toggle("is-active", Number(tile.dataset.sampleIdx) === sampleIdx);
    });

    clearCliBadge();
    if (animate) {
      animateCurrentPixels(flat);
    } else {
      stopAnimation();
      state.autoShowBars = false;
      state.pixels.set(flat);
      renderCanvas();
      runLiveInference();
    }
  }

  function renderSampleStrip(task) {
    const samples = task ? task.samples || [] : [];
    const hasBothLangs = task && task.en_classes > 0 && task.zh_classes > 0;
    dom.sampleFilters.hidden = !hasBothLangs;
    if (!hasBothLangs) state.sampleFilter = "all";

    dom.sampleFilters.querySelectorAll(".filter-pill").forEach((pill) => {
      pill.classList.toggle("is-active", pill.dataset.filter === state.sampleFilter);
    });

    dom.sampleStrip.innerHTML = "";
    const frag = document.createDocumentFragment();
    samples.forEach((sample, idx) => {
      if (state.sampleFilter !== "all" && sample.language !== state.sampleFilter) {
        return;
      }
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `sample-tile${idx === state.activeSampleIdx ? " is-active" : ""}`;
      btn.dataset.sampleIdx = String(idx);
      btn.title = `${sample.label} (${sample.language.toUpperCase()})`;

      const thumb = document.createElement("canvas");
      thumb.className = "sample-thumb";
      thumb.width = 28;
      thumb.height = 28;
      drawSampleThumb(thumb, sample.pixels);

      const lbl = document.createElement("span");
      lbl.className = "sample-tile-label";
      lbl.textContent = sample.label;

      btn.appendChild(thumb);
      btn.appendChild(lbl);
      btn.addEventListener("click", () => loadSample(idx, { animate: false }));
      frag.appendChild(btn);
    });
    dom.sampleStrip.appendChild(frag);
  }

  // ---------------------------------------------------------------------------
  // Task & Tier Switcher + Card Header Rendering
  // ---------------------------------------------------------------------------

  function renderTaskAndTierControls() {
    if (!state.modelsPayload) return;
    const tasks = state.modelsPayload.tasks;

    dom.taskTabs.innerHTML = "";
    for (const task of tasks) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.role = "tab";
      btn.className = `task-tab${task.id === state.activeTaskId ? " is-active" : ""}`;
      btn.setAttribute("aria-selected", String(task.id === state.activeTaskId));

      const dotCls = task.status === "ready" ? "dot--live" : "dot--pending";
      const name = state.lang === "zh" ? task.short_zh : task.short_en;
      let meta = t("status_pending");
      if (task.status === "ready" && task.tiers.length > 0) {
        const minB = Math.min(...task.tiers.map((x) => x.total_bytes));
        const maxB = Math.max(...task.tiers.map((x) => x.total_bytes));
        meta = minB === maxB ? `${minB}B` : `${minB}–${maxB}B`;
      }

      btn.innerHTML = `
        <span class="dot ${dotCls}"></span>
        <span>${escapeHtml(name)}</span>
        <span class="task-tab__meta">${escapeHtml(meta)}</span>
      `;
      btn.addEventListener("click", () => selectTask(task.id));
      dom.taskTabs.appendChild(btn);
    }

    const task = activeTask();
    dom.tierBar.innerHTML = "";
    if (task && task.tiers && task.tiers.length > 0) {
      for (const tierObj of task.tiers) {
        const pill = document.createElement("button");
        pill.type = "button";
        pill.className = `tier-pill${tierObj.tier === state.activeTier ? " is-active" : ""}`;
        const lbl = state.lang === "zh" ? tierObj.label_zh : tierObj.label_en;
        const acc = tierObj.metrics && tierObj.metrics.test_acc != null
          ? formatPct(tierObj.metrics.test_acc, 1)
          : "";
        pill.innerHTML = `
          <span>${escapeHtml(lbl)}</span>
          <span>· ${tierObj.total_bytes}B</span>
          ${acc ? `<span class="tier-pill__acc">${escapeHtml(acc)}</span>` : ""}
        `;
        pill.addEventListener("click", () => selectTier(tierObj.tier));
        dom.tierBar.appendChild(pill);
      }
    }
  }

  function renderHeaderAndFooter() {
    const task = activeTask();
    const ckpt = activeCheckpoint();
    if (!task) return;

    // Pending banner
    if (task.status !== "ready" || !ckpt) {
      dom.pendingBanner.hidden = false;
      dom.pendingBannerText.textContent =
        state.lang === "zh" ? task.status_message_zh : task.status_message_en;
    } else {
      dom.pendingBanner.hidden = true;
    }

    // Headline
    dom.headlinePrefix.textContent = state.lang === "zh" ? task.headline_zh : task.headline_en;
    dom.headlineConnector.textContent = t("headline_in");
    dom.headlineBytes.textContent = ckpt
      ? `${ckpt.total_bytes} ${t("bytes_unit")}`
      : t("pending_bytes");
    dom.heroSubtitle.textContent = state.lang === "zh" ? task.subtitle_zh : task.subtitle_en;

    // Accuracy hero block
    const m = ckpt ? ckpt.metrics || {} : {};
    dom.heroAccuracy.textContent = ckpt ? formatPct(m.test_acc, 2) : "—";
    dom.heroSplitBadges.innerHTML = "";
    if (ckpt) {
      const chips = [];
      if (m.test_en_acc != null && task.zh_classes > 0) {
        chips.push(`EN ${formatPct(m.test_en_acc, 1)}`);
      }
      if (m.test_zh_acc != null) {
        chips.push(`中文 ${formatPct(m.test_zh_acc, 1)}`);
      }
      if (m.en_full_test_acc != null && task.id !== "mnist96") {
        chips.push(`Full EN ${formatPct(m.en_full_test_acc, 1)}`);
      }
      dom.heroSplitBadges.innerHTML = chips
        .map((c) => `<span class="split-chip">${escapeHtml(c)}</span>`)
        .join("");
    }

    // Feature caption
    if (ckpt) {
      const cfg = ckpt.template_cfg;
      dom.featureCountLabel.textContent = `${ckpt.effective_feature_dim} ${t("features_unit")}`;
      dom.featureArchHint.textContent = `${cfg.channels} · K=${cfg.K} · ${cfg.weight_mode}`;
      buildFeatureGridDom(ckpt.effective_feature_dim);
    } else {
      dom.featureCountLabel.textContent = `— ${t("features_unit")}`;
      dom.featureArchHint.textContent = "";
      dom.featureGrid.innerHTML = "";
    }

    // Score footer summary
    if (!ckpt) {
      dom.scoreSummary.textContent = t("pending_score");
    } else if (m.test_correct != null && m.test_total != null) {
      dom.scoreSummary.textContent = `${Number(m.test_correct).toLocaleString()} / ${Number(
        m.test_total
      ).toLocaleString()} ${t("correct_suffix")}`;
    } else if (m.test_acc != null) {
      dom.scoreSummary.textContent = `${formatPct(m.test_acc, 2)} ${t("test_accuracy")}`;
    } else {
      dom.scoreSummary.textContent = `${ckpt.total_bytes} ${t("bytes_unit")}`;
    }

    dom.btnVerifyCli.disabled = !ckpt;
    dom.btnAnimate.disabled = !(task.samples && task.samples.length > 0);
  }

  function selectTask(taskId, { preserveCanvas = false } = {}) {
    stopAnimation();
    clearCliBadge();
    state.activeTaskId = taskId;
    const task = activeTask();
    if (!task) return;
    state.activeTier = task.default_tier || (task.tiers[0] ? task.tiers[0].tier : null);
    state.sampleFilter = "all";
    state.activeSampleIdx = 0;

    renderTaskAndTierControls();
    renderHeaderAndFooter();
    renderJellyInspector(activeCheckpoint());
    renderSampleStrip(task);

    if (!preserveCanvas && task.samples && task.samples.length > 0) {
      loadSample(0, { animate: false });
    } else {
      renderCanvas();
      runLiveInference();
    }
  }

  function selectTier(tier) {
    stopAnimation();
    clearCliBadge();
    state.activeTier = tier;
    renderTaskAndTierControls();
    renderHeaderAndFooter();
    renderJellyInspector(activeCheckpoint());
    runLiveInference();
  }

  // ---------------------------------------------------------------------------
  // Server API Integration (`/api/models` and `/api/predict?verify_cli=true`)
  // ---------------------------------------------------------------------------

  async function fetchModels({ rescan = false, initial = false } = {}) {
    const url = rescan ? "/api/models?rescan=1" : "/api/models";
    const resp = await fetch(url, { cache: "no-store" });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const payload = await resp.json();
    state.modelsPayload = payload;
    state.cliAvailable = Boolean(payload.jelly_cli_available);

    // Preserve active task if still valid; keep active tier if present
    const existingTask = activeTask();
    if (!existingTask) {
      state.activeTaskId = payload.tasks[0].id;
    }
    const task = activeTask();
    if (task && (!task.tiers.some((x) => x.tier === state.activeTier))) {
      state.activeTier = task.default_tier || (task.tiers[0] ? task.tiers[0].tier : null);
    }

    renderTaskAndTierControls();
    renderHeaderAndFooter();
    renderJellyInspector(activeCheckpoint());
    renderSampleStrip(task);

    if (initial && task && task.samples && task.samples.length > 0) {
      // Load sample 0 (or digit 9 if available on MNIST-96 to echo the opening frame!)
      const startIdx = task.id === "mnist96" && task.samples.length >= 10 ? 9 : 0;
      loadSample(startIdx, { animate: false });
    } else {
      renderCanvas();
      runLiveInference();
    }
  }

  async function verifyInJellyCli() {
    const ckpt = activeCheckpoint();
    if (!ckpt) return;

    dom.cliBadge.hidden = false;
    dom.cliBadge.className = "cli-badge is-loading";
    dom.cliBadge.textContent = t("cli_checking");
    dom.btnVerifyCli.disabled = true;

    // Convert flat Uint8Array(784) to 28x28 nested list
    const grid = [];
    for (let r = 0; r < 28; r++) {
      grid.push(Array.from(state.pixels.subarray(r * 28, (r + 1) * 28)));
    }

    try {
      const resp = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model_id: ckpt.model_id,
          image: grid,
          verify_cli: true,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.error || `HTTP ${resp.status}`);
      }
      const cv = data.cli_verification;
      if (cv && cv.verified) {
        const jsPred = state.lastEval ? state.lastEval.predictedIndex : data.predicted_index;
        const exact = cv.matches_python && cv.cli_predicted_index === jsPred;
        dom.cliBadge.className = `cli-badge${exact ? "" : " is-error"}`;
        dom.cliBadge.textContent = exact
          ? `✓ ${t("cli_match")}: ${cv.cli_predicted_label} (${cv.cli_latency_ms.toFixed(0)} ms · ${cv.sbcs_bytes}B)`
          : `✗ ${t("cli_mismatch")}: CLI=${cv.cli_predicted_label} vs JS=${jsPred}`;
      } else {
        dom.cliBadge.className = "cli-badge is-error";
        dom.cliBadge.textContent = `${t("cli_unavailable")}: ${(cv && cv.error) || "error"}`;
      }
    } catch (err) {
      dom.cliBadge.className = "cli-badge is-error";
      dom.cliBadge.textContent = `${t("cli_unavailable")}: ${err.message}`;
    } finally {
      dom.btnVerifyCli.disabled = !activeCheckpoint();
    }
  }

  // ---------------------------------------------------------------------------
  // Event Binding
  // ---------------------------------------------------------------------------

  function bindEvents() {
    // Language switch
    document.querySelectorAll(".lang-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.lang = btn.dataset.lang;
        applyStaticI18n();
        renderTaskAndTierControls();
        renderHeaderAndFooter();
        renderJellyInspector(activeCheckpoint());
        runLiveInference();
      });
    });

    // Prediction display mode toggle
    document.querySelectorAll(".view-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        state.predViewMode = pill.dataset.mode;
        document.querySelectorAll(".view-pill").forEach((p) => {
          p.classList.toggle("is-active", p.dataset.mode === state.predViewMode);
        });
        renderPredictionPanel(state.lastEval, activeTask(), activeCheckpoint());
      });
    });

    // Sample language filter
    dom.sampleFilters.querySelectorAll(".filter-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        state.sampleFilter = pill.dataset.filter;
        renderSampleStrip(activeTask());
      });
    });

    // Interactive drawing with Pointer Events (mouse + pen + touch)
    dom.drawCanvas.addEventListener("contextmenu", (e) => e.preventDefault());
    dom.drawCanvas.addEventListener("pointerdown", (e) => {
      stopAnimation();
      clearCliBadge();
      if (state.settleTimer) clearTimeout(state.settleTimer);
      state.isDrawing = true;
      state.isErasing = e.button === 2 || e.buttons === 2;
      state.autoShowBars = true;
      dom.drawCanvas.setPointerCapture(e.pointerId);
      const pt = eventToGridCoord(e);
      state.lastPt = pt;
      paintBrushAt(pt.x, pt.y, state.isErasing);
      renderCanvas();
      runLiveInference();
    });

    dom.drawCanvas.addEventListener("pointermove", (e) => {
      if (!state.isDrawing) return;
      const pt = eventToGridCoord(e);
      paintStrokeSegment(state.lastPt || pt, pt, state.isErasing);
      state.lastPt = pt;
      renderCanvas();
      runLiveInference();
    });

    const endStroke = () => {
      if (!state.isDrawing) return;
      state.isDrawing = false;
      state.lastPt = null;
      // Settle smoothly from live probability bars into giant cobalt glyph
      if (state.settleTimer) clearTimeout(state.settleTimer);
      state.settleTimer = setTimeout(() => {
        state.autoShowBars = false;
        renderPredictionPanel(state.lastEval, activeTask(), activeCheckpoint());
      }, 420);
    };
    dom.drawCanvas.addEventListener("pointerup", endStroke);
    dom.drawCanvas.addEventListener("pointercancel", endStroke);

    // Canvas buttons
    dom.btnClear.addEventListener("click", () => {
      stopAnimation();
      clearCliBadge();
      state.pixels.fill(0);
      state.autoShowBars = false;
      renderCanvas();
      runLiveInference();
    });

    dom.btnCenter.addEventListener("click", () => {
      stopAnimation();
      clearCliBadge();
      const task = activeTask();
      const innerBox = task ? task.inner_box || 20 : 20;
      const centered = Sim.autoCenterImage(state.pixels, innerBox);
      state.pixels.set(centered);
      renderCanvas();
      runLiveInference();
    });

    dom.btnAnimate.addEventListener("click", () => {
      // Animate current canvas if non-empty, otherwise animate active sample
      let hasInk = false;
      for (let i = 0; i < 784; i++) {
        if (state.pixels[i] > 10) {
          hasInk = true;
          break;
        }
      }
      if (hasInk) {
        animateCurrentPixels(state.pixels);
      } else {
        const task = activeTask();
        if (task && task.samples && task.samples[state.activeSampleIdx]) {
          animateCurrentPixels(flatten28x28ToUint8(task.samples[state.activeSampleIdx].pixels));
        }
      }
    });

    dom.btnVerifyCli.addEventListener("click", verifyInJellyCli);

    const onRescan = async () => {
      dom.btnRescan.disabled = true;
      try {
        await fetchModels({ rescan: true, initial: false });
      } finally {
        dom.btnRescan.disabled = false;
      }
    };
    dom.btnRescan.addEventListener("click", onRescan);
    dom.btnPendingRescan.addEventListener("click", onRescan);

    dom.btnCopyCode.addEventListener("click", async () => {
      const ckpt = activeCheckpoint();
      if (!ckpt) return;
      try {
        await navigator.clipboard.writeText(ckpt.utf8_code);
        const span = dom.btnCopyCode.querySelector("[data-i18n]");
        span.textContent = t("btn_copied");
        setTimeout(() => {
          span.textContent = t("btn_copy");
        }, 1200);
      } catch (_err) {
        // Ignore clipboard permission errors in non-HTTPS contexts
      }
    });
  }

  // Boot
  applyStaticI18n();
  bindEvents();
  fetchModels({ rescan: false, initial: true }).catch((err) => {
    dom.pendingBanner.hidden = false;
    dom.pendingBannerText.textContent = `Failed to load /api/models: ${err.message}`;
  });
})();
