/**
 * Bit-exact client-side JavaScript port of `jelly_engine/features.py` & `compiler.py`.
 *
 * Uses ES BigInt integer arithmetic prior to `Math.sin(Number(...))` so every chaotic
 * weight codebook entry (`pow`, `mul`, `mul_sq`, `add_cb`) matches Python's arbitrary-
 * precision `math.sin(int(w) ** c)` to within <= 1 ULP across C = 10, 25, and 52.
 *
 * Works identically in browser (`window.JellySim`) and Node.js (`module.exports`) with
 * zero build tooling or external dependencies.
 */
(function (root, factory) {
  const api = factory();
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  if (root && typeof root === "object") {
    root.JellySim = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const VALID_WEIGHT_ALPHABET_SIZE = 250;
  const SOFTMAX_Z_TEMP = 1.6;

  // Official 256-glyph Jelly SBCS code page (BMP code units, indices 0..255).
  const CODE_PAGE =
    "\u00a1\u00a2\u00a3\u00a4\u00a5\u00a6\u00a9\u00ac\u00ae\u00b5\u00bd\u00bf\u20ac\u00c6\u00c7\u00d0" +
    "\u00d1\u00d7\u00d8\u0152\u00de\u00df\u00e6\u00e7\u00f0\u0131\u0237\u00f1\u00f7\u00f8\u0153\u00fe" +
    " !\"#$%&'()*+,-./0123456789:;<=>?" +
    "@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_" +
    "`abcdefghijklmnopqrstuvwxyz{|}~\u00b6" +
    "\u00b0\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079\u207a\u207b\u207c\u207d\u207e\u0181" +
    "\u0187\u018a\u0191\u0193\u0198\u2c6e\u019d\u01a4\u01ac\u01b2\u0224\u0253\u0188\u0257\u0192\u0260" +
    "\u0266\u0199\u0271\u0272\u01a5\u02a0\u027c\u0282\u01ad\u028b\u0225\u1ea0\u1e04\u1e0c\u1eb8\u1e24" +
    "\u1eca\u1e32\u1e36\u1e42\u1e46\u1ecc\u1e5a\u1e62\u1e6c\u1ee4\u1e7e\u1e88\u1ef4\u1e92\u0226\u1e02" +
    "\u010a\u1e0a\u0116\u1e1e\u0120\u1e22\u0130\u013f\u1e40\u1e44\u022e\u1e56\u1e58\u1e60\u1e6a\u1e86" +
    "\u1e8a\u1e8e\u017b\u1ea1\u1e05\u1e0d\u1eb9\u1e25\u1ecb\u1e33\u1e37\u1e43\u1e47\u1ecd\u1e5b\u1e63" +
    "\u1e6d\u00a7\u00c4\u1e89\u1ef5\u1e93\u0227\u1e03\u010b\u1e0b\u0117\u1e1f\u0121\u1e23\u0140\u1e41" +
    "\u1e45\u022f\u1e57\u1e59\u1e61\u1e6b\u1e87\u1e8b\u1e8f\u017c\u00ab\u00bb\u2018\u2019\u201c\u201d";

  const _basisCache = new Map();
  const _elmCache = new Map();
  const _dictCache = new Map();

  function normalizeConfig(cfg) {
    const c = cfg || {};
    const C = c.C != null ? Number(c.C) : 10;
    const K = c.K != null ? Number(c.K) : 5;
    const div = c.div != null ? Number(c.div) : 11;
    const channels = c.channels || "3ch";
    const F = c.F === undefined ? 54 : c.F === null ? null : Number(c.F);
    const elm_hidden = c.elm_hidden != null ? Number(c.elm_hidden) : 0;
    const elm_mode = c.elm_mode || "skip";
    const bias = Boolean(c.bias);
    const weight_mode = c.weight_mode || "pow";
    const pair_mode = c.pair_mode || "single";
    return { C, K, div, channels, F, elm_hidden, elm_mode, bias, weight_mode, pair_mode };
  }

  function getSpatialBasis(K, div, length = 28) {
    const key = `${K}:${div}:${length}`;
    let cached = _basisCache.get(key);
    if (cached) return cached;
    const B = new Array(K);
    for (let k = 0; k < K; k++) {
      const row = new Float64Array(length);
      for (let i = 0; i < length; i++) {
        row[i] = Math.sin(((k + 1) * (i + 1)) / div);
      }
      B[k] = row;
    }
    _basisCache.set(key, B);
    return B;
  }

  function getElmProjectionMatrix(H, fBase) {
    const key = `${H}:${fBase}`;
    let cached = _elmCache.get(key);
    if (cached) return cached;
    const R = new Array(H);
    for (let h = 1; h <= H; h++) {
      const row = new Float64Array(fBase);
      const bh = BigInt(h);
      for (let i = 1; i <= fBase; i++) {
        const s = BigInt(i) + bh;
        row[i - 1] = Math.sin(Number(s * s * s));
      }
      R[h - 1] = row;
    }
    _elmCache.set(key, R);
    return R;
  }

  /**
   * Compute exact chaotic weight codebook D of shape Float64Array[250 * C] (row-major).
   * Matches `jelly_engine.features.get_dictionary(C, weight_mode)` via ES BigInt.
   */
  function getDictionary(C, weightMode = "pow") {
    const key = `${C}:${weightMode}`;
    let cached = _dictCache.get(key);
    if (cached) return cached;

    if (weightMode === "pow" && C > 128) {
      throw new Error(`weight_mode='pow' overflows float64 for C=${C} > 128`);
    }

    const D = new Float64Array(VALID_WEIGHT_ALPHABET_SIZE * C);
    for (let w = 0; w < VALID_WEIGHT_ALPHABET_SIZE; w++) {
      const bw = BigInt(w);
      const base = w * C;
      if (weightMode === "pow") {
        let p = 1n;
        for (let c = 0; c < C; c++) {
          p *= bw;
          D[base + c] = Math.sin(Number(p));
        }
      } else if (weightMode === "mul") {
        for (let c = 0; c < C; c++) {
          D[base + c] = Math.sin(Number(bw * BigInt(c + 1)));
        }
      } else if (weightMode === "mul_sq") {
        for (let c = 0; c < C; c++) {
          const prod = bw * BigInt(c + 1);
          D[base + c] = Math.sin(Number(prod * prod));
        }
      } else if (weightMode === "add_cb") {
        for (let c = 0; c < C; c++) {
          const sum = bw + BigInt(c + 1);
          D[base + c] = Math.sin(Number(sum * sum * sum));
        }
      } else {
        throw new Error(`Unknown weight_mode: ${weightMode}`);
      }
    }
    _dictCache.set(key, D);
    return D;
  }

  function flattenImage28x28(image) {
    const X = new Float64Array(784);
    if (Array.isArray(image) && image.length === 28 && Array.isArray(image[0])) {
      for (let r = 0; r < 28; r++) {
        const row = image[r];
        const off = r * 28;
        for (let c = 0; c < 28; c++) {
          X[off + c] = Number(row[c]) || 0;
        }
      }
    } else if (image && image.length === 784) {
      for (let i = 0; i < 784; i++) {
        X[i] = Number(image[i]) || 0;
      }
    } else {
      throw new Error("Expected 28x28 nested array or length-784 flat array");
    }
    return X;
  }

  /**
   * Bit-exact JS port of `jelly_engine.features.extract_features(image_28x28, cfg)`.
   * Returns a Float64Array of length `effective_feature_dim`.
   */
  function extractFeatures(image, templateCfg) {
    const cfg = normalizeConfig(templateCfg);
    const X = flattenImage28x28(image);
    const K = cfg.K;
    const B = getSpatialBasis(K, cfg.div, 28);

    // gy: shape (27, 26)
    // s0[a, b] = X[a, b] + X[a+1, b] for a=0..26, b=0..27
    // t0[b, a] = s0[a, b]
    // d0[b, a] = t0[b, a+1] - t0[b, a]
    // gy[r, c] = d0[r+1, c]
    const s0 = new Float64Array(27 * 28);
    for (let a = 0; a < 27; a++) {
      const offA = a * 28;
      const offA1 = (a + 1) * 28;
      for (let b = 0; b < 28; b++) {
        s0[offA + b] = X[offA + b] + X[offA1 + b];
      }
    }
    const gy = new Float64Array(27 * 26);
    for (let r = 0; r < 27; r++) {
      const b = r + 1;
      const gyRow = r * 26;
      for (let c = 0; c < 26; c++) {
        gy[gyRow + c] = s0[(c + 1) * 28 + b] - s0[c * 28 + b];
      }
    }

    // gx: shape (26, 27)
    // XT[a, b] = X[b, a]
    // s1[a, b] = XT[a, b] + XT[a+1, b] = X[b, a] + X[b, a+1]
    // d1[b, a] = s1[a+1, b] - s1[a, b]
    // gx[r, c] = d1[c+1, r] for r=0..25, c=0..26
    const s1 = new Float64Array(27 * 28);
    for (let a = 0; a < 27; a++) {
      const off = a * 28;
      for (let b = 0; b < 28; b++) {
        s1[off + b] = X[b * 28 + a] + X[b * 28 + (a + 1)];
      }
    }
    const gx = new Float64Array(26 * 27);
    for (let r = 0; r < 26; r++) {
      const gxRow = r * 27;
      for (let c = 0; c < 27; c++) {
        const b = c + 1;
        gx[gxRow + c] = s1[(r + 1) * 28 + b] - s1[r * 28 + b];
      }
    }

    // Stage 1 first-axis sine projections
    const p1Ch0 = new Float64Array(K * 27);
    const p1Ch1 = new Float64Array(K * 27);
    const p1Ch2 = new Float64Array(K * 26);

    for (let k = 0; k < K; k++) {
      const Bk = B[k];
      const off27 = k * 27;
      const off26 = k * 26;

      // ch0 = gy * gy (27 x 26)
      for (let r = 0; r < 27; r++) {
        const gyRow = r * 26;
        let acc = 0.0;
        for (let c = 0; c < 26; c++) {
          const v = gy[gyRow + c];
          acc += v * v * Bk[c];
        }
        p1Ch0[off27 + r] = acc;
      }

      // ch1 = ragged(gy * gx): rows 0..25 len 27, row 26 len 26
      for (let r = 0; r < 26; r++) {
        const gyRow = r * 26;
        const gxRow = r * 27;
        let acc = 0.0;
        for (let c = 0; c < 26; c++) {
          acc += gy[gyRow + c] * gx[gxRow + c] * Bk[c];
        }
        acc += gx[gxRow + 26] * Bk[26];
        p1Ch1[off27 + r] = acc;
      }
      {
        const gyBot = 26 * 26;
        let acc = 0.0;
        for (let c = 0; c < 26; c++) {
          acc += gy[gyBot + c] * Bk[c];
        }
        p1Ch1[off27 + 26] = acc;
      }

      // ch2 = gx * gx (26 x 27)
      for (let r = 0; r < 26; r++) {
        const gxRow = r * 27;
        let acc = 0.0;
        for (let c = 0; c < 27; c++) {
          const v = gx[gxRow + c];
          acc += v * v * Bk[c];
        }
        p1Ch2[off26 + r] = acc;
      }
    }

    const is4ch = cfg.channels === "4ch";
    const nCh = is4ch ? 4 : 3;
    let p1Ch3 = null;
    if (is4ch) {
      p1Ch3 = new Float64Array(K * 28);
      for (let k = 0; k < K; k++) {
        const Bk = B[k];
        const off28 = k * 28;
        for (let r = 0; r < 28; r++) {
          const xRow = r * 28;
          let acc = 0.0;
          for (let c = 0; c < 28; c++) {
            const v = X[xRow + c];
            acc += v * v * Bk[c];
          }
          p1Ch3[off28 + r] = acc;
        }
      }
    }

    // Stage 2 second-axis sine projections -> interleaved (m, k, ch)
    const fullBase = nCh * K * K;
    let feats = new Float64Array(fullBase);
    for (let m = 0; m < K; m++) {
      const Bm = B[m];
      for (let k = 0; k < K; k++) {
        const off27 = k * 27;
        const off26 = k * 26;
        let sCh0 = 0.0;
        let sCh1 = 0.0;
        for (let r = 0; r < 27; r++) {
          const bm = Bm[r];
          sCh0 += p1Ch0[off27 + r] * bm;
          sCh1 += p1Ch1[off27 + r] * bm;
        }
        let sCh2 = 0.0;
        for (let r = 0; r < 26; r++) {
          sCh2 += p1Ch2[off26 + r] * Bm[r];
        }
        const dst = (m * K + k) * nCh;
        feats[dst] = sCh0;
        feats[dst + 1] = sCh1;
        feats[dst + 2] = sCh2;
        if (is4ch) {
          const off28 = k * 28;
          let sCh3 = 0.0;
          for (let r = 0; r < 28; r++) {
            sCh3 += p1Ch3[off28 + r] * Bm[r];
          }
          feats[dst + 3] = sCh3;
        }
      }
    }

    if (cfg.F !== null && cfg.F < feats.length) {
      feats = feats.slice(0, cfg.F);
    }

    if (cfg.elm_hidden > 0) {
      const H = cfg.elm_hidden;
      const fBase = feats.length;
      const R = getElmProjectionMatrix(H, fBase);
      const hVec = new Float64Array(H);
      for (let h = 0; h < H; h++) {
        const Rh = R[h];
        let acc = 0.0;
        for (let i = 0; i < fBase; i++) {
          acc += feats[i] * Rh[i];
        }
        hVec[h] = acc > 0.0 ? acc : 0.0;
      }
      if (cfg.elm_mode === "relu") {
        feats = hVec;
      } else {
        const joined = new Float64Array(H + fBase);
        joined.set(hVec, 0);
        joined.set(feats, H);
        feats = joined;
      }
    }

    if (cfg.bias) {
      let l1 = 0.0;
      for (let i = 0; i < feats.length; i++) {
        l1 += Math.abs(feats[i]);
      }
      const withBias = new Float64Array(feats.length + 1);
      withBias.set(feats, 0);
      withBias[feats.length] = l1;
      feats = withBias;
    }

    return feats;
  }

  function expandFeaturesForPairs(features, pairMode = "single") {
    const F = features.length;
    if (pairMode === "single") return features;
    const out = new Float64Array(2 * F);
    out.set(features, 0);
    if (pairMode === "signed") {
      for (let i = 0; i < F; i++) out[F + i] = -features[i];
    } else if (pairMode === "half") {
      for (let i = 0; i < F; i++) out[F + i] = 0.5 * features[i];
    } else if (pairMode === "sum") {
      out.set(features, F);
    } else {
      throw new Error(`Unknown pair_mode: ${pairMode}`);
    }
    return out;
  }

  function logitsToProbabilities(logits) {
    const C = logits.length;
    if (C === 0) return [];
    let sum = 0.0;
    for (let i = 0; i < C; i++) sum += logits[i];
    const mean = sum / C;
    let varSum = 0.0;
    for (let i = 0; i < C; i++) {
      const d = logits[i] - mean;
      varSum += d * d;
    }
    const std = Math.sqrt(varSum / C);
    if (!Number.isFinite(std) || std <= 1e-12) {
      return new Array(C).fill(1.0 / C);
    }
    const scaled = new Float64Array(C);
    let maxS = -Infinity;
    for (let i = 0; i < C; i++) {
      const v = ((logits[i] - mean) / std) * SOFTMAX_Z_TEMP;
      scaled[i] = v;
      if (v > maxS) maxS = v;
    }
    const probs = new Array(C);
    let denom = 0.0;
    for (let i = 0; i < C; i++) {
      const e = Math.exp(scaled[i] - maxS);
      probs[i] = e;
      denom += e;
    }
    if (!Number.isFinite(denom) || denom <= 0.0) {
      return new Array(C).fill(1.0 / C);
    }
    for (let i = 0; i < C; i++) probs[i] /= denom;
    return probs;
  }

  /**
   * Full bit-exact Jelly evaluation returning features, logits, probabilities, and argmax.
   */
  function evaluateJelly(image, weightsIdx, templateCfg) {
    const cfg = normalizeConfig(templateCfg);
    const features = extractFeatures(image, cfg);
    const xExp = expandFeaturesForPairs(features, cfg.pair_mode);
    if (weightsIdx.length !== xExp.length) {
      throw new Error(
        `Weight length mismatch: expected ${xExp.length}, got ${weightsIdx.length}`
      );
    }
    const C = cfg.C;
    const D = getDictionary(C, cfg.weight_mode);
    const logits = new Float64Array(C);
    const M = xExp.length;
    for (let j = 0; j < M; j++) {
      const xj = xExp[j];
      if (xj === 0.0) continue;
      const wBase = weightsIdx[j] * C;
      for (let c = 0; c < C; c++) {
        logits[c] += xj * D[wBase + c];
      }
    }

    let predictedIndex = 0;
    let bestVal = logits[0];
    for (let c = 1; c < C; c++) {
      if (logits[c] > bestVal) {
        bestVal = logits[c];
        predictedIndex = c;
      }
    }

    const probabilities = logitsToProbabilities(logits);
    return {
      predictedIndex,
      confidence: probabilities[predictedIndex] || 0,
      features: Array.from(features),
      logits: Array.from(logits),
      probabilities,
    };
  }

  /**
   * MNIST-protocol aspect-preserving inner-box scaling + COM centering at (14, 14).
   * Accepts a 28x28 nested array or length-784 array, returns a new length-784 Uint8Array.
   */
  function autoCenterImage(image, innerBox = 20) {
    const src = flattenImage28x28(image);
    let peak = 0;
    for (let i = 0; i < 784; i++) {
      if (src[i] > peak) peak = src[i];
    }
    if (peak <= 1e-3) {
      return new Uint8Array(784);
    }

    const thresh = Math.max(12, peak * 0.11);
    let minY = 28;
    let maxY = -1;
    let minX = 28;
    let maxX = -1;
    for (let y = 0; y < 28; y++) {
      for (let x = 0; x < 28; x++) {
        if (src[y * 28 + x] > thresh) {
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
        }
      }
    }
    if (maxY < minY || maxX < minX) {
      return new Uint8Array(784);
    }

    const ch = maxY - minY + 1;
    const cw = maxX - minX + 1;
    const scale = innerBox / Math.max(ch, cw);
    const newH = Math.max(2, Math.min(innerBox, Math.round(ch * scale)));
    const newW = Math.max(2, Math.min(innerBox, Math.round(cw * scale)));

    const resized = new Float64Array(newH * newW);
    for (let ny = 0; ny < newH; ny++) {
      const sy = minY + ((ny + 0.5) * ch) / newH - 0.5;
      const y0 = Math.max(minY, Math.min(maxY, Math.floor(sy)));
      const y1 = Math.max(minY, Math.min(maxY, y0 + 1));
      const wy = Math.max(0, Math.min(1, sy - y0));
      for (let nx = 0; nx < newW; nx++) {
        const sx = minX + ((nx + 0.5) * cw) / newW - 0.5;
        const x0 = Math.max(minX, Math.min(maxX, Math.floor(sx)));
        const x1 = Math.max(minX, Math.min(maxX, x0 + 1));
        const wx = Math.max(0, Math.min(1, sx - x0));

        const v00 = src[y0 * 28 + x0];
        const v01 = src[y0 * 28 + x1];
        const v10 = src[y1 * 28 + x0];
        const v11 = src[y1 * 28 + x1];
        resized[ny * newW + nx] =
          (1 - wy) * (1 - wx) * v00 +
          (1 - wy) * wx * v01 +
          wy * (1 - wx) * v10 +
          wy * wx * v11;
      }
    }

    const canvas = new Float64Array(784);
    const top = Math.floor((28 - newH) / 2);
    const left = Math.floor((28 - newW) / 2);
    for (let ny = 0; ny < newH; ny++) {
      for (let nx = 0; nx < newW; nx++) {
        canvas[(top + ny) * 28 + (left + nx)] = resized[ny * newW + nx];
      }
    }

    // Center of mass shift clamped to preserve a 1px border margin
    let mass = 0;
    let sumY = 0;
    let sumX = 0;
    for (let y = 0; y < 28; y++) {
      for (let x = 0; x < 28; x++) {
        const v = canvas[y * 28 + x];
        mass += v;
        sumY += v * y;
        sumX += v * x;
      }
    }
    let dy = 14.0 - sumY / mass;
    let dx = 14.0 - sumX / mass;
    const minDy = 1.0 - top;
    const maxDy = 26.0 - (top + newH - 1);
    const minDx = 1.0 - left;
    const maxDx = 26.0 - (left + newW - 1);
    dy = minDy <= maxDy ? Math.max(minDy, Math.min(maxDy, dy)) : 0;
    dx = minDx <= maxDx ? Math.max(minDx, Math.min(maxDx, dx)) : 0;

    const shifted = new Float64Array(784);
    let newPeak = 0;
    for (let y = 0; y < 28; y++) {
      const sy = y - dy;
      const y0 = Math.floor(sy);
      const wy = sy - y0;
      for (let x = 0; x < 28; x++) {
        const sx = x - dx;
        const x0 = Math.floor(sx);
        const wx = sx - x0;
        const sample = (ry, rx) =>
          ry >= 0 && ry < 28 && rx >= 0 && rx < 28 ? canvas[ry * 28 + rx] : 0;
        const val =
          (1 - wy) * (1 - wx) * sample(y0, x0) +
          (1 - wy) * wx * sample(y0, x0 + 1) +
          wy * (1 - wx) * sample(y0 + 1, x0) +
          wy * wx * sample(y0 + 1, x0 + 1);
        shifted[y * 28 + x] = val;
        if (val > newPeak) newPeak = val;
      }
    }

    const out = new Uint8Array(784);
    if (newPeak <= 1e-3) return out;
    const gain = 255.0 / newPeak;
    for (let i = 0; i < 784; i++) {
      const v = Math.round(Math.min(255, shifted[i] * gain));
      out[i] = v < 6 ? 0 : v;
    }
    return out;
  }

  return {
    CODE_PAGE,
    VALID_WEIGHT_ALPHABET_SIZE,
    SOFTMAX_Z_TEMP,
    normalizeConfig,
    getSpatialBasis,
    getElmProjectionMatrix,
    getDictionary,
    extractFeatures,
    expandFeaturesForPairs,
    logitsToProbabilities,
    evaluateJelly,
    autoCenterImage,
  };
});
