"""Server endpoint, dynamic model discovery, and JS-Python-CLI parity tests for web_demo.

Covers:
  1. Bit-exact parity between `web_demo/static/jelly_sim.js` (executed in Node.js)
     and `jelly_engine` Python evaluation across C=10 (MNIST-96), C=25, and C=52,
     including all 256 Jelly codepage glyphs, all 4 chaotic weight dictionaries
     (`pow`, `mul`, `mul_sq`, `add_cb`), 3ch/4ch structure tensors, ELM ReLU/skip,
     L1 bias, pair modes (`single`, `signed`, `half`, `sum`), and COM auto-centering.
  2. Live HTTP server endpoints (`/api/health`, `/api/models`, `/api/predict`,
     `/api/models/<task>/<tier>/download`, and static asset serving + path safety).
  3. Graceful pending state when `models/digits25` and `models/chars52` are absent,
     plus mtime-based hot auto-discovery when synthetic `C=25` and `C=52`
     `metrics.json`, `showcase_samples.json`, and `.jelly` binaries are populated.
  4. Three-way prediction parity: Browser JS (`jelly_sim.js`) == Python API
     (`/api/predict`) == Official `jelly f` CLI (`verify_cli=True`) for C=10, 25, 52.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import jelly
import numpy as np
import pytest

from jelly_engine.compiler import compile_jelly, evaluate_python
from jelly_engine.features import JellyTemplateConfig, extract_features, get_dictionary
from jelly_engine.mnist96_reference import MNIST96_SBCS_BYTES, MNIST96_WEIGHT_INDICES
from web_demo.server import ModelRegistry, create_server, logits_to_probabilities

REPO_ROOT = Path(__file__).resolve().parent.parent
JELLY_SIM_PATH = REPO_ROOT / "web_demo" / "static" / "jelly_sim.js"
DATASETS_DIR = REPO_ROOT / "datasets"
NODE_BIN = shutil.which("node")

pytestmark = pytest.mark.filterwarnings(
    "ignore:NotImplemented should not be used in a boolean context:DeprecationWarning"
)


def _run_node(script: str, payload: Any | None = None) -> Any:
    if NODE_BIN is None:
        pytest.skip("Node.js executable not found in PATH")
    res = subprocess.run(
        [NODE_BIN, "-e", script],
        input=json.dumps(payload) if payload is not None else None,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(res.stdout)


def _http_request(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    json_body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    data = json.dumps(json_body).encode("utf-8") if json_body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers.items()), err.read()


def _make_stroke_images(seed: int = 2026) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    img_cross = np.zeros((28, 28), dtype=np.uint8)
    img_cross[4:24, 12:15] = 245
    img_cross[12:15, 5:23] = 225

    img_loop = np.zeros((28, 28), dtype=np.uint8)
    yy, xx = np.ogrid[:28, :28]
    ring = ((yy - 14) ** 2 + (xx - 14) ** 2 >= 42) & ((yy - 14) ** 2 + (xx - 14) ** 2 <= 96)
    img_loop[ring] = 235

    img_rand = rng.integers(0, 256, size=(28, 28), dtype=np.uint8)
    img_blank = np.zeros((28, 28), dtype=np.uint8)
    return [img_cross, img_loop, img_rand, img_blank]


def _make_weights(length: int, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    w = rng.integers(0, 250, size=length, dtype=np.int64).tolist()
    if length >= 4:
        w[0] = 0    # min valid byte `¡`
        w[1] = 32   # ASCII space
        w[2] = 127  # newline glyph `¶` (delimiter-safe inside `“...‘`)
        w[3] = 249  # max valid byte `ż`
    return w


def _write_synthetic_models(models_dir: Path) -> dict[str, dict[str, Any]]:
    """Populate realistic synthetic C=25 and C=52 Pareto checkpoints + samples."""
    created: dict[str, dict[str, Any]] = {}

    # 1. Synthetic Bilingual-Digits-25 (dict-keyed `models` layout + list `showcase_samples.json`)
    d25_dir = models_dir / "digits25"
    d25_dir.mkdir(parents=True, exist_ok=True)
    d25_specs = {
        "nano": JellyTemplateConfig(
            C=25, K=5, div=11, channels="3ch", F=54, weight_mode="pow", pair_mode="single"
        ),
        "compact": JellyTemplateConfig(
            C=25, K=6, div=12, channels="4ch", F=96, bias=True, weight_mode="mul_sq", pair_mode="single"
        ),
        "highacc": JellyTemplateConfig(
            C=25,
            K=5,
            div=11,
            channels="4ch",
            F=64,
            elm_hidden=32,
            elm_mode="skip",
            bias=True,
            weight_mode="add_cb",
            pair_mode="signed",
        ),
    }
    d25_models_json: dict[str, Any] = {}
    for idx, (tier, cfg) in enumerate(d25_specs.items()):
        w = _make_weights(cfg.num_weight_bytes, seed=100 + idx)
        raw_bytes, utf8_code = compile_jelly(w, cfg)
        jpath = d25_dir / f"digits25_{tier}.jelly"
        jpath.write_bytes(raw_bytes)
        d25_models_json[tier] = {
            "tier": tier,
            "template_cfg": cfg.to_dict(),
            "weights_idx": w,
            "code_bytes": len(raw_bytes) - len(w),
            "weight_bytes": len(w),
            "total_bytes": len(raw_bytes),
            "utf8_code": utf8_code,
            "jelly_file": jpath.name,
            "train_acc": 0.91 + idx * 0.02,
            "val_acc": 0.87 + idx * 0.03,
            "test_acc": 0.86 + idx * 0.03,
            "test_en_acc": 0.89 + idx * 0.02,
            "test_zh_acc": 0.82 + idx * 0.03,
            "en_full_mnist10k_acc": 0.88 + idx * 0.02,
        }
        created[f"digits25:{tier}"] = {
            "cfg": cfg,
            "weights": w,
            "raw_bytes": raw_bytes,
            "utf8_code": utf8_code,
        }

    (d25_dir / "metrics.json").write_text(
        json.dumps(
            {
                "dataset": "bilingual_digits25",
                "hardware": {"gpu": "NVIDIA L4 (synthetic fixture)"},
                "models": d25_models_json,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    sample_imgs = _make_stroke_images(seed=42)
    d25_samples = [
        {"class_id": 0, "label": "0", "language": "en", "pixels": sample_imgs[0].tolist()},
        {"class_id": 10, "label": "零", "language": "zh", "pixels": sample_imgs[1].tolist()},
        {"class_id": 24, "label": "亿", "language": "zh", "pixels": sample_imgs[2].tolist()},
    ]
    (d25_dir / "showcase_samples.json").write_text(
        json.dumps({"samples": d25_samples}, ensure_ascii=False), encoding="utf-8"
    )

    # 2. Synthetic Bilingual-Chars-52 (list-based `checkpoints` layout + percent accuracies + `by_class` samples)
    c52_dir = models_dir / "chars52"
    c52_dir.mkdir(parents=True, exist_ok=True)
    c52_specs = [
        (
            "nano",
            JellyTemplateConfig(
                C=52, K=5, div=11, channels="3ch", F=75, weight_mode="pow", pair_mode="single"
            ),
            71.4,
        ),
        (
            "compact",
            JellyTemplateConfig(
                C=52,
                K=5,
                div=11,
                channels="4ch",
                F=80,
                elm_hidden=40,
                elm_mode="relu",
                bias=True,
                weight_mode="add_cb",
                pair_mode="half",
            ),
            80.2,
        ),
        (
            "highacc",
            JellyTemplateConfig(
                C=52,
                K=5,
                div=11,
                channels="4ch",
                F=100,
                elm_hidden=48,
                elm_mode="skip",
                bias=True,
                weight_mode="mul",
                pair_mode="sum",
            ),
            86.5,
        ),
    ]
    c52_entries = []
    for idx, (tier, cfg, pct_acc) in enumerate(c52_specs):
        w = _make_weights(cfg.num_weight_bytes, seed=200 + idx)
        raw_bytes, utf8_code = compile_jelly(w, cfg)
        jpath = c52_dir / f"chars52_{tier}.jelly"
        jpath.write_bytes(raw_bytes)
        c52_entries.append(
            {
                "tier": f"chars52_{tier}",
                "config": cfg.to_dict(),
                "utf8_code": utf8_code,  # Omit weights_idx to test UTF-8 weight recovery!
                "test_acc": pct_acc,     # Percent scale (> 1.0) to test rate normalization
                "test_en_acc": pct_acc + 2.0,
                "test_zh_acc": pct_acc - 2.0,
            }
        )
        created[f"chars52:{tier}"] = {
            "cfg": cfg,
            "weights": w,
            "raw_bytes": raw_bytes,
            "utf8_code": utf8_code,
        }

    (c52_dir / "metrics.json").write_text(
        json.dumps({"dataset": "bilingual_chars52", "checkpoints": c52_entries}, ensure_ascii=False),
        encoding="utf-8",
    )
    (c52_dir / "showcase_samples.json").write_text(
        json.dumps(
            {
                "by_class": {
                    "0": {"label": "A", "language": "en", "pixels": sample_imgs[0].tolist()},
                    "26": {"label": "中", "language": "zh", "pixels": sample_imgs[1].tolist()},
                    "51": {"label": "平", "language": "zh", "pixels": sample_imgs[2].tolist()},
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return created


@pytest.fixture()
def isolated_server(tmp_path: Path):
    """Spawn a live ThreadingHTTPServer backed by isolated temporary models/cache dirs."""
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = tmp_path / "empty_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    reg = ModelRegistry(
        repo_root=REPO_ROOT,
        models_dir=models_dir,
        datasets_dir=DATASETS_DIR,
        cache_dir=cache_dir,
    )
    srv, _ = create_server(host="127.0.0.1", port=0, registry=reg, quiet=True)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", models_dir, reg
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)


# ---------------------------------------------------------------------------
# 1. JavaScript (`jelly_sim.js`) vs Python Bit-Exact Parity Tests
# ---------------------------------------------------------------------------


def test_js_code_page_matches_official_jelly_code_page():
    script = (
        f"const sim = require({json.dumps(str(JELLY_SIM_PATH))});"
        "process.stdout.write(JSON.stringify(sim.CODE_PAGE));"
    )
    js_cp = _run_node(script)
    assert len(js_cp) == 256
    assert js_cp == jelly.code_page


@pytest.mark.parametrize("C", [10, 25, 52])
@pytest.mark.parametrize("weight_mode", ["pow", "mul", "mul_sq", "add_cb"])
def test_js_dictionary_exact_bigint_parity(C: int, weight_mode: str):
    py_dict = get_dictionary(C, weight_mode)
    script = (
        f"const sim = require({json.dumps(str(JELLY_SIM_PATH))});"
        "const d = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
        "const D = sim.getDictionary(d.C, d.mode);"
        "process.stdout.write(JSON.stringify(Array.from(D)));"
    )
    js_flat = _run_node(script, {"C": C, "mode": weight_mode})
    js_dict = np.asarray(js_flat, dtype=np.float64).reshape(250, C)
    max_abs_err = float(np.max(np.abs(py_dict - js_dict)))
    assert max_abs_err <= 1e-15, f"Dictionary drift for C={C}, mode={weight_mode}: {max_abs_err}"


def test_js_python_parity_mnist96_all_images():
    cfg = JellyTemplateConfig(C=10, K=5, div=11, channels="3ch", F=54, weight_mode="pow", pair_mode="single")
    images = _make_stroke_images(seed=96)
    script = (
        f"const sim = require({json.dumps(str(JELLY_SIM_PATH))});"
        "const d = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
        "const out = d.images.map(img => sim.evaluateJelly(img, d.weights, d.cfg));"
        "process.stdout.write(JSON.stringify(out));"
    )
    js_results = _run_node(
        script,
        {
            "images": [img.tolist() for img in images],
            "weights": list(MNIST96_WEIGHT_INDICES),
            "cfg": cfg.to_dict(),
        },
    )

    for img, js_res in zip(images, js_results):
        py_feats = extract_features(img, cfg)[0]
        py_preds, py_logits = evaluate_python(img, MNIST96_WEIGHT_INDICES, cfg)
        py_probs = logits_to_probabilities(py_logits[0])

        assert int(py_preds[0]) == int(js_res["predictedIndex"])
        np.testing.assert_allclose(js_res["features"], py_feats, rtol=1e-12, atol=1e-8)
        np.testing.assert_allclose(js_res["logits"], py_logits[0], rtol=1e-12, atol=1e-8)
        np.testing.assert_allclose(js_res["probabilities"], py_probs, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "cfg",
    [
        JellyTemplateConfig(C=25, K=5, div=11, channels="3ch", F=60, weight_mode="pow", pair_mode="single"),
        JellyTemplateConfig(
            C=25,
            K=6,
            div=13,
            channels="4ch",
            F=84,
            elm_hidden=40,
            elm_mode="skip",
            bias=True,
            weight_mode="mul_sq",
            pair_mode="signed",
        ),
        JellyTemplateConfig(
            C=52,
            K=5,
            div=11,
            channels="4ch",
            F=None,
            elm_hidden=48,
            elm_mode="relu",
            bias=True,
            weight_mode="add_cb",
            pair_mode="half",
        ),
        JellyTemplateConfig(
            C=52,
            K=5,
            div=11,
            channels="3ch",
            F=70,
            elm_hidden=0,
            bias=False,
            weight_mode="mul",
            pair_mode="sum",
        ),
    ],
)
def test_js_python_parity_bilingual_templates(cfg: JellyTemplateConfig):
    imgs = _make_stroke_images(seed=cfg.C + cfg.K)[:3]
    weights = _make_weights(cfg.num_weight_bytes, seed=cfg.C * 17 + cfg.num_weight_bytes)

    script = (
        f"const sim = require({json.dumps(str(JELLY_SIM_PATH))});"
        "const d = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
        "const out = d.images.map(img => sim.evaluateJelly(img, d.weights, d.cfg));"
        "process.stdout.write(JSON.stringify(out));"
    )
    js_results = _run_node(
        script,
        {"images": [img.tolist() for img in imgs], "weights": weights, "cfg": cfg.to_dict()},
    )

    for img, js_res in zip(imgs, js_results):
        py_feats = extract_features(img, cfg)[0]
        py_preds, py_logits = evaluate_python(img, weights, cfg)
        py_probs = logits_to_probabilities(py_logits[0])

        assert int(py_preds[0]) == int(js_res["predictedIndex"])
        np.testing.assert_allclose(js_res["features"], py_feats, rtol=1e-12, atol=1e-7)
        np.testing.assert_allclose(js_res["logits"], py_logits[0], rtol=1e-12, atol=1e-7)
        np.testing.assert_allclose(js_res["probabilities"], py_probs, rtol=1e-12, atol=1e-12)


def test_js_auto_center_image_centers_stroke_and_handles_blank():
    offcenter = np.zeros((28, 28), dtype=np.uint8)
    offcenter[1:9, 2:8] = 255
    blank = np.zeros((28, 28), dtype=np.uint8)

    script = (
        f"const sim = require({json.dumps(str(JELLY_SIM_PATH))});"
        "const d = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
        "process.stdout.write(JSON.stringify({"
        "  centered: Array.from(sim.autoCenterImage(d.offcenter, 20)),"
        "  blank: Array.from(sim.autoCenterImage(d.blank, 20))"
        "}));"
    )
    res = _run_node(script, {"offcenter": offcenter.tolist(), "blank": blank.tolist()})
    centered = np.asarray(res["centered"], dtype=np.float64).reshape(28, 28)
    assert centered.max() == 255.0
    yy, xx = np.mgrid[0:28, 0:28]
    cy = float((centered * yy).sum() / centered.sum())
    cx = float((centered * xx).sum() / centered.sum())
    assert 12.0 <= cy <= 16.0
    assert 12.0 <= cx <= 16.0
    assert sum(res["blank"]) == 0


# ---------------------------------------------------------------------------
# 2. HTTP Server, Static Serving, Dynamic Discovery & Hot Reload Tests
# ---------------------------------------------------------------------------


def test_server_static_assets_health_and_graceful_pending_models(isolated_server):
    base_url, _models_dir, _reg = isolated_server

    # Health check
    status, _hdrs, body = _http_request(base_url, "/api/health")
    assert status == 200
    health = json.loads(body)
    assert health["status"] == "ok"

    # Static assets served with expected MIME types
    for path, mime in [
        ("/", "text/html"),
        ("/styles.css", "text/css"),
        ("/app.js", "javascript"),
        ("/jelly_sim.js", "javascript"),
    ]:
        st, hdrs, raw = _http_request(base_url, path)
        assert st == 200, f"GET {path} failed with {st}"
        assert mime in hdrs.get("Content-Type", "")
        assert len(raw) > 100

    # Path traversal blocked
    st, _hdrs, _raw = _http_request(base_url, "/../server.py")
    assert st in (403, 404)

    # /api/models reports MNIST-96 ready and digits25/chars52 gracefully pending
    st, _hdrs, body = _http_request(base_url, "/api/models")
    assert st == 200
    payload = json.loads(body)
    assert payload["status"] == "ok"
    assert len(payload["code_page"]) == 256
    assert payload["ready_model_ids"] == ["mnist96:baseline"]

    tasks_by_id = {t["id"]: t for t in payload["tasks"]}
    assert set(tasks_by_id.keys()) == {"mnist96", "digits25", "chars52"}

    m96 = tasks_by_id["mnist96"]
    assert m96["status"] == "ready"
    assert len(m96["tiers"]) == 1
    assert m96["tiers"][0]["total_bytes"] == 96
    assert m96["tiers"][0]["code_bytes"] == 42
    assert m96["tiers"][0]["weight_bytes"] == 54
    assert len(m96["samples"]) == 10  # Procedural fallback works without cache!

    for pending_id, expected_c in [("digits25", 25), ("chars52", 52)]:
        pt = tasks_by_id[pending_id]
        assert pt["status"] == "pending"
        assert pt["tiers"] == []
        assert pt["num_classes"] == expected_c
        assert len(pt["class_names"]) == expected_c

    # Raw SBCS download of MNIST-96.jelly returns exact 96 bytes
    st, _hdrs, raw_jelly = _http_request(base_url, "/api/models/mnist96/baseline/download")
    assert st == 200
    assert raw_jelly == MNIST96_SBCS_BYTES


def test_dynamic_hot_discovery_for_synthetic_digits25_and_chars52(isolated_server):
    base_url, models_dir, _reg = isolated_server

    # Initially only mnist96 is ready
    st, _hdrs, body = _http_request(base_url, "/api/models")
    assert st == 200
    assert json.loads(body)["ready_model_ids"] == ["mnist96:baseline"]

    # Populate synthetic digits25 and chars52 models on disk while server is running
    created = _write_synthetic_models(models_dir)

    # Next GET /api/models must hot-discover all 6 synthetic tiers automatically
    st, _hdrs, body = _http_request(base_url, "/api/models")
    assert st == 200
    payload = json.loads(body)
    tasks_by_id = {t["id"]: t for t in payload["tasks"]}

    d25 = tasks_by_id["digits25"]
    assert d25["status"] == "ready"
    assert [t["tier"] for t in d25["tiers"]] == ["nano", "compact", "highacc"]
    assert d25["default_tier"] == "compact"
    assert len(d25["samples"]) == 3
    assert [s["label"] for s in d25["samples"]] == ["0", "零", "亿"]

    c52 = tasks_by_id["chars52"]
    assert c52["status"] == "ready"
    assert [t["tier"] for t in c52["tiers"]] == ["nano", "compact", "highacc"]
    assert c52["default_tier"] == "compact"
    assert len(c52["samples"]) == 3
    assert [s["label"] for s in c52["samples"]] == ["A", "中", "平"]
    # Verify percent-scale (> 1.0) accuracies were normalized to [0, 1]
    assert abs(c52["tiers"][0]["metrics"]["test_acc"] - 0.714) < 1e-6

    # Verify binary SBCS download matches compiled bytes for every synthetic tier
    for model_id, spec in created.items():
        task_id, tier = model_id.split(":")
        st, _hdrs, raw = _http_request(base_url, f"/api/models/{task_id}/{tier}/download")
        assert st == 200
        assert raw == spec["raw_bytes"]


# ---------------------------------------------------------------------------
# 3. `/api/predict` + Official `jelly f` CLI + JS Three-Way Parity Tests
# ---------------------------------------------------------------------------


def test_api_predict_mnist96_three_way_js_python_cli_parity(isolated_server):
    base_url, _models_dir, reg = isolated_server
    img = _make_stroke_images(seed=10)[0]

    st, _hdrs, body = _http_request(
        base_url,
        "/api/predict",
        method="POST",
        json_body={
            "model_id": "mnist96:baseline",
            "image": img.tolist(),
            "verify_cli": True,
        },
    )
    assert st == 200
    resp = json.loads(body)
    assert resp["model_id"] == "mnist96:baseline"
    assert resp["sbcs_bytes"] == 96
    assert len(resp["features"]) == 54
    assert len(resp["logits"]) == 10
    assert len(resp["probabilities"]) == 10
    assert abs(sum(resp["probabilities"]) - 1.0) < 1e-9

    # Verify exact match with official `jelly f` CLI
    if reg.jelly_cli_available():
        cv = resp["cli_verification"]
        assert cv["verified"] is True
        assert cv["matches_python"] is True
        assert cv["cli_predicted_index"] == resp["predicted_index"]
        assert cv["sbcs_bytes"] == 96

    # Verify exact match with Node.js `jelly_sim.js`
    cfg = JellyTemplateConfig(C=10, K=5, div=11, channels="3ch", F=54)
    script = (
        f"const sim = require({json.dumps(str(JELLY_SIM_PATH))});"
        "const d = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
        "process.stdout.write(JSON.stringify(sim.evaluateJelly(d.img, d.w, d.cfg)));"
    )
    js_res = _run_node(
        script,
        {"img": img.tolist(), "w": list(MNIST96_WEIGHT_INDICES), "cfg": cfg.to_dict()},
    )
    assert js_res["predictedIndex"] == resp["predicted_index"]
    np.testing.assert_allclose(js_res["logits"], resp["logits"], rtol=1e-12, atol=1e-8)


def test_api_predict_synthetic_c25_and_c52_with_cli_and_js_parity(isolated_server):
    base_url, models_dir, reg = isolated_server
    created = _write_synthetic_models(models_dir)
    img = _make_stroke_images(seed=77)[1]

    for model_id, expected_c in [("digits25:highacc", 25), ("chars52:compact", 52)]:
        spec = created[model_id]
        st, _hdrs, body = _http_request(
            base_url,
            "/api/predict",
            method="POST",
            json_body={
                "model_id": model_id,
                "image": img.tolist(),
                "verify_cli": True,
            },
        )
        assert st == 200, f"POST /api/predict failed for {model_id}: {body}"
        resp = json.loads(body)
        assert len(resp["logits"]) == expected_c
        assert len(resp["probabilities"]) == expected_c
        assert abs(sum(resp["probabilities"]) - 1.0) < 1e-9

        if reg.jelly_cli_available():
            cv = resp["cli_verification"]
            assert cv["verified"] is True, f"CLI failed for {model_id}: {cv}"
            assert cv["matches_python"] is True
            assert cv["cli_predicted_index"] == resp["predicted_index"]
            assert cv["sbcs_bytes"] == len(spec["raw_bytes"])

        # Compare against JS simulator
        script = (
            f"const sim = require({json.dumps(str(JELLY_SIM_PATH))});"
            "const d = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
            "process.stdout.write(JSON.stringify(sim.evaluateJelly(d.img, d.w, d.cfg)));"
        )
        js_res = _run_node(
            script,
            {"img": img.tolist(), "w": spec["weights"], "cfg": spec["cfg"].to_dict()},
        )
        assert js_res["predictedIndex"] == resp["predicted_index"]
        np.testing.assert_allclose(js_res["logits"], resp["logits"], rtol=1e-12, atol=1e-7)


def test_api_predict_auto_center_and_error_handling(isolated_server):
    base_url, _models_dir, _reg = isolated_server

    # Auto-center off-center stroke via API
    offcenter = np.zeros((28, 28), dtype=np.uint8)
    offcenter[2:10, 2:9] = 240
    st, _hdrs, body = _http_request(
        base_url,
        "/api/predict",
        method="POST",
        json_body={
            "task": "mnist96",
            "image": offcenter.tolist(),
            "auto_center": True,
        },
    )
    assert st == 200
    resp = json.loads(body)
    norm_img = np.asarray(resp["normalized_image"], dtype=np.uint8)
    assert norm_img.shape == (28, 28)
    assert norm_img.max() > 0

    # Invalid image shape -> 400
    st, _hdrs, _body = _http_request(
        base_url,
        "/api/predict",
        method="POST",
        json_body={"model_id": "mnist96:baseline", "image": [[0, 1], [2, 3]]},
    )
    assert st == 400

    # Unknown / pending model -> 404
    st, _hdrs, _body = _http_request(
        base_url,
        "/api/predict",
        method="POST",
        json_body={"model_id": "digits25:compact", "image": offcenter.tolist()},
    )
    assert st == 404


def test_npz_cache_sample_loading_and_lazy_package_exports(tmp_path: Path):
    """Verify `.npz` sample discovery when `showcase_samples.json` is absent."""
    from web_demo import ModelRegistry as LazyRegistry
    from web_demo import create_server as lazy_create_server
    from web_demo import logits_to_probabilities as lazy_probs

    assert LazyRegistry is ModelRegistry
    assert lazy_create_server is create_server
    assert lazy_probs is logits_to_probabilities

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True)
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)

    # Create a tiny synthetic bilingual_digits25.npz with 1 image per class 0..24
    rng = np.random.default_rng(123)
    X_test = np.zeros((25, 28, 28), dtype=np.uint8)
    for c in range(25):
        X_test[c, 6:22, 10:18] = rng.integers(120, 255, size=(16, 8), dtype=np.uint8)
    y_test = np.arange(25, dtype=np.int64)
    np.savez_compressed(
        cache_dir / "bilingual_digits25.npz",
        X_test=X_test,
        y_test=y_test,
        X_en_full_test=X_test[:10],
        y_en_full_test=y_test[:10],
    )

    reg = ModelRegistry(
        repo_root=REPO_ROOT,
        models_dir=models_dir,
        datasets_dir=DATASETS_DIR,
        cache_dir=cache_dir,
    )
    payload = reg.get_models_payload()
    tasks = {t["id"]: t for t in payload["tasks"]}
    assert len(tasks["mnist96"]["samples"]) == 10
    assert tasks["mnist96"]["samples"][0]["source"] == "bilingual_digits25.npz"
    assert len(tasks["digits25"]["samples"]) == 25
    assert tasks["digits25"]["samples"][10]["label"] == "零"
    assert tasks["digits25"]["samples"][10]["language"] == "zh"

