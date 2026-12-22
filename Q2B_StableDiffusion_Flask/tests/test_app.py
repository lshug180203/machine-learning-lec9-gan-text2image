"""
Comprehensive automated test suite for Q2B Multi-Model Text-to-Image Flask App.

Covers ALL 8 required test scenarios plus security & parameter validation:
  1. Generate image using Model A (sd_turbo)
  2. Generate image using Model B (bk_sdm_small)
  3. Generate image using Model C (sd_1_5)
  4. Compare multiple models using the exact same prompt and seed
  5. Empty / whitespace-only prompt rejection (HTTP 400)
  6. Invalid model selection rejection (HTTP 400)
  7. Model-loading failure handling (HTTP 502 + graceful partial failure in /api/compare)
  8. GPU OOM error handling (HTTP 507 + memory flush)
  9. CFG-free warning & override behavior for distilled Turbo models
 10. Sequential single-model memory management (unloads previous model on switch)
 11. Path-traversal protection on /generated_images/<filename>
 12. Health, Models, Gallery endpoints and backward-compatible POST /
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from app import create_app
from model_manager import MODEL_REGISTRY, ModelSpec, Text2ImageManager


class DummyPipeline:
    """Fast deterministic mock Diffusers pipeline for endpoint & contract testing."""

    def __init__(self, color=(40, 120, 200)):
        self.color = color
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        w = kwargs.get("width", 64)
        h = kwargs.get("height", 64)
        img = Image.new("RGB", (w, h), color=self.color)
        return SimpleNamespace(images=[img])


class FakeCudaOOMError(RuntimeError):
    pass


def make_test_app(tmp_path: Path, loader_fn=None):
    colors = {
        "sd_turbo": (220, 80, 60),
        "bk_sdm_small": (60, 180, 120),
        "sd_1_5": (60, 110, 220),
        "ssd_1b": (200, 160, 40),
    }
    load_log = []

    def default_loader(spec: ModelSpec, hardware: dict):
        load_log.append(spec.key)
        return DummyPipeline(color=colors.get(spec.key, (128, 128, 128)))

    hw = {"device": "cpu", "dtype": "float32", "gpu_name": None, "vram_gb": None, "note": "Test CPU"}
    mgr = Text2ImageManager(loader=loader_fn or default_loader, hardware=hw)
    app = create_app(manager=mgr, generated_dir=tmp_path / "generated_images")
    app.config["TESTING"] = True
    return app, mgr, load_log


def test_health_models_and_index(tmp_path):
    app, _, _ = make_test_app(tmp_path)
    client = app.test_client()

    r_html = client.get("/")
    assert r_html.status_code == 200
    assert b"Multi-Model Text-to-Image Studio" in r_html.data
    assert b"HF_TOKEN" not in r_html.data

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    hdata = r_health.get_json()
    assert hdata["status"] == "ok"
    assert hdata["available_models"] == len(MODEL_REGISTRY)

    r_models = client.get("/api/models")
    assert r_models.status_code == 200
    mkeys = {m["key"] for m in r_models.get_json()["models"]}
    assert {"sd_turbo", "bk_sdm_small", "sd_1_5", "dreamlike_photoreal", "ssd_1b", "sdxl_turbo", "sdxl_base"} <= mkeys


def test_scenario_1_2_3_generate_three_models_and_sequential_eviction(tmp_path):
    app, mgr, load_log = make_test_app(tmp_path)
    client = app.test_client()
    prompt = "A serene alpine lake at sunrise with snow-capped mountains."

    for model_key, cfg, neg in [
        ("sd_turbo", 0.0, ""),
        ("bk_sdm_small", 7.5, "blurry"),
        ("sd_1_5", 7.5, "watermark"),
    ]:
        resp = client.post(
            "/api/generate",
            json={
                "prompt": prompt,
                "model_key": model_key,
                "negative_prompt": neg,
                "width": 256,
                "height": 256,
                "steps": 2,
                "guidance_scale": cfg,
                "seed": 42,
            },
        )
        assert resp.status_code == 200, resp.get_json()
        body = resp.get_json()
        assert body["ok"] is True
        res = body["result"]
        assert res["model_key"] == model_key
        assert res["seed"] == 42
        assert res["width"] == 256 and res["height"] == 256
        assert res["cache_hit"] is False
        # Served image exists and is valid PNG
        img_resp = client.get(res["image_url"])
        assert img_resp.status_code == 200
        assert img_resp.mimetype == "image/png"
        assert mgr.loaded_model_key == model_key  # At most 1 model loaded

    assert load_log == ["sd_turbo", "bk_sdm_small", "sd_1_5"]

    # Second call to same model hits cache
    resp_cached = client.post(
        "/api/generate",
        json={"prompt": prompt, "model_key": "sd_1_5", "width": 256, "height": 256, "steps": 2, "seed": 42},
    )
    assert resp_cached.status_code == 200
    assert resp_cached.get_json()["result"]["cache_hit"] is True
    assert len(load_log) == 3

    # Gallery contains 4 entries
    gal = client.get("/api/gallery").get_json()["items"]
    assert len(gal) == 4


def test_scenario_4_compare_multiple_models_same_prompt(tmp_path):
    app, _, load_log = make_test_app(tmp_path)
    client = app.test_client()
    shared_prompt = "A modern smart factory with industrial robots."

    resp = client.post(
        "/api/compare",
        json={
            "prompt": shared_prompt,
            "model_keys": ["sd_turbo", "bk_sdm_small", "sd_1_5"],
            "seed": 123,
            "negative_prompt": "blurry, ugly",
            "width": 256,
            "height": 256,
        },
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ok"] is True
    assert data["prompt"] == shared_prompt
    assert data["seed"] == 123
    assert len(data["results"]) == 3
    for r in data["results"]:
        assert r["status"] == "ok"
        assert r["prompt"] == shared_prompt
        assert r["seed"] == 123
        assert client.get(r["image_url"]).status_code == 200
    # CFG-free warning emitted for sd_turbo because negative_prompt was passed
    assert any("negative_prompt" in w for w in data["results"][0]["warnings"])
    assert load_log == ["sd_turbo", "bk_sdm_small", "sd_1_5"]


def test_scenario_5_empty_prompt_rejected(tmp_path):
    app, _, _ = make_test_app(tmp_path)
    client = app.test_client()

    r1 = client.post("/api/generate", json={"prompt": "   ", "model_key": "sd_turbo"})
    assert r1.status_code == 400
    assert r1.get_json()["error_type"] == "validation"

    r2 = client.post("/api/compare", json={"prompt": "", "model_keys": ["sd_turbo", "sd_1_5"]})
    assert r2.status_code == 400


def test_scenario_6_invalid_model_and_params_rejected(tmp_path):
    app, _, _ = make_test_app(tmp_path)
    client = app.test_client()

    r1 = client.post("/api/generate", json={"prompt": "A cat", "model_key": "nonexistent_model"})
    assert r1.status_code == 400
    assert "Invalid model key" in r1.get_json()["error"]

    r2 = client.post("/api/compare", json={"prompt": "A cat", "model_keys": ["sd_turbo", "bad_model"]})
    assert r2.status_code == 400

    # Need at least 2 distinct models for compare
    r3 = client.post("/api/compare", json={"prompt": "A cat", "model_keys": ["sd_turbo", "sd_turbo"]})
    assert r3.status_code == 400

    # Invalid resolution
    r4 = client.post("/api/generate", json={"prompt": "A cat", "model_key": "sd_turbo", "width": 999})
    assert r4.status_code == 400


def test_scenario_7_model_load_failure_and_partial_compare(tmp_path):
    def flaky_loader(spec: ModelSpec, hardware: dict):
        if spec.key == "bk_sdm_small":
            raise ConnectionError("Simulated Hugging Face download failure")
        return DummyPipeline()

    app, _, _ = make_test_app(tmp_path, loader_fn=flaky_loader)
    client = app.test_client()

    # Single load failure -> HTTP 502
    r1 = client.post("/api/generate", json={"prompt": "A robot", "model_key": "bk_sdm_small"})
    assert r1.status_code == 502
    assert r1.get_json()["error_type"] == "model_load"

    # Partial failure during compare -> HTTP 200 with 1 ok card and 1 error card
    r2 = client.post(
        "/api/compare",
        json={"prompt": "A robot", "model_keys": ["sd_turbo", "bk_sdm_small"], "seed": 42},
    )
    assert r2.status_code == 200
    body = r2.get_json()
    assert body["ok"] is True
    assert body["results"][0]["status"] == "ok"
    assert body["results"][1]["status"] == "error"
    assert body["results"][1]["error_type"] == "model_load"


def test_scenario_8_gpu_oom_handling(tmp_path):
    def oom_loader(spec: ModelSpec, hardware: dict):
        raise FakeCudaOOMError("CUDA out of memory. Tried to allocate 2.00 GiB")

    app, mgr, _ = make_test_app(tmp_path, loader_fn=oom_loader)
    client = app.test_client()

    resp = client.post("/api/generate", json={"prompt": "A castle", "model_key": "sdxl_base"})
    assert resp.status_code == 507
    body = resp.get_json()
    assert body["error_type"] == "oom"
    assert "Insufficient memory" in body["error"]
    assert mgr.loaded_model_key is None


def test_cfg_override_warning_and_path_traversal_block(tmp_path):
    app, _, _ = make_test_app(tmp_path)
    client = app.test_client()

    resp = client.post(
        "/api/generate",
        json={
            "prompt": "A futuristic city",
            "model_key": "sd_turbo",
            "guidance_scale": 7.5,
            "negative_prompt": "blurry",
            "width": 256,
            "height": 256,
            "steps": 1,
        },
    )
    assert resp.status_code == 200
    res = resp.get_json()["result"]
    assert res["guidance_scale"] == 0.0
    assert res["negative_prompt"] == ""
    assert len(res["warnings"]) == 2

    # Path traversal blocked
    assert client.get("/generated_images/../app.py").status_code in (400, 404)
    assert client.get("/generated_images/history.json").status_code == 400


def test_backward_compatible_form_post(tmp_path):
    app, _, _ = make_test_app(tmp_path)
    client = app.test_client()

    resp = client.post(
        "/",
        data={"prompt": "A glowing lantern in forest", "model_key": "sd_turbo", "width": "256", "height": "256", "steps": "1"},
    )
    assert resp.status_code == 200
    assert b"/generated_images/sd_turbo_" in resp.data


def test_edge_cases_json_types_bools_and_compare_status_codes(tmp_path):
    # Non-dict JSON payloads must return 400 (never 500 AttributeError)
    app, _, load_log = make_test_app(tmp_path)
    client = app.test_client()

    for bad_body in ([1, 2, 3], "just a string", 42):
        r1 = client.post("/api/generate", json=bad_body)
        assert r1.status_code == 400
        assert r1.get_json()["error_type"] == "validation"

        r2 = client.post("/api/compare", json=bad_body)
        assert r2.status_code == 400
        assert r2.get_json()["error_type"] == "validation"

    # Booleans must be rejected for integer/float parameters
    r_bool_steps = client.post("/api/generate", json={"prompt": "A dog", "model_key": "sd_turbo", "steps": True})
    assert r_bool_steps.status_code == 400
    r_bool_seed = client.post("/api/generate", json={"prompt": "A dog", "model_key": "sd_turbo", "seed": False})
    assert r_bool_seed.status_code == 400
    r_bool_cfg = client.post("/api/generate", json={"prompt": "A dog", "model_key": "sd_1_5", "guidance_scale": True})
    assert r_bool_cfg.status_code == 400

    # Non-finite guidance_scale rejected
    r_inf = client.post("/api/generate", json={"prompt": "A dog", "model_key": "sd_1_5", "guidance_scale": "inf"})
    assert r_inf.status_code == 400
    r_nan = client.post("/api/generate", json={"prompt": "A dog", "model_key": "sd_1_5", "guidance_scale": "nan"})
    assert r_nan.status_code == 400

    # /api/compare pre-validates overrides BEFORE loading any model
    r_pre = client.post(
        "/api/compare",
        json={"prompt": "A bridge", "model_keys": ["sd_turbo", "sd_1_5"], "width": 999},
    )
    assert r_pre.status_code == 400
    assert load_log == []

    # All-OOM compare returns HTTP 507
    def always_oom(spec: ModelSpec, hardware: dict):
        raise FakeCudaOOMError("CUDA out of memory")

    app_oom, _, _ = make_test_app(tmp_path / "oom", loader_fn=always_oom)
    r_oom = app_oom.test_client().post(
        "/api/compare",
        json={"prompt": "A bridge", "model_keys": ["sd_turbo", "sd_1_5"]},
    )
    assert r_oom.status_code == 507
    assert r_oom.get_json()["ok"] is False

    # All-load-fail compare returns HTTP 502
    def always_fail(spec: ModelSpec, hardware: dict):
        raise ConnectionError("HF unreachable")

    app_fail, _, _ = make_test_app(tmp_path / "fail", loader_fn=always_fail)
    r_fail = app_fail.test_client().post(
        "/api/compare",
        json={"prompt": "A bridge", "model_keys": ["sd_turbo", "sd_1_5"]},
    )
    assert r_fail.status_code == 502
    assert r_fail.get_json()["ok"] is False


def test_direct_manager_load_unload_and_history_atomicity(tmp_path):
    app, mgr, load_log = make_test_app(tmp_path)
    pipe1, _, hit1 = mgr.load_model("sd_turbo")
    assert hit1 is False
    pipe2, _, hit2 = mgr.load_model("sd_turbo")
    assert hit2 is True and pipe1 is pipe2
    mgr.unload()
    assert mgr.loaded_model_key is None
    assert load_log == ["sd_turbo"]
    # Confirm no leftover .tmp files after gallery writes
    r = app.test_client().post(
        "/api/generate",
        json={"prompt": "Test atomic write", "model_key": "sd_turbo", "width": 256, "height": 256, "steps": 1},
    )
    assert r.status_code == 200
    assert not list((tmp_path / "generated_images").glob("*.tmp"))


def test_default_pipeline_loader_cpu_fp16_safety_and_local_only(tmp_path, monkeypatch):
    import diffusers
    from model_manager import _default_pipeline_loader

    recorded_calls = []

    class FakeLoadedPipe:
        def enable_attention_slicing(self):
            pass

        def enable_vae_tiling(self):
            pass

        def __call__(self, **kwargs):
            return SimpleNamespace(images=[Image.new("RGB", (kwargs["width"], kwargs["height"]), (10, 20, 30))])

    def fake_from_pretrained(repo_id, **kwargs):
        recorded_calls.append((repo_id, dict(kwargs)))
        return FakeLoadedPipe()

    monkeypatch.setattr(diffusers.StableDiffusionPipeline, "from_pretrained", fake_from_pretrained)
    monkeypatch.setenv("Q2B_PREFER_FP16_ON_CPU", "1")
    monkeypatch.setenv("Q2B_DISABLE_SAFETY_CHECKER", "1")
    monkeypatch.setenv("HF_LOCAL_ONLY", "1")

    hw = {"device": "cpu", "dtype": "float32", "gpu_name": None, "vram_gb": None, "note": "Test CPU"}
    mgr = Text2ImageManager(loader=_default_pipeline_loader, hardware=hw)
    rec = mgr.generate(
        prompt="A smart factory test",
        model_key="bk_sdm_small",
        output_path=tmp_path / "out.png",
        width=256,
        height=256,
        steps=1,
        guidance_scale=7.5,
        seed=42,
    )
    assert len(recorded_calls) == 1
    repo_id, kwargs = recorded_calls[0]
    assert repo_id == "nota-ai/bk-sdm-small"
    assert kwargs["variant"] == "fp16"
    assert kwargs["local_files_only"] is True
    assert kwargs["safety_checker"] is None
    assert kwargs["requires_safety_checker"] is False
    assert "weights_note" in rec
    assert any("fp16 safetensors" in w for w in rec["warnings"])
    assert any("safety_checker disabled" in w for w in rec["warnings"])


def test_default_pipeline_loader_cpu_auto_prefers_cached_fp16(monkeypatch):
    import diffusers
    from model_manager import _default_pipeline_loader

    recorded_calls = []

    class FakeLoadedPipe:
        pass

    def fake_from_pretrained(repo_id, **kwargs):
        recorded_calls.append((repo_id, dict(kwargs)))
        return FakeLoadedPipe()

    monkeypatch.setattr(diffusers.StableDiffusionPipeline, "from_pretrained", fake_from_pretrained)
    monkeypatch.delenv("Q2B_PREFER_FP16_ON_CPU", raising=False)
    monkeypatch.delenv("Q2B_DISABLE_SAFETY_CHECKER", raising=False)
    monkeypatch.delenv("HF_LOCAL_ONLY", raising=False)

    hw = {"device": "cpu", "dtype": "float32", "gpu_name": None, "vram_gb": None, "note": "Test CPU"}
    pipe = _default_pipeline_loader(MODEL_REGISTRY["bk_sdm_small"], hw)
    assert len(recorded_calls) == 1
    _, kwargs = recorded_calls[0]
    assert kwargs["variant"] == "fp16"
    assert kwargs["local_files_only"] is True
    assert "safety_checker" not in kwargs  # Not silently disabled without opt-in
    assert any("reused locally cached fp16" in n for n in pipe._q2b_load_notes)
