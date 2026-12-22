"""
Multi-Model Text-to-Image Flask Web Application (Completed Q2B Project).

Extends lec9_GAN/StableDiffusion_Flask_Text2Image/svr_model.py with:
  - 7 verified Hugging Face models (dropdown selection + comparison mode)
  - Side-by-side multi-model comparison endpoint (/api/compare)
  - Sequential memory-safe loading (prevents VRAM exhaustion)
  - Configurable generation parameters + deterministic seed support
  - Image history gallery + JSON REST API + backward-compatible POST /
  - Comprehensive validation, error handling, and path-traversal protection
"""

from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from flask import Flask, jsonify, render_template, request, send_from_directory

from model_manager import (
    DEFAULT_MODEL_KEY,
    MODEL_REGISTRY,
    GenerationOOMError,
    ModelLoadError,
    Text2ImageManager,
    validate_generation_params,
)

BASE_DIR = Path(__file__).resolve().parent
GENERATED_DIR = BASE_DIR / "generated_images"
HISTORY_FILE = GENERATED_DIR / "history.json"
_HISTORY_LOCK = threading.Lock()


def _load_history(history_file: Path) -> List[Dict[str, Any]]:
    with _HISTORY_LOCK:
        if not history_file.exists():
            return []
        try:
            data = json.loads(history_file.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []


def _append_history(history_file: Path, entry: Dict[str, Any], max_items: int = 60) -> None:
    with _HISTORY_LOCK:
        history_file.parent.mkdir(parents=True, exist_ok=True)
        items: List[Dict[str, Any]] = []
        if history_file.exists():
            try:
                loaded = json.loads(history_file.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    items = loaded
            except Exception:
                items = []
        items.insert(0, entry)
        tmp_file = history_file.with_suffix(".json.tmp")
        tmp_file.write_text(json.dumps(items[:max_items], indent=2), encoding="utf-8")
        tmp_file.replace(history_file)


def _parse_int(val: Any) -> Optional[int]:
    if val is None or (isinstance(val, str) and val.strip() == ""):
        return None
    if isinstance(val, bool):
        raise ValueError("Boolean value is not valid for an integer parameter.")
    return int(val)


def _parse_float(val: Any) -> Optional[float]:
    if val is None or (isinstance(val, str) and val.strip() == ""):
        return None
    if isinstance(val, bool):
        raise ValueError("Boolean value is not valid for a numeric parameter.")
    return float(val)


def _get_json_dict() -> Dict[str, Any]:
    raw = request.get_json(silent=True)
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("Request JSON body must be a JSON object.")
    return raw


def create_app(
    manager: Optional[Text2ImageManager] = None,
    generated_dir: Optional[Path] = None,
) -> Flask:
    app = Flask(
        __name__,
        template_folder=str(BASE_DIR / "templates"),
        static_folder=str(BASE_DIR / "static"),
    )
    img_dir = Path(generated_dir) if generated_dir else GENERATED_DIR
    img_dir.mkdir(parents=True, exist_ok=True)
    history_file = img_dir / "history.json"
    mgr = manager or Text2ImageManager()

    app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024  # 2 MB request cap
    app.config["IMAGE_MANAGER"] = mgr
    app.config["GENERATED_DIR"] = img_dir

    @app.route("/", methods=["GET", "POST"])
    def index():
        models_list = [spec.to_public_dict() for spec in MODEL_REGISTRY.values()]
        if request.method == "POST":
            # Backward-compatible form submission handler
            prompt = request.form.get("prompt", "")
            model_key = request.form.get("model_key", DEFAULT_MODEL_KEY)
            neg_prompt = request.form.get("negative_prompt", "")
            try:
                fname = f"{model_key}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.png"
                record = mgr.generate(
                    prompt=prompt,
                    model_key=model_key,
                    output_path=img_dir / fname,
                    negative_prompt=neg_prompt,
                    width=_parse_int(request.form.get("width")),
                    height=_parse_int(request.form.get("height")),
                    steps=_parse_int(request.form.get("steps")),
                    guidance_scale=_parse_float(request.form.get("guidance_scale")),
                    seed=_parse_int(request.form.get("seed")),
                )
                record["created_at"] = datetime.now(timezone.utc).isoformat()
                record["mode"] = "single"
                _append_history(history_file, record)
                return render_template(
                    "index.html",
                    models=models_list,
                    default_model=model_key,
                    hardware=mgr.hardware,
                    image_url=record["image_url"],
                    result=record,
                    gallery=_load_history(history_file)[:12],
                )
            except (ValueError, ModelLoadError, GenerationOOMError, RuntimeError) as exc:
                return (
                    render_template(
                        "index.html",
                        models=models_list,
                        default_model=model_key if model_key in MODEL_REGISTRY else DEFAULT_MODEL_KEY,
                        hardware=mgr.hardware,
                        error=str(exc),
                        gallery=_load_history(history_file)[:12],
                    ),
                    400 if isinstance(exc, ValueError) else 500,
                )

        return render_template(
            "index.html",
            models=models_list,
            default_model=DEFAULT_MODEL_KEY,
            hardware=mgr.hardware,
            gallery=_load_history(history_file)[:12],
        )

    @app.route("/api/health", methods=["GET"])
    def api_health():
        return jsonify({
            "status": "ok",
            "hardware": mgr.hardware,
            "loaded_model": mgr.loaded_model_key,
            "available_models": len(MODEL_REGISTRY),
        })

    @app.route("/api/models", methods=["GET"])
    def api_models():
        return jsonify({
            "default_model": DEFAULT_MODEL_KEY,
            "models": [spec.to_public_dict() for spec in MODEL_REGISTRY.values()],
        })

    @app.route("/api/gallery", methods=["GET"])
    def api_gallery():
        return jsonify({"items": _load_history(history_file)})

    @app.route("/generated_images/<path:filename>", methods=["GET"])
    def serve_generated_image(filename: str):
        # Strictly prevent serving non-image files or path traversal
        if "/" in filename or "\\" in filename or ".." in filename:
            return jsonify({"error": "Invalid filename."}), 400
        if not filename.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
            return jsonify({"error": "Unsupported file type."}), 400
        return send_from_directory(str(img_dir), filename)

    @app.route("/api/generate", methods=["POST"])
    def api_generate():
        try:
            data = _get_json_dict()
            model_key = str(data.get("model_key", DEFAULT_MODEL_KEY)).strip()
            prompt = str(data.get("prompt", ""))
            neg_prompt = str(data.get("negative_prompt", ""))
            width = _parse_int(data.get("width"))
            height = _parse_int(data.get("height"))
            steps = _parse_int(data.get("steps"))
            guidance = _parse_float(data.get("guidance_scale"))
            seed = _parse_int(data.get("seed"))

            fname = f"{model_key}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.png"
            record = mgr.generate(
                prompt=prompt,
                model_key=model_key,
                output_path=img_dir / fname,
                negative_prompt=neg_prompt,
                width=width,
                height=height,
                steps=steps,
                guidance_scale=guidance,
                seed=seed,
            )
            record["created_at"] = datetime.now(timezone.utc).isoformat()
            record["mode"] = "single"
            _append_history(history_file, record)
            return jsonify({"ok": True, "result": record})
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc), "error_type": "validation"}), 400
        except GenerationOOMError as exc:
            return jsonify({"ok": False, "error": str(exc), "error_type": "oom"}), 507
        except ModelLoadError as exc:
            return jsonify({"ok": False, "error": str(exc), "error_type": "model_load"}), 502
        except Exception as exc:
            return jsonify({"ok": False, "error": f"{type(exc).__name__}: {exc}", "error_type": "runtime"}), 500

    @app.route("/api/compare", methods=["POST"])
    def api_compare():
        try:
            data = _get_json_dict()
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc), "error_type": "validation"}), 400

        prompt = str(data.get("prompt", "")).strip()
        if not prompt:
            return jsonify({"ok": False, "error": "Prompt cannot be empty.", "error_type": "validation"}), 400

        model_keys = data.get("model_keys")
        if not isinstance(model_keys, list) or len(model_keys) < 2:
            return jsonify({
                "ok": False,
                "error": "Please select at least 2 models to compare.",
                "error_type": "validation",
            }), 400

        # Deduplicate while preserving order
        unique_keys: List[str] = []
        for k in model_keys:
            ks = str(k).strip()
            if ks not in MODEL_REGISTRY:
                return jsonify({
                    "ok": False,
                    "error": f"Invalid model key '{ks}'. Available: {', '.join(MODEL_REGISTRY.keys())}.",
                    "error_type": "validation",
                }), 400
            if ks not in unique_keys:
                unique_keys.append(ks)

        if len(unique_keys) < 2:
            return jsonify({"ok": False, "error": "Select at least 2 distinct models.", "error_type": "validation"}), 400

        try:
            neg_prompt = str(data.get("negative_prompt", ""))
            seed = _parse_int(data.get("seed"))
            if seed is None:
                seed = 42
            # Optional overrides; if omitted, each model uses its verified native defaults
            width_override = _parse_int(data.get("width"))
            height_override = _parse_int(data.get("height"))
            steps_override = _parse_int(data.get("steps"))
            guidance_override = _parse_float(data.get("guidance_scale"))
            # Pre-validate parameters for every model BEFORE loading/evicting any model
            for mkey in unique_keys:
                validate_generation_params(
                    prompt=prompt,
                    model_key=mkey,
                    negative_prompt=neg_prompt,
                    width=width_override,
                    height=height_override,
                    steps=steps_override,
                    guidance_scale=guidance_override,
                    seed=seed,
                )
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc), "error_type": "validation"}), 400

        comparison_id = f"cmp_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        results: List[Dict[str, Any]] = []
        any_ok = False

        for mkey in unique_keys:
            spec = MODEL_REGISTRY[mkey]
            fname = f"{comparison_id}_{mkey}.png"
            try:
                rec = mgr.generate(
                    prompt=prompt,
                    model_key=mkey,
                    output_path=img_dir / fname,
                    negative_prompt=neg_prompt,
                    width=width_override,
                    height=height_override,
                    steps=steps_override,
                    guidance_scale=guidance_override,
                    seed=seed,
                )
                rec["status"] = "ok"
                rec["created_at"] = datetime.now(timezone.utc).isoformat()
                rec["mode"] = "compare"
                rec["comparison_id"] = comparison_id
                _append_history(history_file, rec)
                results.append(rec)
                any_ok = True
            except (ValueError, ModelLoadError, GenerationOOMError, RuntimeError) as exc:
                err_type = (
                    "oom" if isinstance(exc, GenerationOOMError)
                    else "model_load" if isinstance(exc, ModelLoadError)
                    else "validation" if isinstance(exc, ValueError)
                    else "runtime"
                )
                results.append({
                    "status": "error",
                    "model_key": spec.key,
                    "model_name": spec.display_name,
                    "repo_id": spec.repo_id,
                    "error": str(exc),
                    "error_type": err_type,
                })

        if any_ok:
            status_code = 200
        else:
            err_types = {r.get("error_type") for r in results}
            if err_types == {"validation"}:
                status_code = 400
            elif "oom" in err_types:
                status_code = 507
            elif err_types == {"model_load"}:
                status_code = 502
            else:
                status_code = 500
        return (
            jsonify({
                "ok": any_ok,
                "comparison_id": comparison_id,
                "prompt": prompt,
                "seed": seed,
                "results": results,
            }),
            status_code,
        )

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=8888, use_reloader=False)
