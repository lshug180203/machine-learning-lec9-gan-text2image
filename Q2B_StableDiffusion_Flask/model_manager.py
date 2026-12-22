"""
Model registry, hardware detection, memory-safe sequential loading,
and text-to-image inference manager for Q2B StableDiffusion Flask App.

Fixes bugs present in the original lec9_GAN/StableDiffusion_Flask_Text2Image/text2img_model.py:
  1. Fixed GUIDANCE_SCALE default from 0.75 -> 7.5 (standard CFG) and 0.0 for distilled turbo models.
  2. Fixed invalid keyword arg `num_images_per_request` -> `num_images_per_prompt`.
  3. Replaced global stateful `torch.manual_seed(42)` generator with a fresh per-call Generator.
  4. Removed deprecated/inaccessible `stabilityai/stable-diffusion-2-1` (HTTP 401 on HF API).
  5. Updated `runwayml/stable-diffusion-v1-5` -> canonical `stable-diffusion-v1-5/stable-diffusion-v1-5`.
  6. Added sequential single-model caching + VRAM cleanup + OOM / load error handling.
"""

from __future__ import annotations

import gc
import math
import os
import threading
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from PIL import Image

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    repo_id: str
    pipeline_type: str  # "auto" | "sd" | "diffusion"
    default_width: int
    default_height: int
    default_steps: int
    default_guidance: float
    supports_negative_prompt: bool
    recommended_device: str
    approx_fp16_gb: str
    license: str
    variant: Optional[str]
    description: str
    origin: str  # "original" | "new"

    def to_public_dict(self) -> Dict[str, Any]:
        return asdict(self)


# All repositories verified via Hugging Face Hub API (gated=False)
MODEL_REGISTRY: Dict[str, ModelSpec] = {
    "sd_turbo": ModelSpec(
        key="sd_turbo",
        display_name="SD-Turbo (Fast, 1–4 steps)",
        repo_id="stabilityai/sd-turbo",
        pipeline_type="auto",
        default_width=512,
        default_height=512,
        default_steps=2,
        default_guidance=0.0,
        supports_negative_prompt=False,
        recommended_device="CPU or GPU",
        approx_fp16_gb="2.58 GB",
        license="SAI Non-Commercial (see model card)",
        variant="fp16",
        description="Ultra-fast distilled SD 2.1 model. CFG-free (guidance=0.0). Best option for quick CPU tests.",
        origin="new",
    ),
    "bk_sdm_small": ModelSpec(
        key="bk_sdm_small",
        display_name="BK-SDM-Small (Compact)",
        repo_id="nota-ai/bk-sdm-small",
        pipeline_type="sd",
        default_width=512,
        default_height=512,
        default_steps=20,
        default_guidance=7.5,
        supports_negative_prompt=True,
        recommended_device="CPU or GPU",
        approx_fp16_gb="1.99 GB",
        license="CreativeML OpenRAIL-M",
        variant="fp16",
        description="Structurally pruned Stable Diffusion v1.4 retained from the original project list. Very lightweight.",
        origin="original",
    ),
    "sd_1_5": ModelSpec(
        key="sd_1_5",
        display_name="Stable Diffusion v1.5",
        repo_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
        pipeline_type="auto",
        default_width=512,
        default_height=512,
        default_steps=25,
        default_guidance=7.5,
        supports_negative_prompt=True,
        recommended_device="GPU (CPU slow)",
        approx_fp16_gb="2.74 GB",
        license="CreativeML OpenRAIL-M",
        variant="fp16",
        description="Canonical community mirror of SD v1.5 (replaces deprecated runwayml/ alias). Versatile 512x512 baseline.",
        origin="new",
    ),
    "dreamlike_photoreal": ModelSpec(
        key="dreamlike_photoreal",
        display_name="Dreamlike Photoreal 2.0",
        repo_id="dreamlike-art/dreamlike-photoreal-2.0",
        pipeline_type="sd",
        default_width=512,
        default_height=512,
        default_steps=25,
        default_guidance=7.5,
        supports_negative_prompt=True,
        recommended_device="GPU (CPU slow)",
        approx_fp16_gb="4.27 GB (fp32 sf)",
        license="Dreamlike (see model card)",
        variant=None,
        description="Photorealistic SD 1.5 fine-tune retained from the original project list. Great for realistic photography.",
        origin="original",
    ),
    "ssd_1b": ModelSpec(
        key="ssd_1b",
        display_name="Segmind SSD-1B (Distilled SDXL)",
        repo_id="segmind/SSD-1B",
        pipeline_type="diffusion",
        default_width=1024,
        default_height=1024,
        default_steps=25,
        default_guidance=7.5,
        supports_negative_prompt=True,
        recommended_device="GPU (8+ GB VRAM)",
        approx_fp16_gb="4.47 GB",
        license="Apache-2.0",
        variant="fp16",
        description="50% smaller knowledge-distilled SDXL architecture delivering 1024x1024 images faster than SDXL Base.",
        origin="new",
    ),
    "sdxl_turbo": ModelSpec(
        key="sdxl_turbo",
        display_name="SDXL-Turbo (Fast SDXL)",
        repo_id="stabilityai/sdxl-turbo",
        pipeline_type="auto",
        default_width=512,
        default_height=512,
        default_steps=4,
        default_guidance=0.0,
        supports_negative_prompt=False,
        recommended_device="GPU (8+ GB VRAM)",
        approx_fp16_gb="6.94 GB",
        license="SAI Non-Commercial Community",
        variant="fp16",
        description="Adversarial Diffusion Distillation (ADD) version of SDXL. CFG-free, 1–4 steps.",
        origin="new",
    ),
    "sdxl_base": ModelSpec(
        key="sdxl_base",
        display_name="Stable Diffusion XL 1.0",
        repo_id="stabilityai/stable-diffusion-xl-base-1.0",
        pipeline_type="auto",
        default_width=1024,
        default_height=1024,
        default_steps=25,
        default_guidance=7.5,
        supports_negative_prompt=True,
        recommended_device="GPU (12+ GB VRAM)",
        approx_fp16_gb="7.11 GB",
        license="OpenRAIL++",
        variant="fp16",
        description="Flagship open SDXL 1.0 base model with dual CLIP text encoders and native 1024x1024 output.",
        origin="new",
    ),
}

DEFAULT_MODEL_KEY = "sd_turbo"
MAX_PROMPT_CHARS = 1000
VALID_RESOLUTIONS = {256, 384, 512, 768, 1024}


class ModelLoadError(RuntimeError):
    """Raised when a model cannot be loaded from Hugging Face or local cache."""


class GenerationOOMError(RuntimeError):
    """Raised when GPU/CPU memory is exhausted during model load or inference."""


def detect_hardware() -> Dict[str, Any]:
    """Detect available compute device without throwing if torch is unavailable."""
    if torch is None:
        return {
            "device": "cpu",
            "dtype": "float32",
            "gpu_name": None,
            "vram_gb": None,
            "torch_available": False,
            "note": "PyTorch is not installed in this environment.",
        }

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        return {
            "device": "cuda",
            "dtype": "float16",
            "gpu_name": torch.cuda.get_device_name(0),
            "vram_gb": round(props.total_memory / (1024 ** 3), 2),
            "torch_available": True,
            "torch_version": torch.__version__,
            "note": "CUDA acceleration active; sequential single-model loading enabled to prevent VRAM exhaustion.",
        }

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return {
            "device": "mps",
            "dtype": "float16",
            "gpu_name": "Apple Silicon MPS",
            "vram_gb": None,
            "torch_available": True,
            "torch_version": torch.__version__,
            "note": "Apple MPS acceleration active.",
        }

    return {
        "device": "cpu",
        "dtype": "float32",
        "gpu_name": None,
        "vram_gb": None,
        "torch_available": True,
        "torch_version": torch.__version__,
        "note": "Running on CPU (no CUDA GPU detected). Use SD-Turbo or BK-SDM-Small for practical speeds.",
    }


def validate_generation_params(
    prompt: str,
    model_key: str,
    negative_prompt: str = "",
    width: Optional[int] = None,
    height: Optional[int] = None,
    steps: Optional[int] = None,
    guidance_scale: Optional[float] = None,
    seed: Optional[int] = None,
) -> Tuple[Dict[str, Any], List[str]]:
    """Validate and normalize generation inputs. Returns (clean_params, warnings)."""
    if model_key not in MODEL_REGISTRY:
        raise ValueError(
            f"Invalid model key '{model_key}'. Choose one of: {', '.join(MODEL_REGISTRY.keys())}."
        )

    clean_prompt = (prompt or "").strip()
    if not clean_prompt:
        raise ValueError("Prompt cannot be empty. Please enter a descriptive text prompt.")
    if len(clean_prompt) > MAX_PROMPT_CHARS:
        raise ValueError(f"Prompt is too long ({len(clean_prompt)} chars). Maximum is {MAX_PROMPT_CHARS}.")

    spec = MODEL_REGISTRY[model_key]
    warnings: List[str] = []

    w_raw = spec.default_width if width is None else width
    h_raw = spec.default_height if height is None else height
    if isinstance(w_raw, bool) or isinstance(h_raw, bool):
        raise ValueError("Width and height must be integers, not booleans.")
    w = int(w_raw)
    h = int(h_raw)
    if w not in VALID_RESOLUTIONS or h not in VALID_RESOLUTIONS:
        raise ValueError(f"Resolution must be chosen from {sorted(VALID_RESOLUTIONS)} pixels (got {w}x{h}).")

    steps_raw = spec.default_steps if steps is None else steps
    if isinstance(steps_raw, bool):
        raise ValueError("Inference steps must be an integer, not a boolean.")
    n_steps = int(steps_raw)
    if not (1 <= n_steps <= 100):
        raise ValueError(f"Inference steps must be between 1 and 100 (got {n_steps}).")

    cfg_raw = spec.default_guidance if guidance_scale is None else guidance_scale
    if isinstance(cfg_raw, bool):
        raise ValueError("Guidance scale must be a number, not a boolean.")
    cfg_val = float(cfg_raw)
    if not math.isfinite(cfg_val) or not (0.0 <= cfg_val <= 20.0):
        raise ValueError(f"Guidance scale must be a finite number between 0.0 and 20.0 (got {cfg_val}).")

    clean_neg = (negative_prompt or "").strip()
    if not spec.supports_negative_prompt:
        if cfg_val != 0.0:
            warnings.append(
                f"{spec.display_name} is a CFG-free distilled model; overriding guidance_scale {cfg_val} -> 0.0."
            )
            cfg_val = 0.0
        if clean_neg:
            warnings.append(
                f"{spec.display_name} does not use negative prompts; negative_prompt was ignored."
            )
            clean_neg = ""

    seed_raw = 42 if seed is None else seed
    if isinstance(seed_raw, bool):
        raise ValueError("Seed must be an integer, not a boolean.")
    clean_seed = int(seed_raw)
    if not (0 <= clean_seed <= 2 ** 32 - 1):
        raise ValueError("Seed must be an integer between 0 and 4294967295.")

    return (
        {
            "prompt": clean_prompt,
            "negative_prompt": clean_neg,
            "model_key": model_key,
            "width": w,
            "height": h,
            "steps": n_steps,
            "guidance_scale": cfg_val,
            "seed": clean_seed,
        },
        warnings,
    )


def _env_flag(name: str, default: str = "0") -> str:
    return os.environ.get(name, default).strip().lower()


def _is_truthy(val: str) -> bool:
    return val in ("1", "true", "yes", "on")


def _default_pipeline_loader(spec: ModelSpec, hardware: Dict[str, Any]) -> Any:
    """Real Hugging Face Diffusers pipeline loader with memory optimizations.

    Supports optional environment controls for constrained CPU/offline setups:
      - Q2B_PREFER_FP16_ON_CPU: "1"/"true" loads fp16 safetensors cast to float32 on CPU
        (halves download size); "auto" (default) reuses locally cached fp16 weights if present.
      - Q2B_DISABLE_SAFETY_CHECKER: "1"/"true" sets safety_checker=None for benign academic
        tests when the ~1.2 GB safety checker weights are not desired (always emits a warning).
      - HF_LOCAL_ONLY: "1"/"true" restricts loading to the local Hugging Face cache.
    """
    from diffusers import AutoPipelineForText2Image, DiffusionPipeline, StableDiffusionPipeline

    device = hardware["device"]
    dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
    kwargs: Dict[str, Any] = {"torch_dtype": dtype, "use_safetensors": True}
    load_notes: List[str] = []

    # Read optional HF token ONLY from environment variable (never hardcoded or sent to frontend)
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        kwargs["token"] = hf_token

    local_only = _is_truthy(_env_flag("HF_LOCAL_ONLY", "0"))
    if local_only:
        kwargs["local_files_only"] = True

    disable_safety = _is_truthy(_env_flag("Q2B_DISABLE_SAFETY_CHECKER", "0"))
    if disable_safety and spec.pipeline_type in ("sd", "auto"):
        kwargs["safety_checker"] = None
        kwargs["requires_safety_checker"] = False
        load_notes.append(
            "safety_checker disabled via Q2B_DISABLE_SAFETY_CHECKER=1 (academic/benign prompt mode)"
        )

    prefer_fp16_cpu = _env_flag("Q2B_PREFER_FP16_ON_CPU", "auto")
    use_fp16_variant = False
    if spec.variant == "fp16":
        if device in ("cuda", "mps"):
            use_fp16_variant = True
        elif _is_truthy(prefer_fp16_cpu):
            use_fp16_variant = True
            load_notes.append("fp16 safetensors loaded as float32 on CPU")

    if use_fp16_variant:
        kwargs["variant"] = "fp16"

    if spec.pipeline_type == "auto":
        cls = AutoPipelineForText2Image
    elif spec.pipeline_type == "sd":
        cls = StableDiffusionPipeline
    else:
        cls = DiffusionPipeline

    pipe = None
    # In CPU "auto" mode, prefer already-cached fp16 weights before downloading fp32 weights
    if device == "cpu" and spec.variant == "fp16" and prefer_fp16_cpu == "auto" and not use_fp16_variant:
        try:
            cache_kwargs = {**kwargs, "variant": "fp16", "local_files_only": True}
            pipe = cls.from_pretrained(spec.repo_id, **cache_kwargs)
            load_notes.append("reused locally cached fp16 safetensors as float32 on CPU")
        except (ValueError, OSError):
            pipe = None

    if pipe is None:
        try:
            pipe = cls.from_pretrained(spec.repo_id, **kwargs)
        except (ValueError, OSError):
            # Fallback if fp16 safetensors variant is not published
            if "variant" in kwargs and not local_only:
                kwargs.pop("variant", None)
                load_notes = [n for n in load_notes if "fp16 safetensors" not in n]
                pipe = cls.from_pretrained(spec.repo_id, **kwargs)
            else:
                raise

    if device in ("cuda", "mps"):
        pipe = pipe.to(device)

    # Apply memory optimizations when supported
    if hasattr(pipe, "enable_attention_slicing"):
        try:
            pipe.enable_attention_slicing()
        except Exception:
            pass
    if hasattr(pipe, "enable_vae_tiling"):
        try:
            pipe.enable_vae_tiling()
        except Exception:
            pass
    if load_notes:
        try:
            pipe._q2b_load_notes = load_notes
        except Exception:
            pass
    return pipe


class Text2ImageManager:
    """
    Thread-safe, memory-conscious manager that keeps at most one large pipeline
    resident in memory at a time (sequential loading for comparison mode).
    """

    def __init__(
        self,
        loader: Optional[Callable[[ModelSpec, Dict[str, Any]], Any]] = None,
        hardware: Optional[Dict[str, Any]] = None,
    ):
        self._lock = threading.RLock()
        self._loader = loader or _default_pipeline_loader
        self.hardware = hardware or detect_hardware()
        self._current_key: Optional[str] = None
        self._current_pipe: Any = None

    @property
    def loaded_model_key(self) -> Optional[str]:
        return self._current_key

    def _flush_memory(self) -> None:
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass

    def unload(self) -> None:
        with self._lock:
            if self._current_pipe is not None:
                del self._current_pipe
                self._current_pipe = None
                self._current_key = None
            self._flush_memory()

    def load_model(self, model_key: str) -> Tuple[Any, float, bool]:
        """Returns (pipeline, load_time_s, cache_hit)."""
        if model_key not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model key: {model_key}")

        with self._lock:
            if self._current_key == model_key and self._current_pipe is not None:
                return self._current_pipe, 0.0, True

            # Unload previous model BEFORE loading next to avoid VRAM exhaustion
            self.unload()
            spec = MODEL_REGISTRY[model_key]
            t0 = time.perf_counter()
            try:
                pipe = self._loader(spec, self.hardware)
            except Exception as exc:
                self._flush_memory()
                msg = str(exc)
                if "OutOfMemory" in type(exc).__name__ or "out of memory" in msg.lower():
                    raise GenerationOOMError(
                        f"Insufficient memory to load '{spec.display_name}'. "
                        f"Try a lighter model (e.g., SD-Turbo or BK-SDM-Small) or reduce resolution."
                    ) from exc
                raise ModelLoadError(
                    f"Failed to load '{spec.display_name}' ({spec.repo_id}): {type(exc).__name__}: {msg}"
                ) from exc

            self._current_key = model_key
            self._current_pipe = pipe
            return pipe, round(time.perf_counter() - t0, 2), False

    def _make_generator(self, seed: int):
        if torch is None:
            return None
        gen_device = "cuda" if self.hardware["device"] == "cuda" else "cpu"
        return torch.Generator(device=gen_device).manual_seed(seed)

    def generate(
        self,
        prompt: str,
        model_key: str,
        output_path: Path,
        negative_prompt: str = "",
        width: Optional[int] = None,
        height: Optional[int] = None,
        steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        seed: Optional[int] = 42,
    ) -> Dict[str, Any]:
        clean, warnings = validate_generation_params(
            prompt=prompt,
            model_key=model_key,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            steps=steps,
            guidance_scale=guidance_scale,
            seed=seed,
        )
        spec = MODEL_REGISTRY[model_key]

        with self._lock:
            pipe, load_time_s, cache_hit = self.load_model(model_key)
            load_notes = getattr(pipe, "_q2b_load_notes", None) or []
            if load_notes:
                warnings.extend(load_notes)

            if torch is not None and self.hardware["device"] == "cuda":
                torch.cuda.reset_peak_memory_stats()

            call_kwargs: Dict[str, Any] = {
                "prompt": clean["prompt"],
                "num_inference_steps": clean["steps"],
                "guidance_scale": clean["guidance_scale"],
                "num_images_per_prompt": 1,  # Fixed bug from original `num_images_per_request`
                "height": clean["height"],
                "width": clean["width"],
            }
            gen = self._make_generator(clean["seed"])
            if gen is not None:
                call_kwargs["generator"] = gen
            if spec.supports_negative_prompt and clean["negative_prompt"]:
                call_kwargs["negative_prompt"] = clean["negative_prompt"]

            if torch is not None and self.hardware["device"] == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            try:
                result = pipe(**call_kwargs)
                image: Image.Image = result.images[0]
            except Exception as exc:
                msg = str(exc)
                if "OutOfMemory" in type(exc).__name__ or "out of memory" in msg.lower():
                    self._flush_memory()
                    raise GenerationOOMError(
                        f"Memory exhausted while generating with '{spec.display_name}'. "
                        f"Lower resolution/steps or choose a smaller model."
                    ) from exc
                raise RuntimeError(
                    f"Image generation failed on '{spec.display_name}': {type(exc).__name__}: {msg}"
                ) from exc

            if torch is not None and self.hardware["device"] == "cuda":
                torch.cuda.synchronize()
            gen_time_s = round(time.perf_counter() - t0, 2)
            peak_vram_gb = (
                round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
                if (torch is not None and self.hardware["device"] == "cuda")
                else None
            )

            output_path.parent.mkdir(parents=True, exist_ok=True)
            image.save(output_path)

        return {
            "model_key": spec.key,
            "model_name": spec.display_name,
            "repo_id": spec.repo_id,
            "license": spec.license,
            "prompt": clean["prompt"],
            "negative_prompt": clean["negative_prompt"],
            "width": clean["width"],
            "height": clean["height"],
            "steps": clean["steps"],
            "guidance_scale": clean["guidance_scale"],
            "seed": clean["seed"],
            "load_time_s": load_time_s,
            "generation_time_s": gen_time_s,
            "total_time_s": round(load_time_s + gen_time_s, 2),
            "cache_hit": cache_hit,
            "peak_vram_gb": peak_vram_gb,
            "device": self.hardware["device"],
            "warnings": warnings,
            "filename": output_path.name,
            "image_url": f"/generated_images/{output_path.name}",
            **({"weights_note": "; ".join(load_notes)} if load_notes else {}),
        }
