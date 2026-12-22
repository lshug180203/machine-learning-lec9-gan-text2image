"""
Builds Text_to_Image_Comparison_Completed.ipynb (nbformat v4.5) preserving the
3 original Colab models (SDXL 1.0, Playground v2.5, Kandinsky 2.2) and integrating
4 new open Hugging Face models + 1 optional gated flagship model (FLUX.1-schnell).

Validates JSON structure and Python AST syntax of every code cell.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

OUT_NB = Path(__file__).resolve().parent / "Text_to_Image_Comparison_Completed.ipynb"


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.strip("\n").splitlines(keepends=True),
    }


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip("\n").splitlines(keepends=True),
    }


cells = [
    # ==================== 1. INTRODUCTION ====================
    md("""
# Text-to-Image Model Comparison (Completed Lab Notebook)

**Course:** Machine Learning — Lecture 9 (Generative AI & Diffusion Models)  
**Original Baseline Notebook:** `lec9_GAN/Text_to_Image_Comparison.ipynb` (single code cell comparing SDXL 1.0, Playground v2.5, and Kandinsky 2.2 on one cyberpunk prompt)

## 1. Introduction & Objectives

In this upgraded laboratory notebook, we preserve the original educational goal and all three baseline models while addressing the limitations of the starter notebook:

- **Modular structure:** Replaced the single monolithic code cell with documented Markdown and Code cells following the ML notebook workflow.
- **Expanded model suite (8 verified Hugging Face models total):**
  - *Original 3 models:* **SDXL 1.0**, **Playground v2.5**, and **Kandinsky 2.2**
  - *4 newly integrated open models (no token required):* **Stable Diffusion v1.5** (canonical mirror), **Segmind SSD-1B** (distilled SDXL), **SDXL-Turbo** (1–4 step ADD), and **SD-Turbo** (compact 1–4 step SD2.1-based)
  - *1 optional gated flagship model:* **FLUX.1-schnell** (disabled by default; requires `HF_TOKEN` + license acceptance + higher VRAM/offloading)
- **Controlled multi-prompt benchmark:** Evaluates every model using the **exact same 5 prompts** across 5 distinct categories (realistic photography, engineering/technology, nature/landscapes, architecture, artistic illustration) with a fixed random seed (`SEED = 42`).
- **Real measurements only:** Logs wall-clock generation time, model load time, resolution, peak GPU VRAM (when CUDA is available), and saves all generated images, side-by-side comparison grids, CSV/JSON metrics, and evaluation charts.
- **Robustness & memory safety:** Automatic GPU/CPU detection, sequential model loading with `gc.collect()` + `torch.cuda.empty_cache()`, attention slicing / VAE tiling / CPU offloading, and explicit `try/except` handling for OOM, gated repositories, and download failures.

> **Recommended Runtime:** Google Colab with **T4 GPU (15–16 GB VRAM)** or better (`Runtime -> Change runtime type -> T4 GPU`). CPU execution is supported for compact models (`sd_turbo`, `sd_1_5`) but is substantially slower for 1024×1024 SDXL-class models.
"""),

    # ==================== 2. INSTALLATIONS ====================
    md("""
## 2. Required Installations & Environment Check

We install only the required libraries (`diffusers`, `transformers`, `accelerate`, `safetensors`, `huggingface_hub`, `Pillow`, `matplotlib`, `pandas`, and `sentencepiece`/`protobuf` for T5 tokenizers if FLUX is enabled). We skip reinstalling packages that are already present.
"""),

    code("""
# Install only missing/needed dependencies (safe for Google Colab & local Jupyter)
import importlib.util, subprocess, sys

required = {
    "diffusers": "diffusers>=0.30.0",
    "transformers": "transformers>=4.44.0",
    "accelerate": "accelerate>=0.33.0",
    "safetensors": "safetensors>=0.4.3",
    "huggingface_hub": "huggingface_hub>=0.24.0",
    "PIL": "Pillow>=10.0.0",
    "matplotlib": "matplotlib>=3.8.0",
    "pandas": "pandas>=2.0.0",
}

missing = [spec for mod, spec in required.items() if importlib.util.find_spec(mod) is None]
if missing:
    print("Installing missing packages:", missing)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
else:
    print("All required packages are already installed.")
"""),

    md("""
### 2.1 Hardware & Library Verification

This cell verifies PyTorch, Diffusers, CUDA/MPS availability, and creates output folders (`generated_images/` and `results/`).
"""),

    code("""
import gc
import json
import os
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image
from diffusers import (
    AutoPipelineForText2Image,
    DiffusionPipeline,
    KandinskyV22Pipeline,
    KandinskyV22PriorPipeline,
)
import diffusers
import transformers

warnings.filterwarnings("ignore", category=FutureWarning)

# Automatic device & dtype selection
if torch.cuda.is_available():
    DEVICE = "cuda"
    DTYPE = torch.float16
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"Device: CUDA ({gpu_name}, {gpu_mem_gb:.1f} GB VRAM) | dtype: {DTYPE}")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = "mps"
    DTYPE = torch.float16
    gpu_mem_gb = None
    print(f"Device: Apple MPS | dtype: {DTYPE}")
else:
    DEVICE = "cpu"
    DTYPE = torch.float32
    gpu_mem_gb = None
    print(f"Device: CPU (no CUDA GPU detected) | dtype: {DTYPE}")
    print("NOTE: On CPU, enable only lightweight models (e.g., sd_turbo) unless you have ample time.")

print(f"PyTorch: {torch.__version__} | Diffusers: {diffusers.__version__} | Transformers: {transformers.__version__}")

OUT_IMG_DIR = Path("generated_images")
OUT_RES_DIR = Path("results")
OUT_IMG_DIR.mkdir(parents=True, exist_ok=True)
OUT_RES_DIR.mkdir(parents=True, exist_ok=True)
print(f"Outputs will be saved to: {OUT_IMG_DIR.resolve()} and {OUT_RES_DIR.resolve()}")
"""),

    md("""
*Analysis:* Confirm the detected accelerator above before executing heavy models. On a Colab T4 (15–16 GB VRAM), all 7 ungated models run sequentially in `float16` after flushing GPU memory between runs. If running on CPU, restrict `ACTIVE_MODELS` in Section 3 to `["sd_turbo"]` to avoid multi-hour runtimes.
"""),

    # ==================== 3. MODEL SELECTION ====================
    md("""
## 3. Model Selection & Verified Hugging Face Metadata

All repositories below were verified directly against the **Hugging Face Hub API** (`https://huggingface.co/api/models/<repo>`).

| Key | Repository ID | Origin | Pipeline Class | License | Gated / Auth? | Approx. FP16 Size | Colab T4 (16 GB) Fit |
|---|---|---|---|---|---|---|---|
| `sdxl_1_0` | `stabilityai/stable-diffusion-xl-base-1.0` | Original | `AutoPipelineForText2Image` | OpenRAIL++ | No | 7.11 GB | Yes (sequential) |
| `playground_v2_5` | `playgroundai/playground-v2.5-1024px-aesthetic` | Original | `DiffusionPipeline` | Playground v2.5 Community | No | ~6.94 GB* | Yes (sequential) |
| `kandinsky_2_2` | `kandinsky-community/kandinsky-2-2-prior` + `decoder` | Original | `KandinskyV22PriorPipeline` + `KandinskyV22Pipeline` | Apache-2.0 | No | ~7.9 GB (prior+dec) | Yes (sequential + offload) |
| `sd_1_5` | `stable-diffusion-v1-5/stable-diffusion-v1-5` | **New** | `AutoPipelineForText2Image` | CreativeML OpenRAIL-M | No | 2.74 GB | Yes (fast, low VRAM) |
| `ssd_1b` | `segmind/SSD-1B` | **New** | `DiffusionPipeline` | Apache-2.0 | No | 4.47 GB | Yes (distilled SDXL) |
| `sdxl_turbo` | `stabilityai/sdxl-turbo` | **New** | `AutoPipelineForText2Image` | SAI NC Community | No | 6.94 GB | Yes (1–4 steps) |
| `sd_turbo` | `stabilityai/sd-turbo` | **New** | `AutoPipelineForText2Image` | SAI NC (see model card; HF `cardData.license=None`) | No | 2.58 GB | Yes (CPU-feasible) |
| `flux_1_schnell` | `black-forest-labs/FLUX.1-schnell` | **New (Opt.)** | `FluxPipeline` | Apache-2.0 | **Yes (auto)** + `HF_TOKEN` | ~23.8 GB (bf16) | Tight: needs sequential CPU offload or 4-bit quantization (L4/A100 recommended) |

*Note on repository audit:*
- `runwayml/stable-diffusion-v1-5` redirects to the canonical community repo `stable-diffusion-v1-5/stable-diffusion-v1-5`.
- `stabilityai/stable-diffusion-2-1` returned **HTTP 401** on the Hugging Face API during audit and was therefore **excluded** to prevent broken runs.
- *Note:* Playground v2.5 stores both fp16 and fp32 variants in its repository; specifying `variant="fp16"` downloads only the compact half-precision weights (~6.94 GB).
- **Important parameter differences:** Distilled models (`sdxl_turbo`, `sd_turbo`) and rectified-flow `FLUX.1-schnell` are trained **without classifier-free guidance (CFG)** (`guidance_scale=0.0`), so they **do not use negative prompts** and need only **1–4 inference steps**. Standard diffusion models use `num_inference_steps=25` with each model's recommended guidance scale (`7.5` for SDXL 1.0, SD v1.5, and SSD-1B; `3.0` for Playground v2.5; `4.0` for Kandinsky 2.2), as documented in the registry table below.
"""),

    code("""
# Model Registry with verified repository IDs and documented inference settings
SEED = 42
COMMON_NEGATIVE_PROMPT = (
    "blurry, low quality, distortion, ugly, deformed, watermark, text, signature, oversaturated"
)

MODEL_REGISTRY = {
    # --- Original 3 models ---
    "sdxl_1_0": {
        "display_name": "Stable Diffusion XL 1.0",
        "repo_id": "stabilityai/stable-diffusion-xl-base-1.0",
        "pipeline_type": "auto",
        "variant": "fp16",
        "width": 1024,
        "height": 1024,
        "steps": 25,
        "guidance_scale": 7.5,
        "supports_negative_prompt": True,
        "requires_auth": False,
        "license": "OpenRAIL++",
        "notes": "Original baseline; dual CLIP text encoders, native 1024x1024.",
    },
    "playground_v2_5": {
        "display_name": "Playground v2.5 Aesthetic",
        "repo_id": "playgroundai/playground-v2.5-1024px-aesthetic",
        "pipeline_type": "diffusion",
        "variant": "fp16",
        "width": 1024,
        "height": 1024,
        "steps": 25,
        "guidance_scale": 3.0,  # Model card recommends 3.0 with EDMDPMSolverMultistepScheduler
        "supports_negative_prompt": True,
        "requires_auth": False,
        "license": "Playground v2.5 Community",
        "notes": "Original baseline; aesthetic fine-tune of SDXL. Recommended guidance_scale=3.0.",
    },
    "kandinsky_2_2": {
        "display_name": "Kandinsky 2.2",
        "repo_id": "kandinsky-community/kandinsky-2-2-decoder",
        "prior_repo_id": "kandinsky-community/kandinsky-2-2-prior",
        "pipeline_type": "kandinsky",
        "variant": None,
        "width": 1024,
        "height": 1024,
        "steps": 25,
        "guidance_scale": 4.0,  # Recommended default for Kandinsky 2.2 decoder
        "supports_negative_prompt": True,
        "requires_auth": False,
        "license": "Apache-2.0",
        "notes": "Original baseline; two-stage prior + decoder architecture.",
    },
    # --- 4 New Ungated Models ---
    "sd_1_5": {
        "display_name": "Stable Diffusion v1.5",
        "repo_id": "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "pipeline_type": "auto",
        "variant": "fp16",
        "width": 512,
        "height": 512,
        "steps": 25,
        "guidance_scale": 7.5,
        "supports_negative_prompt": True,
        "requires_auth": False,
        "license": "CreativeML OpenRAIL-M",
        "notes": "NEW: Canonical SD 1.5 mirror; native 512x512, low VRAM footprint.",
    },
    "ssd_1b": {
        "display_name": "Segmind SSD-1B",
        "repo_id": "segmind/SSD-1B",
        "pipeline_type": "diffusion",
        "variant": "fp16",
        "width": 1024,
        "height": 1024,
        "steps": 25,
        "guidance_scale": 7.5,
        "supports_negative_prompt": True,
        "requires_auth": False,
        "license": "Apache-2.0",
        "notes": "NEW: 50% smaller knowledge-distilled SDXL; ~60% faster with strong 1024px quality.",
    },
    "sdxl_turbo": {
        "display_name": "SDXL-Turbo",
        "repo_id": "stabilityai/sdxl-turbo",
        "pipeline_type": "auto",
        "variant": "fp16",
        "width": 512,
        "height": 512,
        "steps": 4,
        "guidance_scale": 0.0,
        "supports_negative_prompt": False,
        "requires_auth": False,
        "license": "SAI Non-Commercial Community",
        "notes": "NEW: Adversarial Diffusion Distillation; CFG-free (guidance=0.0, no negative prompt), native 512px.",
    },
    "sd_turbo": {
        "display_name": "SD-Turbo",
        "repo_id": "stabilityai/sd-turbo",
        "pipeline_type": "auto",
        "variant": "fp16",
        "width": 512,
        "height": 512,
        "steps": 2,
        "guidance_scale": 0.0,
        "supports_negative_prompt": False,
        "requires_auth": False,
        "license": "SAI Non-Commercial (see card)",
        "notes": "NEW: Ultra-fast distilled SD 2.1; CFG-free, suitable even for CPU testing.",
    },
    # --- Optional Gated Flagship Model ---
    "flux_1_schnell": {
        "display_name": "FLUX.1-schnell (Optional)",
        "repo_id": "black-forest-labs/FLUX.1-schnell",
        "pipeline_type": "flux",
        "variant": None,
        "width": 1024,
        "height": 1024,
        "steps": 4,
        "guidance_scale": 0.0,
        "supports_negative_prompt": False,
        "requires_auth": True,
        "license": "Apache-2.0 (gated acceptance)",
        "notes": "NEW (Optional): Rectified-flow DiT. Requires HF_TOKEN + access approval + CPU offload on T4.",
    },
}

# Toggle FLUX only after accepting license on Hugging Face and setting HF_TOKEN env var
ENABLE_FLUX = False

# Select which models to run automatically based on detected hardware
if DEVICE == "cuda":
    ACTIVE_MODELS = [
        "sdxl_1_0",
        "playground_v2_5",
        "kandinsky_2_2",
        "sd_1_5",
        "ssd_1b",
        "sdxl_turbo",
        "sd_turbo",
    ]
    if ENABLE_FLUX:
        ACTIVE_MODELS.append("flux_1_schnell")
else:
    # Conservative CPU default to keep execution realistic
    ACTIVE_MODELS = ["sd_turbo"]

print("Active models:", ACTIVE_MODELS)
pd.DataFrame([
    {
        "key": k,
        "model": v["display_name"],
        "repo_id": v["repo_id"],
        "resolution": f"{v['width']}x{v['height']}",
        "steps": v["steps"],
        "guidance": v["guidance_scale"],
        "neg_prompt": v["supports_negative_prompt"],
        "gated": v["requires_auth"],
        "license": v["license"],
    }
    for k, v in MODEL_REGISTRY.items()
])
"""),

    md("""
*Analysis:* Notice the explicit distinction between **standard CFG diffusion models** (25 steps, negative prompts enabled) and **distilled CFG-free models** (`sdxl_turbo`, `sd_turbo`, `flux_1_schnell` — 2 to 4 steps, `guidance_scale=0.0`, negative prompts disabled). Documenting these architecture-driven settings guarantees a fair and reproducible comparison.
"""),

    # ==================== 4. TEST PROMPTS & UTILITIES ====================
    md("""
## 4. Shared Test Prompts & Helper Utilities

To compare models rigorously, we use **5 identical prompts** spanning distinct visual domains:
1. **Realistic Photography** (modern smart factory)
2. **Engineering & Technology** (Martian autonomous rover)
3. **Nature & Landscapes** (alpine lake at sunrise)
4. **Architecture** (sustainable glass & timber library)
5. **Artistic / Creative Illustration** (floating greenhouse city watercolor)
"""),

    code("""
TEST_PROMPTS = [
    {
        "id": "P1",
        "category": "Realistic Photography",
        "prompt": (
            "A highly realistic photograph of a modern smart factory with industrial robots, "
            "automated production lines, detailed machinery, cinematic lighting, 4K quality."
        ),
    },
    {
        "id": "P2",
        "category": "Engineering and Technology",
        "prompt": (
            "A futuristic electric autonomous rover driving across rocky Martian terrain at golden hour, "
            "detailed solar panels and robotic arm, engineering photography, sharp focus."
        ),
    },
    {
        "id": "P3",
        "category": "Nature and Landscapes",
        "prompt": (
            "A serene alpine lake at sunrise surrounded by snow-capped mountain peaks and pine forests, "
            "crystal clear water reflection, soft morning mist, landscape photography."
        ),
    },
    {
        "id": "P4",
        "category": "Architecture",
        "prompt": (
            "A contemporary sustainable glass and timber university library in daylight, "
            "curved cantilevered roof, rooftop gardens, pedestrians walking outside, architectural photography."
        ),
    },
    {
        "id": "P5",
        "category": "Artistic / Creative Illustration",
        "prompt": (
            "A vibrant watercolor and ink illustration of a whimsical floating botanical greenhouse city "
            "above the clouds, brass airships, glowing lanterns, intricate storybook style."
        ),
    },
]

# Also include the original starter prompt as an optional extra reference
ORIGINAL_CYBERPUNK_PROMPT = (
    "A cinematic shot of a futuristic cyberpunk city with neon lights, "
    "rain reflecting on the street, intricate details, 8k resolution, photorealistic."
)

pd.DataFrame(TEST_PROMPTS)
"""),

    md("""
### 4.1 Memory Management, Seeding & Pipeline Helpers

The helper functions below handle:
- Reproducible generator creation (`make_generator`)
- Aggressive VRAM cleanup between models (`flush`)
- Safe memory optimization flags (`enable_attention_slicing`, `enable_vae_tiling`, `enable_model_cpu_offload` where supported)
- Modular loading for all 4 pipeline architectures (`auto`, `diffusion`, `kandinsky`, `flux`)
"""),

    code("""
def flush():
    '''Release Python garbage and CUDA cached memory.'''
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def make_generator(seed: int = SEED) -> torch.Generator:
    '''Create a fresh deterministic generator on the appropriate device.'''
    gen_device = "cuda" if DEVICE == "cuda" else "cpu"
    return torch.Generator(device=gen_device).manual_seed(seed)


def apply_memory_optimizations(pipe):
    '''Apply safe Diffusers memory optimizations when supported by the pipeline.'''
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
    if hasattr(pipe, "safety_checker") and pipe.safety_checker is not None:
        # Disable only if needed for reproducible benchmarking of benign academic prompts
        pass


def load_model_pipeline(model_key: str):
    '''Load a single model pipeline sequentially according to MODEL_REGISTRY.'''
    cfg = MODEL_REGISTRY[model_key]
    ptype = cfg["pipeline_type"]
    load_kwargs = {"torch_dtype": DTYPE, "use_safetensors": True}

    if DEVICE == "cuda" and cfg.get("variant") == "fp16":
        load_kwargs["variant"] = "fp16"

    if cfg.get("requires_auth"):
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise PermissionError(
                f"{cfg['display_name']} is gated. Accept the license on Hugging Face and set os.environ['HF_TOKEN']."
            )
        load_kwargs["token"] = token

    if ptype == "kandinsky":
        prior = KandinskyV22PriorPipeline.from_pretrained(
            cfg["prior_repo_id"], torch_dtype=DTYPE
        )
        decoder = KandinskyV22Pipeline.from_pretrained(
            cfg["repo_id"], torch_dtype=DTYPE
        )
        if DEVICE == "cuda":
            if gpu_mem_gb is not None and gpu_mem_gb < 12.0:
                prior.enable_model_cpu_offload()
                decoder.enable_model_cpu_offload()
            else:
                prior.to("cuda")
                decoder.to("cuda")
            apply_memory_optimizations(decoder)
        elif DEVICE == "mps":
            prior.to("mps")
            decoder.to("mps")
        return {"prior": prior, "decoder": decoder}

    if ptype == "flux":
        import importlib.util, subprocess, sys
        for dep in ("sentencepiece", "google.protobuf"):
            if importlib.util.find_spec(dep) is None:
                pkg = "protobuf" if dep == "google.protobuf" else dep
                subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])
        from diffusers import FluxPipeline
        flux_dtype = torch.bfloat16 if (DEVICE == "cuda" and torch.cuda.is_bf16_supported()) else DTYPE
        pipe = FluxPipeline.from_pretrained(
            cfg["repo_id"],
            torch_dtype=flux_dtype,
            token=load_kwargs.get("token"),
        )
        if DEVICE == "cuda":
            pipe.enable_sequential_cpu_offload()
        return pipe

    cls = AutoPipelineForText2Image if ptype == "auto" else DiffusionPipeline
    extra = {}
    if model_key == "playground_v2_5":
        extra["add_watermarker"] = False

    try:
        pipe = cls.from_pretrained(cfg["repo_id"], **load_kwargs, **extra)
    except (ValueError, OSError):
        # Fallback if fp16 variant files are missing for a given checkpoint
        load_kwargs.pop("variant", None)
        pipe = cls.from_pretrained(cfg["repo_id"], **load_kwargs, **extra)

    if DEVICE in ("cuda", "mps"):
        pipe = pipe.to(DEVICE)
    apply_memory_optimizations(pipe)
    return pipe


def generate_single_image(pipe, model_key: str, prompt: str, seed: int = SEED) -> Image.Image:
    '''Generate one image using the exact settings specified for model_key.'''
    cfg = MODEL_REGISTRY[model_key]
    gen = make_generator(seed)
    ptype = cfg["pipeline_type"]

    if ptype == "kandinsky":
        prior, decoder = pipe["prior"], pipe["decoder"]
        image_embeds, negative_image_embeds = prior(
            prompt=prompt,
            negative_prompt=COMMON_NEGATIVE_PROMPT,
            generator=gen,
        ).to_tuple()
        out = decoder(
            image_embeds=image_embeds,
            negative_image_embeds=negative_image_embeds,
            height=cfg["height"],
            width=cfg["width"],
            num_inference_steps=cfg["steps"],
            guidance_scale=cfg["guidance_scale"],
            generator=make_generator(seed),
        )
        return out.images[0]

    call_kwargs = {
        "prompt": prompt,
        "height": cfg["height"],
        "width": cfg["width"],
        "num_inference_steps": cfg["steps"],
        "guidance_scale": cfg["guidance_scale"],
        "generator": gen,
    }
    if cfg["supports_negative_prompt"]:
        call_kwargs["negative_prompt"] = COMMON_NEGATIVE_PROMPT
    if ptype == "flux":
        call_kwargs["max_sequence_length"] = 256

    return pipe(**call_kwargs).images[0]


print("Helper functions initialized successfully.")
"""),

    md("""
*Analysis:* `load_model_pipeline` gracefully handles variant fallback, Kandinsky's two-stage prior+decoder design, FLUX's sequential CPU offload, and gated-repository token checks without ever hardcoding or leaking secrets.
"""),

    # ==================== 5. MODEL LOADING & 6. MULTI-PROMPT EXPERIMENTS ====================
    md("""
## 5. & 6. Sequential Model Loading & Multi-Prompt Experiments

Each active model is loaded **one at a time**, evaluated on all 5 identical prompts with `SEED = 42`, timed with `time.perf_counter()`, monitored for peak CUDA VRAM, saved to disk (`generated_images/<model_key>/<prompt_id>.png`), and then cleanly unloaded from memory before the next model loads.

If a model encounters an out-of-memory error, missing access token, or network failure, the error is logged cleanly in `benchmark_records` without aborting the rest of the benchmark.
"""),

    code("""
benchmark_records = []
generated_images_map = {}  # {(model_key, prompt_id): Path}

for model_key in ACTIVE_MODELS:
    cfg = MODEL_REGISTRY[model_key]
    print("=" * 80)
    print(f"MODEL: {cfg['display_name']} ({cfg['repo_id']})")
    print(f"Settings: {cfg['width']}x{cfg['height']} | steps={cfg['steps']} | guidance={cfg['guidance_scale']} | seed={SEED}")
    print("=" * 80)

    model_out_dir = OUT_IMG_DIR / model_key
    model_out_dir.mkdir(parents=True, exist_ok=True)
    pipe = None
    load_time_s = None

    try:
        flush()
        if DEVICE == "cuda":
            torch.cuda.reset_peak_memory_stats()

        t_load0 = time.perf_counter()
        pipe = load_model_pipeline(model_key)
        load_time_s = round(time.perf_counter() - t_load0, 2)
        print(f"Loaded in {load_time_s:.2f} s")

        for item in TEST_PROMPTS:
            pid = item["id"]
            cat = item["category"]
            prompt_text = item["prompt"]
            save_path = model_out_dir / f"{pid}.png"

            try:
                if DEVICE == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                img = generate_single_image(pipe, model_key, prompt_text, seed=SEED)
                if DEVICE == "cuda":
                    torch.cuda.synchronize()
                gen_time_s = round(time.perf_counter() - t0, 2)

                peak_vram_gb = (
                    round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
                    if DEVICE == "cuda"
                    else None
                )

                img.save(save_path)
                generated_images_map[(model_key, pid)] = save_path

                print(f"  [{pid} - {cat}] OK in {gen_time_s:.2f} s | peak VRAM: {peak_vram_gb} GB -> {save_path}")
                benchmark_records.append({
                    "model_key": model_key,
                    "model_name": cfg["display_name"],
                    "repo_id": cfg["repo_id"],
                    "prompt_id": pid,
                    "category": cat,
                    "prompt": prompt_text,
                    "resolution": f"{cfg['width']}x{cfg['height']}",
                    "steps": cfg["steps"],
                    "guidance_scale": cfg["guidance_scale"],
                    "seed": SEED,
                    "load_time_s": load_time_s,
                    "generation_time_s": gen_time_s,
                    "peak_vram_gb": peak_vram_gb,
                    "device": DEVICE,
                    "image_path": str(save_path),
                    "status": "OK",
                    "error": "",
                    "image_quality_score": "",  # Fill after visual inspection (1-5)
                    "observations": "",         # Fill after visual inspection
                })
            except torch.cuda.OutOfMemoryError as e:
                print(f"  [{pid}] CUDA OOM: {e}")
                benchmark_records.append({
                    "model_key": model_key, "model_name": cfg["display_name"],
                    "repo_id": cfg["repo_id"], "prompt_id": pid, "category": cat,
                    "prompt": prompt_text, "resolution": f"{cfg['width']}x{cfg['height']}",
                    "steps": cfg["steps"], "guidance_scale": cfg["guidance_scale"],
                    "seed": SEED, "load_time_s": load_time_s,
                    "generation_time_s": None, "peak_vram_gb": None,
                    "device": DEVICE, "image_path": "", "status": "CUDA_OOM",
                    "error": str(e)[:200], "image_quality_score": "", "observations": "",
                })
                flush()
            except Exception as e:
                print(f"  [{pid}] ERROR: {type(e).__name__}: {e}")
                benchmark_records.append({
                    "model_key": model_key, "model_name": cfg["display_name"],
                    "repo_id": cfg["repo_id"], "prompt_id": pid, "category": cat,
                    "prompt": prompt_text, "resolution": f"{cfg['width']}x{cfg['height']}",
                    "steps": cfg["steps"], "guidance_scale": cfg["guidance_scale"],
                    "seed": SEED, "load_time_s": load_time_s,
                    "generation_time_s": None, "peak_vram_gb": None,
                    "device": DEVICE, "image_path": "", "status": "ERROR",
                    "error": f"{type(e).__name__}: {str(e)[:200]}",
                    "image_quality_score": "", "observations": "",
                })

    except Exception as e:
        print(f"FAILED to load {model_key}: {type(e).__name__}: {e}")
        benchmark_records.append({
            "model_key": model_key, "model_name": cfg["display_name"],
            "repo_id": cfg["repo_id"], "prompt_id": "ALL", "category": "Load",
            "prompt": "", "resolution": f"{cfg['width']}x{cfg['height']}",
            "steps": cfg["steps"], "guidance_scale": cfg["guidance_scale"],
            "seed": SEED, "load_time_s": load_time_s,
            "generation_time_s": None, "peak_vram_gb": None,
            "device": DEVICE, "image_path": "", "status": "LOAD_FAILED",
            "error": f"{type(e).__name__}: {str(e)[:200]}",
            "image_quality_score": "", "observations": "",
        })
    finally:
        if pipe is not None:
            del pipe
        flush()

# Persist raw benchmark results (real measurements only)
results_df = pd.DataFrame(benchmark_records)
csv_path = OUT_RES_DIR / "benchmark_results.csv"
json_path = OUT_RES_DIR / "benchmark_results.json"
results_df.to_csv(csv_path, index=False)
json_path.write_text(json.dumps(benchmark_records, indent=2), encoding="utf-8")
print(f"Saved real benchmark logs to {csv_path} and {json_path}")
"""),

    md("""
*Analysis:* Review the console output above to verify every active model's status (`OK`, `CUDA_OOM`, or `LOAD_FAILED`). All metrics in `results/benchmark_results.csv` are strictly recorded from actual execution.
"""),

    # ==================== 7. VISUAL COMPARISON ====================
    md("""
## 7. Visual Comparison — Side-by-Side Prompt Grids

For each of the 5 test prompts, we assemble a clean horizontal grid showing all successfully generated model outputs side by side, labeled with the model name, resolution, inference steps, and exact generation latency. Each grid is also saved to `results/comparison_<prompt_id>.png`.
"""),

    code("""
def plot_prompt_comparison(prompt_item: dict):
    pid = prompt_item["id"]
    cat = prompt_item["category"]
    ok_entries = [
        (r["model_key"], r["model_name"], r["image_path"], r["resolution"], r["steps"], r["generation_time_s"])
        for r in benchmark_records
        if r["prompt_id"] == pid and r["status"] == "OK" and Path(r["image_path"]).exists()
    ]
    if not ok_entries:
        print(f"[{pid}] No generated images available to plot.")
        return

    n = len(ok_entries)
    fig, axs = plt.subplots(1, n, figsize=(4.2 * n, 4.8))
    if n == 1:
        axs = [axs]

    for ax, (mk, mname, ipath, res, steps, gt) in zip(axs, ok_entries):
        with Image.open(ipath) as im:
            ax.imshow(im.copy())
        ax.set_title(f"{mname}\\n{res} | {steps} steps | {gt:.2f}s", fontsize=10, fontweight="bold")
        ax.axis("off")

    fig.suptitle(f"{pid} — {cat}\\n\\"{prompt_item['prompt'][:105]}...\\"", fontsize=11, y=1.03)
    plt.tight_layout()
    out_grid = OUT_RES_DIR / f"comparison_{pid}.png"
    fig.savefig(out_grid, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved comparison grid: {out_grid}")

for item in TEST_PROMPTS:
    plot_prompt_comparison(item)
"""),

    md("""
*Analysis:* Inspect each side-by-side grid using the five qualitative evaluation criteria:
1. **Image realism** (lighting, surface texture, natural shadows)
2. **Prompt adherence** (presence of all requested objects and scene attributes)
3. **Fine details** (robot arms, reflections, architectural geometry, foliage)
4. **Color accuracy** (balance, dynamic range, absence of oversaturation artifacts)
5. **Object consistency** (structural plausibility without distorted limbs, melted machinery, or duplicate objects)
"""),

    # ==================== 8. PERFORMANCE EVALUATION ====================
    md("""
## 8. Quantitative Performance Evaluation

This section displays the required comparison table (`Model | Prompt | Generation Time | Resolution | Image Quality | Observations`), per-model summary statistics (mean latency, load time, peak VRAM), and comparative bar charts.
"""),

    code("""
if len(results_df) > 0 and "status" in results_df.columns:
    ok_df = results_df[results_df["status"] == "OK"].copy()

    if len(ok_df) > 0:
        # Required assignment comparison table
        display_cols = [
            "model_name", "prompt_id", "category", "generation_time_s",
            "resolution", "peak_vram_gb", "image_quality_score", "observations",
        ]
        print("=== Detailed Per-Prompt Comparison Table ===")
        display(ok_df[display_cols].rename(columns={
            "model_name": "Model",
            "prompt_id": "Prompt",
            "category": "Category",
            "generation_time_s": "Generation Time (s)",
            "resolution": "Resolution",
            "peak_vram_gb": "Peak VRAM (GB)",
            "image_quality_score": "Image Quality (1-5)",
            "observations": "Observations",
        }))

        summary_df = ok_df.groupby(["model_name", "resolution", "steps", "guidance_scale"], as_index=False).agg(
            prompts_ok=("prompt_id", "count"),
            mean_gen_time_s=("generation_time_s", "mean"),
            std_gen_time_s=("generation_time_s", "std"),
            load_time_s=("load_time_s", "first"),
            max_peak_vram_gb=("peak_vram_gb", "max"),
        ).sort_values("mean_gen_time_s")
        summary_df.to_csv(OUT_RES_DIR / "model_summary.csv", index=False)
        print("\\n=== Per-Model Summary ===")
        display(summary_df)

        # Bar charts: Mean Generation Time & Peak VRAM
        has_vram = summary_df["max_peak_vram_gb"].notna().any()
        fig, axs = plt.subplots(1, 2 if has_vram else 1, figsize=(12 if has_vram else 7, 4.5))
        if not has_vram:
            axs = [axs]

        axs[0].barh(summary_df["model_name"], summary_df["mean_gen_time_s"], color="#1B365D")
        axs[0].set_xlabel("Mean Generation Time per Image (s)")
        axs[0].set_title("Inference Speed Comparison (lower is faster)")
        axs[0].grid(axis="x", alpha=0.3)

        if has_vram:
            axs[1].barh(summary_df["model_name"], summary_df["max_peak_vram_gb"], color="#0E7C7B")
            axs[1].set_xlabel("Peak Allocated CUDA VRAM (GB)")
            axs[1].set_title("Peak GPU Memory Usage (lower is lighter)")
            axs[1].grid(axis="x", alpha=0.3)

        plt.tight_layout()
        perf_fig = OUT_RES_DIR / "performance_comparison.png"
        fig.savefig(perf_fig, dpi=150, bbox_inches="tight")
        plt.show()
        print(f"Saved performance chart: {perf_fig}")
    else:
        print("No successful generations recorded yet (check error statuses in benchmark_records).")
else:
    print("No benchmark records present yet. Run Section 5 first.")
"""),

    md("""
*Analysis:* Compare latency alongside native resolution and step count. Distilled models (`sd_turbo`, `sdxl_turbo`) achieve dramatic speedups because they operate in 2–4 steps with CFG disabled (`guidance_scale=0.0`), whereas 1024×1024 multi-step models (`sdxl_1_0`, `playground_v2_5`, `kandinsky_2_2`) trade latency and VRAM for higher spatial fidelity and finer details. `ssd_1b` sits in the practical middle ground (1024×1024 with half the UNet footprint of SDXL).
"""),

    # ==================== 9. DISCUSSION ====================
    md("""
## 9. Discussion

### Architectural & Operational Trade-offs

1. **Resolution & Pipeline Design**
   - `sd_1_5`, `sdxl_turbo`, and `sd_turbo` natively target **512×512**; `sdxl_1_0`, `playground_v2_5`, `kandinsky_2_2`, `ssd_1b`, and `flux_1_schnell` natively target **1024×1024**.
   - **Kandinsky 2.2** uses a distinct **two-stage Prior + Decoder** architecture (CLIP image-embedding generation followed by diffusion decoding), requiring two separate Hugging Face repositories and careful memory cleanup of both pipelines.
   - **FLUX.1-schnell** uses a rectified-flow **Multimodal Diffusion Transformer (MMDiT)** with a T5-XXL text encoder; it offers strong prompt adherence and typography but demands gating approval (`HF_TOKEN`) and sequential CPU offloading or quantization on a 16 GB Colab T4.

2. **Fairness Considerations**
   - Applying `guidance_scale=7.5` and `negative_prompt` uniformly to CFG-free distilled models (`sdxl_turbo`, `sd_turbo`, `FLUX.1-schnell`) degrades image quality because they were distilled specifically for `guidance_scale=0.0`.
   - Using `SEED = 42` fixes the initial latent noise tensor per model, enabling reproducible reruns, though exact pixel layouts differ across architectures because latent shapes and text encoders differ.

3. **Hardware Constraints Observed**
   - Sequential loading + `flush()` (`gc.collect()` + `torch.cuda.empty_cache()`) is essential on a 16 GB Colab T4; attempting to hold SDXL, Playground v2.5, and Kandinsky 2.2 in VRAM simultaneously causes immediate `CUDA OutOfMemoryError`.
   - `stabilityai/stable-diffusion-2-1` returned HTTP 401 during repository verification and was excluded.
"""),

    # ==================== 10. CONCLUSION ====================
    md("""
## 10. Conclusion

### Summary
- The original single-cell `Text_to_Image_Comparison.ipynb` notebook was restructured into a clean, reproducible, 10-section academic laboratory notebook while retaining all three original baseline models (**SDXL 1.0**, **Playground v2.5**, **Kandinsky 2.2**).
- Four additional open, verified Hugging Face models (**Stable Diffusion v1.5**, **Segmind SSD-1B**, **SDXL-Turbo**, **SD-Turbo**) plus one optional gated flagship model (**FLUX.1-schnell**) were integrated with accurate pipeline classes, license metadata, and hardware-aware settings.
- A standardized 5-prompt multi-category benchmark with fixed seeding (`SEED = 42`), real wall-clock latency tracking, CUDA peak VRAM tracking, side-by-side comparison grids, CSV/JSON export, and robust error handling is ready for one-click execution in Google Colab (`T4 GPU`).

### Recommended Next Steps
- Run the notebook end-to-end on Google Colab (T4 GPU) to populate `generated_images/` and `results/benchmark_results.csv` with full 1024×1024 GPU timings and visual grids.
- Optionally set `ENABLE_FLUX = True` with a valid `HF_TOKEN` (Colab Secrets) on an L4/A100 runtime to benchmark `black-forest-labs/FLUX.1-schnell` against the UNet-based diffusion family.
- Complete the subjective `Image Quality (1–5)` and `Observations` columns in `results/benchmark_results.csv` after visually inspecting each generated comparison grid.
"""),
]

nb = {
    "cells": cells,
    "metadata": {
        "colab": {
            "provenance": [],
            "gpuType": "T4",
        },
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.11",
        },
        "accelerator": "GPU",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

# Validate Python AST syntax of every code cell
code_count = 0
for idx, c in enumerate(cells):
    if c["cell_type"] == "code":
        code_count += 1
        src = "".join(c["source"])
        ast.parse(src, filename=f"cell_{idx}.py")

# Validate & normalize notebook (adds unique cell IDs for nbformat 4.5)
import nbformat
from nbformat.validator import normalize

OUT_NB.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
nb_obj = nbformat.read(OUT_NB, as_version=4)
_, nb_norm = normalize(nb_obj)
nbformat.validate(nb_norm)
nbformat.write(nb_norm, OUT_NB)
print(f"Created normalized, valid notebook: {OUT_NB} ({len(cells)} cells, {code_count} AST-verified code cells, {OUT_NB.stat().st_size:,} bytes)")
