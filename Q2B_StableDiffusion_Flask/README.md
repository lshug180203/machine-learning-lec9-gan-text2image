# Multi-Model Text-to-Image Flask Web Application (Q2B)

Extended, production-cleaned version of `lec9_GAN/StableDiffusion_Flask_Text2Image` built with **Flask** and **Hugging Face Diffusers**.

## Bugs Fixed from the Original Project

| File | Original Issue | Fix Implemented |
|---|---|---|
| `text2img_model.py` | `GUIDANCE_SCALE = 0.75` (disables CFG!) | Default `7.5` for standard diffusion models; `0.0` for CFG-free distilled models (`sd-turbo`, `sdxl-turbo`) |
| `text2img_model.py` | Invalid kwarg `num_images_per_request = 1` | Fixed to `num_images_per_prompt = 1` |
| `text2img_model.py` | Global stateful `rand_seed = torch.manual_seed(42)` | Fresh deterministic `torch.Generator(device=...).manual_seed(seed)` per request |
| `text2img_model.py` | `stabilityai/stable-diffusion-2-1` (now HTTP 401 on HF API) | Removed inaccessible repo; updated `runwayml/stable-diffusion-v1-5` → canonical `stable-diffusion-v1-5/stable-diffusion-v1-5` |
| `svr_model.py` | Hardcoded single model, overwrote `static/output.jpg`, no error handling | 7 verified models, unique saved filenames + gallery, `/api/generate`, `/api/compare`, full validation & OOM/load handling |
| `templates/index.html` | Basic Vietnamese form without dropdown, comparison, or spinner | Clean responsive English UI with dropdown, Compare Mode, parameter controls, timer/spinner, error banner, gallery |

## Verified Hugging Face Models Integrated

All repositories were verified via the Hugging Face Hub API (`gated=False`, no token required):

| Key | Repository ID | Origin | Defaults (Res / Steps / CFG) | License |
|---|---|---|---|---|
| `sd_turbo` | `stabilityai/sd-turbo` | New | 512×512 / 2 / 0.0 (no neg prompt) | SAI Non-Commercial |
| `bk_sdm_small` | `nota-ai/bk-sdm-small` | Original | 512×512 / 20 / 7.5 | CreativeML OpenRAIL-M |
| `sd_1_5` | `stable-diffusion-v1-5/stable-diffusion-v1-5` | New | 512×512 / 25 / 7.5 | CreativeML OpenRAIL-M |
| `dreamlike_photoreal` | `dreamlike-art/dreamlike-photoreal-2.0` | Original | 512×512 / 25 / 7.5 | Dreamlike |
| `ssd_1b` | `segmind/SSD-1B` | New | 1024×1024 / 25 / 7.5 | Apache-2.0 |
| `sdxl_turbo` | `stabilityai/sdxl-turbo` | New | 512×512 / 4 / 0.0 (no neg prompt) | SAI Non-Commercial Community |
| `sdxl_base` | `stabilityai/stable-diffusion-xl-base-1.0` | New | 1024×1024 / 25 / 7.5 | OpenRAIL++ |

## Memory Safety & Security

- **Sequential single-model caching:** `Text2ImageManager` keeps at most **one** diffusion pipeline loaded at a time. When switching models (or running `/api/compare`), the previous pipeline is explicitly deleted and `gc.collect()` + `torch.cuda.empty_cache()` are executed before loading the next.
- **No secret exposure:** Optional `HF_TOKEN` is read only on the backend via `os.environ.get("HF_TOKEN")` and is never sent to templates or JSON responses.
- **Path-traversal protection:** `/generated_images/<filename>` rejects slashes, `..`, and non-image extensions.

## Setup & Run

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:8888` in your browser.

### Optional CPU / Offline Environment Controls

For constrained CPU environments or when reusing cached `fp16` weights:

- `Q2B_PREFER_FP16_ON_CPU=auto` (default) — reuses locally cached `fp16` safetensors cast to `float32` on CPU before attempting an `fp32` download; set to `1` to request `variant="fp16"` on download as well.
- `Q2B_DISABLE_SAFETY_CHECKER=1` — opts out of loading the ~1.2 GB safety checker weights for benign academic tests (emits an explicit warning in API responses).
- `HF_LOCAL_ONLY=1` — restricts Hugging Face loading strictly to the local cache.

Example using cached `nota-ai/bk-sdm-small` locally on CPU:

```bash
python run_real_cpu_comparison.py --models bk_sdm_small:12:7.5 --fp16-on-cpu --disable-safety-checker --local-only
```

## API Endpoints

- `GET /` — Responsive web interface
- `GET /api/health` — Compute device, VRAM, loaded model status
- `GET /api/models` — Verified model registry metadata
- `POST /api/generate` — Single image generation (`prompt`, `model_key`, `negative_prompt`, `width`, `height`, `steps`, `guidance_scale`, `seed`)
- `POST /api/compare` — Side-by-side comparison (`prompt`, `model_keys: [...]`, `seed`, optional overrides)
- `GET /api/gallery` — Saved generation history

## Running Tests

```bash
pytest -v tests/test_app.py
```
