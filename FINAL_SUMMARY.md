# Machine Learning Assignment (Lecture 9 — GANs & Text-to-Image) — Final Summary

All completed deliverables are stored under `Machine_Learning_Assignment/` without modifying or deleting any original course files in `lec9_GAN/`.

## 1. Files Inspected
- `lec9_GAN/GAN.pdf` (59 PDF pages; footer slide numbers 1–60, #37 skipped in source; confirmed byte-identical to root `GAN.pdf` via MD5 `76a1ab9e3e4fe4ecba9161319d8884d2`)
- `lec9_GAN/Text_to_Image_Comparison.ipynb` (single monolithic code cell comparing SDXL 1.0, Playground v2.5, Kandinsky 2.2)
- `lec9_GAN/StableDiffusion_Flask_Text2Image/` (`svr_model.py`, `text2img_model.py`, `templates/index.html`, `static/output.jpg`, `setup.txt`, `README.md`, `backup/`)
- Directory listing of `02_Google_Colab/`, `03_MATLAB/`, and `04_Student_Templates/`

## 2. Q1 — Worked Examples Modified & Recalculated (`Q1/Q1_Worked_Examples_Recalculated.docx`)
All numerical and worked examples in `lec9_GAN/GAN.pdf` were changed to new valid values, recalculated step by step, and verified programmatically via `verify_q1_calculations.py` (all assertions passed, error `< 1e-12` on analytical identities):
- **Slide 10 (BCE Table):** `p = [0.95, 0.45, 0.05, 0.15, 0.85]` → `BCE = [0.0513, 0.7985, 2.9957, 0.1625, 1.8971]`
- **Worked Example 1 (Slide 12, `m=3`):** `D(x) = [0.85, 0.75, 0.55]`, `D(G(z)) = [0.25, 0.35, 0.15]` → `L_real = 0.3493`, `L_fake = 0.2937`, `L_D = 0.6430`
- **Worked Example 2 (Slide 13):** `D(G(z)) = 0.15` (`a = -1.7346`) → `L_MM = -0.1625` (`∂L/∂a = -0.15`), `L_NS = 1.8971` (`∂L/∂a = -0.85`, **5.67× stronger**); sweep `[0.15, 0.50, 0.85]`
- **Worked Example 3 & 4 (Slides 15–16):** `p_data = (0.10, 0.20, 0.25, 0.45)`, `p_g = (0.30, 0.30, 0.25, 0.15)` → `D* = (0.25, 0.40, 0.50, 0.75)`, `V(D*, G) = -1.2454`, `JSD = 0.0704`, `-ln 4 + 2·JSD = -1.2454` ✓
- **In-Class Exercise A & B (Slides 17–18):** Ex A (`D(x)=0.80, D(G(z))=0.35`) → `L_D = 0.6539, L_GNS = 1.0498, L_GMM = -0.4308`; Ex B (`p_data=0.45, p_g=0.30`) → `D* = 0.6000`
- **Worked Example 5 (Slide 39, FID):** 1-D `Real ~ N(3.0, 2.25)`, `A ~ N(4.5, 6.25)`, `B ~ N(3.3, 2.56)` → `FID_A = 3.25`, `FID_B = 0.10` (**B better**); explicit 2-D diagonal example verified via `scipy.linalg.sqrtm` → `3.25 + 1.25 = 4.50`
- **Practice 1 (Slides 54 & 57, `m=4`):** `D(x) = [0.85, 0.92, 0.65, 0.55]`, `D(G(z)) = [0.25, 0.08, 0.45, 0.18]` → `L_D = 0.6105`, `L_GNS = 1.6063`, `L_GMM = -0.2918` (strongest NS: fake #2; strongest MM: fake #3)
- **Architecture & Code Parameter Counts (Slides 19–20, 24–25, 45–48, 51–52):** Verified all 6 original counts exactly in PyTorch (`771,969; 138,689; 559,632; 533,505; 1,086,069; 147,553`), recalculated with `batch_size=64` (937 batches/ep, 18,740 updates = `2.002×`), `8→16→32` ConvT shapes, `z_dim=128`, `emb=64`, new MLP widths, and both `28×28` and `32×32` DCGAN/Conditional counts (`DCGAN-G=947,585 [28px] / 1,197,185 [32px]; DCGAN-D=138,689 [28px] / 140,609 [32px]; MLP-G=948,112; MLP-D=375,553; Cond-G=1,349,633; Cond-D=147,553 [28px] / 151,873 [32px]`), plus BCE sanity check `p=0.60 → 0.5108`
- **Slide 60 Programming Question (Label Smoothing):** Changed `real_t = 0.90 → 0.80`; derived `D*_smooth = α·p_data/(p_data+p_g)` (equilibrium `α/2 = 0.40`, `L_D_eq = 1.3460`, `L_G_eq = 0.9163`); 5-epoch PyTorch experiment converged to `D(x) = 0.5002 (α=1.0), 0.4503 (α=0.9), 0.4002 (α=0.8)` (`L_D` within `0.0006` and `L_G` within `0.0012` of closed-form theory)

## 3. Q2A & Q2B — Verified Hugging Face Models Integrated
All repos were checked live via the Hugging Face REST API (`https://huggingface.co/api/models/<repo>?blobs=true`):
- **Q2A (`Text_to_Image_Comparison_Completed.ipynb`, 25 cells, 8 AST-verified code cells):**
  - Original 3 preserved: `stabilityai/stable-diffusion-xl-base-1.0`, `playgroundai/playground-v2.5-1024px-aesthetic`, `kandinsky-community/kandinsky-2-2-prior` + `decoder`
  - New 4 ungated: `stable-diffusion-v1-5/stable-diffusion-v1-5`, `segmind/SSD-1B`, `stabilityai/sdxl-turbo`, `stabilityai/sd-turbo`
  - Optional gated flagship (`ENABLE_FLUX = False`): `black-forest-labs/FLUX.1-schnell`
  - 5 identical prompts covering Realistic Photography, Engineering/Tech, Nature/Landscapes, Architecture, and Artistic Illustration
- **Q2B (`Q2B_StableDiffusion_Flask/`):**
  - 7 verified ungated models (`sd_turbo`, `bk_sdm_small`, `sd_1_5`, `dreamlike_photoreal`, `ssd_1b`, `sdxl_turbo`, `sdxl_base`)
  - Excluded `stabilityai/stable-diffusion-2-1` (returned **HTTP 401** on HF API)
  - Fixed original bugs: `GUIDANCE_SCALE` `0.75 → 7.5` (and `0.0` for CFG-free Turbo models), `num_images_per_request → num_images_per_prompt`, stateful global seed → fresh per-call `torch.Generator`
  - Added dropdown selection, Compare Mode side-by-side endpoint (`/api/compare`) with pre-validation and accurate HTTP 400/502/507 status mapping, RLock-guarded sequential single-model caching, CUDA timing sync, atomic locked `history.json`, non-dict JSON/bool/`NaN`/`Inf` rejection, persistent gallery, responsive UI, path-traversal protection
  - Note on folder naming: Q2B Step 6 in the task text mentions `StableDiffusion_Flask_Text2Image_Completed/`, while the Final Deliverables tree specifies `Machine_Learning_Assignment/Q2B_StableDiffusion_Flask/`; the canonical deliverables path is used without duplicating the project folder.

## 4. Tests Successfully Executed
- `Q1/verify_q1_calculations.py`: All analytical, PyTorch (`BCELoss`, autograd, Conv/ConvTranspose, `28×28` + `32×32` parameter counts, 5-epoch label smoothing vs. exact equilibrium losses), and SciPy (`sqrtm` FID) assertions passed; 4 figures generated (with `fig2` `x=4` label overlap fixed).
- `Q2A/build_q2a_notebook.py`: All 8 code cells passed Python `ast.parse`; normalized notebook passed `nbformat.validate` (v4.5); fixed CUDA `synchronize()`, Kandinsky `<12 GB` offload option, conditional FLUX `sentencepiece`/`protobuf` check, `Image.open` context manager, empty-table guard, and Playground CFG doc alignment.
- `Q2B`: `pytest -v Machine_Learning_Assignment/Q2B_StableDiffusion_Flask/tests/test_app.py` → **13/13 PASSED in 19.10s** covering all 8 required scenarios + CFG override warnings + path-traversal blocking + backward-compatible `POST /` + non-dict JSON / bool / `NaN`/`Inf` / compare pre-validation / all-OOM 507 / all-load-fail 502 / RLock & atomic history + CPU `fp16` auto cache-reuse (without silently disabling safety checker) & explicit env-flag warning propagation.
- `Q2B` real local CPU weight loading & inference (zero mocking): Downloaded `nota-ai/bk-sdm-small` `fp16` safetensors (14/14 files, 1,315.89 MB, no safety checker) and ran:
  - **Direct Diffusers 512×512 (`CFG=7.5`, `Seed=42`, `torch 2.14.1+cpu`, `diffusers 0.43.0`, `fp16 → float32`, `safety_checker=None`):**
    - **12 steps:** `load=2.01 s`, `gen=75.91 s` → `Q2B_StableDiffusion_Flask/generated_images/real_cpu_20261222_042758_bk_sdm_small.png` (`543,576 B`)
    - **20 steps:** `load=1.43 s`, `gen=111.56 s` → `Q2B_StableDiffusion_Flask/generated_images/real_cpu_20261222_043031_bk_sdm_small_20steps.png` (`523,595 B`)
  - **End-to-end live Flask route `POST /api/generate` (temp dir, `Q2B_PREFER_FP16_ON_CPU=1`, `Q2B_DISABLE_SAFETY_CHECKER=1`, `HF_LOCAL_ONLY=1`):** `256×256`, `2 steps`, `CFG=7.5`, `Seed=42` → **HTTP 200**, `load=14.62 s`, `gen=7.06 s`, `weights_note` & warnings propagated, `GET /generated_images/...` **HTTP 200** (`140,423 B`), `GET /api/gallery` returning `steps=2`.
  - Saved `Q2A_Text_to_Image_Comparison/generated_images/bk_sdm_small/` (`P1.png`, `P1_20steps.png`, MD5-identical to Q2B PNGs), `Q2A_Text_to_Image_Comparison/results/cpu_real_verification.json`, and 2-panel side-by-side `Q2A_Text_to_Image_Comparison/results/real_cpu_comparison_P1.png`.
- `Q2B` live server check & populated gallery screenshot: Updated `templates/index.html` and `static/app.js` so gallery cards display step counts (`20 steps` / `12 steps`); verified `GET /api/gallery` returns 2 real records and both PNG URLs return HTTP 200; captured fresh headless Chrome screenshot `Q2_Comparison_Report/screenshots/flask_ui_results.png` (`487,172` bytes) alongside `flask_ui_home.png` (`242,580` bytes).
- **Q2A Google Colab Pro (`Tesla T4 GPU`) full execution:** Extracted `colab_q2a_outputs (1).zip` (63.5 MB) and `original_3models.zip` (7.1 MB) into `Q2A_Text_to_Image_Comparison/`. **7/7 ungated models × 5 identical prompts (`P1`–`P5`, `SEED = 42`) = 35/35 real images** (`status = OK`) plus 3 original baseline cyberpunk images:
  - `SD-Turbo` (512×512, 2 steps, CFG 0.0): `0.50 s` mean (`std 0.06 s`), load `66.01 s`, peak VRAM `3.02 GB`
  - `SDXL-Turbo` (512×512, 4 steps, CFG 0.0): `1.37 s` mean (`std 0.12 s`), load `175.10 s`, peak VRAM `7.48 GB`
  - `Stable Diffusion v1.5` (512×512, 25 steps, CFG 7.5): `6.63 s` mean (`std 0.04 s`), load `78.79 s`, peak VRAM `3.18 GB`
  - `Segmind SSD-1B` (1024×1024, 25 steps, CFG 7.5): `24.13 s` mean (`std 1.25 s`), load `118.06 s`, peak VRAM `7.38 GB`
  - `Kandinsky 2.2` (1024×1024, 25 steps, CFG 4.0): `28.00 s` mean (`std 1.74 s`), load `918.92 s`, peak VRAM `11.69 GB`
  - `Stable Diffusion XL 1.0` (1024×1024, 25 steps, CFG 7.5): `33.61 s` mean (`std 4.06 s`), load `89.02 s`, peak VRAM `9.73 GB`
  - `Playground v2.5 Aesthetic` (1024×1024, 25 steps, CFG 3.0): `37.54 s` mean (`std 0.76 s`), load `64.42 s`, peak VRAM `9.73 GB`
  - Artifacts: `generated_images/<model>/P1..P5.png`, `results/comparison_P1..P5.png`, `results/performance_comparison.png`, `results/model_summary.csv`, `results/benchmark_results.csv`, `results/benchmark_results.json`, and `results/original_baseline_colab/` (`orig_comparison_3models.png` + 3 individual PNGs).
- **Q2 Report rebuilt with real GPU + CPU data:** `Q2_Comparison_Report/Q2_Text_to_Image_Model_Comparison_Report.docx` (`28,616,997 B`) now embeds all 5 T4 7-model comparison grids, the latency/VRAM chart, the original 3-model cyberpunk baseline, both Flask UI screenshots, the BK-SDM-Small CPU comparison grid, and the complete 35-row timing log.
- **Word 16.0 layout QA (Q1):** `Q1_Worked_Examples_Recalculated.docx` (**10 pages**, fills `63%–92%`, `643,469 B`).
- Package compatibility verified on Python 3.14.7: `flask 3.1.3`, `diffusers 0.43.0`, `transformers 5.27.1`, `accelerate 1.16.0`, `safetensors 0.8.0`, `huggingface_hub 2.8.0`, `torch 2.14.1+cpu` all import cleanly.

## 5. Known Limitations (Honest Disclosure)
- **Local workstation has no CUDA GPU** (PyTorch `2.14.1+cpu`, 32 GB RAM; AMD Radeon RX 6600M present without CUDA/ROCm). Full GPU benchmarking was completed on **Google Colab Pro (Tesla T4 GPU)** for all 7 ungated models (`35/35` images).
- **`FLUX.1-schnell` not executed:** `black-forest-labs/FLUX.1-schnell` is `gated=auto` and requires a user Hugging Face token (`HF_TOKEN`), license acceptance, and L4/A100-class VRAM (or heavy offloading on T4).
- **`stabilityai/sd-turbo` not completed locally on CPU:** Its partial local `fp32` cache remains incomplete (`884.5 MB` cached), though it completed cleanly on Colab T4 (`0.50 s` mean, `3.02 GB` VRAM). Local CPU verification used `nota-ai/bk-sdm-small` (`1,315.89 MB`, `fp16 → float32`).
- **Executed `.ipynb` copy:** Saved the executed Google Colab Pro (`T4 GPU`) notebook (`16,458,680 B`, with embedded outputs and images) to `Q2A_Text_to_Image_Comparison/Text_to_Image_Comparison_Completed.ipynb`.
- **Word visual check:** The rebuilt Q2 report (`28.6 MB`) embeds high-resolution PNG grids and should be briefly opened in Microsoft Word to confirm page breaks (and optionally compressed via Word's image compression if Blackboard has a file-size cap).

## 6. Exact Deliverable Paths
- `Machine_Learning_Assignment/Q1/Q1_Worked_Examples_Recalculated.docx`
- `Machine_Learning_Assignment/Q1/verify_q1_calculations.py`
- `Machine_Learning_Assignment/Q1/q1_verified_results.json`
- `Machine_Learning_Assignment/Q1/figures/` (`fig1`–`fig4`)
- `Machine_Learning_Assignment/Q2A_Text_to_Image_Comparison/Text_to_Image_Comparison_Completed.ipynb`
- `Machine_Learning_Assignment/Q2A_Text_to_Image_Comparison/generated_images/` (35 real Colab T4 PNGs across 7 models + 2 local CPU `bk_sdm_small` PNGs)
- `Machine_Learning_Assignment/Q2A_Text_to_Image_Comparison/results/` (`model_summary.csv`, `benchmark_results.csv`, `benchmark_results.json`, `comparison_P1..P5.png`, `performance_comparison.png`, `original_baseline_colab/`, `cpu_real_verification.json`, `real_cpu_comparison_P1.png`)
- `Machine_Learning_Assignment/Q2B_StableDiffusion_Flask/` (`app.py`, `model_manager.py`, `templates/`, `static/`, `requirements.txt`, `README.md`, `tests/test_app.py`, `run_real_cpu_comparison.py`, `generated_images/` with 2 real PNGs + `history.json`)
- `Machine_Learning_Assignment/Q2_Comparison_Report/Q2_Text_to_Image_Model_Comparison_Report.docx`
- `Machine_Learning_Assignment/Q2_Comparison_Report/screenshots/flask_ui_home.png`
- `Machine_Learning_Assignment/Q2_Comparison_Report/screenshots/flask_ui_results.png`
- `Machine_Learning_Assignment/FINAL_SUMMARY.md`
