# Machine Learning — Lecture 9 Assignment (GANs & Text-to-Image Comparison)

Complete, verified deliverables for the Lecture 9 Machine Learning assignment covering **GAN mathematical worked examples (Q1)**, **multi-model Hugging Face Text-to-Image comparison in Google Colab (Q2A)**, **multi-model Flask web application (Q2B)**, and the **experimental comparison report**.

## Repository Structure

```text
machine-learning-lec9-gan-text2image/
├── Q1/
│   ├── Q1_Worked_Examples_Recalculated.docx   # All recalculated worked examples (10 pages)
│   ├── verify_q1_calculations.py              # Analytical + PyTorch + SciPy verification
│   ├── build_q1_docx.py                       # Reproducible DOCX builder
│   ├── q1_verified_results.json               # Verified numerical outputs
│   └── figures/                               # fig1–fig4 publication charts
├── Q2A_Text_to_Image_Comparison/
│   ├── Text_to_Image_Comparison_Completed.ipynb  # Executed Colab Pro T4 notebook (outputs saved)
│   ├── build_q2a_notebook.py                     # Notebook builder & AST validator
│   ├── generated_images/                         # 35 real T4 images (7 models × 5 prompts) + 2 CPU images
│   └── results/                                  # CSV/JSON logs, comparison grids, baseline cyberpunk run
├── Q2B_StableDiffusion_Flask/
│   ├── app.py                                    # Flask REST API & web server
│   ├── model_manager.py                          # Sequential single-model loader & VRAM manager
│   ├── templates/ & static/                      # Responsive UI (dropdown + Compare Mode + gallery)
│   ├── tests/test_app.py                         # 13/13 automated pytest suite
│   ├── run_real_cpu_comparison.py                # CLI real-weight CPU benchmark script
│   ├── generated_images/                         # 2 real local CPU BK-SDM-Small PNGs + history.json
│   ├── requirements.txt
│   └── README.md
├── Q2_Comparison_Report/
│   ├── Q2_Text_to_Image_Model_Comparison_Report.docx  # Complete report w/ real T4 + CPU visuals
│   ├── build_q2_report_docx.py
│   └── screenshots/                                   # Live Flask UI screenshots
└── FINAL_SUMMARY.md
```

## Highlights

### Q1 — Recalculated GAN Worked Examples
- Every worked example and numerical calculation in Lecture 9 (`GAN.pdf`, slides 1–60) was updated with new valid inputs, solved step by step, and verified programmatically via `verify_q1_calculations.py` (analytical, PyTorch `BCELoss`/autograd/Conv/parameter counts, SciPy `sqrtm` FID, and 5-epoch label-smoothing equilibrium check).

### Q2A — Google Colab T4 GPU Benchmark (7 Models × 5 Identical Prompts = 35 Real Images)
All 7 ungated Hugging Face models ran cleanly on **Google Colab Pro (NVIDIA Tesla T4)** with identical prompts (`P1`–`P5`, `SEED = 42`):

| Model | Resolution | Steps / CFG | Mean Gen Time | Std Dev | Load Time | Peak VRAM |
|---|---|---|---|---|---|---|
| **SD-Turbo** | 512×512 | 2 / 0.0 | **0.50 s** | 0.06 s | 66.01 s | **3.02 GB** |
| **SDXL-Turbo** | 512×512 | 4 / 0.0 | **1.37 s** | 0.12 s | 175.10 s | 7.48 GB |
| **Stable Diffusion v1.5** | 512×512 | 25 / 7.5 | **6.63 s** | 0.04 s | 78.79 s | **3.18 GB** |
| **Segmind SSD-1B** | 1024×1024 | 25 / 7.5 | **24.13 s** | 1.25 s | 118.06 s | 7.38 GB |
| **Kandinsky 2.2** | 1024×1024 | 25 / 4.0 | **28.00 s** | 1.74 s | 918.92 s | 11.69 GB |
| **Stable Diffusion XL 1.0** | 1024×1024 | 25 / 7.5 | **33.61 s** | 4.06 s | 89.02 s | 9.73 GB |
| **Playground v2.5 Aesthetic** | 1024×1024 | 25 / 3.0 | **37.54 s** | 0.76 s | 64.42 s | 9.73 GB |

*(Optional gated `black-forest-labs/FLUX.1-schnell` is supported via `ENABLE_FLUX = True` + `HF_TOKEN`.)*

### Q2B — Multi-Model Flask Web Application
- 7 live-verified ungated models (`sd_turbo`, `bk_sdm_small`, `sd_1_5`, `dreamlike_photoreal`, `ssd_1b`, `sdxl_turbo`, `sdxl_base`; HTTP-401 `stable-diffusion-2-1` excluded).
- Dropdown model selection, side-by-side Compare Mode (`/api/compare`), sequential single-model caching with `RLock`, deterministic per-call seeding, strict input validation, atomic gallery history, and server-side-only `HF_TOKEN` handling.
- **Tests:** `pytest -v Q2B_StableDiffusion_Flask/tests/test_app.py` → **13/13 passed**.

## Quick Start (Q2B Flask App)

```bash
cd Q2B_StableDiffusion_Flask
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:8888`.
