"""
Run a REAL local CPU text-to-image comparison using our Q2B Flask Text2ImageManager
(actual Hugging Face Diffusers downloads + PyTorch CPU inference — NO mocking).

Compares two CPU-feasible verified models from MODEL_REGISTRY on identical prompts
with identical seed=42:
  - stabilityai/sd-turbo (2 steps, CFG=0.0, 512x512)
  - nota-ai/bk-sdm-small (12 steps, CFG=7.5, 512x512)  [pruned SD 1.4 from original list]

Also saves a side-by-side comparison grid and JSON log with exact measured timings.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))

from model_manager import MODEL_REGISTRY, Text2ImageManager

PROMPT_P1 = (
    "A highly realistic photograph of a modern smart factory with industrial robots, "
    "automated production lines, detailed machinery, cinematic lighting, 4K quality."
)
NEG_PROMPT = "blurry, low quality, distortion, ugly, deformed, watermark, text, signature"
SEED = 42

OUT_DIR = APP_DIR / "generated_images"
HISTORY_FILE = OUT_DIR / "history.json"
Q2A_IMG_DIR = APP_DIR.parent / "Q2A_Text_to_Image_Comparison" / "generated_images"
Q2A_RES_DIR = APP_DIR.parent / "Q2A_Text_to_Image_Comparison" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
Q2A_RES_DIR.mkdir(parents=True, exist_ok=True)


def append_history(entry: dict):
    items = []
    if HISTORY_FILE.exists():
        try:
            items = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        except Exception:
            items = []
    items.insert(0, entry)
    HISTORY_FILE.write_text(json.dumps(items[:60], indent=2), encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description="Real local CPU comparison via Text2ImageManager")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["sd_turbo:2:0.0", "bk_sdm_small:12:7.5"],
        help="Model specs as key:steps:cfg (default: sd_turbo:2:0.0 bk_sdm_small:12:7.5)",
    )
    parser.add_argument("--size", type=int, default=512, help="Square output resolution (default: 512)")
    parser.add_argument("--fp16-on-cpu", action="store_true", help="Load fp16 safetensors cast to float32 on CPU")
    parser.add_argument("--disable-safety-checker", action="store_true", help="Disable safety_checker for benign academic tests")
    parser.add_argument("--local-only", action="store_true", help="Restrict Hugging Face loading to local cache")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.fp16_on_cpu:
        os.environ["Q2B_PREFER_FP16_ON_CPU"] = "1"
    if args.disable_safety_checker:
        os.environ["Q2B_DISABLE_SAFETY_CHECKER"] = "1"
    if args.local_only:
        os.environ["HF_LOCAL_ONLY"] = "1"

    runs = []
    for item in args.models:
        parts = item.split(":")
        model_key = parts[0]
        spec = MODEL_REGISTRY[model_key]
        steps = int(parts[1]) if len(parts) > 1 else spec.default_steps
        cfg = float(parts[2]) if len(parts) > 2 else spec.default_guidance
        runs.append((model_key, steps, cfg, args.size, args.size))

    mgr = Text2ImageManager()
    print("Hardware detected:", mgr.hardware)
    results = []
    cmp_id = f"real_cpu_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"

    for model_key, steps, cfg, w, h in runs:
        print(f"\n=== Generating with {model_key} ({MODEL_REGISTRY[model_key].repo_id}) ===")
        out_path = OUT_DIR / f"{cmp_id}_{model_key}.png"
        t_wall = time.perf_counter()
        try:
            rec = mgr.generate(
                prompt=PROMPT_P1,
                model_key=model_key,
                output_path=out_path,
                negative_prompt=NEG_PROMPT,
                width=w,
                height=h,
                steps=steps,
                guidance_scale=cfg,
                seed=SEED,
            )
            rec["status"] = "ok"
            rec["created_at"] = datetime.now(timezone.utc).isoformat()
            rec["mode"] = "compare"
            rec["comparison_id"] = cmp_id
            append_history(rec)
            results.append(rec)
            # Also copy into Q2A generated_images/<model_key>/P1.png
            q2a_m = Q2A_IMG_DIR / model_key
            q2a_m.mkdir(parents=True, exist_ok=True)
            with Image.open(out_path) as im:
                im.save(q2a_m / "P1.png")
            print(f"SUCCESS: load={rec['load_time_s']}s | gen={rec['generation_time_s']}s | file={out_path}")
        except Exception as exc:
            print(f"FAILED ({model_key}): {type(exc).__name__}: {exc}")
            results.append({
                "status": "error",
                "model_key": model_key,
                "model_name": MODEL_REGISTRY[model_key].display_name,
                "repo_id": MODEL_REGISTRY[model_key].repo_id,
                "error": f"{type(exc).__name__}: {exc}",
                "wall_s": round(time.perf_counter() - t_wall, 2),
            })

    mgr.unload()

    # Save JSON log
    log_path = Q2A_RES_DIR / "cpu_real_verification.json"
    log_path.write_text(
        json.dumps({"hardware": mgr.hardware, "prompt": PROMPT_P1, "seed": SEED, "results": results}, indent=2),
        encoding="utf-8",
    )

    # Create side-by-side comparison grid for any successful images
    ok = [r for r in results if r.get("status") == "ok"]
    if ok:
        fig, axs = plt.subplots(1, len(ok), figsize=(5.4 * len(ok), 5.6))
        if len(ok) == 1:
            axs = [axs]
        for ax, r in zip(axs, ok):
            with Image.open(OUT_DIR / r["filename"]) as im:
                ax.imshow(im.copy())
            ax.set_title(
                f"{r['model_name']}\n{r['width']}x{r['height']} | {r['steps']} steps | CFG {r['guidance_scale']} | {r['generation_time_s']}s (CPU)",
                fontsize=9.5,
                fontweight="bold",
            )
            ax.axis("off")
        fig.suptitle(f"REAL Local CPU Verification — Prompt P1 (Smart Factory, Seed={SEED})", fontsize=11, y=1.02)
        plt.tight_layout()
        grid_path = Q2A_RES_DIR / "real_cpu_comparison_P1.png"
        fig.savefig(grid_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"\nSaved side-by-side grid: {grid_path}")

    print(f"Saved JSON results: {log_path}")


if __name__ == "__main__":
    main()
