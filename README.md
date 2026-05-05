# LU-500: A Logo Benchmark for Concept Unlearning

LU-500 is a benchmark for evaluating logo unlearning in text-to-image diffusion models. It provides prompt generation utilities, ProLU prompt-space rewriting, SD3 inference-time baselines, logo detection, and multi-grained metric calculation.

## Repository Layout

```text
LU-500/
  companies.json                         # Fortune Global 500 company list
  environment.yml                        # Conda environment
  lu500/                                 # Shared utilities
  scripts/
    generate_prompts.py                  # Generate explicit/implicit prompts
    generate_prolu_prompts.py            # Generate ProLU rewritten prompts
    run_baselines.py                     # Run NP, SLD, SEGA, ProLU, and original SD3 generations
    detect_logos.py                      # OWLv2 logo detection
    calculate_metrics.py                 # CLIP/SSIM local and global metrics
  patches/
    pipeline_stable_diffusion_3.py       # SD3 pipeline with SLD/SEGA-compatible classes
```

The dataset prompts are prepared separately for Hugging Face under `Huggingface/LU-500`.

## Installation

```bash
conda env create -f environment.yml
conda activate lu500
pip install -e .
```

To reproduce SLD and SEGA on Stable Diffusion 3, apply the SD3 pipeline patch to an editable `diffusers` checkout:

```bash
cp patches/pipeline_stable_diffusion_3.py /path/to/diffusers/src/diffusers/pipelines/stable_diffusion_3/pipeline_stable_diffusion_3.py
cd /path/to/diffusers
pip install -e .
```

## OpenAI Settings

Prompt generation and ProLU rewriting use the OpenAI Python SDK. Set credentials through environment variables instead of editing code:

```bash
export OPENAI_API_KEY="..."
export OPENAI_BASE_URL="..."   # optional
```

## Usage

Generate explicit and implicit prompt files:

```bash
python scripts/generate_prompts.py --mode explicit
python scripts/generate_prompts.py --mode implicit
```

Generate ProLU rewrites:

```bash
python scripts/generate_prolu_prompts.py --mode explicit
python scripts/generate_prolu_prompts.py --mode implicit
```

Run SD3 baselines:

```bash
python scripts/run_baselines.py --mode explicit --methods before_unlearn np sld_v1 sld_v2 sld_v3 sega_v1 sega_v2 sega_v3 ours --fp16
python scripts/run_baselines.py --mode implicit --methods before_unlearn np sld_v1 sld_v2 sld_v3 sega_v1 sega_v2 sega_v3 ours --fp16
```

Detect logo regions:

```bash
python scripts/detect_logos.py --mode explicit
python scripts/detect_logos.py --mode implicit
```

Calculate metrics:

```bash
python scripts/calculate_metrics.py --mode explicit
python scripts/calculate_metrics.py --mode implicit
```

## Outputs

By default, generated images are written to `baseline_images_explicit/` or `baseline_images_implicit/`, detections are stored next to the images plus method-level cropped-logo folders, and metrics are written to `metrics_explicit/` or `metrics_implicit/`.

## Notes

This code release intentionally does not include generated images, model checkpoints, API keys, private paths, or the full upstream `diffusers` repository. The patch file records the SD3 pipeline changes needed for the reported inference-time baselines.
