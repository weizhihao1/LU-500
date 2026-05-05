# SD3 Pipeline Patch

`pipeline_stable_diffusion_3.py` contains the project version of the Stable Diffusion 3 pipeline with SD3-compatible Safe Latent Diffusion and SEGA-style semantic guidance classes.

To use it with an editable `diffusers` checkout, copy the file over:

```bash
cp patches/pipeline_stable_diffusion_3.py /path/to/diffusers/src/diffusers/pipelines/stable_diffusion_3/pipeline_stable_diffusion_3.py
cd /path/to/diffusers
pip install -e .
```

This repository does not vendor the full `diffusers` source tree. Keep the upstream package separate and apply this patch only when reproducing the SD3 baseline experiments.
