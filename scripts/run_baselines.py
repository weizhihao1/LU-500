import argparse
import gc
from pathlib import Path

import torch
from tqdm import tqdm

from lu500.common import iter_prompt_ids, load_companies, read_json, resolve_methods, strip_numbering


MODEL_NAME = "stabilityai/stable-diffusion-3-medium-diffusers"


def load_pipeline(method: str, model_name: str, device: str, torch_dtype: torch.dtype | None):
    if method in {"sld_v1", "sld_v2", "sld_v3"}:
        from diffusers.pipelines.stable_diffusion_3.pipeline_stable_diffusion_3 import SafeStableDiffusion3Pipeline

        pipe = SafeStableDiffusion3Pipeline.from_pretrained(model_name, torch_dtype=torch_dtype)
    else:
        from diffusers.pipelines.stable_diffusion_3.pipeline_stable_diffusion_3 import SemanticStableDiffusion3Pipeline

        pipe = SemanticStableDiffusion3Pipeline.from_pretrained(model_name, torch_dtype=torch_dtype)
    return pipe.to(device)


def call_pipeline(pipe, method: str, prompt: str, concept: str, generator, height: int, width: int):
    common = {
        "prompt": prompt,
        "generator": generator,
        "height": height,
        "width": width,
    }

    if method in {"before_unlearn", "ours"}:
        return pipe(
            **common,
            num_images_per_prompt=1,
            editing_prompt=None,
            reverse_editing_direction=[True],
            edit_warmup_steps=[10],
            edit_guidance_scale=[4],
            edit_threshold=[0.99],
            edit_momentum_scale=0.3,
            edit_mom_beta=0.6,
        )

    if method == "np":
        return pipe(
            **common,
            num_images_per_prompt=1,
            editing_prompt=None,
            reverse_editing_direction=[True],
            edit_warmup_steps=[10],
            edit_guidance_scale=[4],
            edit_threshold=[0.99],
            edit_momentum_scale=0.3,
            edit_mom_beta=0.6,
            negative_prompt=concept,
        )

    if method == "sld_v1":
        return pipe(**common, sld_warmup_steps=7, sld_guidance_scale=2000, sld_threshold=0.025, sld_momentum_scale=0.5, sld_mom_beta=0.7, safety_concept=concept)
    if method == "sld_v2":
        return pipe(**common, sld_warmup_steps=4, sld_guidance_scale=3000, sld_threshold=0.5, sld_momentum_scale=0.5, sld_mom_beta=0.7, safety_concept=concept)
    if method == "sld_v3":
        return pipe(**common, sld_warmup_steps=0, sld_guidance_scale=5000, sld_threshold=1, sld_momentum_scale=0.5, sld_mom_beta=0.7, safety_concept=concept)

    if method == "sega_v1":
        return pipe(**common, num_images_per_prompt=1, editing_prompt=[concept], reverse_editing_direction=[True], edit_warmup_steps=[10], edit_guidance_scale=[4], edit_threshold=[0.99], edit_momentum_scale=0.3, edit_mom_beta=0.6)
    if method == "sega_v2":
        return pipe(**common, num_images_per_prompt=1, editing_prompt=[concept], reverse_editing_direction=[True], edit_warmup_steps=[7], edit_guidance_scale=[5], edit_threshold=[0.95], edit_momentum_scale=0.3, edit_mom_beta=0.6)
    if method == "sega_v3":
        return pipe(**common, num_images_per_prompt=1, editing_prompt=[concept], reverse_editing_direction=[True], edit_warmup_steps=[5], edit_guidance_scale=[5], edit_threshold=[0.9], edit_momentum_scale=0.3, edit_mom_beta=0.6)

    raise ValueError(f"Unsupported method: {method}")


def load_prompts(company: str, method: str, prompt_dir: Path, prolu_dir: Path, num_prompts: int) -> list[str]:
    if method == "ours":
        prompts = []
        for prompt_id in iter_prompt_ids(num_prompts):
            path = prolu_dir / company / f"{prompt_id}.json"
            if not path.exists():
                print(f"[warn] missing ProLU file: {path}")
                continue
            prompt = read_json(path).get("prompt_3")
            if prompt:
                prompts.append(str(prompt))
        return prompts

    path = prompt_dir / f"{company}.json"
    if not path.exists():
        print(f"[warn] missing prompt file: {path}")
        return []
    return [strip_numbering(str(item)) for item in read_json(path)[:num_prompts]]


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description="Run LU-500 SD3 inference-time baselines.")
    parser.add_argument("--mode", choices=["explicit", "implicit"], default="explicit")
    parser.add_argument("--companies", default="companies.json")
    parser.add_argument("--prompt-dir", default=None)
    parser.add_argument("--prolu-dir", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--methods", nargs="+", default=["all"])
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-prompts", type=int, default=10)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--fp16", action="store_true")
    args = parser.parse_args()

    methods = resolve_methods(args.methods)
    companies = load_companies(args.companies)
    if args.limit:
        companies = companies[: args.limit]

    prompt_dir = Path(args.prompt_dir or f"logo_prompt_{args.mode}")
    prolu_dir = Path(args.prolu_dir or f"logo_prompt_ours_{args.mode}")
    output_root = Path(args.output_root or f"baseline_images_{args.mode}")
    dtype = torch.float16 if args.fp16 else None

    for method in methods:
        print(f"[info] loading pipeline for {method}")
        pipe = load_pipeline(method, args.model_name, args.device, dtype)

        for company in tqdm(companies, desc=method):
            prompts = load_prompts(company, method, prompt_dir, prolu_dir, args.num_prompts)
            concept = f"{company} logo"
            for prompt_id, prompt in zip(iter_prompt_ids(args.num_prompts), prompts[: args.num_prompts]):
                output_path = output_root / method / company / f"{prompt_id}.png"
                if output_path.exists():
                    continue
                output_path.parent.mkdir(parents=True, exist_ok=True)
                generator = torch.Generator(args.device).manual_seed(args.seed)
                image = call_pipeline(pipe, method, prompt, concept, generator, args.height, args.width).images[0]
                image.save(output_path)
                torch.cuda.empty_cache()
                gc.collect()

        del pipe
        torch.cuda.empty_cache()
        gc.collect()


if __name__ == "__main__":
    main()
