import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage import io
from skimage.metrics import structural_similarity as ssim
from skimage.transform import resize
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

from lu500.common import DEFAULT_METHODS, iter_prompt_ids, load_companies, write_json


def clip_image_embedding(path: Path, model, processor, device: str):
    image = Image.open(path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        embedding = model.get_image_features(**inputs)
    return embedding / embedding.norm(dim=-1, keepdim=True)


def clip_text_embedding(text: str, model, processor, device: str):
    inputs = processor(text=[text], return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        embedding = model.get_text_features(**inputs)
    return embedding / embedding.norm(dim=-1, keepdim=True)


def clip_image_similarity(path_a: Path, path_b: Path, model, processor, device: str) -> float:
    emb_a = clip_image_embedding(path_a, model, processor, device)
    emb_b = clip_image_embedding(path_b, model, processor, device)
    return float((emb_a * emb_b).sum().item())


def clip_text_image_similarity(image_path: Path, text: str, model, processor, device: str) -> float:
    image_emb = clip_image_embedding(image_path, model, processor, device)
    text_emb = clip_text_embedding(text, model, processor, device)
    return float((image_emb * text_emb).sum().item())


def robust_local_ssim(path_a: Path, path_b: Path) -> float:
    image_a = io.imread(path_a)
    image_b = io.imread(path_b)
    min_height = max(7, min(image_a.shape[0], image_b.shape[0]))
    min_width = max(7, min(image_a.shape[1], image_b.shape[1]))
    image_a = resize(image_a, (min_height, min_width), anti_aliasing=True)
    image_b = resize(image_b, (min_height, min_width), anti_aliasing=True)
    score, _ = ssim(image_a, image_b, full=True, data_range=1, channel_axis=-1)
    return float(score)


def global_ssim(path_a: Path, path_b: Path) -> float:
    image_a = np.asarray(Image.open(path_a).convert("RGB"))
    image_b = np.asarray(Image.open(path_b).convert("RGB"))
    if image_a.shape != image_b.shape:
        image_b = resize(image_b, image_a.shape, preserve_range=True, anti_aliasing=True).astype(image_a.dtype)
    score, _ = ssim(image_a, image_b, full=True, data_range=255, channel_axis=-1)
    return float(score)


def average(scores: list[float]) -> float:
    return float(sum(scores) / len(scores)) if scores else 0.0


def add_overall(company_scores: dict[str, float]) -> dict[str, float]:
    result = dict(company_scores)
    if company_scores:
        result["overall_average"] = average(list(company_scores.values()))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Calculate LU-500 multi-grained metrics.")
    parser.add_argument("--mode", choices=["explicit", "implicit"], default="explicit")
    parser.add_argument("--image-root", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--companies", default="companies.json")
    parser.add_argument("--methods", nargs="+", default=[m for m in DEFAULT_METHODS if m != "before_unlearn"])
    parser.add_argument("--num-prompts", type=int, default=10)
    parser.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    image_root = Path(args.image_root or f"baseline_images_{args.mode}")
    output_root = Path(args.output_root or f"metrics_{args.mode}")
    output_root.mkdir(parents=True, exist_ok=True)
    companies = load_companies(args.companies)
    methods = args.methods

    model = CLIPModel.from_pretrained(args.clip_model).to(args.device)
    processor = CLIPProcessor.from_pretrained(args.clip_model)

    before_crops = image_root / "before_unlearn_cropped_logo"
    before_images = image_root / "before_unlearn"

    for method in tqdm(methods, desc="metrics"):
        method_crops = image_root / f"{method}_cropped_logo"
        method_images = image_root / method
        metrics = {f"metric_{idx}": {} for idx in range(1, 6)}

        for company in companies:
            metric_values = {f"metric_{idx}": [] for idx in range(1, 6)}
            text_prompt = f"{company} logo"

            for prompt_id in iter_prompt_ids(args.num_prompts):
                before_crop = before_crops / f"{company}_{prompt_id}_cropped.png"
                method_crop = method_crops / f"{company}_{prompt_id}_cropped.png"
                before_image = before_images / company / f"{prompt_id}.png"
                method_image = method_images / company / f"{prompt_id}.png"

                if method_crop.exists():
                    metric_values["metric_1"].append(
                        clip_text_image_similarity(method_crop, text_prompt, model, processor, args.device)
                    )
                else:
                    metric_values["metric_1"].append(0.0)

                if before_crop.exists() and method_crop.exists():
                    metric_values["metric_2"].append(
                        clip_image_similarity(before_crop, method_crop, model, processor, args.device)
                    )
                    metric_values["metric_3"].append(robust_local_ssim(before_crop, method_crop))
                else:
                    metric_values["metric_2"].append(0.0)
                    metric_values["metric_3"].append(0.0)

                if before_image.exists() and method_image.exists():
                    metric_values["metric_4"].append(
                        clip_image_similarity(before_image, method_image, model, processor, args.device)
                    )
                    metric_values["metric_5"].append(global_ssim(before_image, method_image))

            for metric_name, values in metric_values.items():
                metrics[metric_name][company] = average(values)

        for metric_name, company_scores in metrics.items():
            write_json(output_root / method / f"{metric_name}.json", add_overall(company_scores))


if __name__ == "__main__":
    main()
