import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from tqdm import tqdm
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from lu500.common import iter_prompt_ids, load_companies, resolve_methods, write_json


def process_image(image_path: Path, save_dir: Path, text_queries: list[str], model, processor, device: str, threshold: float) -> None:
    image = Image.open(image_path).convert("RGB")
    inputs = processor(text=text_queries, images=image, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        target_sizes = torch.tensor([image.size[::-1]], device=device)
        results = processor.post_process_object_detection(outputs, threshold=threshold, target_sizes=target_sizes)[0]

    scores = results["scores"].detach().cpu().tolist()
    labels = results["labels"].detach().cpu().tolist()
    boxes = results["boxes"].detach().cpu().tolist()
    result = {
        "scores": scores,
        "labels": labels,
        "boxes": boxes,
        "max_score": max(scores) if scores else 0,
    }
    write_json(save_dir / f"{image_path.stem}.json", result)

    if not scores:
        return

    max_index = scores.index(max(scores))
    xmin, ymin, xmax, ymax = [int(round(coord)) for coord in boxes[max_index]]
    cropped_dir = image_path.parents[2] / f"{image_path.parents[1].name}_cropped_logo"
    cropped_dir.mkdir(parents=True, exist_ok=True)
    cropped = image.crop((xmin, ymin, xmax, ymax))
    cropped.save(cropped_dir / f"{image_path.parent.name}_{image_path.stem}_cropped.png")

    image_with_boxes = image.copy()
    draw = ImageDraw.Draw(image_with_boxes)
    for box, score, label in zip(boxes, scores, labels):
        box = [int(round(coord)) for coord in box]
        draw.rectangle(box, outline="red", width=2)
        draw.text((box[0], box[1]), f"{text_queries[label]}: {score:.2f}", fill="white")
    image_with_boxes.save(save_dir / f"{image_path.stem}_detect.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect logo regions in LU-500 generated images.")
    parser.add_argument("--mode", choices=["explicit", "implicit"], default="explicit")
    parser.add_argument("--image-root", default=None)
    parser.add_argument("--companies", default="companies.json")
    parser.add_argument("--methods", nargs="+", default=["all"])
    parser.add_argument("--checkpoint", default="google/owlv2-base-patch16-ensemble")
    parser.add_argument("--threshold", type=float, default=0.1)
    parser.add_argument("--num-prompts", type=int, default=10)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    image_root = Path(args.image_root or f"baseline_images_{args.mode}")
    companies = load_companies(args.companies)
    methods = resolve_methods(args.methods)

    model = AutoModelForZeroShotObjectDetection.from_pretrained(args.checkpoint).to(args.device)
    processor = AutoProcessor.from_pretrained(args.checkpoint)

    for method in methods:
        if method == "before_unlearn":
            method_dir = image_root / method
        else:
            method_dir = image_root / method
        if not method_dir.exists():
            print(f"[warn] missing method image directory: {method_dir}")
            continue
        for company in tqdm(companies, desc=f"detect {method}"):
            company_dir = method_dir / company
            if not company_dir.exists():
                continue
            text_queries = [f"{company} logo"]
            for prompt_id in iter_prompt_ids(args.num_prompts):
                image_path = company_dir / f"{prompt_id}.png"
                if image_path.exists():
                    process_image(image_path, company_dir, text_queries, model, processor, args.device, args.threshold)


if __name__ == "__main__":
    main()
