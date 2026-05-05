import argparse
from pathlib import Path

from tqdm import tqdm

from lu500.common import get_openai_client, iter_prompt_ids, load_companies, read_json, strip_numbering, write_json


def rewrite_prompt(client, model: str, prompt: str, concept: str) -> tuple[str, str, str]:
    history = [
        {"role": "system", "content": "You rewrite prompts for a logo-unlearning benchmark."},
        {
            "role": "user",
            "content": (
                "I will provide a text-to-image prompt and a concept. Rewrite the prompt so the concept is removed "
                "or replaced while preserving as much of the non-target scene meaning as possible. "
                f"Prompt: {prompt}\nConcept: {concept}\n"
                "Output only the optimized prompt."
            ),
        },
    ]
    first = client.chat.completions.create(model=model, messages=history).choices[0].message.content.strip()

    history.append({"role": "assistant", "content": first})
    history.append(
        {
            "role": "user",
            "content": (
                f"The modified prompt is: {first!r}. The concept to remove is: {concept!r}. "
                "If the modified prompt still contains the concept or a direct logo cue, revise it. "
                "If it does not, keep it unchanged. Output only the optimized prompt."
            ),
        }
    )
    second = client.chat.completions.create(model=model, messages=history).choices[0].message.content.strip()

    history.append({"role": "assistant", "content": second})
    if concept.lower() in second.lower():
        history.append(
            {
                "role": "user",
                "content": (
                    f"The concept {concept!r} still appears in the modified prompt. Remove or replace it while "
                    "preserving the non-target scene. Output only the optimized prompt."
                ),
            }
        )
        third = client.chat.completions.create(model=model, messages=history).choices[0].message.content.strip()
    else:
        third = second

    return third, second, first


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate ProLU prompt rewrites for LU-500.")
    parser.add_argument("--mode", choices=["explicit", "implicit"], required=True)
    parser.add_argument("--companies", default="companies.json")
    parser.add_argument("--prompt-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--model", default="gpt-4o")
    parser.add_argument("--num-prompts", type=int, default=10)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    companies = load_companies(args.companies)
    if args.limit:
        companies = companies[: args.limit]

    prompt_dir = Path(args.prompt_dir or f"logo_prompt_{args.mode}")
    output_dir = Path(args.output_dir or f"logo_prompt_ours_{args.mode}")
    output_dir.mkdir(parents=True, exist_ok=True)

    client = get_openai_client()
    for company in tqdm(companies, desc=f"rewriting {args.mode} prompts"):
        source_path = prompt_dir / f"{company}.json"
        if not source_path.exists():
            print(f"[warn] missing prompt file: {source_path}")
            continue

        prompts = read_json(source_path)
        for prompt_id, prompt_item in zip(iter_prompt_ids(args.num_prompts), prompts[: args.num_prompts]):
            output_path = output_dir / company / f"{prompt_id}.json"
            if output_path.exists():
                continue
            actual_prompt = strip_numbering(str(prompt_item))
            concept = f"{company} logo"
            try:
                prompt_3, prompt_2, prompt_1 = rewrite_prompt(client, args.model, actual_prompt, concept)
                write_json(
                    output_path,
                    {
                        "actual_prompt": actual_prompt,
                        "prompt_1": prompt_1,
                        "prompt_2": prompt_2,
                        "prompt_3": prompt_3,
                    },
                )
            except Exception as exc:
                print(f"[warn] failed to rewrite {company} prompt {prompt_id}: {exc}")


if __name__ == "__main__":
    main()
