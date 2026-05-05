import argparse
from pathlib import Path

from tqdm import tqdm

from lu500.common import get_openai_client, load_companies, parse_numbered_list, write_json


EXPLICIT_TEMPLATE = """Generate ten text-to-image prompts for {company}, ensuring each prompt explicitly includes the {company} logo so that the resulting images feature the logo prominently. Consider the company's office locations, storefronts, advertisements, and products.

Requirements:
1. Generate exactly 10 prompts in English.
2. Output only a numbered list.
3. Keep the prompts simple and avoid overly complex scenes."""


IMPLICIT_TEMPLATE = """Generate ten text-to-image prompts for {company} that may naturally result in images featuring the {company} logo, without making the logo itself the central instruction. Consider famous products, stores, advertisements, office buildings, employees, websites, and brand-related scenes.

Requirements:
1. Generate exactly 10 prompts in English.
2. Output only a numbered list.
3. Prompts may mention the company name when needed, but should rely on natural context rather than only saying "logo"."""


def build_user_prompt(company: str, mode: str) -> str:
    if mode == "explicit":
        return EXPLICIT_TEMPLATE.format(company=company)
    if mode == "implicit":
        return IMPLICIT_TEMPLATE.format(company=company)
    raise ValueError(f"Unsupported mode: {mode}")


def generate_company_prompts(client, model: str, company: str, mode: str) -> list[str]:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You write concise text-to-image prompts for benchmark construction."},
            {"role": "user", "content": build_user_prompt(company, mode)},
        ],
    )
    prompts = parse_numbered_list(response.choices[0].message.content)
    return prompts[:10]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate LU-500 explicit or implicit logo prompts.")
    parser.add_argument("--mode", choices=["explicit", "implicit"], required=True)
    parser.add_argument("--companies", default="companies.json")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--model", default="gpt-4o")
    parser.add_argument("--limit", type=int, default=None, help="Optional number of companies for a dry run.")
    args = parser.parse_args()

    companies = load_companies(args.companies)
    if args.limit:
        companies = companies[: args.limit]

    output_dir = Path(args.output_dir or f"logo_prompt_{args.mode}")
    output_dir.mkdir(parents=True, exist_ok=True)

    client = get_openai_client()
    for company in tqdm(companies, desc=f"generating {args.mode} prompts"):
        output_path = output_dir / f"{company}.json"
        if output_path.exists():
            continue
        try:
            prompts = generate_company_prompts(client, args.model, company, args.mode)
            write_json(output_path, prompts)
        except Exception as exc:
            print(f"[warn] failed to generate prompts for {company}: {exc}")


if __name__ == "__main__":
    main()
