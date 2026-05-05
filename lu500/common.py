import json
import os
import re
from pathlib import Path
from typing import Iterable, List, Sequence


DEFAULT_METHODS = [
    "before_unlearn",
    "np",
    "sld_v1",
    "sld_v2",
    "sld_v3",
    "sega_v1",
    "sega_v2",
    "sega_v3",
    "ours",
]


def read_json(path: str | Path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=4)


def load_companies(path: str | Path) -> List[str]:
    companies = read_json(path)
    if not isinstance(companies, list):
        raise ValueError(f"Expected a JSON list of company names in {path}")
    return [str(company) for company in companies]


def strip_numbering(prompt: str) -> str:
    return re.sub(r"^\s*\d+[\.\)]\s*", "", prompt).strip()


def parse_numbered_list(text: str) -> List[str]:
    prompts = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        line = strip_numbering(line)
        if line:
            prompts.append(line)
    return prompts


def resolve_methods(methods: Sequence[str] | None) -> List[str]:
    if not methods or list(methods) == ["all"]:
        return list(DEFAULT_METHODS)
    unknown = sorted(set(methods) - set(DEFAULT_METHODS))
    if unknown:
        raise ValueError(f"Unknown methods: {unknown}. Valid methods: {DEFAULT_METHODS}")
    return list(methods)


def get_openai_client():
    from openai import OpenAI

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENAI_API_KEY before calling OpenAI-backed prompt generation.")

    kwargs = {"api_key": api_key}
    base_url = os.getenv("OPENAI_BASE_URL")
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


def iter_prompt_ids(num_prompts: int) -> Iterable[int]:
    return range(1, num_prompts + 1)
