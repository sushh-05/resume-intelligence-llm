"""Scale resume instruction datasets with synthetic perturbations and optional LLM expansion."""

from __future__ import annotations

import argparse
import json
import random
import re
from copy import deepcopy
from pathlib import Path
from typing import Any


def permute_resume_layout(input_text: str) -> str:
    """Shuffle section lines to emulate different resume formats."""
    lines = [line.strip() for line in input_text.splitlines() if line.strip()]
    if len(lines) <= 3:
        return input_text

    header = lines[:2]
    body = lines[2:]
    random.shuffle(body)
    return "\n".join(header + body)


def inject_missing_fields(output_obj: dict[str, Any], max_missing: int = 2) -> dict[str, Any]:
    """Drop selected keys to simulate incomplete extraction targets."""
    cloned = deepcopy(output_obj)
    removable_fields = [
        "phone",
        "location",
        "certifications",
        "summary",
        "total_experience_years",
    ]
    remove_count = random.randint(0, min(max_missing, len(removable_fields)))
    to_remove = random.sample(removable_fields, k=remove_count)
    for field in to_remove:
        cloned.pop(field, None)
    return cloned


def add_ocr_noise(text: str, noise_ratio: float = 0.03) -> str:
    """Inject OCR-like noise into text."""
    replacements = {
        "o": "0",
        "O": "0",
        "l": "1",
        "i": "1",
        "e": "3",
        "a": "@",
        "S": "5",
    }

    chars = list(text)
    for idx, char in enumerate(chars):
        if random.random() < noise_ratio and char in replacements:
            chars[idx] = replacements[char]

    noisy = "".join(chars)
    noisy = re.sub(r"\s+", " ", noisy).replace(" ", " ")
    return noisy


def llm_assisted_generation(
    seed_example: dict[str, Any],
    num_samples: int,
    model_id: str | None = None,
) -> list[dict[str, Any]]:
    """Demonstrate optional LLM-assisted synthetic data generation pipeline.

    This function is intentionally defensive and can run in dry-mode if transformers
    is unavailable. Replace prompt design as needed for your domain schema.
    """
    generated: list[dict[str, Any]] = []

    if not model_id:
        return generated

    try:
        from transformers import pipeline
    except Exception:
        return generated

    generator = pipeline("text-generation", model=model_id)
    prompt = (
        "Generate one JSON training example for resume parsing with keys "
        "instruction, input, output. Keep output as valid JSON object with "
        "candidate_name, email, phone, location, total_experience_years, "
        "skills, education, work_experience, certifications, summary."
    )

    for _ in range(num_samples):
        result = generator(prompt, max_new_tokens=500, do_sample=True, temperature=0.7)
        text = result[0]["generated_text"]
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            continue
        try:
            candidate = json.loads(match.group(0))
            if isinstance(candidate, dict):
                generated.append(candidate)
        except json.JSONDecodeError:
            continue

    return generated


def scale_dataset(
    seed_data: list[dict[str, Any]],
    target_size: int,
    include_ocr_noise: bool = True,
    include_missing_fields: bool = True,
) -> list[dict[str, Any]]:
    """Scale dataset by cloning seed records and applying perturbations."""
    if not seed_data:
        raise ValueError("Seed data must not be empty.")

    scaled: list[dict[str, Any]] = []
    while len(scaled) < target_size:
        seed = deepcopy(random.choice(seed_data))

        seed["input"] = permute_resume_layout(seed["input"])
        if include_ocr_noise:
            seed["input"] = add_ocr_noise(seed["input"], noise_ratio=0.02)

        if include_missing_fields:
            seed["output"] = inject_missing_fields(seed["output"], max_missing=2)

        scaled.append(seed)

    return scaled[:target_size]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scale resume dataset with synthetic perturbations.")
    parser.add_argument("--input", type=Path, required=True, help="Path to seed dataset JSON file.")
    parser.add_argument("--output", type=Path, required=True, help="Path to output scaled dataset JSON file.")
    parser.add_argument("--target-size", type=int, default=500, help="Target number of examples.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--llm-model", type=str, default=None, help="Optional model ID for LLM-assisted generation.")
    parser.add_argument("--llm-samples", type=int, default=0, help="Number of LLM-assisted examples to append.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    with args.input.open("r", encoding="utf-8") as f:
        seed_data = json.load(f)

    if not isinstance(seed_data, list):
        raise ValueError("Input dataset must be a JSON array.")

    scaled = scale_dataset(
        seed_data=seed_data,
        target_size=args.target_size,
        include_ocr_noise=True,
        include_missing_fields=True,
    )

    if args.llm_samples > 0:
        synthetic = llm_assisted_generation(
            seed_example=seed_data[0],
            num_samples=args.llm_samples,
            model_id=args.llm_model,
        )
        scaled.extend(synthetic)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(scaled, f, ensure_ascii=False, indent=2)

    print(f"Wrote {len(scaled)} examples to {args.output}")


if __name__ == "__main__":
    main()
