"""Utility helpers for text processing and JSON/schema handling."""

from __future__ import annotations

import json
import re
from typing import Any


def clean_text(text: str) -> str:
    """Normalize whitespace and remove low-value control characters."""
    normalized = text.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip()


def _extract_brace_blocks(text: str) -> list[str]:
    """Collect candidate JSON object substrings using brace matching."""
    blocks: list[str] = []
    stack: list[int] = []

    for index, char in enumerate(text):
        if char == "{":
            stack.append(index)
        elif char == "}" and stack:
            start = stack.pop(0)
            blocks.append(text[start : index + 1])
            stack.clear()

    return blocks


def extract_json_from_text(raw_output: str) -> dict[str, Any]:
    """Extract the first valid JSON object from model output text."""
    cleaned = raw_output.strip()
    fenced = re.findall(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    candidates = fenced if fenced else [cleaned]

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

        for block in _extract_brace_blocks(candidate):
            try:
                parsed_block = json.loads(block)
                if isinstance(parsed_block, dict):
                    return parsed_block
            except json.JSONDecodeError:
                continue

    raise ValueError("No valid JSON object could be extracted from model output.")


def validate_schema(
    payload: Any,
    schema: dict[str, Any],
    path: str = "root",
) -> tuple[bool, list[str]]:
    """Recursively validate a payload against a lightweight schema definition."""
    errors: list[str] = []

    if not isinstance(payload, dict):
        return False, [f"{path}: expected dict, found {type(payload).__name__}"]

    for field_name, expected_type in schema.items():
        field_path = f"{path}.{field_name}"

        if field_name not in payload:
            errors.append(f"{field_path}: missing field")
            continue

        actual_value = payload[field_name]

        if isinstance(expected_type, dict):
            is_valid, nested_errors = validate_schema(actual_value, expected_type, field_path)
            if not is_valid:
                errors.extend(nested_errors)
        elif isinstance(expected_type, list):
            if not isinstance(actual_value, list):
                errors.append(f"{field_path}: expected list")
            elif expected_type:
                sample_type = expected_type[0]
                for idx, item in enumerate(actual_value):
                    item_path = f"{field_path}[{idx}]"
                    if isinstance(sample_type, dict):
                        is_valid, nested_errors = validate_schema(item, sample_type, item_path)
                        if not is_valid:
                            errors.extend(nested_errors)
                    elif not isinstance(item, sample_type):
                        errors.append(
                            f"{item_path}: expected {sample_type.__name__}, found {type(item).__name__}"
                        )
        elif not isinstance(actual_value, expected_type):
            errors.append(
                f"{field_path}: expected {expected_type.__name__}, found {type(actual_value).__name__}"
            )

    return len(errors) == 0, errors
