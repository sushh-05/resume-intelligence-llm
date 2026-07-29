"""Evaluation suite for resume parsing model outputs."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from rapidfuzz import fuzz

from .config import settings
from .utils import clean_text


class ResumeEvaluator:
    """Provides JSON, schema, hallucination, and regression metrics."""

    @staticmethod
    def _flatten_dict(payload: dict[str, Any], prefix: str = "") -> dict[str, Any]:
        flattened: dict[str, Any] = {}
        for key, value in payload.items():
            full_key = f"{prefix}.{key}" if prefix else key
            if isinstance(value, dict):
                flattened.update(ResumeEvaluator._flatten_dict(value, full_key))
            else:
                flattened[full_key] = value
        return flattened

    @staticmethod
    def _collect_string_values(payload: Any) -> list[str]:
        values: list[str] = []
        if isinstance(payload, dict):
            for value in payload.values():
                values.extend(ResumeEvaluator._collect_string_values(value))
        elif isinstance(payload, list):
            for item in payload:
                values.extend(ResumeEvaluator._collect_string_values(item))
        elif isinstance(payload, str):
            stripped = payload.strip()
            if stripped:
                values.append(stripped)
        return values

    def json_syntax_validity_score(self, predictions: Sequence[str]) -> float:
        """Return ratio of predictions that are valid JSON documents."""
        if not predictions:
            return 0.0

        valid = 0
        for prediction in predictions:
            try:
                json.loads(prediction)
                valid += 1
            except (TypeError, json.JSONDecodeError):
                continue

        return valid / len(predictions)

    def schema_precision_recall(
        self,
        predictions: Sequence[dict[str, Any]],
        references: Sequence[dict[str, Any]],
    ) -> dict[str, float]:
        """Compute field-level precision and recall with exact-match values."""
        if len(predictions) != len(references):
            raise ValueError("Predictions and references must have the same length.")

        true_positive = 0
        false_positive = 0
        false_negative = 0

        for predicted, expected in zip(predictions, references):
            pred_flat = self._flatten_dict(predicted)
            ref_flat = self._flatten_dict(expected)

            all_keys = set(pred_flat) | set(ref_flat)
            for key in all_keys:
                in_pred = key in pred_flat
                in_ref = key in ref_flat
                pred_value = clean_text(str(pred_flat.get(key, "")))
                ref_value = clean_text(str(ref_flat.get(key, "")))

                if in_pred and in_ref and pred_value == ref_value:
                    true_positive += 1
                elif in_pred and (not in_ref or pred_value != ref_value):
                    false_positive += 1
                elif in_ref and (not in_pred or pred_value != ref_value):
                    false_negative += 1

        precision = true_positive / max(true_positive + false_positive, 1)
        recall = true_positive / max(true_positive + false_negative, 1)
        f1_score = 2 * precision * recall / max(precision + recall, 1e-12)

        return {
            "precision": precision,
            "recall": recall,
            "f1": f1_score,
        }

    def hallucination_detection(
        self,
        predictions: Sequence[dict[str, Any]],
        source_texts: Sequence[str],
        fuzzy_threshold: int | None = None,
    ) -> dict[str, float | int]:
        """Detect extracted values weakly supported by source text using fuzzy match."""
        if len(predictions) != len(source_texts):
            raise ValueError("Predictions and source_texts must have the same length.")

        threshold = fuzzy_threshold or settings.hallucination_fuzzy_threshold
        total_values = 0
        hallucinated_values = 0

        for prediction, source in zip(predictions, source_texts):
            normalized_source = clean_text(source).lower()
            values = self._collect_string_values(prediction)

            for value in values:
                candidate = clean_text(value).lower()
                if len(candidate) < 3:
                    continue

                total_values += 1
                score = fuzz.partial_ratio(candidate, normalized_source)
                if score < threshold:
                    hallucinated_values += 1

        hallucination_rate = hallucinated_values / max(total_values, 1)
        grounded_score = 1.0 - hallucination_rate

        return {
            "total_string_values": total_values,
            "hallucinated_values": hallucinated_values,
            "hallucination_rate": hallucination_rate,
            "grounded_score": grounded_score,
        }

    def compare_models(
        self,
        model_a_predictions: Sequence[dict[str, Any]],
        model_b_predictions: Sequence[dict[str, Any]],
        references: Sequence[dict[str, Any]],
        source_texts: Sequence[str],
    ) -> dict[str, Any]:
        """Compare two model variants on schema and hallucination metrics."""
        metrics_a = self.schema_precision_recall(model_a_predictions, references)
        metrics_b = self.schema_precision_recall(model_b_predictions, references)

        hallucination_a = self.hallucination_detection(model_a_predictions, source_texts)
        hallucination_b = self.hallucination_detection(model_b_predictions, source_texts)

        return {
            "model_a": {
                "schema": metrics_a,
                "hallucination": hallucination_a,
            },
            "model_b": {
                "schema": metrics_b,
                "hallucination": hallucination_b,
            },
            "delta": {
                "schema_f1": metrics_b["f1"] - metrics_a["f1"],
                "grounded_score": hallucination_b["grounded_score"] - hallucination_a["grounded_score"],
            },
        }

    def regression_test(
        self,
        baseline_predictions: Sequence[dict[str, Any]],
        current_predictions: Sequence[dict[str, Any]],
        references: Sequence[dict[str, Any]],
        source_texts: Sequence[str],
        tolerance: float = 0.01,
    ) -> dict[str, Any]:
        """Check whether the current model regressed beyond allowed tolerance."""
        comparison = self.compare_models(
            model_a_predictions=baseline_predictions,
            model_b_predictions=current_predictions,
            references=references,
            source_texts=source_texts,
        )

        schema_delta = comparison["delta"]["schema_f1"]
        grounded_delta = comparison["delta"]["grounded_score"]

        passed = schema_delta >= -tolerance and grounded_delta >= -tolerance
        return {
            "passed": passed,
            "tolerance": tolerance,
            "schema_f1_delta": schema_delta,
            "grounded_score_delta": grounded_delta,
            "details": comparison,
        }
