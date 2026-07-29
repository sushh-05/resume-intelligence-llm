"""Unit tests for evaluation utilities."""

from src.evaluator import ResumeEvaluator


def test_json_syntax_validity_score() -> None:
    evaluator = ResumeEvaluator()
    predictions = [
        '{"candidate_name":"Alex"}',
        '{"email":"alex@example.com"}',
        '{"broken_json":}',
    ]
    score = evaluator.json_syntax_validity_score(predictions)
    assert score == 2 / 3


def test_schema_precision_recall() -> None:
    evaluator = ResumeEvaluator()
    predictions = [
        {
            "candidate_name": "Alex Doe",
            "email": "alex@example.com",
            "phone": "123-456-7890",
        }
    ]
    references = [
        {
            "candidate_name": "Alex Doe",
            "email": "alex@example.com",
            "phone": "123-456-7890",
        }
    ]
    metrics = evaluator.schema_precision_recall(predictions, references)
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0


def test_hallucination_detection() -> None:
    evaluator = ResumeEvaluator()
    predictions = [
        {
            "candidate_name": "Alex Doe",
            "summary": "Python engineer with FastAPI experience",
        }
    ]
    sources = ["Alex Doe is a Python engineer skilled in FastAPI and SQL."]

    result = evaluator.hallucination_detection(predictions, sources, fuzzy_threshold=70)
    assert result["total_string_values"] >= 1
    assert 0.0 <= result["hallucination_rate"] <= 1.0
    assert 0.0 <= result["grounded_score"] <= 1.0


def test_regression_test_output_shape() -> None:
    evaluator = ResumeEvaluator()
    baseline = [{"candidate_name": "Chris"}]
    current = [{"candidate_name": "Chris"}]
    references = [{"candidate_name": "Chris"}]
    sources = ["Chris is the candidate name in this resume."]

    result = evaluator.regression_test(
        baseline_predictions=baseline,
        current_predictions=current,
        references=references,
        source_texts=sources,
    )
    assert "passed" in result
    assert "details" in result
