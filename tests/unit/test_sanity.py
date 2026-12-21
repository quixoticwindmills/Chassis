"""Unit tests for the 1-second output-sanity gate (JSON, factual QA, n-gram repetition loop)."""

from __future__ import annotations

from chassis.bench.sanity import detect_ngram_repetition_loop, evaluate_sanity_outputs


def test_sanity_gate_passes_valid_outputs() -> None:
    res = evaluate_sanity_outputs(
        json_output='{"status": "ok", "sum": 12}',
        factual_output="Paris",
        sample_output="PCIe BAR1 enables direct memory mapping between peer devices cleanly.",
    )
    assert res.passed is True
    assert res.json_ok is True
    assert res.factual_ok is True
    assert res.repetition_ok is True


def test_sanity_gate_flags_broken_json_wrong_fact_and_repetition_loops() -> None:
    bad_json = evaluate_sanity_outputs(json_output="not json at all", factual_output="Paris")
    assert bad_json.passed is False
    assert bad_json.json_ok is False

    bad_fact = evaluate_sanity_outputs(
        json_output='{"status": "ok", "sum": 12}',
        factual_output="Lyon",
    )
    assert bad_fact.passed is False
    assert bad_fact.factual_ok is False

    loop_text = "the quick brown fox " * 8
    has_loop, gram = detect_ngram_repetition_loop(loop_text)
    assert has_loop is True
    assert gram == "the quick brown fox"

    bad_loop = evaluate_sanity_outputs(
        json_output='{"status": "ok", "sum": 12}',
        factual_output="Paris",
        sample_output=loop_text,
    )
    assert bad_loop.passed is False
    assert bad_loop.repetition_ok is False
