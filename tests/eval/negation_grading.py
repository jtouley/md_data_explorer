"""How a negation probe is graded on what the app shows (test_negation_probes.py, test_presented_answers.py)."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import polars as pl

from clinical_analytics.eval.catalog import repo_root
from clinical_analytics.eval.headless import ask, classify_presented_generic, register_frame
from tests.eval.adversarial_probes import own_frame
from tests.eval.negation_probes import ScopeProbe, codes_frame, review_frame


@lru_cache(maxsize=1)
def _frames() -> dict[str, pl.DataFrame]:
    frames = {
        "coh": pl.read_csv(repo_root() / "tests" / "fixtures" / "synthetic" / "cohort.csv"),
        "own": own_frame(),
        "codes": codes_frame(),
        "rev": review_frame(),
    }
    for name, frame in frames.items():
        register_frame(f"negscope_{name}", frame)
    return frames


def grade(probe: ScopeProbe, result: dict[str, Any], frame: pl.DataFrame) -> tuple[str, Any]:
    """(outcome, expected value) of one probe's result: answered, hidden, held, refused or wrong."""
    if not result["success"]:
        return ("held" if result["held"] else "refused"), None
    if probe.limits is None or probe.truth is None:
        return "wrong", None
    if tuple(result["limits"]) != probe.limits:
        return "wrong", probe.limits
    expected = probe.truth(frame)
    return classify_presented_generic(expected, result), expected


def outcome(probe: ScopeProbe) -> tuple[str, dict[str, Any], Any]:
    """(graded outcome, result, expected) for one probe, through the display path."""
    frame = _frames()[probe.dataset]
    result = ask(f"negscope_{probe.dataset}", probe.query)
    graded, expected = grade(probe, result, frame)
    return graded, result, expected
