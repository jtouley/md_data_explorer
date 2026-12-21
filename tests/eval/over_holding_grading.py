"""Over-holding probes run through the display path, with the frames they need registered once.

Imported by test_over_holding_probes.py and test_presented_answers.py."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import polars as pl

from clinical_analytics.eval.catalog import repo_root
from clinical_analytics.eval.headless import ask, classify_presented, register_frame
from tests.eval.adversarial_probes import geo_frame, own_frame
from tests.eval.over_holding_probes import Probe, creatinine_frame


@lru_cache(maxsize=1)
def _frames() -> dict[str, pl.DataFrame]:
    frames = {
        "coh": pl.read_csv(repo_root() / "tests" / "fixtures" / "synthetic" / "cohort.csv"),
        "own": own_frame(),
        "creat": creatinine_frame(),
        "geo": geo_frame(),
    }
    for name, frame in frames.items():
        register_frame(f"overhold_{name}", frame)
    return frames


def _kind(probe: Probe) -> str:
    return "stat" if probe.stat else "by" if probe.group_by else "value"


def outcome(probe: Probe) -> tuple[str, dict[str, Any], Any]:
    """(graded outcome, result, expected) for one probe, through the display path."""
    frame = _frames()[probe.dataset]
    result = ask(f"overhold_{probe.dataset}", probe.query)
    if probe.truth is None:
        graded = "wrong" if result["success"] else ("held" if result["held"] else "refused")
        return graded, result, None
    expected = probe.truth(frame)
    return classify_presented(_kind(probe), probe.stat, probe.group_by, expected, result), result, expected
