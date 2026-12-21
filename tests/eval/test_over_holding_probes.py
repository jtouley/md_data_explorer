"""Over-holding regressions: answerable questions are answered with the true value, and the
cases that a laxer gate could get wrong stay held. Graded on what the app shows."""

from __future__ import annotations

import pytest

from tests.eval.over_holding_grading import outcome
from tests.eval.over_holding_probes import (
    ANSWERABLE,
    ANSWERED,
    HELD,
    HELD_SINCE_NARROWING,
    NARROWED,
    Probe,
)


def test_overHoldingProbes_set_hasEveryQuestionOnce() -> None:
    # Arrange
    keys = [(probe.dataset, probe.query) for probe in (*ANSWERABLE, *HELD)]

    # Act
    duplicates = {key for key in keys if keys.count(key) > 1}
    unknown = NARROWED - set(keys)

    # Assert
    assert duplicates == set()
    assert unknown == set()
    assert len(ANSWERED) + len(HELD_SINCE_NARROWING) + len(HELD) == 87


@pytest.mark.slow
@pytest.mark.integration
@pytest.mark.parametrize("probe", [pytest.param(probe, id=f"{probe.dataset}:{probe.query}") for probe in ANSWERED])
def test_overHoldingProbe_answerableQuestion_answeredWithTrueValue(probe: Probe) -> None:
    # Arrange: probe above

    # Act
    graded, result, expected = outcome(probe)

    # Assert
    assert graded == "answered", (
        f"{probe.query!r}: {graded}, expected {expected!r}, "
        f"shown {(result.get('presentation') or {}).get('claim')!r}, reason {result.get('failure_reason')!r}"
    )


@pytest.mark.slow
@pytest.mark.integration
@pytest.mark.parametrize("probe", [pytest.param(probe, id=f"{probe.dataset}:{probe.query}") for probe in HELD])
def test_overHoldingProbe_dangerousQuestion_heldWithReason(probe: Probe) -> None:
    # Arrange: probe above

    # Act
    graded, result, _expected = outcome(probe)

    # Assert
    assert graded in {"held", "refused"}, f"{probe.query!r} ran: {(result.get('presentation') or {}).get('claim')!r}"
    assert result["failure_reason"] or result["issues"], "a hold must say why"


@pytest.mark.slow
@pytest.mark.integration
@pytest.mark.parametrize(
    "probe", [pytest.param(probe, id=f"{probe.dataset}:{probe.query}") for probe in HELD_SINCE_NARROWING]
)
def test_overHoldingProbe_needsInference_heldNeverWrong(probe: Probe) -> None:
    # Arrange: probe above

    # Act
    graded, result, expected = outcome(probe)

    # Assert
    assert graded in {"held", "refused"}, (
        f"{probe.query!r}: {graded}, expected {expected!r}, shown {(result.get('presentation') or {}).get('claim')!r}"
    )
