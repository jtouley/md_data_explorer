"""Tests for scripts/check_jscpd_baseline.py (a fixed clone left in .jscpd-baseline.json fails)."""

import json
import subprocess
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from scripts import check_jscpd_baseline as jb


def _baseline(path: Path, fingerprints: dict[str, int]) -> Path:
    path.write_text(json.dumps({"version": 2, "fingerprints": fingerprints}))
    return path


@pytest.fixture
def fake_jscpd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Point the checker at a temp baseline and replace jscpd with one that writes the given tree fingerprints."""

    def _install(committed: dict[str, int], tree: dict[str, int], returncode: int = 0) -> None:
        monkeypatch.setattr(jb, "BASELINE", _baseline(tmp_path / ".jscpd-baseline.json", committed))

        def run(cmd: list[str], **_: object) -> subprocess.CompletedProcess[str]:
            assert "--update-baseline" in cmd
            _baseline(Path(cmd[cmd.index("--baseline") + 1]), tree)
            return subprocess.CompletedProcess(cmd, returncode, "jscpd out", "")

        monkeypatch.setattr(jb.subprocess, "run", run)

    return _install


@pytest.mark.parametrize(
    ("committed", "tree", "expected"),
    [
        ({"a": 1, "b": 2}, {"a": 1, "b": 2}, 0),
        ({"a": 1, "b": 2}, {"a": 1}, 1),
        ({"a": 1, "b": 2}, {"a": 1, "b": 1}, 1),
        ({"a": 1}, {"a": 1, "c": 1}, 0),
        ({}, {}, 0),
    ],
    ids=["unchanged", "clone_removed", "count_dropped", "new_clone_is_jscpds_job", "empty"],
)
def test_main_baselineAgainstTree_failsOnlyOnStaleEntries(
    fake_jscpd, committed: dict[str, int], tree: dict[str, int], expected: int
) -> None:
    # Arrange
    fake_jscpd(committed, tree)

    # Act
    code = jb.main()

    # Assert
    assert code == expected


def test_main_staleEntry_namesItAndTheFix(fake_jscpd, capsys) -> None:
    # Arrange
    fake_jscpd({"a": 1, "dead": 1}, {"a": 1})

    # Act
    jb.main()

    # Assert
    out = capsys.readouterr().out
    assert "  - dead" in out
    assert "make check-clones-update" in out


def test_main_jscpdFails_exitsWithItsOutput(fake_jscpd) -> None:
    # Arrange
    fake_jscpd({"a": 1}, {"a": 1}, returncode=2)

    # Act / Assert
    with pytest.raises(SystemExit, match="jscpd failed"):
        jb.main()


def test_fingerprints_malformedBaseline_exits(tmp_path: Path) -> None:
    # Arrange
    path = tmp_path / "b.json"
    path.write_text('{"fingerprints": ["a"]}')

    # Act / Assert
    with pytest.raises(SystemExit, match="fingerprint"):
        jb.fingerprints(path)


counts = st.dictionaries(st.sampled_from(["a", "b", "c"]), st.integers(min_value=1, max_value=3))


@given(known=counts, found=counts)
def test_stale_fingerprints_anyCounts_exactlyThoseOverTheTree(known: dict[str, int], found: dict[str, int]) -> None:
    # Act
    stale = jb.stale_fingerprints(known, found)

    # Assert
    assert set(stale) == {k for k in known if known[k] > found.get(k, 0)}
    assert stale == sorted(stale)
