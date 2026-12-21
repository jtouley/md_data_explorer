"""Tests for scripts/check_sprawl.py (the test and code sprawl ratchet)."""

import json
import sys
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from scripts import check_sprawl as sprawl

FIXTURE = "import pytest\n\n\n@pytest.fixture\ndef {name}():\n    return 1\n"


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty project with a tests/ tree; check_sprawl resolves paths against it."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "pyproject.toml").write_text('[tool.check_sprawl]\nchecks = ["test-imports", "fixture-dupes"]\n')
    monkeypatch.setattr(sprawl, "ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _write(repo: Path, rel: str, text: str) -> None:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _main(monkeypatch: pytest.MonkeyPatch, *args: str) -> int:
    monkeypatch.setattr(sys, "argv", ["check_sprawl.py", *args])
    return sprawl.main()


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("from tests.test_b import helper", {"tests/test_a.py -> test_b"}),
        ("from tests import test_b", {"tests/test_a.py -> test_b"}),
        ("import tests.test_b", {"tests/test_a.py -> test_b"}),
        ("from test_b import helper", {"tests/test_a.py -> test_b"}),
        ("from tests.helpers import helper", set()),
        ("from tests.test_b_helpers import x", {"tests/test_a.py -> test_b_helpers"}),
    ],
    ids=["from_module", "from_package", "plain_import", "sys_path_import", "helper_module", "test_prefixed_helper"],
)
def test_check_test_imports_importForms_findsOnlyTestModules(repo: Path, line: str, expected: set[str]) -> None:
    # Arrange
    _write(repo, "tests/test_a.py", f"{line}\n")

    # Act
    found = sprawl.check_test_imports(repo / "tests")

    # Assert
    assert found == expected


def test_check_test_imports_helperModuleImportingTests_notCounted(repo: Path) -> None:
    # Arrange: only test_*.py importers count; a helper module may import a test module's data
    _write(repo, "tests/helpers.py", "from tests.test_b import x\n")

    # Act / Assert
    assert sprawl.check_test_imports(repo / "tests") == set()


def test_check_fixture_dupes_sameNameInTwoFiles_listsBothDefinitions(repo: Path) -> None:
    # Arrange
    _write(repo, "tests/conftest.py", FIXTURE.format(name="layer"))
    _write(repo, "tests/core/test_x.py", FIXTURE.format(name="layer"))
    _write(repo, "tests/core/test_y.py", FIXTURE.format(name="other"))

    # Act
    found = sprawl.check_fixture_dupes(repo / "tests")

    # Assert
    assert found == {"layer @ tests/conftest.py", "layer @ tests/core/test_x.py"}


def test_check_fixture_dupes_calledDecoratorAndOneFile_notADuplicate(repo: Path) -> None:
    # Arrange: two definitions in one file (e.g. per class) are not a cross-file copy
    _write(
        repo,
        "tests/test_x.py",
        "import pytest\n\n\nclass A:\n    @pytest.fixture(scope='module')\n    def layer(self):\n        return 1\n\n\n"
        "class B:\n    @pytest.fixture\n    def layer(self):\n        return 2\n",
    )

    # Act / Assert
    assert sprawl.check_fixture_dupes(repo / "tests") == set()


def test_main_newFinding_failsAndNamesIt(repo: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    # Arrange
    _write(repo, "tests/test_a.py", "x = 1\n")
    assert _main(monkeypatch, "--update") == 0
    _write(repo, "tests/test_a.py", "from tests.test_b import x\n")

    # Act
    code = _main(monkeypatch)

    # Assert
    assert code == 1
    assert "+ tests/test_a.py -> test_b" in capsys.readouterr().out


def test_main_fixedFindingStillInBaseline_failsUntilUpdated(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    _write(repo, "tests/test_a.py", "from tests.test_b import x\n")
    assert _main(monkeypatch, "--update") == 0
    _write(repo, "tests/test_a.py", "x = 1\n")

    # Act
    stale = _main(monkeypatch)
    _main(monkeypatch, "--update")
    after_update = _main(monkeypatch)

    # Assert
    assert stale == 1
    assert after_update == 0
    assert json.loads((repo / ".sprawl-baseline.json").read_text())["test-imports"] == []


def test_main_onlyUnknownCheck_exitsWithMessage(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Act / Assert
    with pytest.raises(SystemExit, match="unknown or disabled"):
        _main(monkeypatch, "--only", "dead-code")


@given(
    before=st.sets(st.sampled_from(["test_b", "test_c", "test_d"])),
    after=st.sets(st.sampled_from(["test_b", "test_c", "test_d"])),
)
def test_main_anyChange_passesOnlyWhenTreeMatchesBaseline(
    tmp_path_factory: pytest.TempPathFactory, before: set[str], after: set[str]
) -> None:
    # Arrange
    root = tmp_path_factory.mktemp("repo")
    (root / "tests").mkdir()
    (root / "pyproject.toml").write_text('[tool.check_sprawl]\nchecks = ["test-imports"]\n')
    test_file = root / "tests" / "test_a.py"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sprawl, "ROOT", root)
        mp.chdir(root)
        test_file.write_text("".join(f"from tests.{m} import x\n" for m in sorted(before)) or "x = 1\n")
        _main(mp, "--update")
        test_file.write_text("".join(f"from tests.{m} import x\n" for m in sorted(after)) or "x = 1\n")

        # Act
        code = _main(mp)

    # Assert: the ratchet holds exactly the current findings, no more and no fewer
    assert (code == 0) == (before == after)


@pytest.mark.parametrize(
    ("kinds", "expected"),
    [
        ([], {"src/m.py: unused function 'unused_helper'", "src/m.py: unused variable 'UNUSED_FIELD'"}),
        (["unused function"], {"src/m.py: unused function 'unused_helper'"}),
    ],
    ids=["all_kinds", "functions_only"],
)
def test_check_dead_code_kindsSetting_countsOnlyThoseKinds(repo: Path, kinds: list[str], expected: set[str]) -> None:
    # Arrange
    _write(repo, "src/m.py", "UNUSED_FIELD = 1\n\n\ndef unused_helper():\n    return 2\n")
    (repo / "pyproject.toml").write_text(
        f"[tool.check_sprawl]\ndead_code_kinds = {json.dumps(kinds)}\n\n"
        '[tool.vulture]\npaths = ["src"]\nmin_confidence = 60\n'
    )

    # Act
    found = sprawl.check_dead_code(repo / "tests")

    # Assert
    assert found == expected
