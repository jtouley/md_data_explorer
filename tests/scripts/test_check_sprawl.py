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
        ("from tests.helpers import test_frame", set()),
        ("from clinical_analytics.api.health import test_connection", set()),
        ("from tests.test_missing import x", set()),
    ],
    ids=[
        "from_module",
        "from_package",
        "plain_import",
        "sys_path_import",
        "helper_module",
        "test_prefixed_helper",
        "test_named_helper_function",
        "test_named_src_function",
        "no_such_test_module",
    ],
)
def test_check_test_imports_importForms_findsOnlyTestModules(repo: Path, line: str, expected: set[str]) -> None:
    # Arrange: only names that resolve to a real tests/**/test_*.py file count
    for rel in ("tests/test_b.py", "tests/test_b_helpers.py", "tests/helpers.py"):
        _write(repo, rel, "x = 1\n")
    _write(repo, "tests/test_a.py", f"{line}\n")

    # Act
    found = sprawl.check_test_imports(repo / "tests")

    # Assert
    assert found == expected


def test_check_test_imports_helperModuleImportingTests_counted(repo: Path) -> None:
    # Arrange: a helper module that imports a test module couples them just as a test module would
    _write(repo, "tests/test_b.py", "x = 1\n")
    _write(repo, "tests/helpers.py", "from tests.test_b import x\n")

    # Act / Assert
    assert sprawl.check_test_imports(repo / "tests") == {"tests/helpers.py -> test_b"}


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("from . import test_b", {"tests/pkg/test_a.py -> test_b"}),
        ("from .test_b import x", {"tests/pkg/test_a.py -> test_b"}),
        ("from ..test_c import x", {"tests/pkg/test_a.py -> test_c"}),
        ("from .helpers import test_frame", set()),
        ("import importlib\nimportlib.import_module('tests.pkg.test_b')", {"tests/pkg/test_a.py -> test_b"}),
        ("from importlib import import_module\nimport_module('tests.test_c')", {"tests/pkg/test_a.py -> test_c"}),
        ("import importlib\nimportlib.import_module('tests.pkg.helpers')", set()),
        ("import importlib\nimportlib.import_module(name)", set()),
    ],
    ids=[
        "relative_package",
        "relative_module",
        "relative_parent",
        "relative_helper_function",
        "importlib_module",
        "import_module_bare",
        "importlib_helper",
        "importlib_dynamic_name",
    ],
)
def test_check_test_imports_relativeAndImportlib_resolveToTestModules(
    repo: Path, line: str, expected: set[str]
) -> None:
    # Arrange
    for rel in ("tests/pkg/test_b.py", "tests/test_c.py", "tests/pkg/helpers.py"):
        _write(repo, rel, "x = 1\n")
    _write(repo, "tests/pkg/test_a.py", f"{line}\n")

    # Act
    found = sprawl.check_test_imports(repo / "tests")

    # Assert
    assert found == expected


@pytest.mark.parametrize(
    ("importer", "expected"),
    [
        ("tests/smoke_test_app.py", {"tests/smoke_test_app.py -> test_app"}),
        ("tests/sub/test_app.py", {"tests/sub/test_app.py -> test_app"}),
        ("tests/test_app.py", set()),
    ],
    ids=["name_ends_like_target", "same_name_other_dir", "only_itself"],
)
def test_check_test_imports_nameMatchesOwnModule_onlyItselfIgnored(
    repo: Path, importer: str, expected: set[str]
) -> None:
    # Arrange: `import test_app` names tests/test_app.py; only that file importing itself is not a finding
    _write(repo, "tests/test_app.py", "x = 1\n")
    _write(repo, importer, "import test_app\n")

    # Act
    found = sprawl.check_test_imports(repo / "tests")

    # Assert
    assert found == expected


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
    _write(repo, "tests/test_b.py", "x = 1\n")
    _write(repo, "tests/test_a.py", "x = 1\n")
    assert _main(monkeypatch, "--accept-new") == 0
    _write(repo, "tests/test_a.py", "from tests.test_b import x\n")

    # Act
    code = _main(monkeypatch)

    # Assert
    assert code == 1
    assert "+ tests/test_a.py -> test_b" in capsys.readouterr().out


def test_main_fixedFindingStillInBaseline_failsUntilUpdated(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    _write(repo, "tests/test_b.py", "x = 1\n")
    _write(repo, "tests/test_a.py", "from tests.test_b import x\n")
    assert _main(monkeypatch, "--accept-new") == 0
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
    for name in ("test_b", "test_c", "test_d"):
        (root / "tests" / f"{name}.py").write_text("x = 1\n")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sprawl, "ROOT", root)
        mp.chdir(root)
        test_file.write_text("".join(f"from tests.{m} import x\n" for m in sorted(before)) or "x = 1\n")
        _main(mp, "--accept-new")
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


def test_main_updateWithNewFinding_doesNotAddIt(repo: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    # Arrange
    _write(repo, "tests/test_b.py", "x = 1\n")
    _write(repo, "tests/test_a.py", "from tests.test_b import x\n")

    # Act
    _main(monkeypatch, "--update")
    out = capsys.readouterr().out
    code = _main(monkeypatch)

    # Assert: --update only ever drops keys, so the new finding still fails
    assert json.loads((repo / ".sprawl-baseline.json").read_text())["test-imports"] == []
    assert "NOT added" in out
    assert code == 1


def test_main_acceptNew_addsKeyLoudly(repo: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    # Arrange
    _write(repo, "tests/test_b.py", "x = 1\n")
    _write(repo, "tests/test_a.py", "from tests.test_b import x\n")

    # Act
    _main(monkeypatch, "--accept-new")
    out = capsys.readouterr().out
    code = _main(monkeypatch)

    # Assert
    baseline = json.loads((repo / ".sprawl-baseline.json").read_text())
    assert baseline["test-imports"] == ["tests/test_a.py -> test_b"]
    assert "+ tests/test_a.py -> test_b   <-- NEW DEBT ACCEPTED" in out
    assert code == 0


def test_main_settingsChanged_failsUntilAcceptNew(repo: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    # Arrange: record the digest, then loosen a setting
    assert _main(monkeypatch, "--accept-new") == 0
    assert sprawl.SETTINGS_KEY in json.loads((repo / ".sprawl-baseline.json").read_text())
    (repo / "pyproject.toml").write_text('[tool.check_sprawl]\nchecks = ["fixture-dupes"]\n')

    # Act
    changed = _main(monkeypatch)
    _main(monkeypatch, "--update")
    after_update = _main(monkeypatch)
    _main(monkeypatch, "--accept-new")
    after_accept = _main(monkeypatch)

    # Assert: --update does not record a new digest; only --accept-new does
    assert changed == 1
    assert after_update == 1
    assert after_accept == 0
    assert "settings" in capsys.readouterr().out


def test_main_digestMissing_failsUntilAcceptNew(repo: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    # Arrange: a baseline without the digest, as if someone deleted it to loosen a setting unnoticed
    assert _main(monkeypatch, "--accept-new") == 0
    path = repo / ".sprawl-baseline.json"
    baseline = json.loads(path.read_text())
    del baseline[sprawl.SETTINGS_KEY]
    path.write_text(json.dumps(baseline))

    # Act
    missing = _main(monkeypatch)
    _main(monkeypatch, "--update")
    after_update = _main(monkeypatch)
    _main(monkeypatch, "--accept-new")
    after_accept = _main(monkeypatch)

    # Assert: --update never records a digest; only --accept-new does
    assert missing == 1
    assert after_update == 1
    assert after_accept == 0
    assert "is missing from" in capsys.readouterr().out


@pytest.mark.parametrize("config", [".jscpd.json", "[tool.vulture]"], ids=["jscpd", "vulture"])
def test_settings_digest_otherConfigChanged_differs(repo: Path, config: str) -> None:
    # Arrange
    before = sprawl.settings_digest()

    # Act
    if config == ".jscpd.json":
        (repo / ".jscpd.json").write_text('{"threshold": 50}\n')
    else:
        (repo / "pyproject.toml").write_text(
            (repo / "pyproject.toml").read_text() + "\n[tool.vulture]\nmin_confidence = 100\n"
        )

    # Assert
    assert sprawl.settings_digest() != before


def test_main_unknownCheckName_exitsWithMessage(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange: a typo must not silently switch a check off
    (repo / "pyproject.toml").write_text('[tool.check_sprawl]\nchecks = ["test-imports", "dead-cod"]\n')

    # Act / Assert
    with pytest.raises(SystemExit, match="unknown name"):
        _main(monkeypatch)


def test_check_dead_fixtures_collectionError_fails(repo: Path) -> None:
    # Arrange: the fixture is used, but its only user cannot import; pytest-deadfixtures still exits 0 or 11
    _write(repo, "tests/conftest.py", FIXTURE.format(name="used"))
    _write(repo, "tests/test_a.py", "import no_such_module_xyz\n\n\ndef test_a(used):\n    assert used\n")

    # Act / Assert
    with pytest.raises(SystemExit, match="dead-fixtures failed"):
        sprawl.check_dead_fixtures(repo / "tests")


def test_check_dead_fixtures_cleanTree_listsOnlyUnusedFixtures(repo: Path) -> None:
    # Arrange
    _write(repo, "tests/conftest.py", FIXTURE.format(name="used") + FIXTURE.format(name="unused"))
    _write(repo, "tests/test_a.py", "def test_a(used):\n    assert used\n")

    # Act
    found = sprawl.check_dead_fixtures(repo / "tests")

    # Assert
    assert found == {"tests/conftest.py::unused"}


def test_check_dead_code_repeatedUnreachable_keysNumbered(repo: Path) -> None:
    # Arrange: two identical findings in one file must be two baseline keys, not one
    body = "def f():\n    return 1\n    print(1)\n\n\ndef g():\n    return 2\n    print(2)\n"
    _write(repo, "src/m.py", f"{body}\n\nf()\ng()\n")
    (repo / "pyproject.toml").write_text(
        '[tool.check_sprawl]\ndead_code_kinds = ["unreachable code"]\n\n[tool.vulture]\npaths = ["src"]\n'
    )

    # Act
    found = sprawl.check_dead_code(repo / "tests")

    # Assert
    assert found == {"src/m.py: unreachable code after 'return'", "src/m.py: unreachable code after 'return' #2"}


@given(keys=st.lists(st.sampled_from(["a", "b"]), max_size=6))
def test_numbered_anyKeys_oneDistinctKeyPerOccurrence(keys: list[str]) -> None:
    # Act
    out = sprawl.numbered(keys)

    # Assert
    assert len(out) == len(keys)
    assert {k.split(" #")[0] for k in out} == set(keys)
