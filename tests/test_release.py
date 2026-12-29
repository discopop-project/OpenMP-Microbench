# This file is part of the DiscoPoP software (http://www.discopop.tu-darmstadt.de)
#
# Copyright (c) 2020, Technische Universitaet Darmstadt, Germany
#
# This software may be modified and distributed under the terms of
# the 3-Clause BSD License.  See the LICENSE file in the package base
# directory for details.
import importlib.util
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("packaging")


@pytest.fixture
def release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    spec = importlib.util.spec_from_file_location("release", Path(__file__).parents[1] / "scripts" / "release.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "VERSION_FILE", tmp_path / "VERSION")
    monkeypatch.setattr("sys.argv", ["release.py", "plan"])
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    return module


@pytest.mark.parametrize(
    "version, published, expected",
    [
        ("0.1.0", [], "true"),
        ("0.2.0a1", ["0.1.0"], "true"),
        ("0.1.0", ["0.1.0"], "false"),
        ("0.1.0a01", ["0.1.0a1"], "false"),  # another spelling of the same version
    ],
)
def test_a_new_version_is_published(
    release: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str, published: list[str], expected: str
) -> None:
    (tmp_path / "VERSION").write_text(version + "\n")
    monkeypatch.setattr(release, "published_versions", lambda: published)

    release.main()

    assert (tmp_path / "output").read_text() == f"version={version}\npublish={expected}\n"


def test_an_invalid_version_fails(release: Any, tmp_path: Path) -> None:
    (tmp_path / "VERSION").write_text("one\n")

    with pytest.raises(SystemExit, match="no valid version"):
        release.main()
