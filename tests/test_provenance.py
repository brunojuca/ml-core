"""Run provenance: packages, environment list and deterministic flag."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from ml_core.tracking.metadata import (
    collect_run_metadata,
    installed_distributions,
    package_provenance,
    write_run_metadata,
)
from ml_core.train import _deterministic_flag


def _make_pkg(root: Path, name: str, dirty: bool) -> Path:
    pkg = root / name
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("X = 1\n")
    run = lambda *a: subprocess.run(["git", *a], cwd=root, check=True, capture_output=True)  # noqa: E731
    run("init", "-q")
    run("-c", "user.email=t@t", "-c", "user.name=t", "add", ".")
    run("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "init")
    if dirty:
        (pkg / "__init__.py").write_text("X = 2\n")
    return pkg


def test_package_provenance_records_git_state(tmp_path, monkeypatch):
    _make_pkg(tmp_path / "repo", "provpkg_demo", dirty=True)
    monkeypatch.syspath_prepend(str(tmp_path / "repo"))
    info, diff = package_provenance("provpkg_demo")
    assert info["location"].endswith("provpkg_demo")
    assert info["git"]["dirty"] is True
    assert len(info["git"]["commit"]) == 40
    assert diff is not None and "X = 2" in diff


def test_package_provenance_unknown_package():
    info, diff = package_provenance("surely_not_installed_pkg_xyz")
    assert info["error"] == "not importable"
    assert diff is None


def test_collect_and_write_metadata(tmp_path, monkeypatch):
    _make_pkg(tmp_path / "repo", "provpkg_meta", dirty=True)
    monkeypatch.syspath_prepend(str(tmp_path / "repo"))
    cfg = OmegaConf.create({"provenance_packages": ["provpkg_meta", "torch"]})
    meta, _ = collect_run_metadata(cfg)
    assert set(meta["packages"]) == {"provpkg_meta", "torch"}
    assert meta["packages"]["torch"]["version"]

    class _Paths:
        def metadata(self, fold=None):
            return tmp_path / "out" / "run_metadata.json"

        def git_diff(self, fold=None):
            return tmp_path / "out" / "git_diff.patch"

    (tmp_path / "out").mkdir()
    write_run_metadata(_Paths(), meta, None)
    saved = json.loads((tmp_path / "out" / "run_metadata.json").read_text())
    assert "_package_diffs" not in saved and "_distributions" not in saved
    assert (tmp_path / "out" / "git_diff_provpkg_meta.patch").is_file()
    env = (tmp_path / "out" / "environment.txt").read_text().splitlines()
    assert env == installed_distributions()
    assert any(line.startswith("torch==") for line in env)


@pytest.mark.parametrize(
    "value, expected",
    [(True, True), (False, False), ("warn", "warn"), ("WARN", "warn"), ("true", True)],
)
def test_deterministic_flag(value, expected):
    assert _deterministic_flag(value) == expected


def test_deterministic_flag_rejects_unknown():
    with pytest.raises(ValueError):
        _deterministic_flag("sometimes")
