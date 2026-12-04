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


def test_package_provenance_reads_git_direct_url(tmp_path, monkeypatch):
    """A non-editable git install has no .git; the commit comes from direct_url.json."""
    site = tmp_path / "site"
    (site / "provpkg_git").mkdir(parents=True)
    (site / "provpkg_git" / "__init__.py").write_text("X = 1\n")
    dist = site / "provpkg_git-1.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: provpkg-git\nVersion: 1.0\n")
    sha = "a" * 40
    (dist / "direct_url.json").write_text(
        json.dumps(
            {
                "url": "ssh://git@github.com/o/provpkg-git.git",
                "vcs_info": {"vcs": "git", "commit_id": sha, "requested_revision": sha},
            }
        )
    )
    monkeypatch.syspath_prepend(str(site))
    info, diff = package_provenance("provpkg_git")
    assert info["version"] == "1.0"
    assert info["git"] is None
    assert info["source"]["commit_id"] == sha
    assert info["source"]["vcs"] == "git"
    assert diff is None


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


def test_container_info_reads_image_build_file(tmp_path, monkeypatch):
    from ml_core.tracking.metadata import _container_info

    info_file = tmp_path / "IMAGE_INFO.json"
    info_file.write_text('{"ml_core_revision": "abc123", "backend": "cu130"}')
    sif = tmp_path / "img.sif"
    sif.write_bytes(b"x" * 10)
    monkeypatch.setenv("ML_IMAGE_INFO", str(info_file))
    monkeypatch.setenv("SINGULARITY_NAME", "img.sif")
    monkeypatch.setenv("SINGULARITY_CONTAINER", str(sif))
    info = _container_info()
    assert info["size_bytes"] == 10
    assert info["build"] == {"ml_core_revision": "abc123", "backend": "cu130"}


def test_locked_requirements_script_skips_torch():
    script = Path(__file__).resolve().parents[1] / "containers" / "locked_requirements.sh"
    root = script.parents[1]
    out = subprocess.run(
        ["bash", str(script), str(root), "--extra", "cu126", "--skip-torch"],
        capture_output=True,
        text=True,
    )
    if out.returncode != 0 and "uv" in out.stderr and "not found" in out.stderr:
        pytest.skip("uv not installed")
    assert out.returncode == 0, out.stderr
    names = [line.split("==")[0].lower() for line in out.stdout.splitlines()]
    assert "lightning" in names and "hydra-core" in names
    assert not any(n in ("torch", "triton") or n.startswith("cuda-") for n in names)
    # CUDA runtime wheels go (the image provides them); the NVML bindings stay.
    assert not any(n.startswith("nvidia-") and n != "nvidia-ml-py" for n in names)
    assert "nvidia-ml-py" in names
    assert all("==" in line for line in out.stdout.splitlines())
