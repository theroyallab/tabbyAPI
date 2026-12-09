"""The start script's CUDA backend for NVIDIA GPUs: CUDA 12, except on Python
3.14, which has no CUDA 12 wheels of torch and exllamav3."""

import tomllib

import pytest
from packaging.requirements import Requirement

import start


def detect_nvidia(monkeypatch, version):
    monkeypatch.setattr(start.sys, "version_info", version)
    monkeypatch.setattr(start, "start_options", {})
    monkeypatch.setattr(start, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr("builtins.input", lambda *a: pytest.fail("prompted"))


@pytest.mark.parametrize(
    "version, lib", [((3, 10, 0), "cu12"), ((3, 13, 5), "cu12"), ((3, 14, 0), "cu13")]
)
def test_detected_nvidia_gpu_gets_a_backend_with_wheels(monkeypatch, version, lib):
    detect_nvidia(monkeypatch, version)
    assert start.get_install_features() == lib
    assert start.start_options["gpu_lib"] == lib


def test_explicit_cu12_on_python_314_is_kept_with_a_warning(monkeypatch, capsys):
    detect_nvidia(monkeypatch, (3, 14, 0))
    assert start.get_install_features("cu12") == "cu12"
    assert "--gpu-lib cu13" in capsys.readouterr().out


def test_no_warning_for_cu12_where_it_has_wheels(monkeypatch, capsys):
    detect_nvidia(monkeypatch, (3, 13, 0))
    start.get_install_features("cu12")
    assert "WARN" not in capsys.readouterr().out


def python_versions(group, package):
    with open("pyproject.toml", "rb") as f:
        reqs = [Requirement(r) for r in tomllib.load(f)["project"]["optional-dependencies"][group]]
    return {
        f"3.{minor}"
        for r in reqs
        if r.name == package
        for minor in range(10, 16)
        if r.marker.evaluate(
            {
                "python_version": f"3.{minor}",
                "platform_system": "Linux",
                "platform_machine": "x86_64",
            }
        )
    }


def test_the_cutoff_matches_the_wheels_in_pyproject():
    # If CUDA 12 wheels for a newer Python appear, CU12_MAX_PYTHON should move with them
    newest_cu12 = max(python_versions("cu12", "exllamav3"), key=lambda v: int(v.split(".")[1]))
    assert newest_cu12 == "%d.%d" % start.CU12_MAX_PYTHON
    assert {"3.12", "3.13", "3.14"} <= python_versions("cu13", "exllamav3")
    assert {"3.12", "3.13", "3.14"} <= python_versions("cu13", "torch")
