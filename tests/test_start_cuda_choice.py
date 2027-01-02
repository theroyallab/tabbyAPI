"""The start script's CUDA backend selection and pyproject.toml CUDA wheel coverage.

ExLlamaV3 v1.8.0+ NVRTC wheels are CUDA-version independent (+cuda.torchX.Y.Z),
while PyTorch still ships separate cu128 (cu12) and cu130 (cu13) wheels.
"""

import tomllib

import pytest
from packaging.requirements import Requirement

import start


def detect_nvidia(monkeypatch, version):
    monkeypatch.setattr(start.sys, "version_info", version)
    monkeypatch.setattr(start, "start_options", {})
    monkeypatch.setattr(start, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr("builtins.input", lambda *a: pytest.fail("prompted"))


@pytest.mark.parametrize("version", [(3, 10, 0), (3, 13, 5), (3, 14, 0)])
def test_detected_nvidia_gpu_defaults_to_cu12_across_supported_pythons(monkeypatch, version):
    detect_nvidia(monkeypatch, version)
    assert start.get_install_features() == "cu12"
    assert start.start_options["gpu_lib"] == "cu12"


def test_explicit_cu13_on_python_below_312_warns(monkeypatch, capsys):
    detect_nvidia(monkeypatch, (3, 11, 0))
    assert start.get_install_features("cu13") == "cu13"
    assert "--gpu-lib cu12" in capsys.readouterr().out


def test_no_warning_for_cu12_or_cu13_where_they_have_wheels(monkeypatch, capsys):
    detect_nvidia(monkeypatch, (3, 14, 0))
    start.get_install_features("cu12")
    start.get_install_features("cu13")
    assert "WARN" not in capsys.readouterr().out


def python_versions(group, package, platform_system="Linux"):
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
                "platform_system": platform_system,
                "platform_machine": "x86_64" if platform_system == "Linux" else "AMD64",
            }
        )
    }


def test_cuda_extras_cover_expected_pythons_with_nvrtc_exllamav3_wheels():
    with open("pyproject.toml", "rb") as f:
        extras = tomllib.load(f)["project"]["optional-dependencies"]

    for plat in ("Linux", "Windows"):
        assert {"3.10", "3.11", "3.12", "3.13", "3.14"} <= python_versions("cu12", "torch", plat)
        assert {"3.10", "3.11", "3.12", "3.13", "3.14"} <= python_versions(
            "cu12", "exllamav3", plat
        )
        assert {"3.12", "3.13", "3.14"} <= python_versions("cu13", "torch", plat)
        assert {"3.12", "3.13", "3.14"} <= python_versions("cu13", "exllamav3", plat)

    for group, expected_torch in (("cu12", "torch2.9.0"), ("cu13", "torch2.11.0")):
        wheels = [Requirement(r) for r in extras[group] if Requirement(r).name == "exllamav3"]
        for wheel in wheels:
            assert f"exllamav3-1.8.0%2Bcuda.{expected_torch}-" in wheel.url
            assert "+cu12" not in wheel.url and "+cu13" not in wheel.url
