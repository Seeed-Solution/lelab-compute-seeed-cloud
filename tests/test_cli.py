from __future__ import annotations

import os


def _old_env_name(suffix: str) -> str:
    return "_".join(("SEEED", "GPU", suffix))


def test_run_doctor_reports_missing_required_env(monkeypatch, capsys) -> None:
    from lelab_compute_seeed_cloud.cli import run_doctor

    monkeypatch.delenv("SEEED_CLOUD_API_URL", raising=False)
    monkeypatch.delenv("SEEED_CLOUD_TOKEN", raising=False)
    monkeypatch.delenv("SEEED_CLOUD_FLAVORS", raising=False)
    monkeypatch.delenv("LELAB_COMPUTE_PROVIDER_MODULES", raising=False)

    exit_code = run_doctor(check_api=False)

    out = capsys.readouterr().out
    assert exit_code == 1
    assert "SEEED_CLOUD_API_URL" in out
    assert "SEEED_CLOUD_TOKEN" in out
    assert "LELAB_COMPUTE_PROVIDER_MODULES" in out


def test_run_doctor_accepts_configured_environment(monkeypatch, capsys) -> None:
    from lelab_compute_seeed_cloud.cli import run_doctor

    monkeypatch.setenv("SEEED_CLOUD_API_URL", "https://gpu.example.com/api")
    monkeypatch.setenv("SEEED_CLOUD_TOKEN", "token-123")
    monkeypatch.delenv("LELAB_COMPUTE_PROVIDER_MODULES", raising=False)

    exit_code = run_doctor(check_api=False)

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "Seeed Cloud Platform provider is configured" in out


def test_run_doctor_ignores_legacy_gpu_environment(monkeypatch, capsys) -> None:
    from lelab_compute_seeed_cloud.cli import run_doctor

    monkeypatch.delenv("SEEED_CLOUD_API_URL", raising=False)
    monkeypatch.delenv("SEEED_CLOUD_TOKEN", raising=False)
    monkeypatch.delenv("SEEED_CLOUD_FLAVORS", raising=False)
    monkeypatch.setenv(_old_env_name("API_URL"), "https://gpu.example.com/api")
    monkeypatch.setenv(_old_env_name("TOKEN"), "token-123")
    monkeypatch.setenv(_old_env_name("FLAVORS"), "RTX 4090")
    monkeypatch.delenv("LELAB_COMPUTE_PROVIDER_MODULES", raising=False)

    exit_code = run_doctor(check_api=False)

    out = capsys.readouterr().out
    assert exit_code == 1
    assert "[MISSING] SEEED_CLOUD_API_URL" in out
    assert "[MISSING] SEEED_CLOUD_TOKEN" in out
    assert "Seeed Cloud Platform provider is configured" not in out


def test_ensure_provider_module_env_sets_default(monkeypatch) -> None:
    from lelab_compute_seeed_cloud.cli import ensure_provider_module_env

    monkeypatch.delenv("LELAB_COMPUTE_PROVIDER_MODULES", raising=False)

    ensure_provider_module_env()

    assert os.environ["LELAB_COMPUTE_PROVIDER_MODULES"] == "lelab_compute_seeed_cloud.provider:create_provider"


def test_ensure_provider_module_env_appends_without_overwriting(monkeypatch) -> None:
    from lelab_compute_seeed_cloud.cli import ensure_provider_module_env

    monkeypatch.setenv("LELAB_COMPUTE_PROVIDER_MODULES", "custom.module:create_provider")

    ensure_provider_module_env()

    assert os.environ["LELAB_COMPUTE_PROVIDER_MODULES"] == (
        "custom.module:create_provider,lelab_compute_seeed_cloud.provider:create_provider"
    )
