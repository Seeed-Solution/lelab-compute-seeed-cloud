from __future__ import annotations

import os
import sys

PROVIDER_SPEC = "lelab_compute_seeed_cloud.provider:create_provider"
ENV_PROVIDER_MODULES = "LELAB_COMPUTE_PROVIDER_MODULES"


def ensure_provider_module_env() -> None:
    current = os.environ.get(ENV_PROVIDER_MODULES, "").strip()
    if not current:
        os.environ[ENV_PROVIDER_MODULES] = PROVIDER_SPEC
        return
    specs = [part.strip() for part in current.split(",") if part.strip()]
    if PROVIDER_SPEC not in specs:
        specs.append(PROVIDER_SPEC)
    os.environ[ENV_PROVIDER_MODULES] = ",".join(specs)


def run_doctor(*, check_api: bool = False) -> int:
    ensure_provider_module_env()
    failures = 0

    def emit(ok: bool, label: str, detail: str = "") -> None:
        nonlocal failures
        if not ok:
            failures += 1
        status = "OK" if ok else "MISSING"
        suffix = f" - {detail}" if detail else ""
        print(f"[{status}] {label}{suffix}")

    api_url = os.environ.get("SEEED_CLOUD_API_URL", "").strip()
    token = os.environ.get("SEEED_CLOUD_TOKEN", "").strip()
    providers = os.environ.get(ENV_PROVIDER_MODULES, "").strip()

    emit(bool(api_url), "SEEED_CLOUD_API_URL", api_url or "set the Seeed Cloud API base URL")
    emit(bool(token), "SEEED_CLOUD_TOKEN", "configured" if token else "set a Seeed Cloud bearer token")
    emit(PROVIDER_SPEC in providers, ENV_PROVIDER_MODULES, providers or "provider fallback was not installed")

    if api_url and token and PROVIDER_SPEC in providers:
        print("Seeed Cloud Platform provider is configured.")

    if check_api and api_url and token:
        from .client import SeeedCloudClient

        try:
            SeeedCloudClient(api_url, token).health()
            emit(True, "Seeed Cloud API health")
        except Exception as exc:
            emit(False, "Seeed Cloud API health", str(exc))

    return 0 if failures == 0 else 1


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "doctor":
        check_api = "--api" in sys.argv[2:]
        raise SystemExit(run_doctor(check_api=check_api))

    ensure_provider_module_env()
    try:
        from lelab.scripts.lelab import main as lelab_main
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "LeLab is not installed in this Python environment. "
            "Install LeLab first, then run lelab-seeed again."
        ) from exc
    lelab_main()
