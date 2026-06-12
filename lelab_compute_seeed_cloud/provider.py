from __future__ import annotations

import json
import os
import re
import tarfile
import tempfile
from datetime import datetime
from dataclasses import replace
from pathlib import Path
from queue import Queue

from .client import SeeedCloudClient

_RUNNING_STATUSES = {
    "QUEUED",
    "INSTANCE_CREATING",
    "DATASET_PREPARING",
    "INSTANCE_READY",
    "TRAINING_STARTING",
    "TRAINING_RUNNING",
    "ARTIFACT_UPLOADING",
}
_SUCCESS_STATUSES = {"SUCCEEDED"}
_FAILED_STATUSES = {"FAILED", "CANCELLED"}
_CONFIG_PATH_ENV = "LELAB_SEEED_CLOUD_CONFIG_PATH"


class SeeedCloudProvider:
    id = "seeed_cloud"
    display_name = "Seeed Cloud Platform"

    def __init__(
        self,
        *,
        base_url: str | None = None,
        token: str | None = None,
        flavors: list[str | dict] | None = None,
    ) -> None:
        config = _load_local_config()
        self.base_url = (
            base_url if base_url is not None else _env("SEEED_CLOUD_API_URL", config.get("api_url", ""))
        ).strip()
        self.token = (token if token is not None else _env("SEEED_CLOUD_TOKEN", config.get("token", ""))).strip()
        self._flavors = [_normalize_flavor(f) for f in flavors] if flavors is not None else None
        self._gpu_types: dict[str, str] = {}
        self._refresh_gpu_type_map()

    def is_configured(self) -> bool:
        return bool(self.base_url and self.token)

    def auth_status(self) -> tuple[bool, str | None]:
        if not self.base_url:
            return False, None
        if not self.token:
            return False, "missing token"
        return SeeedCloudClient(self.base_url, self.token).authenticated()

    def list_flavors(self) -> list[dict]:
        flavors = self._ensure_flavors_loaded()
        return [dict(flavor) for flavor in flavors]

    def list_jobs(self) -> list:
        if not self.is_configured():
            return []
        jobs = SeeedCloudClient(self.base_url, self.token).list_training_jobs()
        web_url = self._web_url()
        if not web_url:
            return jobs
        return [
            replace(job, external_job_url=job.external_job_url or f"{web_url}/jobs/{job.id}")
            for job in jobs
        ]

    def list_metrics_history(self, job_id: str) -> list:
        if not self.is_configured():
            return []
        return SeeedCloudClient(self.base_url, self.token).list_training_metrics_history(job_id)

    def list_logs(self, job_id: str) -> list:
        if not self.is_configured():
            return []
        return SeeedCloudClient(self.base_url, self.token).list_training_logs(job_id)

    def download_artifact(self, job_id: str, destination) -> Path:
        return SeeedCloudClient(self.base_url, self.token).download_training_artifact(job_id, destination)

    def create_runner(self, metrics, log_file_path: Path, target):
        target_flavor = target.flavor or ""
        if target_flavor and target_flavor not in self._gpu_types:
            self._ensure_flavors_loaded()
        return SeeedCloudRunner(
            client=SeeedCloudClient(self.base_url, self.token),
            metrics=metrics,
            log_file_path=log_file_path,
            flavor=target_flavor,
            gpu_type=self._gpu_types.get(target_flavor, target_flavor),
        )

    def _ensure_flavors_loaded(self) -> list[dict]:
        if self._flavors is not None:
            return self._flavors
        if not self.base_url:
            self._flavors = []
            self._refresh_gpu_type_map()
            return self._flavors
        try:
            raw_flavors = SeeedCloudClient(self.base_url, self.token).list_flavors()
        except Exception:
            raw_flavors = []
        self._flavors = [_normalize_flavor(item) for item in raw_flavors]
        self._refresh_gpu_type_map()
        return self._flavors

    def _refresh_gpu_type_map(self) -> None:
        flavors = self._flavors or []
        self._gpu_types = {
            str(flavor.get("name") or ""): str(flavor.get("gpu_type") or flavor.get("accelerator") or "")
            for flavor in flavors
            if str(flavor.get("name") or "") and str(flavor.get("gpu_type") or flavor.get("accelerator") or "")
        }

    def _web_url(self) -> str:
        config = _load_local_config()
        return _env("SEEED_CLOUD_WEB_URL", config.get("web_url", "")).rstrip("/")


class SeeedCloudRunner:
    def __init__(
        self,
        *,
        client: SeeedCloudClient,
        metrics,
        log_file_path: Path,
        flavor: str,
        gpu_type: str,
    ) -> None:
        self._client = client
        self._metrics = metrics
        self._log_file_path = log_file_path
        self._flavor = flavor
        self._gpu_type = gpu_type
        self._job_id: str | None = None
        self._status: str | None = None
        self._error_message: str | None = None
        self._log_queue: Queue = Queue()
        self._seen_logs: set[tuple[int | None, int | None, str]] = set()

    def start(self, job_id: str, config, output_dir: str) -> None:
        del job_id, output_dir
        dataset_ref = _resolve_dataset_ref(config, self._client)
        dataset_kwargs = {
            "dataset_url": dataset_ref["url"],
            "dataset_repo_id": dataset_ref["repo_id"],
        }
        if dataset_ref["dataset_id"]:
            dataset_kwargs["dataset_id"] = dataset_ref["dataset_id"]
        job = self._client.create_training_job(
            **dataset_kwargs,
            policy_type=config.policy_type,
            train_steps=config.steps,
            gpu_type=self._gpu_type,
            flavor=self._flavor,
            training_config=config.model_dump(mode="json"),
        )
        self._job_id = job.id
        self._status = job.status
        self._error_message = job.error_message
        self._apply_remote_metrics(job)

    def reattach(self, job_id: str) -> None:
        self._job_id = job_id

    def stop(self) -> None:
        if self._job_id:
            self._client.cancel_training_job(self._job_id)
            self._status = "CANCELLED"

    def is_running(self) -> bool:
        self._refresh()
        return self._status in _RUNNING_STATUSES

    def returncode(self) -> int | None:
        self._refresh()
        if self._status in _SUCCESS_STATUSES:
            return 0
        if self._status in _FAILED_STATUSES:
            return 1
        return None

    def stream_log_lines(self):
        self._refresh_logs()
        out = []
        while not self._log_queue.empty():
            out.append(self._log_queue.get())
        return out

    def wandb_run_url(self) -> str | None:
        return None

    def terminal_message(self) -> str | None:
        return self._error_message

    def external_job_id(self) -> str | None:
        return self._job_id

    def external_job_url(self) -> str | None:
        if not self._job_id:
            return None
        config = _load_local_config()
        web_url = _env("SEEED_CLOUD_WEB_URL", config.get("web_url", "")).rstrip("/")
        if not web_url:
            return None
        return f"{web_url}/jobs/{self._job_id}"

    def _refresh(self) -> None:
        if not self._job_id:
            return
        job = self._client.get_training_job(self._job_id)
        self._status = job.status
        self._error_message = job.error_message
        self._apply_remote_metrics(job)

    def _apply_remote_metrics(self, job) -> None:
        if not hasattr(self._metrics, "current_step"):
            return
        metrics = job.metrics
        self._metrics.current_step = metrics.current_step
        self._metrics.total_steps = metrics.total_steps or job.train_steps or self._metrics.total_steps
        self._metrics.current_loss = metrics.current_loss
        self._metrics.current_lr = metrics.current_lr
        self._metrics.grad_norm = metrics.grad_norm
        self._metrics.eta_seconds = metrics.eta_seconds

    def _refresh_logs(self) -> None:
        if not self._job_id:
            return
        from lelab.jobs import LogLine, parse_metrics_into

        self._log_file_path.parent.mkdir(parents=True, exist_ok=True)
        with self._log_file_path.open("a", buffering=1) as log_file:
            for item in self._client.list_training_logs(self._job_id):
                key = (item.id, item.line_no, item.content)
                if key in self._seen_logs:
                    continue
                self._seen_logs.add(key)
                timestamp = _parse_timestamp(item.created_at)
                line = LogLine(timestamp=timestamp, message=item.content)
                parse_metrics_into(item.content, self._metrics)
                log_file.write(line.model_dump_json() + "\n")
                self._log_queue.put(line)


def create_provider() -> SeeedCloudProvider:
    return SeeedCloudProvider()


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _load_local_config() -> dict[str, str]:
    path = os.environ.get(_CONFIG_PATH_ENV, "").strip()
    config_path = Path(path).expanduser() if path else Path.home() / ".config" / "lelab" / "seeed-cloud.json"
    if not config_path.exists():
        return {}
    try:
        data = json.loads(config_path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        "api_url": str(data.get("api_url") or "").strip(),
        "web_url": str(data.get("web_url") or "").strip(),
        "token": str(data.get("token") or "").strip(),
    }


def _normalize_flavor(value) -> dict:
    if isinstance(value, dict):
        gpu_type = str(value.get("gpu_type") or value.get("accelerator") or value.get("pretty_name") or "").strip()
        name = str(value.get("name") or _slugify(gpu_type)).strip()
        accelerator = str(value.get("accelerator") or gpu_type).strip()
        pretty_name = str(value.get("pretty_name") or f"Nvidia {accelerator}").strip()
        flavor = dict(value)
        flavor.update(
            {
                "name": name,
                "pretty_name": pretty_name,
                "cpu": str(value.get("cpu") or ""),
                "ram": str(value.get("ram") or ""),
                "accelerator": accelerator,
                "unit_cost_usd": value.get("unit_cost_usd", 0),
                "unit_label": str(value.get("unit_label") or "hour"),
                "gpu_type": gpu_type or accelerator,
            }
        )
        return flavor

    value = str(value).strip()
    if ":" in value:
        name, label = [part.strip() for part in value.split(":", 1)]
        label = label or _label_from_slug(name)
        return _normalize_flavor({"name": _slugify(name), "accelerator": label, "gpu_type": label})
    name = _slugify(value)
    label = _label_from_slug(value) if value == name else value
    return _normalize_flavor({"name": name, "accelerator": label, "gpu_type": label})


def _slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def _label_from_slug(value: str) -> str:
    parts = [part for part in re.split(r"[-_\s]+", value.strip()) if part]
    return " ".join(part.upper() if any(ch.isdigit() for ch in part) else part.upper() for part in parts)


def _resolve_dataset_ref(config, client: SeeedCloudClient | None = None) -> dict[str, str | None]:
    override = _env("SEEED_CLOUD_DATASET_URL")
    if override:
        return {"url": override, "repo_id": None, "dataset_id": None}
    dataset = str(config.dataset_repo_id).strip()
    if dataset.startswith("http://") or dataset.startswith("https://"):
        return {"url": dataset, "repo_id": None, "dataset_id": None}
    if dataset:
        local_root = _local_lerobot_dataset_root(dataset)
        if local_root is not None and client is not None:
            archive_path = _pack_local_lerobot_dataset(local_root)
            try:
                dataset_id = client.upload_dataset_archive(archive_path, archive_path.name)
            finally:
                archive_path.unlink(missing_ok=True)
            return {"url": None, "repo_id": None, "dataset_id": dataset_id}
        return {"url": None, "repo_id": dataset, "dataset_id": None}
    raise RuntimeError("Seeed Cloud MVP requires dataset_repo_id or SEEED_CLOUD_DATASET_URL")


def _local_lerobot_dataset_root(repo_id: str) -> Path | None:
    cache_root = Path(os.environ.get("HF_LEROBOT_HOME", "~/.cache/huggingface/lerobot")).expanduser()
    dataset_root = cache_root / repo_id
    if (dataset_root / "meta" / "info.json").is_file():
        return dataset_root
    return None


def _pack_local_lerobot_dataset(dataset_root: Path) -> Path:
    with tempfile.NamedTemporaryFile(
        prefix=f"{dataset_root.name}-",
        suffix=".tar.gz",
        delete=False,
    ) as tmp:
        archive_path = Path(tmp.name)
    final_path = archive_path.with_name(f"{dataset_root.name}.tar.gz")
    if final_path.exists():
        final_path.unlink()
    archive_path.rename(final_path)
    with tarfile.open(final_path, "w:gz") as archive:
        archive.add(dataset_root, arcname=dataset_root.name)
    return final_path


def _parse_timestamp(value: str | None) -> float:
    if not value:
        return datetime.now().timestamp()
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return datetime.now().timestamp()
