from __future__ import annotations

import http.client
import json
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .types import SeeedCloudJob, SeeedCloudLogLine, SeeedCloudMetricHistoryPoint, SeeedCloudMetrics

Transport = Callable[[str, str, dict[str, str], bytes | None], dict[str, Any]]


class SeeedCloudClient:
    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        transport: Transport | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token.strip()
        self._transport = transport
        self._timeout = timeout

    def create_training_job(
        self,
        *,
        dataset_id: str | None = None,
        dataset_url: str | None = None,
        dataset_repo_id: str | None = None,
        policy_type: str,
        train_steps: int,
        gpu_type: str,
        training_config: dict[str, Any] | None = None,
        module_id: str = "lerobot",
        flavor: str | None = None,
    ) -> SeeedCloudJob:
        config = dict(training_config or {})
        config.setdefault("policy_type", policy_type)
        config.setdefault("steps", train_steps)
        if module_id:
            config.setdefault("module_id", module_id)
        if dataset_id:
            config.pop("dataset_repo_id", None)
            config.pop("dataset_url", None)
            config["dataset_id"] = dataset_id
        elif dataset_url:
            config.setdefault("dataset_url", dataset_url)
        elif dataset_repo_id:
            config.setdefault("dataset_repo_id", dataset_repo_id)
        else:
            raise ValueError("dataset_id, dataset_url, or dataset_repo_id is required")
        v2_payload = {
            "config": config,
            "target": {
                "provider": "seeed_cloud",
                "flavor": flavor or "",
                "gpu_type": gpu_type,
            },
        }
        return _job_from_payload(self._request("POST", "/v2/lelab/jobs", v2_payload))

    def upload_dataset_archive(self, path: str | Path, file_name: str | None = None) -> str:
        archive_path = Path(path)
        upload_file_name = file_name or archive_path.name
        plan = self._request("POST", "/datasets/upload-init", {"fileName": upload_file_name})
        dataset_id = str(plan.get("datasetId") or plan.get("dataset_id") or "")
        job_id = str(plan.get("jobId") or plan.get("job_id") or "")
        object_key = str(plan.get("objectKey") or plan.get("object_key") or "")
        upload_url = str(plan.get("uploadUrl") or plan.get("upload_url") or "")
        if not dataset_id or not object_key or not upload_url:
            raise RuntimeError("Seeed Cloud dataset upload-init response is missing datasetId, objectKey, or uploadUrl")
        self._upload_file(upload_url, archive_path)
        complete_payload = {"datasetId": dataset_id, "fileName": upload_file_name, "objectKey": object_key}
        if job_id:
            complete_payload["jobId"] = job_id
        complete = self._request(
            "POST",
            "/datasets/upload-complete",
            complete_payload,
        )
        return str(complete.get("id") or complete.get("datasetId") or complete.get("dataset_id") or dataset_id)

    def get_training_job(self, job_id: str) -> SeeedCloudJob:
        return _job_from_payload(self._request("GET", f"/v2/lelab/jobs/{job_id}"))

    def list_training_jobs(self) -> list[SeeedCloudJob]:
        payload = self._request("GET", "/v2/lelab/jobs")
        raw_jobs = payload.get("jobs", payload.get("items", []))
        if not isinstance(raw_jobs, list):
            return []
        return [_job_from_payload(item) for item in raw_jobs if isinstance(item, dict)]

    def health(self) -> None:
        self._request("GET", "/health")

    def authenticated(self) -> tuple[bool, str | None]:
        try:
            self._request("GET", "/auth/me")
        except RuntimeError as exc:
            return False, str(exc)
        return True, None

    def list_flavors(self) -> list[dict[str, Any]]:
        payload = self._public_request("GET", "/v2/lelab/flavors")
        flavors = payload.get("flavors", [])
        if not isinstance(flavors, list):
            return []
        return [item for item in flavors if isinstance(item, dict)]

    def list_training_logs(self, job_id: str) -> list[SeeedCloudLogLine]:
        payload = self._request("GET", f"/v2/lelab/jobs/{job_id}/logs")
        return [
            SeeedCloudLogLine(
                id=item.get("id"),
                line_no=item.get("lineNo"),
                content=str(item.get("content") or ""),
                created_at=item.get("createdAt"),
            )
            for item in payload.get("items", [])
        ]

    def list_training_metrics_history(self, job_id: str) -> list[SeeedCloudMetricHistoryPoint]:
        payload = self._request("GET", f"/v2/lelab/jobs/{job_id}/metrics-history")
        raw_points = payload.get("points", [])
        if not isinstance(raw_points, list):
            return []
        return [_metric_history_point_from_payload(item) for item in raw_points if isinstance(item, dict)]

    def download_training_artifact(self, job_id: str, destination: str | Path) -> Path:
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        part_path = path.with_suffix(path.suffix + ".part")
        if part_path.exists():
            part_path.unlink()
        headers = {
            "Authorization": f"Bearer {self.token}",
        }
        req = urllib.request.Request(f"{self.base_url}/v2/lelab/jobs/{job_id}/artifact", headers=headers, method="GET")
        opener = urllib.request.build_opener(_NoRedirectHandler)
        try:
            with opener.open(req, timeout=self._timeout) as resp:
                _stream_response_to_path(resp, part_path)
                part_path.replace(path)
        except urllib.error.HTTPError as exc:
            if 300 <= exc.code < 400:
                location = exc.headers.get("Location")
                if location:
                    redirect_req = urllib.request.Request(location, method="GET")
                    with urllib.request.urlopen(redirect_req, timeout=self._timeout) as resp:
                        _stream_response_to_path(resp, part_path)
                        part_path.replace(path)
                    return path
            try:
                data = json.loads(exc.read().decode("utf-8"))
                message = str(data.get("message") or data.get("error") or exc.reason)
            except Exception:
                message = str(exc.reason)
            raise RuntimeError(message) from exc
        return path

    def cancel_training_job(self, job_id: str) -> None:
        self._request("POST", f"/v2/lelab/jobs/{job_id}/cancel", {})

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        }
        url = f"{self.base_url}{path}"
        if self._transport is not None:
            data = self._transport(method, url, headers, body)
        else:
            data = self._urllib_request(method, url, headers, body)
        code = int(data.get("code", 200))
        if code >= 400:
            raise RuntimeError(str(data.get("message") or data.get("error") or f"Seeed Cloud API returned {code}"))
        return data

    def _public_request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
        }
        url = f"{self.base_url}{path}"
        if self._transport is not None:
            data = self._transport(method, url, headers, body)
        else:
            data = self._urllib_request(method, url, headers, body)
        code = int(data.get("code", 200))
        if code >= 400:
            raise RuntimeError(str(data.get("message") or data.get("error") or f"Seeed Cloud API returned {code}"))
        return data

    def _urllib_request(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
    ) -> dict[str, Any]:
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            try:
                data = json.loads(raw.decode("utf-8"))
            except Exception:
                data = {"code": exc.code, "message": exc.reason}
            raise RuntimeError(str(data.get("message") or data.get("error") or exc.reason)) from exc
        if not raw:
            return {"code": 200, "message": "ok"}
        return json.loads(raw.decode("utf-8"))

    def _upload_file(self, upload_url: str, archive_path: Path) -> None:
        if self._transport is not None:
            self._transport("PUT", upload_url, {}, archive_path.read_bytes())
            return
        body = archive_path.read_bytes()
        parsed = urllib.parse.urlsplit(upload_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise RuntimeError("Seeed Cloud dataset upload URL is invalid")
        target = urllib.parse.urlunsplit(("", "", parsed.path or "/", parsed.query, ""))
        conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(parsed.netloc, timeout=self._timeout)
        try:
            conn.putrequest("PUT", target, skip_accept_encoding=True)
            conn.putheader("Content-Length", str(len(body)))
            conn.endheaders()
            conn.send(body)
            resp = conn.getresponse()
            raw = resp.read()
        finally:
            conn.close()
        if resp.status < 200 or resp.status >= 300:
            message = raw.decode("utf-8", errors="ignore").strip() or resp.reason
            raise RuntimeError(message)


def _job_from_payload(payload: dict[str, Any]) -> SeeedCloudJob:
    job = payload.get("job") if isinstance(payload.get("job"), dict) else payload
    target = job.get("target") if isinstance(job.get("target"), dict) else {}
    metrics = job.get("metrics") if isinstance(job.get("metrics"), dict) else {}
    training_config = job.get("training_config")
    if not isinstance(training_config, dict):
        training_config = job.get("trainingConfig")
    if not isinstance(training_config, dict):
        training_config = {}
    return SeeedCloudJob(
        id=str(job.get("id") or ""),
        status=str(job.get("status") or ""),
        gpu_type=str(job.get("gpuType") or job.get("gpu_type") or target.get("gpu_type") or ""),
        policy_type=str(job.get("policyType") or job.get("policy_type") or ""),
        train_steps=int(job.get("trainSteps") or job.get("train_steps") or 0),
        artifact_url=str(job.get("artifactUrl") or job.get("artifact_url") or ""),
        error_message=str(job.get("errorMessage") or job.get("error_message") or ""),
        created_at=job.get("createdAt") or job.get("created_at"),
        updated_at=job.get("updatedAt") or job.get("updated_at"),
        external_job_url=str(job.get("external_job_url") or ""),
        metrics=SeeedCloudMetrics(
            current_step=int(metrics.get("current_step") or metrics.get("currentStep") or 0),
            total_steps=int(metrics.get("total_steps") or metrics.get("totalSteps") or job.get("trainSteps") or job.get("train_steps") or 0),
            current_loss=_optional_float(metrics.get("current_loss", metrics.get("currentLoss"))),
            current_lr=_optional_float(metrics.get("current_lr", metrics.get("currentLr"))),
            grad_norm=_optional_float(metrics.get("grad_norm", metrics.get("gradNorm"))),
            eta_seconds=_optional_float(metrics.get("eta_seconds", metrics.get("etaSeconds"))),
        ),
        training_config=dict(training_config),
        target=dict(target),
    )


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        return None


def _stream_response_to_path(resp, path: Path) -> None:
    with path.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)


def _metric_history_point_from_payload(payload: dict[str, Any]) -> SeeedCloudMetricHistoryPoint:
    return SeeedCloudMetricHistoryPoint(
        step=int(payload.get("step") or payload.get("current_step") or payload.get("currentStep") or 0),
        loss=_optional_float(payload.get("loss", payload.get("current_loss"))),
        lr=_optional_float(payload.get("lr", payload.get("current_lr"))),
        grad_norm=_optional_float(payload.get("grad_norm", payload.get("gradNorm"))),
        eta_seconds=_optional_float(payload.get("eta_seconds", payload.get("etaSeconds"))),
        steps_per_second=_optional_float(payload.get("steps_per_second", payload.get("stepsPerSecond"))),
        sampled_at=payload.get("sampled_at") or payload.get("sampledAt"),
    )
