from __future__ import annotations

import json


class _UrlopenMustNotBeUsed(Exception):
    pass


def test_create_training_job_posts_lelab_training_payload() -> None:
    from lelab_compute_seeed_cloud.client import SeeedCloudClient

    calls: list[dict] = []

    def transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
        calls.append(
            {
                "method": method,
                "url": url,
                "headers": headers,
                "body": json.loads((body or b"{}").decode("utf-8")),
            }
        )
        return {
            "code": 200,
            "message": "ok",
            "job": {
                "id": "lerobot_job_123",
                "target": {"gpu_type": "RTX 4090"},
                "policyType": "act",
                "trainSteps": 1000,
                "status": "INSTANCE_CREATING",
                "artifactUrl": "",
                "errorMessage": "",
            },
        }

    client = SeeedCloudClient(
        base_url="https://gpu.example.com/api",
        token="token-123",
        transport=transport,
    )

    job = client.create_training_job(
        dataset_url="https://storage.example.com/datasets/so101.zip",
        policy_type="act",
        train_steps=1000,
        gpu_type="RTX 4090",
        flavor="rtx-4090",
        training_config={
            "dataset_repo_id": "lerobot/so101",
            "batch_size": 8,
            "wandb_enable": True,
        },
    )

    assert job.id == "lerobot_job_123"
    assert calls == [
        {
            "method": "POST",
            "url": "https://gpu.example.com/api/v2/lelab/jobs",
            "headers": {
                "Authorization": "Bearer token-123",
                "Content-Type": "application/json",
            },
            "body": {
                "config": {
                    "dataset_url": "https://storage.example.com/datasets/so101.zip",
                    "dataset_repo_id": "lerobot/so101",
                    "module_id": "lerobot",
                    "policy_type": "act",
                    "steps": 1000,
                    "batch_size": 8,
                    "wandb_enable": True,
                },
                "target": {
                    "provider": "seeed_cloud",
                    "flavor": "rtx-4090",
                    "gpu_type": "RTX 4090",
                },
            },
        }
    ]


def test_create_training_job_posts_dataset_repo_id_payload() -> None:
    from lelab_compute_seeed_cloud.client import SeeedCloudClient

    calls: list[dict] = []

    def transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
        del headers
        calls.append({"method": method, "url": url, "body": json.loads((body or b"{}").decode("utf-8"))})
        return {
            "code": 200,
            "message": "ok",
            "job": {
                "id": "lerobot_job_456",
                "target": {"gpu_type": "RTX 4090"},
                "policyType": "act",
                "trainSteps": 1000,
                "status": "INSTANCE_CREATING",
            },
        }

    client = SeeedCloudClient(
        base_url="https://gpu.example.com/api",
        token="token-123",
        transport=transport,
    )

    job = client.create_training_job(
        dataset_repo_id="lerobot/so101",
        policy_type="act",
        train_steps=1000,
        gpu_type="RTX 4090",
    )

    assert job.id == "lerobot_job_456"
    assert calls[0]["body"] == {
        "config": {
            "dataset_repo_id": "lerobot/so101",
            "module_id": "lerobot",
            "policy_type": "act",
            "steps": 1000,
        },
        "target": {
            "provider": "seeed_cloud",
            "flavor": "",
            "gpu_type": "RTX 4090",
        },
    }


def test_create_training_job_posts_dataset_id_payload() -> None:
    from lelab_compute_seeed_cloud.client import SeeedCloudClient

    calls: list[dict] = []

    def transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
        del headers
        calls.append({"method": method, "url": url, "body": json.loads((body or b"{}").decode("utf-8"))})
        return {
            "code": 200,
            "message": "ok",
            "job": {
                "id": "lerobot_job_456",
                "target": {"gpu_type": "RTX 4090"},
                "policyType": "act",
                "trainSteps": 1000,
                "status": "INSTANCE_CREATING",
            },
        }

    client = SeeedCloudClient("https://gpu.example.com/api", "token-123", transport=transport)

    client.create_training_job(
        dataset_id="lerobot_ds_uploaded",
        policy_type="act",
        train_steps=1000,
        gpu_type="RTX 4090",
    )

    assert calls[0]["body"]["config"]["dataset_id"] == "lerobot_ds_uploaded"
    assert "dataset_repo_id" not in calls[0]["body"]["config"]


def test_upload_dataset_archive_uses_direct_upload_flow(tmp_path) -> None:
    from lelab_compute_seeed_cloud.client import SeeedCloudClient

    archive = tmp_path / "dataset.tar.gz"
    archive.write_bytes(b"dataset-bytes")
    calls: list[dict] = []

    def transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
        calls.append({"method": method, "url": url, "headers": headers, "body": body})
        if url.endswith("/datasets/upload-init"):
            return {
                "datasetId": "lerobot_ds_uploaded",
                "fileName": "dataset.tar.gz",
                "jobId": "lerobot-job-upload-1",
                "objectKey": "datasets/tmp/dataset.tar.gz",
                "uploadUrl": "https://uploads.example.com/dataset.tar.gz",
            }
        if url == "https://uploads.example.com/dataset.tar.gz":
            return {}
        if url.endswith("/datasets/upload-complete"):
            return {"id": "lerobot_ds_uploaded"}
        raise AssertionError(f"unexpected call: {method} {url}")

    client = SeeedCloudClient("https://gpu.example.com/api", "token-123", transport=transport)

    dataset_id = client.upload_dataset_archive(archive, "dataset.tar.gz")

    assert dataset_id == "lerobot_ds_uploaded"
    assert [c["method"] for c in calls] == ["POST", "PUT", "POST"]
    assert calls[1]["body"] == b"dataset-bytes"
    assert "Authorization" not in calls[1]["headers"]
    assert "Content-Type" not in calls[1]["headers"]
    assert json.loads(calls[2]["body"].decode("utf-8")) == {
        "datasetId": "lerobot_ds_uploaded",
        "fileName": "dataset.tar.gz",
        "jobId": "lerobot-job-upload-1",
        "objectKey": "datasets/tmp/dataset.tar.gz",
    }


def test_upload_file_sends_presigned_put_without_content_type(monkeypatch, tmp_path) -> None:
    import http.client

    from lelab_compute_seeed_cloud import client as client_module

    archive = tmp_path / "dataset.tar.gz"
    archive.write_bytes(b"dataset-bytes")
    requests: list[dict] = []

    class FakeResponse:
        status = 200
        reason = "OK"

        def read(self):
            return b""

    class FakeHTTPSConnection:
        def __init__(self, host: str, timeout: float):
            self.host = host
            self.timeout = timeout
            self.headers: dict[str, str] = {}

        def putrequest(self, method: str, target: str, **kwargs):
            self.method = method
            self.target = target

        def putheader(self, name: str, value: str):
            self.headers[name] = value

        def endheaders(self):
            pass

        def send(self, body: bytes):
            requests.append(
                {
                    "host": self.host,
                    "timeout": self.timeout,
                    "method": self.method,
                    "target": self.target,
                    "headers": dict(self.headers),
                    "body": body,
                }
            )

        def getresponse(self):
            return FakeResponse()

        def close(self):
            pass

    def fail_urlopen(*args, **kwargs):
        raise _UrlopenMustNotBeUsed("urllib urlopen adds a default Content-Type to PUT bodies")

    monkeypatch.setattr(client_module.urllib.request, "urlopen", fail_urlopen)
    monkeypatch.setattr(http.client, "HTTPSConnection", FakeHTTPSConnection)

    client = client_module.SeeedCloudClient("https://gpu.example.com/api", "token-123")

    client._upload_file("https://uploads.example.com/dataset.tar.gz?x-oss-signature=abc", archive)

    assert requests[0]["method"] == "PUT"
    assert requests[0]["target"] == "/dataset.tar.gz?x-oss-signature=abc"
    assert requests[0]["headers"] == {"Content-Length": str(len(b"dataset-bytes"))}
    assert requests[0]["body"] == b"dataset-bytes"


def test_list_flavors_gets_dynamic_catalog() -> None:
    from lelab_compute_seeed_cloud.client import SeeedCloudClient

    calls: list[dict] = []

    def transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
        calls.append({"method": method, "url": url, "headers": headers, "body": body})
        return {
            "code": 200,
            "message": "ok",
            "flavors": [
                {
                    "name": "rtx-4090",
                    "pretty_name": "Nvidia RTX 4090",
                    "cpu": "",
                    "ram": "",
                    "accelerator": "RTX 4090",
                    "unit_cost_usd": 0,
                    "unit_label": "hour",
                    "gpu_type": "RTX 4090",
                    "idle_gpu_num": 12,
                    "total_gpu_num": 30,
                }
            ],
        }

    client = SeeedCloudClient(
        base_url="https://gpu.example.com/api",
        token="token-123",
        transport=transport,
    )

    assert client.list_flavors() == [
        {
            "name": "rtx-4090",
            "pretty_name": "Nvidia RTX 4090",
            "cpu": "",
            "ram": "",
            "accelerator": "RTX 4090",
            "unit_cost_usd": 0,
            "unit_label": "hour",
            "gpu_type": "RTX 4090",
            "idle_gpu_num": 12,
            "total_gpu_num": 30,
        }
    ]
    assert calls == [
        {
            "method": "GET",
            "url": "https://gpu.example.com/api/v2/lelab/flavors",
            "headers": {
                "Content-Type": "application/json",
            },
            "body": None,
        }
    ]


def test_list_flavors_uses_public_catalog_without_token() -> None:
    from lelab_compute_seeed_cloud.client import SeeedCloudClient

    calls: list[dict] = []

    def transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
        calls.append({"method": method, "url": url, "headers": headers, "body": body})
        return {"code": 200, "flavors": []}

    client = SeeedCloudClient(
        base_url="https://gpu.example.com/api",
        token="expired-token",
        transport=transport,
    )

    assert client.list_flavors() == []
    assert calls == [
        {
            "method": "GET",
            "url": "https://gpu.example.com/api/v2/lelab/flavors",
            "headers": {"Content-Type": "application/json"},
            "body": None,
        }
    ]


def test_authenticated_reports_expired_token() -> None:
    from lelab_compute_seeed_cloud.client import SeeedCloudClient

    calls: list[dict] = []

    def transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
        calls.append({"method": method, "url": url, "headers": headers, "body": body})
        return {"code": 401, "message": "invalid or expired token"}

    client = SeeedCloudClient(
        base_url="https://gpu.example.com/api",
        token="expired-token",
        transport=transport,
    )

    assert client.authenticated() == (False, "invalid or expired token")
    assert calls == [
        {
            "method": "GET",
            "url": "https://gpu.example.com/api/auth/me",
            "headers": {
                "Authorization": "Bearer expired-token",
                "Content-Type": "application/json",
            },
            "body": None,
        }
    ]


def test_list_training_jobs_gets_v2_lelab_jobs() -> None:
    from lelab_compute_seeed_cloud.client import SeeedCloudClient

    calls: list[dict] = []

    def transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
        del headers, body
        calls.append({"method": method, "url": url})
        return {
            "code": 200,
            "message": "ok",
            "jobs": [
                {
                    "id": "lerobot-job-1",
                    "status": "SUCCEEDED",
                    "target": {"gpu_type": "RTX 4090D"},
                    "policyType": "act",
                    "trainSteps": 100,
                    "artifact_url": "https://r2.example.com/model.tar.gz",
                    "external_job_url": "https://gpu.example.com/jobs/lerobot-job-1",
                    "createdAt": "2026-06-07T08:37:30Z",
                }
            ],
        }

    client = SeeedCloudClient(
        base_url="https://gpu.example.com/api",
        token="token-123",
        transport=transport,
    )

    jobs = client.list_training_jobs()

    assert calls == [{"method": "GET", "url": "https://gpu.example.com/api/v2/lelab/jobs"}]
    assert len(jobs) == 1
    assert jobs[0].id == "lerobot-job-1"
    assert jobs[0].gpu_type == "RTX 4090D"
    assert jobs[0].artifact_url == "https://r2.example.com/model.tar.gz"


def test_get_training_job_parses_v2_metrics_config_and_target() -> None:
    from lelab_compute_seeed_cloud.client import SeeedCloudClient

    calls: list[dict] = []

    def transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
        del headers, body
        calls.append({"method": method, "url": url})
        return {
            "code": 200,
            "message": "ok",
            "job": {
                "id": "lerobot-job-1",
                "status": "TRAINING_RUNNING",
                "target": {"provider": "seeed_cloud", "flavor": "rtx-4090d", "gpu_type": "RTX 4090D"},
                "policyType": "smolvla",
                "trainSteps": 10000,
                "training_config": {"dataset_repo_id": "links7/soarm101", "policy_type": "smolvla", "steps": 10000},
                "metrics": {
                    "current_step": 250,
                    "total_steps": 10000,
                    "current_loss": 1.25,
                    "current_lr": 0.0001,
                    "grad_norm": 0.8,
                    "eta_seconds": 3600,
                },
            },
        }

    client = SeeedCloudClient("https://gpu.example.com/api", "token-123", transport=transport)

    job = client.get_training_job("lerobot-job-1")

    assert calls == [{"method": "GET", "url": "https://gpu.example.com/api/v2/lelab/jobs/lerobot-job-1"}]
    assert job.training_config["dataset_repo_id"] == "links7/soarm101"
    assert job.target["flavor"] == "rtx-4090d"
    assert job.metrics.current_step == 250
    assert job.metrics.current_loss == 1.25


def test_client_uses_v2_only_without_legacy_fallback() -> None:
    from lelab_compute_seeed_cloud.client import SeeedCloudClient

    calls: list[str] = []

    def transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
        del method, headers, body
        calls.append(url)
        return {"code": 404, "message": "not found"}

    client = SeeedCloudClient("https://gpu.example.com/api", "token-123", transport=transport)

    try:
        client.list_flavors()
    except RuntimeError:
        pass
    else:
        raise AssertionError("list_flavors should raise on v2 404")

    assert calls == ["https://gpu.example.com/api/v2/lelab/flavors"]


def test_logs_and_cancel_use_v2_paths() -> None:
    from lelab_compute_seeed_cloud.client import SeeedCloudClient

    calls: list[dict] = []

    def transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
        del headers, body
        calls.append({"method": method, "url": url})
        if method == "GET":
            return {"code": 200, "items": [{"id": 1, "lineNo": 2, "content": "hello", "createdAt": None}]}
        return {"code": 200, "message": "ok"}

    client = SeeedCloudClient("https://gpu.example.com/api", "token-123", transport=transport)

    logs = client.list_training_logs("lerobot-job-1")
    client.cancel_training_job("lerobot-job-1")

    assert logs[0].content == "hello"
    assert calls == [
        {"method": "GET", "url": "https://gpu.example.com/api/v2/lelab/jobs/lerobot-job-1/logs"},
        {"method": "POST", "url": "https://gpu.example.com/api/v2/lelab/jobs/lerobot-job-1/cancel"},
    ]


def test_metrics_history_uses_v2_path() -> None:
    from lelab_compute_seeed_cloud.client import SeeedCloudClient

    calls: list[dict] = []

    def transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
        del headers, body
        calls.append({"method": method, "url": url})
        return {
            "code": 200,
            "points": [
                {"step": 10, "loss": 37.69, "lr": 0.00001, "grad_norm": 100.5},
                {"step": 100, "loss": 4.124, "lr": 0.00001, "grad_norm": 105.453},
            ],
        }

    client = SeeedCloudClient("https://gpu.example.com/api", "token-123", transport=transport)

    points = client.list_training_metrics_history("lerobot-job-1")

    assert calls == [
        {"method": "GET", "url": "https://gpu.example.com/api/v2/lelab/jobs/lerobot-job-1/metrics-history"}
    ]
    assert len(points) == 2
    assert points[0].step == 10
    assert points[1].loss == 4.124
