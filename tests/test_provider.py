from __future__ import annotations

from dataclasses import dataclass


def _old_env_name(suffix: str) -> str:
    return "_".join(("SEEED", "GPU", suffix))


@dataclass
class _Config:
    dataset_repo_id: str = "lerobot/so101"
    policy_type: str = "act"
    steps: int = 1000
    batch_size: int = 8

    def model_dump(self, *, mode: str):
        assert mode == "json"
        return {
            "dataset_repo_id": self.dataset_repo_id,
            "policy_type": self.policy_type,
            "steps": self.steps,
            "batch_size": self.batch_size,
        }


class _Client:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def create_training_job(self, **kwargs):
        from lelab_compute_seeed_cloud.types import SeeedCloudJob

        self.calls.append(kwargs)
        return SeeedCloudJob(id="remote-job-1", status="INSTANCE_CREATING")


class _Target:
    flavor = "rtx-4090"


def test_provider_ignores_legacy_gpu_environment(monkeypatch, tmp_path) -> None:
    from lelab_compute_seeed_cloud.provider import SeeedCloudProvider

    monkeypatch.setenv("LELAB_SEEED_CLOUD_CONFIG_PATH", str(tmp_path / "missing.json"))
    monkeypatch.delenv("SEEED_CLOUD_API_URL", raising=False)
    monkeypatch.delenv("SEEED_CLOUD_TOKEN", raising=False)
    monkeypatch.delenv("SEEED_CLOUD_FLAVORS", raising=False)
    monkeypatch.setenv(_old_env_name("API_URL"), "https://gpu.example.com/api")
    monkeypatch.setenv(_old_env_name("TOKEN"), "token-123")
    monkeypatch.setenv(_old_env_name("FLAVORS"), "RTX 4090")

    provider = SeeedCloudProvider()

    assert provider.is_configured() is False
    assert provider.list_flavors() == []


def test_provider_reads_local_connection_config(monkeypatch, tmp_path) -> None:
    from lelab_compute_seeed_cloud.provider import SeeedCloudProvider

    config_path = tmp_path / "seeed-cloud.json"
    config_path.write_text(
        '{"api_url":"https://gpu.example.com/api","token":"token-123","web_url":"https://gpu.example.com"}'
    )
    monkeypatch.setenv("LELAB_SEEED_CLOUD_CONFIG_PATH", str(config_path))
    monkeypatch.delenv("SEEED_CLOUD_API_URL", raising=False)
    monkeypatch.delenv("SEEED_CLOUD_TOKEN", raising=False)

    provider = SeeedCloudProvider()

    assert provider.is_configured() is True
    assert provider.base_url == "https://gpu.example.com/api"
    assert provider.token == "token-123"


def test_provider_exposes_slug_flavor_ids_and_uses_gpu_model_for_platform(tmp_path, monkeypatch) -> None:
    from lelab_compute_seeed_cloud.provider import SeeedCloudProvider

    monkeypatch.delenv("SEEED_CLOUD_DATASET_URL", raising=False)
    provider = SeeedCloudProvider(
        base_url="https://gpu.example.com/api",
        token="token-123",
        flavors=[
                {
                    "name": "rtx-4090",
                    "pretty_name": "Nvidia RTX 4090",
                "cpu": "",
                "ram": "",
                "accelerator": "RTX 4090",
                "unit_cost_usd": 0,
                "unit_label": "hour",
                "gpu_type": "RTX 4090",
            }
        ],
    )
    assert provider.list_flavors() == [
        {
            "name": "rtx-4090",
            "pretty_name": "Nvidia RTX 4090",
            "cpu": "",
            "ram": "",
            "accelerator": "RTX 4090",
            "unit_cost_usd": 0,
            "unit_label": "hour",
            "gpu_type": "RTX 4090",
        }
    ]

    client = _Client()
    runner = provider.create_runner(metrics=object(), log_file_path=tmp_path / "train.log", target=_Target())
    runner._client = client

    runner.start("local-job-1", _Config(), str(tmp_path / "output"))

    assert runner.external_job_id() == "remote-job-1"
    assert client.calls == [
        {
            "dataset_url": None,
            "dataset_repo_id": "lerobot/so101",
            "policy_type": "act",
            "train_steps": 1000,
            "gpu_type": "RTX 4090",
            "flavor": "rtx-4090",
            "training_config": {
                "dataset_repo_id": "lerobot/so101",
                "policy_type": "act",
                "steps": 1000,
                "batch_size": 8,
            },
        }
    ]


def test_provider_fetches_dynamic_flavors_and_uses_gpu_type(monkeypatch, tmp_path) -> None:
    from lelab_compute_seeed_cloud import provider as provider_module
    from lelab_compute_seeed_cloud.provider import SeeedCloudProvider

    monkeypatch.delenv("SEEED_CLOUD_DATASET_URL", raising=False)

    class _CatalogClient:
        def __init__(self, base_url: str, token: str) -> None:
            self.base_url = base_url
            self.token = token

        def list_flavors(self):
            return [
                {
                    "name": "a100",
                    "pretty_name": "Nvidia A100",
                    "cpu": "",
                    "ram": "",
                    "accelerator": "A100",
                    "unit_cost_usd": 0,
                    "unit_label": "hour",
                    "gpu_type": "A100",
                }
            ]

    monkeypatch.setattr(provider_module, "SeeedCloudClient", _CatalogClient)

    provider = SeeedCloudProvider(base_url="https://gpu.example.com/api", token="token-123")

    assert provider.list_flavors()[0]["name"] == "a100"

    client = _Client()
    runner = provider.create_runner(metrics=object(), log_file_path=tmp_path / "train.log", target=type("T", (), {"flavor": "a100"})())
    runner._client = client
    runner.start("local-job-1", _Config(), str(tmp_path / "output"))

    assert client.calls[0]["gpu_type"] == "A100"
    assert client.calls[0]["flavor"] == "a100"


def test_provider_fetches_public_flavors_without_token(monkeypatch) -> None:
    from lelab_compute_seeed_cloud import provider as provider_module
    from lelab_compute_seeed_cloud.provider import SeeedCloudProvider

    class _CatalogClient:
        def __init__(self, base_url: str, token: str) -> None:
            self.base_url = base_url
            self.token = token

        def list_flavors(self):
            return [{"name": "a100", "gpu_type": "A100"}]

    monkeypatch.setattr(provider_module, "SeeedCloudClient", _CatalogClient)

    provider = SeeedCloudProvider(base_url="https://gpu.example.com/api", token="")

    assert provider.is_configured() is False
    assert provider.list_flavors() == [
        {
            "name": "a100",
            "pretty_name": "Nvidia A100",
            "cpu": "",
            "ram": "",
            "accelerator": "A100",
            "unit_cost_usd": 0,
            "unit_label": "hour",
            "gpu_type": "A100",
        }
    ]


def test_provider_auth_status_reports_expired_token(monkeypatch) -> None:
    from lelab_compute_seeed_cloud import provider as provider_module
    from lelab_compute_seeed_cloud.provider import SeeedCloudProvider

    class _AuthClient:
        def __init__(self, base_url: str, token: str) -> None:
            self.base_url = base_url
            self.token = token

        def list_flavors(self):
            return []

        def authenticated(self):
            return False, "invalid or expired token"

    monkeypatch.setattr(provider_module, "SeeedCloudClient", _AuthClient)

    provider = SeeedCloudProvider(base_url="https://gpu.example.com/api", token="expired-token")

    assert provider.is_configured() is True
    assert provider.auth_status() == (False, "invalid or expired token")


def test_provider_uploads_local_lerobot_dataset_before_start(monkeypatch, tmp_path) -> None:
    from lelab_compute_seeed_cloud.provider import SeeedCloudProvider

    cache_root = tmp_path / "cache"
    dataset_root = cache_root / "links7" / "soarm101"
    (dataset_root / "meta").mkdir(parents=True)
    (dataset_root / "meta" / "info.json").write_text("{}")
    (dataset_root / "data").mkdir()
    (dataset_root / "data" / "chunk-000.parquet").write_text("data")
    monkeypatch.setenv("HF_LEROBOT_HOME", str(cache_root))
    monkeypatch.delenv("SEEED_CLOUD_DATASET_URL", raising=False)

    provider = SeeedCloudProvider(
        base_url="https://gpu.example.com/api",
        token="token-123",
        flavors=[{"name": "rtx-4090", "gpu_type": "RTX 4090"}],
    )
    client = _Client()

    def upload_dataset_archive(path, file_name):
        assert file_name == "soarm101.tar.gz"
        assert path.exists()
        return "lerobot_ds_uploaded"

    client.upload_dataset_archive = upload_dataset_archive
    runner = provider.create_runner(metrics=object(), log_file_path=tmp_path / "train.log", target=_Target())
    runner._client = client
    runner.start("local-job-1", _Config(dataset_repo_id="links7/soarm101"), str(tmp_path / "output"))

    assert client.calls[0]["dataset_url"] is None
    assert client.calls[0]["dataset_repo_id"] is None
    assert client.calls[0]["dataset_id"] == "lerobot_ds_uploaded"


def test_provider_list_jobs_adds_web_url_when_platform_omits_it(monkeypatch, tmp_path) -> None:
    from lelab_compute_seeed_cloud import provider as provider_module
    from lelab_compute_seeed_cloud.provider import SeeedCloudProvider
    from lelab_compute_seeed_cloud.types import SeeedCloudJob

    config_path = tmp_path / "seeed-cloud.json"
    config_path.write_text(
        '{"api_url":"https://gpu.example.com/api","token":"token-123","web_url":"https://gpu.example.com"}'
    )
    monkeypatch.setenv("LELAB_SEEED_CLOUD_CONFIG_PATH", str(config_path))

    class _JobsClient:
        def __init__(self, base_url: str, token: str) -> None:
            self.base_url = base_url
            self.token = token

        def list_training_jobs(self):
            return [SeeedCloudJob(id="lerobot-job-1", status="SUCCEEDED", gpu_type="RTX 4090D")]

    monkeypatch.setattr(provider_module, "SeeedCloudClient", _JobsClient)

    provider = SeeedCloudProvider()
    jobs = provider.list_jobs()

    assert jobs[0].external_job_url == "https://gpu.example.com/jobs/lerobot-job-1"


def test_runner_refresh_copies_structured_metrics(tmp_path) -> None:
    from lelab_compute_seeed_cloud.provider import SeeedCloudRunner
    from lelab_compute_seeed_cloud.types import SeeedCloudJob, SeeedCloudMetrics

    class _Metrics:
        current_step = 0
        total_steps = 0
        current_loss = None
        current_lr = None
        grad_norm = None
        eta_seconds = None

    class _RefreshClient:
        def get_training_job(self, job_id: str):
            assert job_id == "remote-job-1"
            return SeeedCloudJob(
                id="remote-job-1",
                status="TRAINING_RUNNING",
                train_steps=1000,
                metrics=SeeedCloudMetrics(
                    current_step=250,
                    total_steps=1000,
                    current_loss=1.5,
                    current_lr=0.0001,
                    grad_norm=0.7,
                    eta_seconds=300,
                ),
            )

        def list_training_logs(self, job_id: str):
            return []

        def cancel_training_job(self, job_id: str) -> None:
            pass

    metrics = _Metrics()
    runner = SeeedCloudRunner(
        client=_RefreshClient(),
        metrics=metrics,
        log_file_path=tmp_path / "log.jsonl",
        flavor="rtx-4090d",
        gpu_type="RTX 4090D",
    )
    runner.reattach("remote-job-1")

    assert runner.is_running() is True
    assert metrics.current_step == 250
    assert metrics.total_steps == 1000
    assert metrics.current_loss == 1.5
    assert metrics.current_lr == 0.0001
    assert metrics.grad_norm == 0.7
    assert metrics.eta_seconds == 300
