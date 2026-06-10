from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SeeedCloudMetrics:
    current_step: int = 0
    total_steps: int = 0
    current_loss: float | None = None
    current_lr: float | None = None
    grad_norm: float | None = None
    eta_seconds: float | None = None


@dataclass(frozen=True)
class SeeedCloudMetricHistoryPoint:
    step: int
    loss: float | None = None
    lr: float | None = None
    grad_norm: float | None = None
    eta_seconds: float | None = None
    steps_per_second: float | None = None
    sampled_at: str | None = None


@dataclass(frozen=True)
class SeeedCloudJob:
    id: str
    status: str
    gpu_type: str = ""
    policy_type: str = ""
    train_steps: int = 0
    artifact_url: str = ""
    error_message: str = ""
    created_at: str | None = None
    updated_at: str | None = None
    external_job_url: str = ""
    metrics: SeeedCloudMetrics = field(default_factory=SeeedCloudMetrics)
    training_config: dict[str, Any] = field(default_factory=dict)
    target: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SeeedCloudLogLine:
    id: int | None
    line_no: int | None
    content: str
    created_at: str | None = None
