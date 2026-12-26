"""Versioned model artifact persistence and loading registry."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from app.core.exceptions import ModelUnavailableError
from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class LoadedModelBundle:
    """In-memory trained model bundle ready for Influencer Intel inference."""

    version: str
    preprocessor: Any
    views_models: dict[str, Any]
    engagement_models: dict[str, Any]
    conformal_margins: dict[str, float]
    metrics: dict[str, Any]
    trained_on_synthetic_data: bool


def save_model_bundle(
    model_dir: Path,
    version: str,
    *,
    preprocessor: Any,
    views_models: dict[str, Any],
    engagement_models: dict[str, Any],
    conformal_margins: dict[str, float],
    metrics: dict[str, Any],
) -> Path:
    """Persist trained models, preprocessor, calibration margins, and metrics.json."""
    version_dir = model_dir / version
    version_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(preprocessor, version_dir / "preprocessor.joblib")
    joblib.dump(views_models, version_dir / "views_models.joblib")
    joblib.dump(engagement_models, version_dir / "engagement_models.joblib")

    with (version_dir / "calibration.json").open("w", encoding="utf-8") as fh:
        json.dump(conformal_margins, fh, indent=2)

    with (version_dir / "metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    latest_pointer = model_dir / "latest.json"
    with latest_pointer.open("w", encoding="utf-8") as fh:
        json.dump({"active_version": version}, fh, indent=2)

    logger.info("Saved model bundle version '%s' to %s", version, version_dir)
    return version_dir


def resolve_active_version(model_dir: Path, configured_version: str = "") -> str:
    """Resolve active model version from env override or trained_models/latest.json."""
    if configured_version:
        return configured_version
    pointer = model_dir / "latest.json"
    if not pointer.exists():
        raise ModelUnavailableError(
            "No trained ML model artifacts found. Run `python scripts/train_models.py` first."
        )
    data = json.loads(pointer.read_text(encoding="utf-8"))
    version = str(data.get("active_version", "")).strip()
    if not version:
        raise ModelUnavailableError("trained_models/latest.json does not specify active_version.")
    return version


def load_model_bundle(model_dir: Path, configured_version: str = "") -> LoadedModelBundle:
    """Load persisted model bundle or raise ModelUnavailableError cleanly."""
    version = resolve_active_version(model_dir, configured_version)
    version_dir = model_dir / version
    required = [
        "preprocessor.joblib",
        "views_models.joblib",
        "engagement_models.joblib",
        "calibration.json",
        "metrics.json",
    ]
    missing = [name for name in required if not (version_dir / name).exists()]
    if missing:
        raise ModelUnavailableError(
            f"Model bundle '{version}' is incomplete; missing files: {missing}."
        )

    try:
        preprocessor = joblib.load(version_dir / "preprocessor.joblib")
        views_models = joblib.load(version_dir / "views_models.joblib")
        engagement_models = joblib.load(version_dir / "engagement_models.joblib")
        margins = json.loads((version_dir / "calibration.json").read_text(encoding="utf-8"))
        metrics = json.loads((version_dir / "metrics.json").read_text(encoding="utf-8"))
    except Exception as exc:
        raise ModelUnavailableError(
            f"Failed to load model bundle '{version}': {exc}"
        ) from exc

    return LoadedModelBundle(
        version=version,
        preprocessor=preprocessor,
        views_models=views_models,
        engagement_models=engagement_models,
        conformal_margins=margins,
        metrics=metrics,
        trained_on_synthetic_data=bool(metrics.get("trained_on_synthetic_data", True)),
    )
