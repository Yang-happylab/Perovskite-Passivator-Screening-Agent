"""Read-only loader for the formal full-pool prediction landscape.

The workstation uses this module only to place a single-molecule result in
the latest *validated* ``run_pipeline`` result.  It does not treat a historic
CSV as a single-molecule cache and never writes prediction outputs.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ...core.recommendation_run import RecommendationRunError, validate_recommendation_run
from ...paths import output_version, prediction_output_root


PREDICTION_FILE = "candidate_predictions_raw.csv"


@dataclass(frozen=True)
class LandscapePoint:
    """One formally predicted pool molecule, reduced to display-only fields."""

    mol_id: str
    strength: float
    stability: float
    risk_level: str


@dataclass(frozen=True)
class PredictionLandscape:
    """A validated formal prediction run ready for a two-dimensional plot."""

    run_dir: Path
    completed_at: str
    candidate_rows: int
    points: tuple[LandscapePoint, ...]


class PredictionLandscapeError(RuntimeError):
    """Raised when no valid formal all-pool prediction data can be read."""


def _as_float(value: object, *, field: str, row_number: int) -> float:
    try:
        result = float(str(value))
    except (TypeError, ValueError) as exc:
        raise PredictionLandscapeError(
            f"Prediction row {row_number} has no finite {field} value"
        ) from exc
    if result != result or result in {float("inf"), float("-inf")}:
        raise PredictionLandscapeError(
            f"Prediction row {row_number} has no finite {field} value"
        )
    return result


def _load_points(path: Path) -> tuple[LandscapePoint, ...]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {
                "mol_id",
                "pred_strength_mean",
                "pred_stability_mean",
                "ad_risk_level",
                "prediction_status",
            }
            headers = set(reader.fieldnames or ())
            missing = sorted(required - headers)
            if missing:
                raise PredictionLandscapeError(
                    f"Formal prediction CSV is missing columns: {', '.join(missing)}"
                )
            points: list[LandscapePoint] = []
            for row_number, row in enumerate(reader, start=2):
                if str(row.get("prediction_status", "")).strip() != "eligible":
                    continue
                points.append(
                    LandscapePoint(
                        mol_id=str(row.get("mol_id", "")).strip(),
                        strength=_as_float(
                            row.get("pred_strength_mean"),
                            field="pred_strength_mean",
                            row_number=row_number,
                        ),
                        stability=_as_float(
                            row.get("pred_stability_mean"),
                            field="pred_stability_mean",
                            row_number=row_number,
                        ),
                        risk_level=str(row.get("ad_risk_level", "unknown")).strip().lower(),
                    )
                )
    except OSError as exc:
        raise PredictionLandscapeError(f"Formal prediction CSV is unreadable: {path}") from exc
    if not points:
        raise PredictionLandscapeError(f"Formal prediction CSV has no eligible rows: {path}")
    return tuple(points)


def load_landscape_from_run(run_dir: Path, manifest: dict[str, Any]) -> PredictionLandscape:
    """Load a run only after its caller has checked the run contract."""

    directory = Path(run_dir).resolve()
    return PredictionLandscape(
        run_dir=directory,
        completed_at=str(manifest.get("completed_at", "")).strip(),
        candidate_rows=int(manifest.get("candidate_rows", 0)),
        points=_load_points(directory / PREDICTION_FILE),
    )


def latest_prediction_landscape(
    root: Path | None = None,
    *,
    validator: Callable[[Path], dict[str, Any]] = validate_recommendation_run,
) -> PredictionLandscape:
    """Return the newest complete current-contract formal prediction landscape.

    Each candidate is validated before reading.  A directory name, an image,
    or a CSV by itself is never enough to identify a result as current.
    """

    output_root = (root or prediction_output_root()).resolve()
    candidates = sorted(
        (path for path in output_root.glob("run_*") if path.is_dir()),
        key=lambda path: (output_version(path), path.stat().st_mtime),
        reverse=True,
    )
    rejected: list[str] = []
    for candidate in candidates:
        try:
            manifest = validator(candidate)
            return load_landscape_from_run(candidate, manifest)
        except (OSError, RecommendationRunError, PredictionLandscapeError, ValueError) as exc:
            rejected.append(f"{candidate.name}: {exc}")
    detail = f" Newest rejection: {rejected[0]}" if rejected else ""
    raise PredictionLandscapeError(
        f"No current complete formal prediction run found under {output_root}.{detail}"
    )
