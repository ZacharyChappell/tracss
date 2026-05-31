"""QC report construction and writing for TraCSS."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from tracss.io.outputs import write_json, write_table
from tracss.qc.failure_modes import (
    QCFlagMaps,
    QCThresholds,
    add_feature_qc_flags,
    add_profile_qc_flags,
    feature_qc_summary,
    make_skeleton_qc_flags,
    summarise_qc_flags,
)


@dataclass(frozen=True)
class QCIssue:
    """One QC issue for reports."""

    severity: str
    code: str
    message: str
    count: int | None = None
    fraction: float | None = None


@dataclass(frozen=True)
class SubjectQCReport:
    """Subject-level TraCSS QC report."""

    subject_id: str
    passed: bool
    thresholds: QCThresholds
    summary: dict[str, Any]
    issues: tuple[QCIssue, ...]
    skeleton_flag_summary: pd.DataFrame | None
    feature_qc_table: pd.DataFrame
    profile_qc_table: pd.DataFrame | None

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-safe report metadata."""

        return {
            "subject_id": self.subject_id,
            "passed": self.passed,
            "thresholds": asdict(self.thresholds),
            "summary": self.summary,
            "issues": [asdict(issue) for issue in self.issues],
        }


@dataclass(frozen=True)
class QCOutputPaths:
    """Paths written by ``write_subject_qc_report``."""

    metadata_json: Path
    feature_qc_tsv: Path
    skeleton_flags_tsv: Path | None
    profile_qc_tsv: Path | None


def build_subject_qc_report(
    *,
    subject_id: str,
    feature_table: pd.DataFrame,
    profile_table: pd.DataFrame | None = None,
    skeleton: ArrayLike | None = None,
    normals: ArrayLike | None = None,
    mask: ArrayLike | None = None,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    thresholds: QCThresholds | None = None,
) -> SubjectQCReport:
    """Build a subject-level QC report from TraCSS outputs."""

    cfg = QCThresholds() if thresholds is None else thresholds

    feature_qc = add_feature_qc_flags(feature_table, thresholds=cfg)
    profile_qc = (
        add_profile_qc_flags(profile_table, thresholds=cfg)
        if profile_table is not None
        else None
    )

    skeleton_flags: QCFlagMaps | None = None
    skeleton_summary: pd.DataFrame | None = None
    if skeleton is not None:
        skeleton_flags = make_skeleton_qc_flags(
            skeleton,
            mask=mask,
            normals=normals,
            spacing=spacing,
            thresholds=cfg,
        )
        skeleton_summary = summarise_qc_flags(
            skeleton_flags.as_dict(),
            denominator_mask=skeleton_flags.skeleton,
        )

    summary = _build_summary(
        feature_qc=feature_qc,
        profile_qc=profile_qc,
        skeleton_summary=skeleton_summary,
    )
    issues = _build_issues(summary, thresholds=cfg)
    passed = not any(issue.severity == "error" for issue in issues)

    return SubjectQCReport(
        subject_id=subject_id,
        passed=passed,
        thresholds=cfg,
        summary=summary,
        issues=tuple(issues),
        skeleton_flag_summary=skeleton_summary,
        feature_qc_table=feature_qc,
        profile_qc_table=profile_qc,
    )


def write_subject_qc_report(
    report: SubjectQCReport,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
) -> QCOutputPaths:
    """Write a subject-level QC report to JSON and TSV files."""

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    metadata_json = out / "qc_report.json"
    feature_qc_tsv = out / "feature_qc.tsv"
    skeleton_flags_tsv = out / "skeleton_flag_summary.tsv"
    profile_qc_tsv = out / "profile_qc.tsv"

    write_json(report.to_dict(), metadata_json, overwrite=overwrite)
    write_table(report.feature_qc_table, feature_qc_tsv, overwrite=overwrite)

    written_skeleton = None
    if report.skeleton_flag_summary is not None:
        write_table(
            report.skeleton_flag_summary,
            skeleton_flags_tsv,
            overwrite=overwrite,
        )
        written_skeleton = skeleton_flags_tsv

    written_profile = None
    if report.profile_qc_table is not None:
        write_table(report.profile_qc_table, profile_qc_tsv, overwrite=overwrite)
        written_profile = profile_qc_tsv

    return QCOutputPaths(
        metadata_json=metadata_json,
        feature_qc_tsv=feature_qc_tsv,
        skeleton_flags_tsv=written_skeleton,
        profile_qc_tsv=written_profile,
    )


def _build_summary(
    *,
    feature_qc: pd.DataFrame,
    profile_qc: pd.DataFrame | None,
    skeleton_summary: pd.DataFrame | None,
) -> dict[str, Any]:
    summary: dict[str, Any] = feature_qc_summary(feature_qc)

    if profile_qc is not None and not profile_qc.empty:
        summary["n_profile_rows"] = int(len(profile_qc))
        summary["profile_failure_fraction"] = float(profile_qc["qc_any_failure"].mean())
        summary["profile_mean_valid_fraction"] = float(
            profile_qc["valid_fraction"].mean()
        )
    else:
        summary["n_profile_rows"] = 0
        summary["profile_failure_fraction"] = np.nan
        summary["profile_mean_valid_fraction"] = np.nan

    if skeleton_summary is not None:
        for _, row in skeleton_summary.iterrows():
            flag = str(row["flag"])
            summary[f"skeleton_{flag}_count"] = int(row["n_flag"])
            summary[f"skeleton_{flag}_fraction"] = float(row["fraction"])

    return summary


def _build_issues(
    summary: dict[str, Any],
    *,
    thresholds: QCThresholds,
) -> list[QCIssue]:
    issues: list[QCIssue] = []

    feature_failure = _finite_float(summary.get("feature_failure_fraction"))
    if feature_failure > thresholds.warn_feature_failure_fraction:
        issues.append(
            QCIssue(
                severity="error",
                code="high_feature_failure_fraction",
                message=(
                    "Feature-level QC failure fraction exceeds threshold: "
                    f"{feature_failure:.3f} > "
                    f"{thresholds.warn_feature_failure_fraction:.3f}."
                ),
                fraction=feature_failure,
            )
        )

    profile_failure = _finite_float(summary.get("profile_failure_fraction"))
    if profile_failure > thresholds.warn_feature_failure_fraction:
        issues.append(
            QCIssue(
                severity="warning",
                code="high_profile_failure_fraction",
                message=(
                    "Profile-level QC failure fraction exceeds threshold: "
                    f"{profile_failure:.3f} > "
                    f"{thresholds.warn_feature_failure_fraction:.3f}."
                ),
                fraction=profile_failure,
            )
        )

    endpoint_fraction = _finite_float(summary.get("skeleton_endpoint_fraction"))
    if endpoint_fraction > thresholds.warn_endpoint_fraction:
        issues.append(
            QCIssue(
                severity="warning",
                code="high_endpoint_fraction",
                message=(
                    "Endpoint fraction exceeds threshold: "
                    f"{endpoint_fraction:.3f} > "
                    f"{thresholds.warn_endpoint_fraction:.3f}."
                ),
                fraction=endpoint_fraction,
            )
        )

    junction_fraction = _finite_float(summary.get("skeleton_junction_fraction"))
    if junction_fraction > thresholds.warn_junction_fraction:
        issues.append(
            QCIssue(
                severity="warning",
                code="high_junction_fraction",
                message=(
                    "Junction fraction exceeds threshold: "
                    f"{junction_fraction:.3f} > "
                    f"{thresholds.warn_junction_fraction:.3f}."
                ),
                fraction=junction_fraction,
            )
        )

    invalid_normal_fraction = _finite_float(
        summary.get("skeleton_invalid_normal_fraction")
    )
    if invalid_normal_fraction > 0:
        issues.append(
            QCIssue(
                severity="error",
                code="invalid_skeleton_normals",
                message=(
                    "One or more skeleton voxels have invalid normal vectors: "
                    f"fraction={invalid_normal_fraction:.3f}."
                ),
                fraction=invalid_normal_fraction,
            )
        )

    boundary_fraction = _finite_float(
        summary.get("skeleton_boundary_proximity_fraction")
    )
    if boundary_fraction > 0:
        issues.append(
            QCIssue(
                severity="warning",
                code="skeleton_boundary_proximity",
                message=(
                    "One or more skeleton voxels are close to the mask boundary: "
                    f"fraction={boundary_fraction:.3f}."
                ),
                fraction=boundary_fraction,
            )
        )

    return issues


def _finite_float(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not np.isfinite(out):
        return 0.0
    return out
