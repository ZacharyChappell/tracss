"""Group-level TraCSS workflow."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import pandas as pd

from tracss.io import (
    TraCSSManifest,
    collect_subject_feature_tables,
    provenance_payload,
    read_manifest,
    write_json,
    write_table,
)
from tracss.workflows.subject import (
    SubjectWorkflowConfig,
    SubjectWorkflowResult,
    run_subject_tracss,
)

OnError = Literal["raise", "continue"]


@dataclass(frozen=True)
class GroupWorkflowConfig:
    """Configuration for group-level TraCSS execution."""

    subject_config: SubjectWorkflowConfig = SubjectWorkflowConfig()
    on_error: OnError = "raise"
    write_group_outputs: bool = True

    def __post_init__(self) -> None:
        if self.on_error not in {"raise", "continue"}:
            raise ValueError("on_error must be 'raise' or 'continue'.")


@dataclass(frozen=True)
class GroupWorkflowFailure:
    """One failed subject workflow."""

    subject_id: str
    error_type: str
    message: str


@dataclass(frozen=True)
class GroupWorkflowResult:
    """Result of a group workflow run."""

    output_root: Path
    subject_results: tuple[SubjectWorkflowResult, ...]
    failures: tuple[GroupWorkflowFailure, ...]
    feature_table: pd.DataFrame | None
    profile_table: pd.DataFrame | None
    group_metadata: dict


def run_group_tracss(
    manifest: TraCSSManifest | str | Path,
    *,
    output_root: str | Path,
    config: GroupWorkflowConfig | None = None,
    overwrite: bool = False,
) -> GroupWorkflowResult:
    """Run TraCSS over all subjects in a manifest."""

    cfg = GroupWorkflowConfig() if config is None else config
    manifest_obj = (
        read_manifest(manifest) if isinstance(manifest, (str, Path)) else manifest
    )

    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)

    subject_results: list[SubjectWorkflowResult] = []
    failures: list[GroupWorkflowFailure] = []

    for record in manifest_obj.records:
        try:
            result = run_subject_tracss(
                record,
                output_root=root / "subjects",
                config=cfg.subject_config,
                overwrite=overwrite,
            )
            subject_results.append(result)
        except Exception as exc:  # noqa: BLE001 - user-facing batch report
            if cfg.on_error == "raise":
                raise
            failures.append(
                GroupWorkflowFailure(
                    subject_id=record.subject_id,
                    error_type=type(exc).__name__,
                    message=str(exc),
                )
            )

    feature_table = _combine_tables(
        [result.feature_table for result in subject_results],
    )
    profile_table = _combine_tables(
        [result.profile_table for result in subject_results],
    )

    group_metadata = provenance_payload(
        config={
            "workflow": "group",
            "group_config": {
                "on_error": cfg.on_error,
                "write_group_outputs": cfg.write_group_outputs,
                "subject_config": {
                    **asdict(cfg.subject_config),
                    "feature_config": asdict(cfg.subject_config.feature_config),
                },
            },
        },
        extra={
            "n_subjects_requested": len(manifest_obj.records),
            "n_subjects_completed": len(subject_results),
            "n_subjects_failed": len(failures),
            "scalar_maps": manifest_obj.scalar_map_names(),
            "manifest_path": str(manifest_obj.path)
            if manifest_obj.path is not None
            else None,
        },
    )

    if cfg.write_group_outputs:
        group_dir = root / "group"
        tables_dir = group_dir / "tables"
        metadata_dir = group_dir / "metadata"
        tables_dir.mkdir(parents=True, exist_ok=True)
        metadata_dir.mkdir(parents=True, exist_ok=True)

        if feature_table is not None:
            write_table(
                feature_table,
                tables_dir / "features.tsv",
                overwrite=overwrite,
            )
        if profile_table is not None:
            write_table(
                profile_table,
                tables_dir / "profiles.tsv",
                overwrite=overwrite,
            )
        if failures:
            write_table(
                pd.DataFrame([asdict(failure) for failure in failures]),
                tables_dir / "failures.tsv",
                overwrite=overwrite,
            )
        write_json(
            group_metadata,
            metadata_dir / "group_metadata.json",
            overwrite=overwrite,
        )

    return GroupWorkflowResult(
        output_root=root,
        subject_results=tuple(subject_results),
        failures=tuple(failures),
        feature_table=feature_table,
        profile_table=profile_table,
        group_metadata=group_metadata,
    )


def collect_group_features(output_root: str | Path) -> pd.DataFrame:
    """Collect subject-level feature outputs from a group workflow directory."""

    return collect_subject_feature_tables(Path(output_root) / "subjects")


def _combine_tables(tables: list[pd.DataFrame]) -> pd.DataFrame | None:
    if not tables:
        return None
    return pd.concat(tables, axis=0, ignore_index=True)
