"""Output writing and provenance utilities for TraCSS."""

from __future__ import annotations

import json
import platform
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from tracss.io.manifests import SubjectRecord, safe_name


@dataclass(frozen=True)
class OutputLayout:
    """Standard output paths for one TraCSS subject run."""

    root: Path
    subject_dir: Path
    images_dir: Path
    tables_dir: Path
    qc_dir: Path
    logs_dir: Path
    metadata_path: Path
    feature_table_path: Path
    profile_table_path: Path

    def as_dict(self) -> dict[str, str]:
        """Return stringified paths."""

        return {key: str(value) for key, value in asdict(self).items()}


def make_subject_output_layout(
    output_root: str | Path,
    subject: SubjectRecord | str,
    *,
    create: bool = True,
) -> OutputLayout:
    """Create the standard output layout for one subject."""

    root = Path(output_root)
    subject_name = (
        subject.safe_output_id
        if isinstance(subject, SubjectRecord)
        else safe_name(subject)
    )
    subject_dir = root / subject_name
    layout = OutputLayout(
        root=root,
        subject_dir=subject_dir,
        images_dir=subject_dir / "images",
        tables_dir=subject_dir / "tables",
        qc_dir=subject_dir / "qc",
        logs_dir=subject_dir / "logs",
        metadata_path=subject_dir / "metadata.json",
        feature_table_path=subject_dir / "tables" / "features.tsv",
        profile_table_path=subject_dir / "tables" / "profiles.tsv",
    )

    if create:
        for directory in (
            layout.subject_dir,
            layout.images_dir,
            layout.tables_dir,
            layout.qc_dir,
            layout.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    return layout


def write_table(
    table: pd.DataFrame,
    path: str | Path,
    *,
    overwrite: bool = False,
    index: bool = False,
) -> Path:
    """Write a table to TSV or CSV, selected by suffix."""

    if not isinstance(table, pd.DataFrame):
        raise TypeError("table must be a pandas DataFrame.")

    p = Path(path)
    if p.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite table: {p}")
    p.parent.mkdir(parents=True, exist_ok=True)

    suffix = p.suffix.lower()
    if suffix == ".csv":
        table.to_csv(p, index=index)
    else:
        table.to_csv(p, sep="\t", index=index)
    return p


def read_table(path: str | Path) -> pd.DataFrame:
    """Read a CSV/TSV table by suffix."""

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Table does not exist: {p}")

    if p.suffix.lower() == ".csv":
        return pd.read_csv(p)
    return pd.read_csv(p, sep="\t")


def write_json(
    payload: Mapping[str, Any],
    path: str | Path,
    *,
    overwrite: bool = False,
    indent: int = 2,
) -> Path:
    """Write JSON with stable formatting."""

    p = Path(path)
    if p.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite JSON file: {p}")
    p.parent.mkdir(parents=True, exist_ok=True)

    with p.open("w", encoding="utf-8") as handle:
        json.dump(_json_safe(payload), handle, indent=indent, sort_keys=True)
        handle.write("\n")
    return p


def read_json(path: str | Path) -> dict[str, Any]:
    """Read a JSON object."""

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"JSON file does not exist: {p}")
    with p.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {p}.")
    return payload


def provenance_payload(
    *,
    command: str | None = None,
    config: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return lightweight provenance metadata for a run."""

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "command": command,
        "config": dict(config) if config is not None else None,
    }
    if extra:
        payload.update(dict(extra))
    return payload


def write_subject_outputs(
    *,
    output_root: str | Path,
    subject: SubjectRecord | str,
    feature_table: pd.DataFrame | None = None,
    profile_table: pd.DataFrame | None = None,
    metadata: Mapping[str, Any] | None = None,
    overwrite: bool = False,
) -> OutputLayout:
    """Write standard subject-level table and metadata outputs."""

    layout = make_subject_output_layout(output_root, subject, create=True)

    if feature_table is not None:
        write_table(feature_table, layout.feature_table_path, overwrite=overwrite)
    if profile_table is not None:
        write_table(profile_table, layout.profile_table_path, overwrite=overwrite)
    if metadata is not None:
        write_json(metadata, layout.metadata_path, overwrite=overwrite)

    return layout


def collect_subject_feature_tables(
    output_root: str | Path,
    *,
    filename: str = "features.tsv",
    subject_column: str = "subject_output_id",
) -> pd.DataFrame:
    """Collect subject-level feature tables from a standard output tree."""

    root = Path(output_root)
    if not root.exists():
        raise FileNotFoundError(f"Output root does not exist: {root}")

    frames = []
    for path in sorted(root.glob(f"*/tables/{filename}")):
        table = read_table(path)
        table.insert(0, subject_column, path.parents[1].name)
        frames.append(table)

    if not frames:
        raise FileNotFoundError(f"No subject feature tables found under {root}.")
    return pd.concat(frames, axis=0, ignore_index=True)


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        try:
            return value.item()
        except ValueError:
            pass
    return value
