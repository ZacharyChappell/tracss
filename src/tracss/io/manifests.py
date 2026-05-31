"""Manifest handling for TraCSS subject/group processing."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

REQUIRED_MANIFEST_COLUMNS = ("subject_id", "reference_image", "mask_image")
RESERVED_COLUMNS = {
    "subject_id",
    "reference_image",
    "mask_image",
    "skeleton_image",
    "normal_i_image",
    "normal_j_image",
    "normal_k_image",
    "output_id",
}


@dataclass(frozen=True)
class SubjectRecord:
    """One subject row from a TraCSS manifest."""

    subject_id: str
    reference_image: Path
    mask_image: Path
    scalar_maps: dict[str, Path]
    skeleton_image: Path | None = None
    normal_i_image: Path | None = None
    normal_j_image: Path | None = None
    normal_k_image: Path | None = None
    output_id: str | None = None
    row_index: int | None = None

    @property
    def safe_output_id(self) -> str:
        """Filesystem-safe output identifier."""

        return self.output_id or safe_name(self.subject_id)


@dataclass(frozen=True)
class TraCSSManifest:
    """Validated group manifest."""

    table: pd.DataFrame
    records: tuple[SubjectRecord, ...]
    path: Path | None = None

    def __len__(self) -> int:
        return len(self.records)

    def scalar_map_names(self) -> tuple[str, ...]:
        """Return scalar-map names present in the manifest."""

        names: set[str] = set()
        for record in self.records:
            names.update(record.scalar_maps)
        return tuple(sorted(names))


def safe_name(value: str) -> str:
    """Return a conservative filesystem-safe name."""

    text = str(value).strip()
    if not text:
        raise ValueError("Cannot create a safe name from an empty value.")
    allowed = []
    for char in text:
        if char.isalnum() or char in {"-", "_", "."}:
            allowed.append(char)
        else:
            allowed.append("_")
    out = "".join(allowed).strip("._")
    if not out:
        raise ValueError(f"Value {value!r} has no filesystem-safe characters.")
    return out


def read_manifest(
    path: str | Path,
    *,
    base_dir: str | Path | None = None,
    require_exists: bool = True,
) -> TraCSSManifest:
    """Read and validate a TSV/CSV manifest."""

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Manifest file does not exist: {p}")

    if p.suffix.lower() == ".csv":
        table = pd.read_csv(p)
    else:
        table = pd.read_csv(p, sep="\t")

    if base_dir is None:
        resolved_base = p.parent
    else:
        resolved_base = Path(base_dir)

    return manifest_from_dataframe(
        table,
        base_dir=resolved_base,
        require_exists=require_exists,
        path=p,
    )


def write_manifest(
    records: Iterable[SubjectRecord] | pd.DataFrame,
    path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Write a manifest to TSV."""

    p = Path(path)
    if p.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite manifest: {p}")
    p.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(records, pd.DataFrame):
        table = records
    else:
        table = records_to_dataframe(records)

    table.to_csv(p, sep="\t", index=False)
    return p


def records_to_dataframe(records: Iterable[SubjectRecord]) -> pd.DataFrame:
    """Convert subject records to a manifest DataFrame."""

    rows = []
    for record in records:
        row: dict[str, str] = {
            "subject_id": record.subject_id,
            "reference_image": str(record.reference_image),
            "mask_image": str(record.mask_image),
        }
        if record.output_id is not None:
            row["output_id"] = record.output_id
        if record.skeleton_image is not None:
            row["skeleton_image"] = str(record.skeleton_image)
        if record.normal_i_image is not None:
            row["normal_i_image"] = str(record.normal_i_image)
        if record.normal_j_image is not None:
            row["normal_j_image"] = str(record.normal_j_image)
        if record.normal_k_image is not None:
            row["normal_k_image"] = str(record.normal_k_image)
        for name, scalar_path in record.scalar_maps.items():
            row[f"scalar:{name}"] = str(scalar_path)
        rows.append(row)
    return pd.DataFrame.from_records(rows)


def manifest_from_dataframe(
    table: pd.DataFrame,
    *,
    base_dir: str | Path | None = None,
    require_exists: bool = True,
    path: str | Path | None = None,
) -> TraCSSManifest:
    """Validate a manifest DataFrame and build subject records.

    Scalar-map columns must be named ``scalar:<name>``.
    """

    if not isinstance(table, pd.DataFrame):
        raise TypeError("table must be a pandas DataFrame.")
    if table.empty:
        raise ValueError("Manifest table is empty.")

    missing = [col for col in REQUIRED_MANIFEST_COLUMNS if col not in table.columns]
    if missing:
        raise ValueError(f"Manifest is missing required columns: {missing}")

    scalar_columns = [col for col in table.columns if col.startswith("scalar:")]
    if not scalar_columns:
        raise ValueError("Manifest must contain at least one scalar:<name> column.")

    subject_ids = table["subject_id"].astype(str)
    if subject_ids.str.strip().eq("").any():
        raise ValueError("Manifest contains empty subject_id values.")
    if subject_ids.duplicated().any():
        duplicated = sorted(subject_ids[subject_ids.duplicated()].unique())
        raise ValueError(f"Manifest contains duplicated subject IDs: {duplicated}")

    base = Path(".") if base_dir is None else Path(base_dir)
    records: list[SubjectRecord] = []

    for row_index, row in table.reset_index(drop=True).iterrows():
        scalar_maps = {}
        for col in scalar_columns:
            name = col.split(":", 1)[1].strip()
            if not name:
                raise ValueError(f"Invalid scalar column name: {col!r}")
            value = row[col]
            if pd.isna(value) or str(value).strip() == "":
                continue
            scalar_maps[name] = _resolve_manifest_path(value, base)

        if not scalar_maps:
            raise ValueError(
                f"Manifest row {row_index} has no populated scalar:<name> columns."
            )

        record = SubjectRecord(
            subject_id=str(row["subject_id"]),
            reference_image=_resolve_manifest_path(row["reference_image"], base),
            mask_image=_resolve_manifest_path(row["mask_image"], base),
            scalar_maps=scalar_maps,
            skeleton_image=_optional_path(row, "skeleton_image", base),
            normal_i_image=_optional_path(row, "normal_i_image", base),
            normal_j_image=_optional_path(row, "normal_j_image", base),
            normal_k_image=_optional_path(row, "normal_k_image", base),
            output_id=_optional_str(row, "output_id"),
            row_index=int(row_index),
        )
        if require_exists:
            validate_record_paths_exist(record)
        records.append(record)

    return TraCSSManifest(
        table=table.copy(),
        records=tuple(records),
        path=Path(path) if path is not None else None,
    )


def validate_record_paths_exist(record: SubjectRecord) -> None:
    """Check that all paths referenced by a subject record exist."""

    paths = [
        record.reference_image,
        record.mask_image,
        record.skeleton_image,
        record.normal_i_image,
        record.normal_j_image,
        record.normal_k_image,
        *record.scalar_maps.values(),
    ]
    missing = [path for path in paths if path is not None and not path.exists()]
    if missing:
        formatted = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(
            f"Subject {record.subject_id!r} references missing files: {formatted}"
        )


def infer_scalar_columns(columns: Iterable[str]) -> tuple[str, ...]:
    """Infer scalar-map names from manifest column names."""

    names = []
    for col in columns:
        if col.startswith("scalar:"):
            name = col.split(":", 1)[1].strip()
            if name:
                names.append(name)
    return tuple(names)


def make_single_subject_manifest(
    *,
    subject_id: str,
    reference_image: str | Path,
    mask_image: str | Path,
    scalar_maps: Mapping[str, str | Path],
    output_id: str | None = None,
) -> TraCSSManifest:
    """Build a one-subject manifest from explicit paths."""

    record = SubjectRecord(
        subject_id=subject_id,
        reference_image=Path(reference_image),
        mask_image=Path(mask_image),
        scalar_maps={name: Path(path) for name, path in scalar_maps.items()},
        output_id=output_id,
        row_index=0,
    )
    table = records_to_dataframe([record])
    return TraCSSManifest(table=table, records=(record,), path=None)


def _resolve_manifest_path(value: object, base_dir: Path) -> Path:
    if pd.isna(value):
        raise ValueError("Required manifest path value is missing.")
    p = Path(str(value))
    if p.is_absolute():
        return p
    return base_dir / p


def _optional_path(row: pd.Series, column: str, base_dir: Path) -> Path | None:
    if column not in row.index:
        return None
    value = row[column]
    if pd.isna(value) or str(value).strip() == "":
        return None
    return _resolve_manifest_path(value, base_dir)


def _optional_str(row: pd.Series, column: str) -> str | None:
    if column not in row.index:
        return None
    value = row[column]
    if pd.isna(value) or str(value).strip() == "":
        return None
    return safe_name(str(value))
