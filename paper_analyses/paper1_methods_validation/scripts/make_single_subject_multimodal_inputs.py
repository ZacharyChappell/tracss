#!/usr/bin/env python3
"""Prepare a local single-subject multimodal TraCSS manifest and config.

This helper scans a processed imaging directory for commonly used white-matter
MRI maps, checks that selected images share a grid, writes a subject manifest,
and creates a matching config for the Paper 1 single-subject workflow.

Typical use:
    scripts=paper_analyses/paper1_methods_validation/scripts
    python $scripts/make_single_subject_multimodal_inputs.py \
        --data-root /path/to/processed_maps \
        --space MNI \
        --subject-id demo_subject \
        --overwrite

Explicit maps can be supplied when a dataset uses non-standard names:
    python $scripts/make_single_subject_multimodal_inputs.py \
        --data-root /path/to/processed_maps \
        --reference-image sub-001/MNI/FA.nii.gz \
        --mask-image sub-001/MNI/wm_mask.nii.gz \
        --scalar-map FA=sub-001/MNI/FA.nii.gz \
        --scalar-map MD=sub-001/MNI/MD.nii.gz \
        --scalar-map QSM=sub-001/MNI/QSM.nii.gz \
        --subject-id sub-001 \
        --overwrite
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class CandidateMap:
    """Candidate image with one canonical output name and several path patterns."""

    name: str
    patterns: tuple[Path, ...]
    role: str


@dataclass(frozen=True)
class ImageInfo:
    """Small image-grid summary used for compatibility checks."""

    path: Path
    shape: tuple[int, ...]
    affine: np.ndarray
    voxel_sizes: tuple[float, ...]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create a local TraCSS manifest/config from a processed "
            "single-subject MRI directory."
        )
    )
    parser.add_argument(
        "--data-root",
        required=True,
        help="Root directory containing processed subject images.",
    )
    parser.add_argument(
        "--space",
        default="MNI",
        help=(
            "Image-space folder name used when searching standard layouts "
            "(default: MNI)."
        ),
    )
    parser.add_argument(
        "--subject-id",
        default="demo_subject",
        help="Subject label to write into the local config and manifest.",
    )
    parser.add_argument(
        "--reference-image",
        default=None,
        help=(
            "Optional reference image path. Relative paths are resolved under "
            "--data-root."
        ),
    )
    parser.add_argument(
        "--mask-image",
        default=None,
        help=(
            "Optional mask or tissue-probability image path. Relative paths "
            "are resolved under --data-root."
        ),
    )
    parser.add_argument(
        "--skeleton-image",
        default=None,
        help=(
            "Optional skeleton image path. When omitted, a straight in-mask "
            "demonstration skeleton is created."
        ),
    )
    parser.add_argument(
        "--scalar-map",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help=(
            "Additional scalar map to include. May be repeated. Relative paths "
            "are resolved under --data-root."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="local/single_subject_multimodal_inputs",
        help="Local directory for generated mask, skeleton, and inventory files.",
    )
    parser.add_argument(
        "--manifest-out",
        default="local/single_subject_multimodal_manifest.tsv",
        help="Local manifest path to write.",
    )
    parser.add_argument(
        "--config-out",
        default="local/single_subject_multimodal.yml",
        help="Local config path to write.",
    )
    parser.add_argument(
        "--paper-output-root",
        default=(
            "paper_analyses/paper1_methods_validation/outputs/single_subject_multimodal"
        ),
        help="Output root used by run_single_subject_multimodal.py.",
    )
    parser.add_argument(
        "--min-maps",
        type=int,
        default=2,
        help="Minimum number of scalar maps required to write the manifest.",
    )
    parser.add_argument(
        "--mask-threshold",
        type=float,
        default=0.5,
        help=(
            "Threshold used when converting an existing mask or tissue-probability "
            "image into the local binary analysis mask."
        ),
    )
    parser.add_argument(
        "--demo-skeleton-axis",
        choices=("i", "j", "k"),
        default="k",
        help=(
            "Array axis along which to create a straight single-path "
            "demonstration skeleton when --skeleton-image is not supplied."
        ),
    )
    parser.add_argument(
        "--demo-skeleton-min-length",
        type=int,
        default=32,
        help="Minimum voxel length for the generated demonstration skeleton.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow existing manifest, config, mask, and skeleton files to be replaced",
    )
    return parser


def path_patterns(
    stem: str,
    *,
    subject_id: str,
    space: str,
) -> tuple[Path, ...]:
    """Return common processed-imaging paths for one map stem."""

    subject_variants = (
        subject_id,
        f"sub-{subject_id}",
    )
    filenames = (
        f"{stem}.nii.gz",
        f"{stem}.nii",
        *(f"{prefix}_{stem}.nii.gz" for prefix in subject_variants),
        *(f"{prefix}_{stem}.nii" for prefix in subject_variants),
    )

    directories = (
        Path("."),
        Path(space),
        Path(stem),
        Path(space) / stem,
        *(Path(prefix) for prefix in subject_variants),
        *(Path(prefix) / space for prefix in subject_variants),
        *(Path(prefix) / stem for prefix in subject_variants),
        *(Path(prefix) / space / stem for prefix in subject_variants),
    )

    patterns: list[Path] = []
    seen: set[Path] = set()
    for directory in directories:
        for filename in filenames:
            candidate = directory / filename
            if candidate not in seen:
                patterns.append(candidate)
                seen.add(candidate)

    return tuple(patterns)


def make_candidate(
    name: str,
    stems: Sequence[str],
    *,
    role: str,
    subject_id: str,
    space: str,
) -> CandidateMap:
    patterns: list[Path] = []
    seen: set[Path] = set()
    for stem in stems:
        for pattern in path_patterns(stem, subject_id=subject_id, space=space):
            if pattern not in seen:
                patterns.append(pattern)
                seen.add(pattern)
    return CandidateMap(name=name, patterns=tuple(patterns), role=role)


def default_candidates(
    *,
    subject_id: str,
    space: str,
) -> tuple[list[CandidateMap], list[CandidateMap], list[CandidateMap]]:
    """Return generic processed-MRI candidates for reference, mask, and scalar maps."""

    reference = [
        make_candidate(
            "FA",
            ("FA", "dti_FA", "fwdti_FA"),
            role="reference",
            subject_id=subject_id,
            space=space,
        ),
        make_candidate(
            "T1w",
            ("T1w_brain", "T1_brain", "T1w", "T1"),
            role="reference",
            subject_id=subject_id,
            space=space,
        ),
    ]

    masks = [
        make_candidate(
            "wm_mask",
            ("wm_mask", "white_matter_mask", "WM_mask", "brain_wm_mask"),
            role="mask",
            subject_id=subject_id,
            space=space,
        ),
        make_candidate(
            "wm_probability",
            ("T1_brain_pve_2", "wm_pve", "WM_PVE", "white_matter_pve"),
            role="mask",
            subject_id=subject_id,
            space=space,
        ),
        make_candidate(
            "brain_mask",
            ("brain_mask", "nodif_brain_mask", "FA_mask"),
            role="mask",
            subject_id=subject_id,
            space=space,
        ),
    ]

    scalars = [
        make_candidate(
            "FA",
            ("FA", "dti_FA", "fwdti_FA"),
            role="scalar",
            subject_id=subject_id,
            space=space,
        ),
        make_candidate(
            "MD",
            ("MD", "dti_MD", "fwdti_MD"),
            role="scalar",
            subject_id=subject_id,
            space=space,
        ),
        make_candidate(
            "AD",
            ("AD", "dti_AD", "dti_L1", "fwdti_AD"),
            role="scalar",
            subject_id=subject_id,
            space=space,
        ),
        make_candidate(
            "RD",
            ("RD", "dti_RD", "fwdti_RD"),
            role="scalar",
            subject_id=subject_id,
            space=space,
        ),
        make_candidate(
            "FW",
            ("FW", "FWV", "fwdti_FW", "fwdti_FWV", "free_water"),
            role="scalar",
            subject_id=subject_id,
            space=space,
        ),
        make_candidate(
            "QSM",
            ("QSM", "qsm", "susceptibility", "chi"),
            role="scalar",
            subject_id=subject_id,
            space=space,
        ),
        make_candidate(
            "R2star",
            ("R2star", "R2_star", "R2s", "R2star_map"),
            role="scalar",
            subject_id=subject_id,
            space=space,
        ),
        make_candidate(
            "MT",
            ("MT", "MTR", "MTsat", "magnetisation_transfer"),
            role="scalar",
            subject_id=subject_id,
            space=space,
        ),
        make_candidate(
            "WM_PVE",
            ("T1_brain_pve_2", "wm_pve", "WM_PVE", "white_matter_pve"),
            role="scalar",
            subject_id=subject_id,
            space=space,
        ),
        make_candidate(
            "lesion_distance",
            ("lesion_distance", "distance_to_lesion"),
            role="scalar",
            subject_id=subject_id,
            space=space,
        ),
    ]

    return reference, masks, scalars


def explicit_candidate(
    *,
    name: str,
    path: Path,
    role: str,
) -> CandidateMap:
    return CandidateMap(name=name, patterns=(path,), role=role)


def parse_scalar_map_argument(value: str) -> CandidateMap:
    if "=" not in value:
        raise ValueError(
            "--scalar-map must be supplied as NAME=PATH, for example "
            "FA=sub-001/MNI/FA.nii.gz"
        )
    name, path = value.split("=", 1)
    name = name.strip()
    path = path.strip()
    if not name or not path:
        raise ValueError(f"Invalid --scalar-map value: {value!r}")
    return explicit_candidate(name=name, path=Path(path), role="scalar")


def resolve_under_root(root: Path, path: Path) -> Path:
    path = path.expanduser()
    if path.is_absolute():
        return path
    return root / path


def display_path(path: Path, *, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        try:
            return str(path.relative_to(REPO_ROOT))
        except ValueError:
            return str(path)


def load_image_info(path: Path) -> ImageInfo:
    image = nib.load(str(path))
    header = image.header
    zooms = tuple(float(x) for x in header.get_zooms()[:3])
    return ImageInfo(
        path=path,
        shape=tuple(int(x) for x in image.shape[:3]),
        affine=np.asarray(image.affine, dtype=float),
        voxel_sizes=zooms,
    )


def same_grid(a: ImageInfo, b: ImageInfo, *, atol: float = 1e-4) -> bool:
    return a.shape == b.shape and np.allclose(a.affine, b.affine, atol=atol)


def first_existing(
    root: Path,
    candidates: Iterable[CandidateMap],
) -> tuple[CandidateMap, Path, ImageInfo, Path] | None:
    checked: set[Path] = set()
    for candidate in candidates:
        for pattern in candidate.patterns:
            path = resolve_under_root(root, pattern)
            if path in checked:
                continue
            checked.add(path)

            if path.exists() and path.stat().st_size > 0:
                try:
                    info = load_image_info(path)
                except Exception:
                    continue
                return candidate, path, info, pattern
    return None


def image_row(
    *,
    candidate: CandidateMap,
    selected_path: Path | None,
    candidate_path: Path,
    root: Path,
    included: bool,
    reason: str,
    info: ImageInfo | None = None,
) -> dict[str, str]:
    shape = ""
    voxel_sizes = ""
    if info is not None:
        shape = "x".join(str(x) for x in info.shape)
        voxel_sizes = ",".join(f"{x:.6g}" for x in info.voxel_sizes)

    return {
        "map_name": candidate.name,
        "role": candidate.role,
        "candidate_path": str(candidate_path),
        "selected_path": display_path(selected_path, root=root)
        if selected_path is not None
        else "",
        "included": "1" if included else "0",
        "reason": reason,
        "shape": shape,
        "voxel_sizes": voxel_sizes,
    }


def collect_scalar_maps(
    root: Path,
    candidates: Iterable[CandidateMap],
    reference_info: ImageInfo,
) -> tuple[list[tuple[CandidateMap, Path, ImageInfo]], list[dict[str, str]]]:
    included: list[tuple[CandidateMap, Path, ImageInfo]] = []
    inventory: list[dict[str, str]] = []
    seen_names: set[str] = set()

    for candidate in candidates:
        selected = first_existing(root, [candidate])
        if selected is None:
            first_pattern = candidate.patterns[0] if candidate.patterns else Path("")
            inventory.append(
                image_row(
                    candidate=candidate,
                    selected_path=None,
                    candidate_path=first_pattern,
                    root=root,
                    included=False,
                    reason="missing",
                )
            )
            continue

        selected_candidate, path, info, pattern = selected
        if selected_candidate.name in seen_names:
            inventory.append(
                image_row(
                    candidate=selected_candidate,
                    selected_path=path,
                    candidate_path=pattern,
                    root=root,
                    included=False,
                    reason="duplicate_map_name",
                    info=info,
                )
            )
            continue

        if not same_grid(reference_info, info):
            inventory.append(
                image_row(
                    candidate=selected_candidate,
                    selected_path=path,
                    candidate_path=pattern,
                    root=root,
                    included=False,
                    reason="grid_mismatch",
                    info=info,
                )
            )
            continue

        included.append((selected_candidate, path, info))
        seen_names.add(selected_candidate.name)
        inventory.append(
            image_row(
                candidate=selected_candidate,
                selected_path=path,
                candidate_path=pattern,
                root=root,
                included=True,
                reason="ok",
                info=info,
            )
        )

    return included, inventory


def write_binary_mask(
    *,
    mask: np.ndarray,
    reference_path: Path,
    output_path: Path,
    overwrite: bool,
) -> Path:
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"{output_path} exists; pass --overwrite to replace it.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    reference_img = nib.load(str(reference_path))
    mask_img = nib.Nifti1Image(
        mask.astype(np.uint8),
        reference_img.affine,
        reference_img.header,
    )
    mask_img.set_data_dtype(np.uint8)
    nib.save(mask_img, str(output_path))
    return output_path


def choose_or_create_mask(
    *,
    root: Path,
    mask_candidates: Iterable[CandidateMap],
    explicit_mask: Path | None,
    reference_path: Path,
    reference_info: ImageInfo,
    scalar_paths: list[Path],
    output_dir: Path,
    threshold: float,
    overwrite: bool,
) -> tuple[Path, list[dict[str, str]]]:
    inventory: list[dict[str, str]] = []
    output_dir.mkdir(parents=True, exist_ok=True)
    mask_out = output_dir / "analysis_mask.nii.gz"

    selected: tuple[CandidateMap, Path, ImageInfo, Path] | None = None
    if explicit_mask is not None:
        candidate = explicit_candidate(
            name="analysis_mask", path=explicit_mask, role="mask"
        )
        path = resolve_under_root(root, explicit_mask)
        info = load_image_info(path)
        selected = (candidate, path, info, explicit_mask)
    else:
        selected = first_existing(root, mask_candidates)

    if selected is not None:
        candidate, path, info, pattern = selected
        if same_grid(reference_info, info):
            mask_data = np.asanyarray(nib.load(str(path)).dataobj)
            mask = np.isfinite(mask_data) & (mask_data > threshold)
            write_binary_mask(
                mask=mask,
                reference_path=reference_path,
                output_path=mask_out,
                overwrite=overwrite,
            )
            inventory.append(
                image_row(
                    candidate=candidate,
                    selected_path=path,
                    candidate_path=pattern,
                    root=root,
                    included=True,
                    reason=f"thresholded_at_{threshold:g}",
                    info=info,
                )
            )
            return mask_out, inventory

        inventory.append(
            image_row(
                candidate=candidate,
                selected_path=path,
                candidate_path=pattern,
                root=root,
                included=False,
                reason="grid_mismatch",
                info=info,
            )
        )

    reference_img = nib.load(str(reference_path))
    reference_data = np.asanyarray(reference_img.dataobj)
    mask = np.isfinite(reference_data) & (reference_data != 0)

    for scalar_path in scalar_paths:
        scalar = np.asanyarray(nib.load(str(scalar_path)).dataobj)
        mask &= np.isfinite(scalar)

    write_binary_mask(
        mask=mask,
        reference_path=reference_path,
        output_path=mask_out,
        overwrite=overwrite,
    )

    inventory.append(
        {
            "map_name": "analysis_mask",
            "role": "mask",
            "candidate_path": "",
            "selected_path": display_path(mask_out, root=root),
            "included": "1",
            "reason": "created_from_finite_reference_and_scalar_maps",
            "shape": "x".join(str(x) for x in reference_info.shape),
            "voxel_sizes": ",".join(f"{x:.6g}" for x in reference_info.voxel_sizes),
        }
    )
    return mask_out, inventory


def longest_true_run(values: np.ndarray) -> tuple[int, int]:
    """Return [start, stop) indices for the longest contiguous True run."""

    best_start = 0
    best_stop = 0
    current_start: int | None = None

    for index, value in enumerate(values.astype(bool)):
        if value and current_start is None:
            current_start = index
        elif not value and current_start is not None:
            if index - current_start > best_stop - best_start:
                best_start = current_start
                best_stop = index
            current_start = None

    if (
        current_start is not None
        and len(values) - current_start > best_stop - best_start
    ):
        best_start = current_start
        best_stop = len(values)

    return best_start, best_stop


def make_straight_demo_skeleton(
    *,
    mask_path: Path,
    reference_path: Path,
    output_dir: Path,
    axis_name: str,
    min_length: int,
    overwrite: bool,
) -> tuple[Path, dict[str, str]]:
    """Create an unbranched demonstration skeleton inside the analysis mask."""

    axis_lookup = {"i": 0, "j": 1, "k": 2}
    axis = axis_lookup[axis_name]

    output_dir.mkdir(parents=True, exist_ok=True)
    skeleton_out = output_dir / f"demo_single_path_skeleton_axis_{axis_name}.nii.gz"
    if skeleton_out.exists() and not overwrite:
        raise FileExistsError(f"{skeleton_out} exists; pass --overwrite to replace it.")

    mask_img = nib.load(str(mask_path))
    reference_img = nib.load(str(reference_path))
    mask = np.asanyarray(mask_img.dataobj).astype(bool)

    best_run = (0, 0)
    best_other: tuple[int, int] | None = None

    other_axes = [idx for idx in range(3) if idx != axis]
    for first in range(mask.shape[other_axes[0]]):
        for second in range(mask.shape[other_axes[1]]):
            slicer: list[object] = [slice(None), slice(None), slice(None)]
            slicer[other_axes[0]] = first
            slicer[other_axes[1]] = second
            line = mask[tuple(slicer)]
            start, stop = longest_true_run(line)
            if stop - start > best_run[1] - best_run[0]:
                best_run = (start, stop)
                best_other = (first, second)

    if best_other is None or best_run[1] - best_run[0] < min_length:
        raise RuntimeError(
            "Could not find a sufficiently long straight in-mask path for "
            f"axis={axis_name!r}; best length was {best_run[1] - best_run[0]}."
        )

    skeleton = np.zeros(mask.shape, dtype=np.uint8)
    slicer = [slice(None), slice(None), slice(None)]
    slicer[axis] = slice(best_run[0], best_run[1])
    slicer[other_axes[0]] = best_other[0]
    slicer[other_axes[1]] = best_other[1]
    skeleton[tuple(slicer)] = 1

    image = nib.Nifti1Image(
        skeleton,
        reference_img.affine,
        reference_img.header,
    )
    image.set_data_dtype(np.uint8)
    nib.save(image, str(skeleton_out))

    row = {
        "map_name": "demo_single_path_skeleton",
        "role": "skeleton",
        "candidate_path": "",
        "selected_path": display_path(skeleton_out, root=REPO_ROOT),
        "included": "1",
        "reason": (
            f"created_longest_straight_in_mask_axis_{axis_name}_"
            f"length_{best_run[1] - best_run[0]}"
        ),
        "shape": "x".join(str(x) for x in skeleton.shape),
        "voxel_sizes": ",".join(
            f"{x:.6g}" for x in reference_img.header.get_zooms()[:3]
        ),
    }
    return skeleton_out, row


def choose_skeleton(
    *,
    root: Path,
    explicit_skeleton: Path | None,
    reference_info: ImageInfo,
    mask_path: Path,
    reference_path: Path,
    output_dir: Path,
    axis_name: str,
    min_length: int,
    overwrite: bool,
) -> tuple[Path, dict[str, str]]:
    if explicit_skeleton is None:
        return make_straight_demo_skeleton(
            mask_path=mask_path,
            reference_path=reference_path,
            output_dir=output_dir,
            axis_name=axis_name,
            min_length=min_length,
            overwrite=overwrite,
        )

    path = resolve_under_root(root, explicit_skeleton)
    info = load_image_info(path)
    if not same_grid(reference_info, info):
        raise RuntimeError(f"Skeleton image does not match reference grid: {path}")

    row = image_row(
        candidate=explicit_candidate(
            name="provided_skeleton",
            path=explicit_skeleton,
            role="skeleton",
        ),
        selected_path=path,
        candidate_path=explicit_skeleton,
        root=root,
        included=True,
        reason="provided",
        info=info,
    )
    return path, row


def write_manifest(
    *,
    path: Path,
    subject_id: str,
    reference_image: Path,
    mask_image: Path,
    skeleton_image: Path,
    scalar_maps: list[tuple[CandidateMap, Path, ImageInfo]],
    overwrite: bool,
) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass --overwrite to replace it.")

    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "subject_id",
        "reference_image",
        "mask_image",
        "skeleton_image",
    ]
    columns.extend(f"scalar:{candidate.name}" for candidate, _, _ in scalar_maps)

    row = {
        "subject_id": subject_id,
        "reference_image": str(reference_image.resolve()),
        "mask_image": str(mask_image.resolve()),
        "skeleton_image": str(skeleton_image.resolve()),
    }
    for candidate, scalar_path, _ in scalar_maps:
        row[f"scalar:{candidate.name}"] = str(scalar_path.resolve())

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=columns,
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerow(row)


def write_config(
    *,
    path: Path,
    subject_id: str,
    manifest: Path,
    output_root: Path,
    skeleton_strategy: str,
    overwrite: bool,
) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass --overwrite to replace it.")

    path.parent.mkdir(parents=True, exist_ok=True)
    config = {
        "analysis": "single_subject_multimodal_demo",
        "input": {
            "subject_id": subject_id,
            "manifest": str(manifest),
        },
        "output": {
            "root": str(output_root),
            "overwrite": True,
        },
        "workflow": {
            "skeleton_strategy": skeleton_strategy,
            "normal_strategy": "frame_graph",
            "sampling_radius_mm": 5.0,
            "sampling_step_mm": 0.5,
            "interpolation_order": 1,
            "skeleton_threshold": 0.2,
            "skeleton_min_distance_mm": 1.0,
            "normal_sigma_mm": 1.0,
            "max_frame_twist_degrees": 45.0,
            "graph_connectivity": 26,
            "graph_exclude_junction_samples": True,
            "graph_min_sample_nodes": 2,
            "min_gradient": 1.0e-8,
            "min_curvature": 1.0e-10,
            "write_outputs": True,
            "write_qc_outputs": True,
            "feature_config": {
                "edge_strategy": "valid_extent",
                "min_valid_fraction": 0.5,
                "include_distribution_features": True,
                "include_polarity_features": True,
            },
            "qc_thresholds": {
                "min_valid_fraction": 0.8,
                "min_profile_width_mm": 1.0,
                "warn_feature_failure_fraction": 0.1,
            },
        },
        "figures": {
            "enabled": True,
            "formats": ["png"],
        },
    }

    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def write_inventory(path: Path, rows: list[dict[str, str]], overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass --overwrite to replace it.")

    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "map_name",
        "role",
        "candidate_path",
        "selected_path",
        "included",
        "reason",
        "shape",
        "voxel_sizes",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=columns,
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    data_root = Path(args.data_root).expanduser().resolve()
    if not data_root.exists():
        raise FileNotFoundError(f"Data root not found: {data_root}")

    output_dir = (REPO_ROOT / args.output_dir).resolve()
    manifest_out = REPO_ROOT / args.manifest_out
    config_out = REPO_ROOT / args.config_out
    paper_output_root = REPO_ROOT / args.paper_output_root

    reference_candidates, mask_candidates, scalar_candidates = default_candidates(
        subject_id=args.subject_id,
        space=args.space,
    )

    if args.reference_image is not None:
        reference_candidates = [
            explicit_candidate(
                name="reference",
                path=Path(args.reference_image),
                role="reference",
            )
        ]

    scalar_candidates = [
        *scalar_candidates,
        *(parse_scalar_map_argument(value) for value in args.scalar_map),
    ]

    selected_reference = first_existing(data_root, reference_candidates)
    if selected_reference is None:
        raise RuntimeError(
            "No usable reference image found. Supply --reference-image or use "
            "--scalar-map/--space values matching the processed image layout."
        )

    reference_candidate, reference_path, reference_info, reference_pattern = (
        selected_reference
    )
    scalar_maps, scalar_inventory = collect_scalar_maps(
        data_root,
        scalar_candidates,
        reference_info,
    )

    if len(scalar_maps) < args.min_maps:
        names = ", ".join(candidate.name for candidate, _, _ in scalar_maps) or "none"
        raise RuntimeError(
            f"Only {len(scalar_maps)} scalar maps passed checks ({names}); "
            f"minimum required is {args.min_maps}."
        )

    mask_path, mask_inventory = choose_or_create_mask(
        root=data_root,
        mask_candidates=mask_candidates,
        explicit_mask=Path(args.mask_image) if args.mask_image else None,
        reference_path=reference_path,
        reference_info=reference_info,
        scalar_paths=[path for _, path, _ in scalar_maps],
        output_dir=output_dir,
        threshold=args.mask_threshold,
        overwrite=args.overwrite,
    )

    skeleton_path, skeleton_inventory = choose_skeleton(
        root=data_root,
        explicit_skeleton=Path(args.skeleton_image) if args.skeleton_image else None,
        reference_info=reference_info,
        mask_path=mask_path,
        reference_path=reference_path,
        output_dir=output_dir,
        axis_name=args.demo_skeleton_axis,
        min_length=args.demo_skeleton_min_length,
        overwrite=args.overwrite,
    )

    reference_inventory = [
        image_row(
            candidate=reference_candidate,
            selected_path=reference_path,
            candidate_path=reference_pattern,
            root=data_root,
            included=True,
            reason="ok",
            info=reference_info,
        )
    ]

    inventory_rows = (
        reference_inventory + mask_inventory + [skeleton_inventory] + scalar_inventory
    )
    inventory_out = output_dir / "input_inventory.tsv"

    write_manifest(
        path=manifest_out,
        subject_id=args.subject_id,
        reference_image=reference_path,
        mask_image=mask_path,
        skeleton_image=skeleton_path,
        scalar_maps=scalar_maps,
        overwrite=args.overwrite,
    )
    write_config(
        path=config_out,
        subject_id=args.subject_id,
        manifest=manifest_out,
        output_root=paper_output_root,
        skeleton_strategy="provided",
        overwrite=args.overwrite,
    )
    write_inventory(inventory_out, inventory_rows, args.overwrite)

    included = [candidate.name for candidate, _, _ in scalar_maps]
    print(f"Wrote manifest: {manifest_out}")
    print(f"Wrote config:   {config_out}")
    print(f"Wrote inventory:{inventory_out}")
    print(f"Reference:      {display_path(reference_path, root=data_root)}")
    print(f"Mask:           {display_path(mask_path, root=REPO_ROOT)}")
    print(f"Skeleton:       {display_path(skeleton_path, root=REPO_ROOT)}")
    print(f"Scalar maps:    {', '.join(included)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
