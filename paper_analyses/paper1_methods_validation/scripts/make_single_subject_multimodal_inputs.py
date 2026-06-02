#!/usr/bin/env python3
# ruff: noqa: E501
"""Prepare private single-subject multimodal inputs for the TraCSS paper demo.

Typical use:
    python path/to/make_single_subject_multimodal_inputs.py \
        --data-root /mnt/h/ZC \
        --space mni \
        --subject-id single_subject_demo \
        --overwrite
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class CandidateMap:
    name: str
    relative_path: Path
    role: str


@dataclass(frozen=True)
class ImageInfo:
    path: Path
    shape: tuple[int, ...]
    affine: np.ndarray
    voxel_sizes: tuple[float, ...]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create a private TraCSS manifest/config from a processed "
            "single-subject imaging tree."
        )
    )
    parser.add_argument(
        "--data-root",
        required=True,
        help="Root of the processed brain-imaging archive, e.g. /mnt/h/.../ZC.",
    )
    parser.add_argument(
        "--space",
        choices=("mni", "dmri"),
        default="mni",
        help="Processed image-space preset to use.",
    )
    parser.add_argument(
        "--subject-id",
        default="single_subject_demo",
        help="De-identified subject label to write into local config/manifest.",
    )
    parser.add_argument(
        "--output-dir",
        default="local/single_subject_multimodal_inputs",
        help="Private local directory for generated mask and inventory.",
    )
    parser.add_argument(
        "--manifest-out",
        default="local/single_subject_multimodal_manifest.tsv",
        help="Private manifest path to write.",
    )
    parser.add_argument(
        "--config-out",
        default="local/single_subject_multimodal.yml",
        help="Private config path to write.",
    )
    parser.add_argument(
        "--paper-output-root",
        default="paper_analyses/paper1_methods_validation/outputs/single_subject_multimodal",
        help="Output root used by run_single_subject_multimodal.py.",
    )
    parser.add_argument(
        "--min-maps",
        type=int,
        default=2,
        help="Minimum number of scalar maps required to write the manifest.",
    )
    parser.add_argument(
        "--demo-skeleton-axis",
        choices=("i", "j", "k"),
        default="k",
        help=(
            "Array axis along which to create the private straight "
            "single-path demonstration skeleton."
        ),
    )
    parser.add_argument(
        "--demo-skeleton-min-length",
        type=int,
        default=32,
        help="Minimum voxel length for the private demo skeleton.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow existing local manifest/config/mask files to be replaced.",
    )
    return parser


def candidate_maps(
    space: str,
) -> tuple[list[CandidateMap], list[CandidateMap], list[CandidateMap]]:
    """Return reference, mask, and scalar-map candidates for a processed tree."""

    if space == "mni":
        reference = [
            CandidateMap(
                "magnitude", Path("ZC/MMMM/MNI/magnitude.nii.gz"), "reference"
            ),
            CandidateMap("R2_star", Path("ZC/MMMM/MNI/R2_star.nii.gz"), "reference"),
        ]
        mask: list[CandidateMap] = []
        scalars = [
            CandidateMap("AI", Path("ZC/MMMM/MNI/AI.nii.gz"), "scalar"),
            CandidateMap("FO", Path("ZC/MMMM/MNI/FO.nii.gz"), "scalar"),
            CandidateMap("R2_star", Path("ZC/MMMM/MNI/R2_star.nii.gz"), "scalar"),
            CandidateMap("chi_NDI", Path("ZC/MMMM/MNI/chi_NDI.nii.gz"), "scalar"),
            CandidateMap("chi_TKD", Path("ZC/MMMM/MNI/chi_TKD.nii.gz"), "scalar"),
            CandidateMap("magnitude", Path("ZC/MMMM/MNI/magnitude.nii.gz"), "scalar"),
            CandidateMap("phase", Path("ZC/MMMM/MNI/phase.nii.gz"), "scalar"),
        ]
        return reference, mask, scalars

    reference = [
        CandidateMap("dti_FA", Path("dMRI/6_dti/dti_FA.nii.gz"), "reference"),
        CandidateMap(
            "dti_FA_curated", Path("ZC/2_dMRI/eddy/dti_FA.nii.gz"), "reference"
        ),
    ]
    mask = [
        CandidateMap(
            "b0_brain_mask",
            Path("dMRI/2_b0_dmri/MMMM_ZC_b0_topup_unwarped_mean_brain_mask.nii.gz"),
            "mask",
        ),
        CandidateMap(
            "nodif_brain_mask",
            Path("ZC/2_dMRI/bedpostX/nodif_brain_mask.nii.gz"),
            "mask",
        ),
    ]
    scalars = [
        CandidateMap("dti_FA", Path("dMRI/6_dti/dti_FA.nii.gz"), "scalar"),
        CandidateMap("dti_MD", Path("dMRI/6_dti/dti_MD.nii.gz"), "scalar"),
        CandidateMap("dti_L1", Path("dMRI/6_dti/dti_L1.nii.gz"), "scalar"),
        CandidateMap("dti_L2", Path("dMRI/6_dti/dti_L2.nii.gz"), "scalar"),
        CandidateMap("dti_L3", Path("dMRI/6_dti/dti_L3.nii.gz"), "scalar"),
        CandidateMap("fwdti_FA", Path("dMRI/MAP/fwdti_FA.nii"), "scalar"),
        CandidateMap("fwdti_MD", Path("dMRI/MAP/fwdti_MD.nii"), "scalar"),
        CandidateMap("fwdti_RD", Path("dMRI/MAP/fwdti_RD.nii"), "scalar"),
        CandidateMap("fwdti_AD", Path("dMRI/MAP/fwdti_AD.nii"), "scalar"),
        CandidateMap("fwdti_FW_volume", Path("dMRI/MAP/fwdti_FW_volume.nii"), "scalar"),
    ]
    return reference, mask, scalars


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
    root: Path, candidates: Iterable[CandidateMap]
) -> tuple[CandidateMap, Path, ImageInfo] | None:
    for candidate in candidates:
        path = root / candidate.relative_path
        if path.exists() and path.stat().st_size > 0:
            try:
                info = load_image_info(path)
            except Exception:
                continue
            return candidate, path, info
    return None


def collect_scalar_maps(
    root: Path,
    candidates: Iterable[CandidateMap],
    reference_info: ImageInfo,
) -> tuple[list[tuple[CandidateMap, Path, ImageInfo]], list[dict[str, str]]]:
    included: list[tuple[CandidateMap, Path, ImageInfo]] = []
    inventory: list[dict[str, str]] = []
    seen_names: set[str] = set()

    for candidate in candidates:
        path = root / candidate.relative_path
        row = {
            "map_name": candidate.name,
            "role": candidate.role,
            "relative_path": str(candidate.relative_path),
            "absolute_path": str(path.resolve()) if path.exists() else str(path),
            "included": "0",
            "reason": "",
            "shape": "",
            "voxel_sizes": "",
        }

        if candidate.name in seen_names:
            row["reason"] = "duplicate_map_name"
            inventory.append(row)
            continue

        if not path.exists():
            row["reason"] = "missing"
            inventory.append(row)
            continue

        if path.stat().st_size == 0:
            row["reason"] = "zero_byte"
            inventory.append(row)
            continue

        try:
            info = load_image_info(path)
        except Exception as exc:
            row["reason"] = f"load_failed:{type(exc).__name__}"
            inventory.append(row)
            continue

        row["shape"] = "x".join(str(x) for x in info.shape)
        row["voxel_sizes"] = ",".join(f"{x:.6g}" for x in info.voxel_sizes)

        if not same_grid(reference_info, info):
            row["reason"] = "grid_mismatch"
            inventory.append(row)
            continue

        row["included"] = "1"
        row["reason"] = "ok"
        included.append((candidate, path, info))
        seen_names.add(candidate.name)
        inventory.append(row)

    return included, inventory


def choose_or_create_mask(
    *,
    root: Path,
    mask_candidates: Iterable[CandidateMap],
    reference_path: Path,
    reference_info: ImageInfo,
    scalar_paths: list[Path],
    output_dir: Path,
    overwrite: bool,
) -> tuple[Path, list[dict[str, str]]]:
    inventory: list[dict[str, str]] = []

    existing = first_existing(root, mask_candidates)
    if existing is not None:
        candidate, path, info = existing
        inventory.append(
            {
                "map_name": candidate.name,
                "role": "mask",
                "relative_path": str(candidate.relative_path),
                "absolute_path": str(path.resolve()),
                "included": "1" if same_grid(reference_info, info) else "0",
                "reason": "ok" if same_grid(reference_info, info) else "grid_mismatch",
                "shape": "x".join(str(x) for x in info.shape),
                "voxel_sizes": ",".join(f"{x:.6g}" for x in info.voxel_sizes),
            }
        )
        if same_grid(reference_info, info):
            return path, inventory

    output_dir.mkdir(parents=True, exist_ok=True)
    mask_out = output_dir / "derived_valid_intersection_mask.nii.gz"
    if mask_out.exists() and not overwrite:
        raise FileExistsError(f"{mask_out} exists; pass --overwrite to replace it.")

    reference_img = nib.load(str(reference_path))
    reference_data = np.asanyarray(reference_img.dataobj)
    mask = np.isfinite(reference_data) & (reference_data != 0)

    for scalar_path in scalar_paths:
        scalar = np.asanyarray(nib.load(str(scalar_path)).dataobj)
        mask &= np.isfinite(scalar)

    mask_img = nib.Nifti1Image(
        mask.astype(np.uint8), reference_img.affine, reference_img.header
    )
    mask_img.set_data_dtype(np.uint8)
    nib.save(mask_img, str(mask_out))

    inventory.append(
        {
            "map_name": "derived_valid_intersection_mask",
            "role": "mask",
            "relative_path": str(
                mask_out.relative_to(REPO_ROOT)
                if mask_out.is_relative_to(REPO_ROOT)
                else mask_out
            ),
            "absolute_path": str(mask_out.resolve()),
            "included": "1",
            "reason": "created_from_finite_nonzero_reference_and_finite_scalars",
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
    """Create a private unbranched path skeleton inside a valid mask.

    This is a smoke-test/demo skeleton, not an anatomical tract definition.
    It avoids feeding a whole-brain mask skeleton into signed graph frames.
    """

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
        "relative_path": str(
            skeleton_out.relative_to(REPO_ROOT)
            if skeleton_out.is_relative_to(REPO_ROOT)
            else skeleton_out
        ),
        "absolute_path": str(skeleton_out.resolve()),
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
            handle, fieldnames=columns, delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerow(row)


def write_config(
    *,
    path: Path,
    subject_id: str,
    manifest: Path,
    output_root: Path,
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
            "skeleton_strategy": "provided",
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
        "relative_path",
        "absolute_path",
        "included",
        "reason",
        "shape",
        "voxel_sizes",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=columns, delimiter="\t", lineterminator="\n"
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

    reference_candidates, mask_candidates, scalar_candidates = candidate_maps(
        args.space
    )
    selected_reference = first_existing(data_root, reference_candidates)
    if selected_reference is None:
        raise RuntimeError(f"No usable reference image found for preset: {args.space}")

    reference_candidate, reference_path, reference_info = selected_reference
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
        reference_path=reference_path,
        reference_info=reference_info,
        scalar_paths=[path for _, path, _ in scalar_maps],
        output_dir=output_dir,
        overwrite=args.overwrite,
    )
    skeleton_path, skeleton_inventory = make_straight_demo_skeleton(
        mask_path=mask_path,
        reference_path=reference_path,
        output_dir=output_dir,
        axis_name=args.demo_skeleton_axis,
        min_length=args.demo_skeleton_min_length,
        overwrite=args.overwrite,
    )

    reference_inventory = [
        {
            "map_name": reference_candidate.name,
            "role": "reference",
            "relative_path": str(reference_candidate.relative_path),
            "absolute_path": str(reference_path.resolve()),
            "included": "1",
            "reason": "ok",
            "shape": "x".join(str(x) for x in reference_info.shape),
            "voxel_sizes": ",".join(f"{x:.6g}" for x in reference_info.voxel_sizes),
        }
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
        overwrite=args.overwrite,
    )
    write_inventory(inventory_out, inventory_rows, args.overwrite)

    included = [candidate.name for candidate, _, _ in scalar_maps]
    print(f"Wrote manifest: {manifest_out}")
    print(f"Wrote config:   {config_out}")
    print(f"Wrote inventory:{inventory_out}")
    print(f"Reference:      {reference_path}")
    print(f"Mask:           {mask_path}")
    print(f"Skeleton:       {skeleton_path}")
    print(f"Scalar maps:    {', '.join(included)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
