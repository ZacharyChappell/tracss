"""Subject-level TraCSS workflow.

This module is a thin orchestration layer that loads a subject record, validates image geometry, constructs or reads a skeleton support, estimates or reads local sampling directions,
 samples scalar maps, extracts features, and writes standard outputs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from tracss.core import (
    FeatureExtractionConfig,
    ProfileSamples,
    build_graph_segment_frames,
    build_reference_guided_frame,
    describe_skeleton,
    estimate_normals_from_gradient,
    estimate_normals_from_hessian,
    estimate_normals_from_reference,
    extract_features_for_maps,
    frame_quality_summary,
    make_offsets_mm,
    normals_at_coordinates,
    order_single_path_skeleton,
    profiles_to_long_dataframe,
    sample_multiple_maps,
    skeleton_from_mask,
    skeleton_from_scalar_ridge,
)
from tracss.io import (
    LoadedImage,
    OutputLayout,
    SubjectRecord,
    assert_same_grid,
    load_mask,
    load_nifti,
    provenance_payload,
    write_subject_outputs,
)
from tracss.qc import (
    QCThresholds,
    SubjectQCReport,
    build_subject_qc_report,
    write_subject_qc_report,
)

SkeletonStrategy = Literal["mask", "ridge", "provided"]
NormalStrategy = Literal[
    "frame",
    "frame_graph",
    "reference",
    "gradient",
    "hessian",
    "provided",
]
InterpolationOrder = Literal[0, 1, 2, 3, 4, 5]


@dataclass(frozen=True)
class SubjectWorkflowConfig:
    """Configuration for one subject-level TraCSS run."""

    skeleton_strategy: SkeletonStrategy = "mask"
    normal_strategy: NormalStrategy = "reference"
    frame_reference_axes: tuple[tuple[float, float, float], ...] = (
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 0.0),
    )
    max_frame_twist_degrees: float = 45.0
    graph_connectivity: int = 26
    graph_exclude_junction_samples: bool = True
    graph_min_sample_nodes: int = 2
    sampling_radius_mm: float = 6.0
    sampling_step_mm: float = 0.5
    interpolation_order: InterpolationOrder = 1
    skeleton_threshold: float | None = None
    skeleton_min_distance_mm: float = 0.0
    normal_sigma_mm: float = 1.0
    min_gradient: float = 1e-8
    min_curvature: float = 1e-10
    feature_config: FeatureExtractionConfig = field(
        default_factory=FeatureExtractionConfig
    )
    qc_thresholds: QCThresholds = field(default_factory=QCThresholds)
    write_outputs: bool = True
    write_qc_outputs: bool = True

    def __post_init__(self) -> None:
        if self.skeleton_strategy not in {"mask", "ridge", "provided"}:
            raise ValueError(
                "skeleton_strategy must be 'mask', 'ridge', or 'provided'."
            )
        if self.normal_strategy not in {
            "frame",
            "frame_graph",
            "reference",
            "gradient",
            "hessian",
            "provided",
        }:
            raise ValueError(
                "normal_strategy must be 'frame', 'frame_graph', 'reference', "
                "'gradient', 'hessian', or 'provided'."
            )
        if not np.isfinite(self.sampling_radius_mm) or self.sampling_radius_mm < 0:
            raise ValueError("sampling_radius_mm must be finite and non-negative.")
        if not np.isfinite(self.sampling_step_mm) or self.sampling_step_mm <= 0:
            raise ValueError("sampling_step_mm must be finite and positive.")
        if self.interpolation_order not in {0, 1, 2, 3, 4, 5}:
            raise ValueError("interpolation_order must be an integer from 0 to 5.")
        if (
            not np.isfinite(self.skeleton_min_distance_mm)
            or self.skeleton_min_distance_mm < 0
        ):
            raise ValueError(
                "skeleton_min_distance_mm must be finite and non-negative."
            )
        if not np.isfinite(self.normal_sigma_mm) or self.normal_sigma_mm < 0:
            raise ValueError("normal_sigma_mm must be finite and non-negative.")
        if not np.isfinite(self.min_gradient) or self.min_gradient <= 0:
            raise ValueError("min_gradient must be finite and positive.")
        if not np.isfinite(self.min_curvature) or self.min_curvature <= 0:
            raise ValueError("min_curvature must be finite and positive.")
        if (
            not np.isfinite(self.max_frame_twist_degrees)
            or self.max_frame_twist_degrees < 0
        ):
            raise ValueError("max_frame_twist_degrees must be finite and non-negative.")
        if self.graph_connectivity not in {6, 18, 26}:
            raise ValueError("graph_connectivity must be 6, 18, or 26.")
        if self.graph_min_sample_nodes < 1:
            raise ValueError("graph_min_sample_nodes must be positive.")


@dataclass(frozen=True)
class SubjectWorkflowResult:
    """Result of a subject-level workflow run."""

    subject_id: str
    output_layout: OutputLayout | None
    feature_table: pd.DataFrame
    profile_table: pd.DataFrame
    metadata: dict
    qc_report: SubjectQCReport
    skeleton_coordinates: NDArray[np.integer]
    normals: NDArray[np.floating]
    offsets_mm: NDArray[np.floating]


def run_subject_tracss(
    record: SubjectRecord,
    *,
    output_root: str | Path | None = None,
    config: SubjectWorkflowConfig | None = None,
    overwrite: bool = False,
) -> SubjectWorkflowResult:
    """Run TraCSS for one manifest subject record."""

    cfg = SubjectWorkflowConfig() if config is None else config

    reference = load_nifti(record.reference_image, allow_nan=False)
    mask, mask_metadata = load_mask(record.mask_image, allow_empty=False)
    scalar_images = {
        name: load_nifti(path, allow_nan=True)
        for name, path in record.scalar_maps.items()
    }

    assert_same_grid([reference.metadata, mask_metadata, *scalar_images.values()])

    skeleton_mask, skeleton_result = _make_or_load_skeleton(
        record,
        reference=reference,
        mask=mask,
        config=cfg,
    )
    skeleton_coordinates = skeleton_result.coordinates

    frame_metadata: dict[str, object] = {}
    skeleton_annotations = pd.DataFrame()
    if cfg.normal_strategy == "frame":
        (
            skeleton_coordinates,
            normal_field,
            frame_metadata,
            skeleton_annotations,
        ) = _make_frame_normal_field(
            skeleton_mask=skeleton_mask,
            spacing=reference.spacing,
            config=cfg,
        )
        normals = normals_at_coordinates(normal_field, skeleton_coordinates)
    elif cfg.normal_strategy == "frame_graph":
        (
            skeleton_coordinates,
            normal_field,
            frame_metadata,
            skeleton_annotations,
        ) = _make_graph_frame_normal_field(
            skeleton_mask=skeleton_mask,
            spacing=reference.spacing,
            config=cfg,
        )
        normals = normals_at_coordinates(normal_field, skeleton_coordinates)
    else:
        normal_field = _make_or_load_normal_field(
            record,
            reference=reference,
            mask=mask,
            skeleton_mask=skeleton_mask,
            config=cfg,
        )
        normals = normals_at_coordinates(normal_field, skeleton_coordinates)

    offsets_mm = make_offsets_mm(
        radius_mm=cfg.sampling_radius_mm,
        step_mm=cfg.sampling_step_mm,
    )

    profiles_by_map = sample_multiple_maps(
        {name: image.data for name, image in scalar_images.items()},
        skeleton_coordinates=skeleton_coordinates,
        normals=normals,
        offsets_mm=offsets_mm,
        spacing=reference.spacing,
        masks=mask,
        order=int(cfg.interpolation_order),
    )

    feature_table = extract_features_for_maps(
        profiles_by_map,
        config=cfg.feature_config,
    )
    feature_table.insert(0, "subject_id", record.subject_id)

    profile_table = _profiles_by_map_to_dataframe(
        profiles_by_map,
        subject_id=record.subject_id,
    )

    feature_table = _attach_skeleton_annotations(feature_table, skeleton_annotations)
    profile_table = _attach_skeleton_annotations(profile_table, skeleton_annotations)

    metadata = _subject_metadata(
        record=record,
        reference=reference,
        config=cfg,
        skeleton_n=int(skeleton_coordinates.shape[0]),
        scalar_names=tuple(scalar_images),
    )
    if frame_metadata:
        metadata["frame"] = frame_metadata

    qc_report = build_subject_qc_report(
        subject_id=record.subject_id,
        feature_table=feature_table,
        profile_table=profile_table,
        skeleton=skeleton_mask,
        normals=normal_field,
        mask=mask,
        spacing=reference.spacing,
        thresholds=cfg.qc_thresholds,
    )
    metadata["qc_passed"] = qc_report.passed
    metadata["qc_summary"] = qc_report.summary
    metadata["qc_issues"] = [
        {
            "severity": issue.severity,
            "code": issue.code,
            "message": issue.message,
            "count": issue.count,
            "fraction": issue.fraction,
        }
        for issue in qc_report.issues
    ]

    layout: OutputLayout | None = None
    if cfg.write_outputs:
        if output_root is None:
            raise ValueError("output_root is required when write_outputs=True.")
        layout = write_subject_outputs(
            output_root=output_root,
            subject=record,
            feature_table=feature_table,
            profile_table=profile_table,
            metadata=metadata,
            overwrite=overwrite,
        )
        if cfg.write_qc_outputs:
            write_subject_qc_report(
                qc_report,
                layout.qc_dir,
                overwrite=overwrite,
            )

    return SubjectWorkflowResult(
        subject_id=record.subject_id,
        output_layout=layout,
        feature_table=feature_table,
        profile_table=profile_table,
        metadata=metadata,
        qc_report=qc_report,
        skeleton_coordinates=skeleton_coordinates,
        normals=normals,
        offsets_mm=offsets_mm,
    )


def _attach_skeleton_annotations(
    table: pd.DataFrame,
    annotations: pd.DataFrame,
) -> pd.DataFrame:
    """Attach graph/frame segment metadata to profile or feature tables."""

    if annotations.empty:
        return table

    if "skeleton_index" not in table.columns:
        return table

    duplicate_columns = [
        column
        for column in annotations.columns
        if column != "skeleton_index" and column in table.columns
    ]
    clean = table.drop(columns=duplicate_columns) if duplicate_columns else table

    return clean.merge(
        annotations,
        on="skeleton_index",
        how="left",
        validate="many_to_one",
    )


def _make_or_load_skeleton(
    record: SubjectRecord,
    *,
    reference: LoadedImage,
    mask: NDArray[np.bool_],
    config: SubjectWorkflowConfig,
):
    if config.skeleton_strategy == "provided":
        if record.skeleton_image is None:
            raise ValueError(
                "skeleton_strategy='provided' requires record.skeleton_image."
            )
        skeleton_mask, skeleton_metadata = load_mask(
            record.skeleton_image,
            allow_empty=False,
        )
        assert_same_grid([reference.metadata, skeleton_metadata])
        skeleton_result = describe_skeleton(
            skeleton_mask,
            reference=reference.data,
            mask=mask,
            spacing=reference.spacing,
        )
        return skeleton_mask, skeleton_result

    if config.skeleton_strategy == "ridge":
        skeleton_result = skeleton_from_scalar_ridge(
            reference.data,
            spacing=reference.spacing,
            mask=mask,
            threshold=config.skeleton_threshold,
            sigma_mm=max(config.normal_sigma_mm, 1e-6),
        )
        return skeleton_result.skeleton, skeleton_result

    skeleton_result = skeleton_from_mask(
        mask,
        spacing=reference.spacing,
        reference=reference.data,
    )
    skeleton_mask = skeleton_result.skeleton

    if config.skeleton_min_distance_mm > 0:
        distance = skeleton_result.distance_to_background_mm
        skeleton_mask = skeleton_mask & (distance >= config.skeleton_min_distance_mm)
        skeleton_result = describe_skeleton(
            skeleton_mask,
            reference=reference.data,
            mask=mask,
            spacing=reference.spacing,
        )

    return skeleton_mask, skeleton_result


def _make_frame_normal_field(
    *,
    skeleton_mask: NDArray[np.bool_],
    spacing: tuple[float, float, float],
    config: SubjectWorkflowConfig,
) -> tuple[
    NDArray[np.integer],
    NDArray[np.floating],
    dict[str, object],
    pd.DataFrame,
]:
    """Create a stable signed frame axis for a single ordered tract segment."""

    ordered = order_single_path_skeleton(skeleton_mask)
    frame = build_reference_guided_frame(
        ordered.coordinates,
        spacing=spacing,
        reference_axes=config.frame_reference_axes,
    )
    summary = frame_quality_summary(frame)

    max_twist = summary.get("max_twist_angle_degrees", np.nan)
    if np.isfinite(max_twist) and max_twist > config.max_frame_twist_degrees:
        raise ValueError(
            "Stable-frame construction exceeded max_frame_twist_degrees; "
            "signed TraCSS features would be anatomically ambiguous."
        )

    normal_field = np.zeros(skeleton_mask.shape + (3,), dtype=float)
    coords = ordered.coordinates.astype(int)
    normal_field[tuple(coords.T)] = frame.primary_axis

    annotations = pd.DataFrame(
        {
            "skeleton_index": np.arange(frame.n_points, dtype=int),
            "segment_id": np.zeros(frame.n_points, dtype=int),
            "segment_index": np.arange(frame.n_points, dtype=int),
            "graph_node_index": pd.array([pd.NA] * frame.n_points, dtype="Int64"),
            "frame_valid": frame.valid.astype(bool),
            "frame_twist_angle_degrees": frame.twist_angle_degrees,
            "frame_reference_projection_norm": frame.reference_projection_norm,
            "frame_selected_reference_axis": frame.selected_reference_axis,
            "frame_tangent_alignment": frame.tangent_alignment,
        }
    )

    metadata = {
        **summary,
        "strategy": "reference_guided_continuous_frame",
        "requires_ordered_single_path_skeleton": True,
        "reference_axes": [list(axis) for axis in config.frame_reference_axes],
        "start_coordinate": ordered.start_coordinate.tolist(),
        "end_coordinate": ordered.end_coordinate.tolist(),
        "n_ordered_skeleton_points": ordered.n_points,
        "segment_table": [
            {
                "segment_id": 0,
                "n_sample_nodes": int(frame.n_points),
                "start_coordinate": ordered.start_coordinate.tolist(),
                "end_coordinate": ordered.end_coordinate.tolist(),
            }
        ],
    }
    return coords, normal_field, metadata, annotations


def _make_graph_frame_normal_field(
    *,
    skeleton_mask: NDArray[np.bool_],
    spacing: tuple[float, float, float],
    config: SubjectWorkflowConfig,
) -> tuple[
    NDArray[np.integer],
    NDArray[np.floating],
    dict[str, object],
    pd.DataFrame,
]:
    """Create stable signed frame axes over all graph skeleton segments."""

    result = build_graph_segment_frames(
        skeleton_mask,
        spacing=spacing,
        connectivity=config.graph_connectivity,
        reference_axes=config.frame_reference_axes,
        exclude_junction_samples=config.graph_exclude_junction_samples,
        min_sample_nodes=config.graph_min_sample_nodes,
        max_twist_degrees=config.max_frame_twist_degrees,
    )

    frame_table = result.frame_table.copy()
    annotations = pd.DataFrame(
        {
            "skeleton_index": np.arange(len(frame_table), dtype=int),
            "segment_id": frame_table["segment_id"].to_numpy(dtype=int),
            "segment_index": frame_table["frame_index"].to_numpy(dtype=int),
            "graph_node_index": frame_table["node_index"].to_numpy(dtype=int),
            "frame_valid": frame_table["frame_valid"].astype(bool).to_numpy(),
            "frame_twist_angle_degrees": frame_table["twist_angle_degrees"].to_numpy(
                dtype=float
            ),
            "frame_reference_projection_norm": frame_table[
                "reference_projection_norm"
            ].to_numpy(dtype=float),
            "frame_selected_reference_axis": frame_table[
                "selected_reference_axis"
            ].to_numpy(dtype=int),
            "frame_tangent_alignment": frame_table["tangent_alignment"].to_numpy(
                dtype=float
            ),
        }
    )

    metadata = {
        **result.summary,
        "strategy": "reference_guided_graph_segment_frames",
        "requires_segmented_skeleton_graph": True,
        "reference_axes": [list(axis) for axis in config.frame_reference_axes],
        "segment_table": result.segment_table.to_dict(orient="records"),
    }

    return result.coordinates.astype(int), result.normal_field, metadata, annotations


def _make_or_load_normal_field(
    record: SubjectRecord,
    *,
    reference: LoadedImage,
    mask: NDArray[np.bool_],
    skeleton_mask: NDArray[np.bool_],
    config: SubjectWorkflowConfig,
) -> NDArray[np.floating]:
    if config.normal_strategy == "provided":
        return _load_provided_normals(record, reference)

    if config.normal_strategy == "gradient":
        normal_result = estimate_normals_from_gradient(
            reference.data,
            spacing=reference.spacing,
            mask=mask,
            skeleton=skeleton_mask,
            sigma_mm=config.normal_sigma_mm,
            min_gradient=config.min_gradient,
        )
        return normal_result.normals

    if config.normal_strategy == "hessian":
        normal_result = estimate_normals_from_hessian(
            reference.data,
            spacing=reference.spacing,
            mask=mask,
            skeleton=skeleton_mask,
            sigma_mm=max(config.normal_sigma_mm, 1e-6),
            eigenvector="largest_abs",
            min_curvature=config.min_curvature,
        )
        return normal_result.normals

    normal_result = estimate_normals_from_reference(
        reference.data,
        spacing=reference.spacing,
        mask=mask,
        skeleton=skeleton_mask,
        sigma_mm=config.normal_sigma_mm,
        prefer="hessian",
        min_gradient=config.min_gradient,
        min_curvature=config.min_curvature,
    )
    return normal_result.normals


def _load_provided_normals(
    record: SubjectRecord,
    reference: LoadedImage,
) -> NDArray[np.floating]:
    paths = [
        record.normal_i_image,
        record.normal_j_image,
        record.normal_k_image,
    ]
    if any(path is None for path in paths):
        raise ValueError(
            "normal_strategy='provided' requires normal_i_image, normal_j_image, "
            "and normal_k_image."
        )

    loaded = [load_nifti(path, allow_nan=False) for path in paths if path is not None]
    assert_same_grid([reference.metadata, *loaded])
    normals = np.stack([image.data for image in loaded], axis=-1)
    return normals.astype(float)


def _profiles_by_map_to_dataframe(
    profiles_by_map: dict[str, ProfileSamples],
    *,
    subject_id: str,
) -> pd.DataFrame:
    frames = []
    for map_name, profiles in profiles_by_map.items():
        frame = profiles_to_long_dataframe(profiles, value_name="value")
        frame.insert(0, "map_name", map_name)
        frame.insert(0, "subject_id", subject_id)
        frames.append(frame)

    if not frames:
        raise ValueError("No profile tables were generated.")
    return pd.concat(frames, axis=0, ignore_index=True)


def _subject_metadata(
    *,
    record: SubjectRecord,
    reference: LoadedImage,
    config: SubjectWorkflowConfig,
    skeleton_n: int,
    scalar_names: tuple[str, ...],
) -> dict:
    payload = provenance_payload(
        config={
            **asdict(config),
            "feature_config": asdict(config.feature_config),
        },
        extra={
            "workflow": "subject",
            "subject_id": record.subject_id,
            "output_id": record.safe_output_id,
            "image_shape": reference.shape,
            "spacing": reference.spacing,
            "scalar_maps": scalar_names,
            "n_skeleton_voxels": skeleton_n,
            "inputs": {
                "reference_image": str(record.reference_image),
                "mask_image": str(record.mask_image),
                "scalar_maps": {
                    name: str(path) for name, path in record.scalar_maps.items()
                },
                "skeleton_image": str(record.skeleton_image)
                if record.skeleton_image is not None
                else None,
            },
        },
    )
    return payload
