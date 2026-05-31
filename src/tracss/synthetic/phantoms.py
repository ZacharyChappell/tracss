"""Synthetic phantoms for TraCSS validation.

The functions in this module generate small, deterministic 3D images with known
tract geometry and scalar profiles. They are intended for unit tests, examples,
and validation experiments, not for visually realistic MRI simulation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from tracss.core.geometry import normalise_vectors, validate_shape, validate_spacing
from tracss.synthetic.ground_truth import PhantomGroundTruth, SyntheticPhantom
from tracss.synthetic.scalar_fields import ScalarProfile

FloatArray = NDArray[np.floating]
BoolArray = NDArray[np.bool_]
PhantomKind = Literal[
    "straight_cylinder",
    "curved_cylinder",
    "variable_width_cylinder",
    "crossing_cylinders",
]


@dataclass(frozen=True)
class PhantomConfig:
    """Configuration for generating a synthetic phantom."""

    kind: PhantomKind = "straight_cylinder"
    shape: tuple[int, int, int] = (64, 64, 64)
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)
    radius_mm: float = 5.0
    length_fraction: float = 0.70
    centre: tuple[float, float, float] | None = None
    curve_amplitude_mm: float = 6.0
    curve_periods: float = 1.0
    width_amplitude_fraction: float = 0.35
    crossing_angle_degrees: float = 60.0
    profile: ScalarProfile | None = None
    reference_centre_value: float = 1.0
    reference_edge_value: float = 0.15

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", validate_shape(self.shape))
        object.__setattr__(self, "spacing", validate_spacing(self.spacing))
        if self.kind not in {
            "straight_cylinder",
            "curved_cylinder",
            "variable_width_cylinder",
            "crossing_cylinders",
        }:
            raise ValueError(f"Unknown phantom kind: {self.kind!r}.")
        if not np.isfinite(self.radius_mm) or self.radius_mm <= 0:
            raise ValueError("radius_mm must be finite and positive.")
        if not 0 < self.length_fraction <= 0.95:
            raise ValueError("length_fraction must lie in (0, 0.95].")
        if self.centre is not None:
            centre = tuple(float(x) for x in self.centre)
            if len(centre) != 3 or not all(np.isfinite(x) for x in centre):
                raise ValueError("centre must contain three finite values.")
            object.__setattr__(self, "centre", centre)
        if not np.isfinite(self.curve_amplitude_mm) or self.curve_amplitude_mm < 0:
            raise ValueError("curve_amplitude_mm must be finite and non-negative.")
        if not np.isfinite(self.curve_periods) or self.curve_periods <= 0:
            raise ValueError("curve_periods must be finite and positive.")
        if not 0 <= self.width_amplitude_fraction < 1:
            raise ValueError("width_amplitude_fraction must lie in [0, 1).")
        if not 5 <= self.crossing_angle_degrees <= 175:
            raise ValueError("crossing_angle_degrees must lie in [5, 175].")
        if self.profile is None:
            object.__setattr__(
                self,
                "profile",
                ScalarProfile(radius_mm=self.radius_mm),
            )
        elif self.profile.radius_mm != self.radius_mm:
            object.__setattr__(
                self,
                "profile",
                ScalarProfile(
                    kind=self.profile.kind,
                    centre_value=self.profile.centre_value,
                    edge_value=self.profile.edge_value,
                    background_value=self.profile.background_value,
                    radius_mm=self.radius_mm,
                    asymmetry=self.profile.asymmetry,
                    gaussian_sigma_fraction=self.profile.gaussian_sigma_fraction,
                    edge_width_fraction=self.profile.edge_width_fraction,
                ),
            )


def make_phantom(config: PhantomConfig | None = None) -> SyntheticPhantom:
    """Generate a synthetic phantom from a configuration."""

    cfg = PhantomConfig() if config is None else config

    if cfg.kind == "straight_cylinder":
        return make_straight_cylinder(cfg)
    if cfg.kind == "curved_cylinder":
        return make_curved_cylinder(cfg)
    if cfg.kind == "variable_width_cylinder":
        return make_variable_width_cylinder(cfg)
    if cfg.kind == "crossing_cylinders":
        return make_crossing_cylinders(cfg)

    raise ValueError(f"Unknown phantom kind: {cfg.kind!r}.")  # pragma: no cover


def make_straight_cylinder(config: PhantomConfig | None = None) -> SyntheticPhantom:
    """Generate a straight cylindrical tract phantom."""

    cfg = _coerce_config(config, kind="straight_cylinder")
    centre = _centre(cfg)
    axis = np.array([1.0, 0.0, 0.0], dtype=float)
    normal = np.array([0.0, 1.0, 0.0], dtype=float)

    skeleton = _straight_skeleton(cfg, centre, axis)
    return _render_single_tube(
        cfg,
        skeleton_coordinates=skeleton,
        tangents=np.broadcast_to(axis, skeleton.shape).copy(),
        normals=np.broadcast_to(normal, skeleton.shape).copy(),
        radius_by_point=np.full(skeleton.shape[0], cfg.radius_mm, dtype=float),
        metadata_extra={},
    )


def make_curved_cylinder(config: PhantomConfig | None = None) -> SyntheticPhantom:
    """Generate a sinusoidally curved cylindrical tract phantom."""

    cfg = _coerce_config(config, kind="curved_cylinder")
    centre = _centre(cfg)
    spacing = np.asarray(cfg.spacing, dtype=float)

    x_min, x_max = _axis_limits(cfg, axis=0)
    x_vox = np.arange(x_min, x_max + 1, dtype=float)
    x_mm = (x_vox - centre[0]) * spacing[0]

    length_mm = max(np.ptp(x_mm), spacing[0])
    phase = 2.0 * np.pi * cfg.curve_periods * (x_mm - x_mm.min()) / length_mm

    y_vox = centre[1] + (cfg.curve_amplitude_mm / spacing[1]) * np.sin(phase)
    z_vox = np.full_like(y_vox, centre[2])
    skeleton = np.column_stack([x_vox, y_vox, z_vox])
    skeleton_int = np.rint(skeleton).astype(int)

    dy_dx_mm = (
        cfg.curve_amplitude_mm
        * (2.0 * np.pi * cfg.curve_periods / length_mm)
        * np.cos(phase)
    )
    tangents = normalise_vectors(
        np.column_stack([np.ones_like(dy_dx_mm), dy_dx_mm, np.zeros_like(dy_dx_mm)])
    )
    normals = normalise_vectors(
        np.column_stack([-dy_dx_mm, np.ones_like(dy_dx_mm), np.zeros_like(dy_dx_mm)])
    )

    return _render_single_tube(
        cfg,
        skeleton_coordinates=skeleton_int,
        tangents=tangents,
        normals=normals,
        radius_by_point=np.full(skeleton_int.shape[0], cfg.radius_mm, dtype=float),
        metadata_extra={"curve_amplitude_mm": cfg.curve_amplitude_mm},
    )


def make_variable_width_cylinder(
    config: PhantomConfig | None = None,
) -> SyntheticPhantom:
    """Generate a straight tract whose radius varies along its length."""

    cfg = _coerce_config(config, kind="variable_width_cylinder")
    centre = _centre(cfg)
    axis = np.array([1.0, 0.0, 0.0], dtype=float)
    normal = np.array([0.0, 1.0, 0.0], dtype=float)
    skeleton = _straight_skeleton(cfg, centre, axis)

    x = np.linspace(0.0, 2.0 * np.pi, skeleton.shape[0])
    radius_by_point = cfg.radius_mm * (1.0 + cfg.width_amplitude_fraction * np.sin(x))

    return _render_single_tube(
        cfg,
        skeleton_coordinates=skeleton,
        tangents=np.broadcast_to(axis, skeleton.shape).copy(),
        normals=np.broadcast_to(normal, skeleton.shape).copy(),
        radius_by_point=radius_by_point,
        metadata_extra={
            "width_amplitude_fraction": cfg.width_amplitude_fraction,
            "min_radius_mm": float(np.min(radius_by_point)),
            "max_radius_mm": float(np.max(radius_by_point)),
        },
    )


def make_crossing_cylinders(config: PhantomConfig | None = None) -> SyntheticPhantom:
    """Generate two crossing straight cylinders.

    Ground-truth skeleton metadata refers to the first tract. The crossing tract
    is included to create an explicit failure-mode region for skeleton and
    profile validation.
    """

    cfg = _coerce_config(config, kind="crossing_cylinders")
    centre = _centre(cfg)

    axis_a = np.array([1.0, 0.0, 0.0], dtype=float)
    theta = np.deg2rad(cfg.crossing_angle_degrees)
    axis_b = normalise_vectors(np.array([np.cos(theta), np.sin(theta), 0.0]))

    skeleton_a = _straight_skeleton(cfg, centre, axis_a)
    skeleton_b = _straight_skeleton(cfg, centre, axis_b)

    phantom_a = _render_single_tube(
        cfg,
        skeleton_coordinates=skeleton_a,
        tangents=np.broadcast_to(axis_a, skeleton_a.shape).copy(),
        normals=np.broadcast_to(np.array([0.0, 1.0, 0.0]), skeleton_a.shape).copy(),
        radius_by_point=np.full(skeleton_a.shape[0], cfg.radius_mm, dtype=float),
        metadata_extra={"crossing_angle_degrees": cfg.crossing_angle_degrees},
    )
    phantom_b = _render_single_tube(
        cfg,
        skeleton_coordinates=skeleton_b,
        tangents=np.broadcast_to(axis_b, skeleton_b.shape).copy(),
        normals=np.broadcast_to(
            np.array([-axis_b[1], axis_b[0], 0.0]), skeleton_b.shape
        ).copy(),
        radius_by_point=np.full(skeleton_b.shape[0], cfg.radius_mm, dtype=float),
        metadata_extra={"crossing_angle_degrees": cfg.crossing_angle_degrees},
    )

    reference = np.maximum(phantom_a.reference, phantom_b.reference)
    scalar = np.maximum(phantom_a.scalar, phantom_b.scalar)
    mask = phantom_a.mask | phantom_b.mask

    gt = PhantomGroundTruth(
        skeleton_coordinates=phantom_a.ground_truth.skeleton_coordinates,
        tangents=phantom_a.ground_truth.tangents,
        normals=phantom_a.ground_truth.normals,
        radial_distance_mm=np.minimum(
            phantom_a.ground_truth.radial_distance_mm,
            phantom_b.ground_truth.radial_distance_mm,
        ),
        longitudinal_position_mm=phantom_a.ground_truth.longitudinal_position_mm,
        tract_mask=mask,
        skeleton_mask=phantom_a.ground_truth.skeleton_mask,
        scalar_profile_name=phantom_a.ground_truth.scalar_profile_name,
        metadata={
            **phantom_a.ground_truth.metadata,
            "kind": "crossing_cylinders",
            "crossing_angle_degrees": cfg.crossing_angle_degrees,
        },
    )

    return SyntheticPhantom(
        reference=reference,
        scalar=scalar,
        mask=mask,
        spacing=cfg.spacing,
        ground_truth=gt,
    )


def _render_single_tube(
    cfg: PhantomConfig,
    *,
    skeleton_coordinates: NDArray[np.integer],
    tangents: FloatArray,
    normals: FloatArray,
    radius_by_point: FloatArray,
    metadata_extra: dict[str, float],
) -> SyntheticPhantom:
    shape = cfg.shape
    spacing = np.asarray(cfg.spacing, dtype=float)

    skeleton_coordinates = np.asarray(skeleton_coordinates, dtype=int)
    tangents = normalise_vectors(tangents)
    normals = normalise_vectors(normals)
    radius_by_point = np.asarray(radius_by_point, dtype=float)

    _validate_skeleton_inside_image(skeleton_coordinates, shape)

    grid = np.indices(shape, dtype=float)
    coords = np.moveaxis(grid, 0, -1)
    coords_mm = coords * spacing

    skeleton_mm = skeleton_coordinates.astype(float) * spacing
    diff = coords_mm[..., None, :] - skeleton_mm[None, None, None, :, :]
    distance2 = np.sum(diff * diff, axis=-1)
    nearest = np.argmin(distance2, axis=-1)
    radial_distance = np.sqrt(
        np.take_along_axis(distance2, nearest[..., None], axis=-1)[..., 0]
    )
    nearest_radius = radius_by_point[nearest]

    mask = radial_distance <= nearest_radius

    nearest_normal = normals[nearest]
    signed_axis = np.sum(
        diff[
            np.arange(shape[0])[:, None, None],
            np.arange(shape[1])[None, :, None],
            np.arange(shape[2])[None, None, :],
            nearest,
        ]
        * nearest_normal,
        axis=-1,
    )

    reference_profile = ScalarProfile(
        kind="linear_radial_decay",
        centre_value=cfg.reference_centre_value,
        edge_value=cfg.reference_edge_value,
        background_value=0.0,
        radius_mm=cfg.radius_mm,
    )
    reference = reference_profile.evaluate(radial_distance)
    scalar = cfg.profile.evaluate(radial_distance, signed_axis_mm=signed_axis)

    skeleton_mask = np.zeros(shape, dtype=bool)
    skeleton_mask[tuple(skeleton_coordinates.T)] = True

    longitudinal = np.zeros(skeleton_coordinates.shape[0], dtype=float)
    if skeleton_coordinates.shape[0] > 1:
        step = np.linalg.norm(np.diff(skeleton_mm, axis=0), axis=1)
        longitudinal[1:] = np.cumsum(step)

    gt = PhantomGroundTruth(
        skeleton_coordinates=skeleton_coordinates,
        tangents=tangents,
        normals=normals,
        radial_distance_mm=radial_distance,
        longitudinal_position_mm=longitudinal,
        tract_mask=mask,
        skeleton_mask=skeleton_mask,
        scalar_profile_name=cfg.profile.kind,
        metadata={
            "kind": cfg.kind,
            "radius_mm": cfg.radius_mm,
            "shape": cfg.shape,
            "spacing": cfg.spacing,
            **metadata_extra,
        },
    )

    return SyntheticPhantom(
        reference=reference,
        scalar=scalar,
        mask=mask,
        spacing=cfg.spacing,
        ground_truth=gt,
    )


def _coerce_config(config: PhantomConfig | None, *, kind: PhantomKind) -> PhantomConfig:
    if config is None:
        return PhantomConfig(kind=kind)
    if config.kind != kind:
        return PhantomConfig(
            kind=kind,
            shape=config.shape,
            spacing=config.spacing,
            radius_mm=config.radius_mm,
            length_fraction=config.length_fraction,
            centre=config.centre,
            curve_amplitude_mm=config.curve_amplitude_mm,
            curve_periods=config.curve_periods,
            width_amplitude_fraction=config.width_amplitude_fraction,
            crossing_angle_degrees=config.crossing_angle_degrees,
            profile=config.profile,
            reference_centre_value=config.reference_centre_value,
            reference_edge_value=config.reference_edge_value,
        )
    return config


def _centre(cfg: PhantomConfig) -> tuple[float, float, float]:
    if cfg.centre is not None:
        return cfg.centre
    return tuple((np.asarray(cfg.shape, dtype=float) - 1.0) / 2.0)


def _axis_limits(cfg: PhantomConfig, *, axis: int) -> tuple[int, int]:
    n = cfg.shape[axis]
    length = int(np.floor(cfg.length_fraction * n))
    start = max(1, (n - length) // 2)
    stop = min(n - 2, start + length)
    return start, stop


def _straight_skeleton(
    cfg: PhantomConfig,
    centre: tuple[float, float, float],
    axis: FloatArray,
) -> NDArray[np.integer]:
    axis = normalise_vectors(axis)
    start, stop = _axis_limits(cfg, axis=0)

    if np.allclose(axis, [1.0, 0.0, 0.0]):
        x = np.arange(start, stop + 1, dtype=float)
        coords = np.column_stack(
            [
                x,
                np.full_like(x, centre[1]),
                np.full_like(x, centre[2]),
            ]
        )
        return np.rint(coords).astype(int)

    length = stop - start
    t = np.linspace(-0.5 * length, 0.5 * length, length + 1)
    coords = np.asarray(centre, dtype=float)[None, :] + t[:, None] * axis[None, :]
    coords = np.rint(coords).astype(int)
    coords = np.unique(coords, axis=0)
    _validate_skeleton_inside_image(coords, cfg.shape)
    return coords


def _validate_skeleton_inside_image(
    skeleton_coordinates: NDArray[np.integer],
    shape: tuple[int, int, int],
) -> None:
    if skeleton_coordinates.ndim != 2 or skeleton_coordinates.shape[1] != 3:
        raise ValueError("skeleton_coordinates must have shape (n, 3).")
    if skeleton_coordinates.shape[0] == 0:
        raise ValueError("skeleton contains no coordinates.")
    if np.any(skeleton_coordinates < 0) or np.any(
        skeleton_coordinates >= np.asarray(shape)
    ):
        raise ValueError("skeleton coordinates fall outside image bounds.")
