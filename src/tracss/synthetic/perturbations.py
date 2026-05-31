"""Controlled perturbations for synthetic TraCSS validation."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from numpy.typing import ArrayLike
from scipy import ndimage

from tracss.synthetic.ground_truth import SyntheticPhantom


def add_gaussian_noise(
    phantom: SyntheticPhantom,
    *,
    sigma: float,
    seed: int | None = None,
    inside_mask_only: bool = True,
) -> SyntheticPhantom:
    """Add reproducible Gaussian noise to the scalar image."""

    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and non-negative.")

    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, size=phantom.scalar.shape)
    if inside_mask_only:
        noise = np.where(phantom.mask, noise, 0.0)

    return replace(phantom, scalar=phantom.scalar + noise)


def shift_image(
    phantom: SyntheticPhantom,
    *,
    shift_voxels: tuple[float, float, float],
    order: int = 1,
    scalar_only: bool = True,
) -> SyntheticPhantom:
    """Apply a sub-voxel shift to simulate scalar/reference misregistration."""

    shift = np.asarray(shift_voxels, dtype=float)
    if shift.shape != (3,) or not np.all(np.isfinite(shift)):
        raise ValueError("shift_voxels must contain three finite values.")
    if order < 0 or order > 5:
        raise ValueError("order must be between 0 and 5.")

    scalar = ndimage.shift(
        phantom.scalar,
        shift=shift,
        order=order,
        mode="constant",
        cval=float(np.nanmin(phantom.scalar)),
        prefilter=order > 1,
    )

    if scalar_only:
        return replace(phantom, scalar=scalar)

    reference = ndimage.shift(
        phantom.reference,
        shift=shift,
        order=order,
        mode="constant",
        cval=float(np.nanmin(phantom.reference)),
        prefilter=order > 1,
    )
    mask = (
        ndimage.shift(
            phantom.mask.astype(float),
            shift=shift,
            order=0,
            mode="constant",
            cval=0.0,
            prefilter=False,
        )
        >= 0.5
    )
    return replace(phantom, reference=reference, scalar=scalar, mask=mask)


def add_partial_volume_shell(
    phantom: SyntheticPhantom,
    *,
    shell_value: float,
    shell_width_mm: float = 1.0,
) -> SyntheticPhantom:
    """Add a controlled outer shell to mimic partial-volume contamination."""

    if not np.isfinite(shell_value):
        raise ValueError("shell_value must be finite.")
    if not np.isfinite(shell_width_mm) or shell_width_mm <= 0:
        raise ValueError("shell_width_mm must be finite and positive.")

    radial = phantom.ground_truth.radial_distance_mm
    radius = float(phantom.ground_truth.metadata["radius_mm"])
    shell = (radial > radius - shell_width_mm) & (radial <= radius)

    scalar = phantom.scalar.copy()
    scalar[shell] = shell_value
    return replace(phantom, scalar=scalar)


def bias_field(
    phantom: SyntheticPhantom,
    *,
    coefficients: ArrayLike = (0.0, 0.0, 0.0),
) -> SyntheticPhantom:
    """Apply a simple multiplicative linear bias field."""

    coeff = np.asarray(coefficients, dtype=float)
    if coeff.shape != (3,) or not np.all(np.isfinite(coeff)):
        raise ValueError("coefficients must contain three finite values.")

    grid = np.indices(phantom.shape, dtype=float)
    centre = (np.asarray(phantom.shape, dtype=float) - 1.0) / 2.0
    normalised = (grid - centre[:, None, None, None]) / centre[:, None, None, None]
    field = 1.0 + np.tensordot(coeff, normalised, axes=(0, 0))
    scalar = phantom.scalar * field
    return replace(phantom, scalar=scalar)
