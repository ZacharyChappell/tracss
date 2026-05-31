"""Normal/perpendicular direction estimation for TraCSS.

A single signed line through a skeleton point is not a full cross-sectional
plane. It is, however, a useful v0 sampling axis for tract-centred profiling.
This module estimates and regularises such axes while preserving explicit QC
flags for low-confidence, boundary, endpoint, and junction regions.

The design is intentionally modular: future versions can replace this single
axis with a two-vector local plane basis without changing profile sampling
semantics.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from tracss.core.geometry import (
    BoolArray,
    FloatArray,
    align_vector_signs,
    canonicalise_vector_sign,
    gaussian_gradient,
    hessian_eigh,
    hessian_matrix,
    normalise_vectors,
    validate_3d_array,
    validate_3d_mask,
    validate_spacing,
    vector_norm,
)
from tracss.core.skeleton import classify_skeleton_topology


@dataclass(frozen=True)
class NormalFieldResult:
    """Normal/perpendicular field and QC masks."""

    normals: FloatArray
    confidence: FloatArray
    valid: BoolArray
    low_confidence: BoolArray
    endpoints: BoolArray
    junctions: BoolArray
    method: str


def _validate_vector_field(
    vectors: ArrayLike,
    shape: tuple[int, int, int],
    *,
    name: str = "vectors",
) -> FloatArray:
    arr = np.asarray(vectors, dtype=float)
    if arr.shape != shape + (3,):
        raise ValueError(f"{name} must have shape image.shape + (3,).")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values.")
    return arr


def estimate_normals_from_gradient(
    reference: ArrayLike,
    *,
    spacing: Iterable[float] = (1.0, 1.0, 1.0),
    mask: ArrayLike | None = None,
    skeleton: ArrayLike | None = None,
    sigma_mm: float = 1.0,
    min_gradient: float = 1e-8,
    canonicalise_sign: bool = True,
) -> NormalFieldResult:
    """Estimate local normal axes from the reference-image gradient.

    This is most appropriate when the scalar reference has clear radial
    contrast around tract centres. Low-gradient locations are flagged rather
    than silently assigned arbitrary directions.
    """

    arr = validate_3d_array(reference)
    sp = validate_spacing(spacing)
    if min_gradient <= 0 or not np.isfinite(min_gradient):
        raise ValueError("min_gradient must be finite and positive.")

    if mask is None:
        mask_arr = np.ones(arr.shape, dtype=bool)
    else:
        mask_arr = validate_3d_mask(mask)
        if mask_arr.shape != arr.shape:
            raise ValueError("mask shape does not match reference shape.")

    gradient = gaussian_gradient(arr, spacing=sp, sigma_mm=sigma_mm, mask=mask_arr)
    confidence = vector_norm(gradient)
    normals = normalise_vectors(gradient)
    if canonicalise_sign:
        normals = canonicalise_vector_sign(normals)

    low_confidence = confidence < min_gradient
    valid = mask_arr & ~low_confidence
    endpoints, junctions = _topology_masks(arr.shape, skeleton)
    normals = np.where(valid[..., None], normals, 0.0)
    return NormalFieldResult(
        normals=normals,
        confidence=confidence,
        valid=valid,
        low_confidence=low_confidence,
        endpoints=endpoints,
        junctions=junctions,
        method="gradient",
    )


def estimate_normals_from_hessian(
    reference: ArrayLike,
    *,
    spacing: Iterable[float] = (1.0, 1.0, 1.0),
    mask: ArrayLike | None = None,
    skeleton: ArrayLike | None = None,
    sigma_mm: float = 1.0,
    eigenvector: str = "largest_abs",
    min_curvature: float = 1e-10,
    canonicalise_sign: bool = True,
) -> NormalFieldResult:
    """Estimate local axes from the Hessian of a reference image.

    Parameters
    ----------
    eigenvector:
        Which Hessian eigenvector to use:
        ``"largest_abs"`` selects the strongest local curvature direction;
        ``"smallest_abs"`` selects the flattest direction. For a bright tube,
        the strongest curvature direction often corresponds to a radial axis,
        while the flattest direction can approximate the local tangent.
    """

    arr = validate_3d_array(reference)
    sp = validate_spacing(spacing)
    if eigenvector not in {"largest_abs", "smallest_abs"}:
        raise ValueError("eigenvector must be 'largest_abs' or 'smallest_abs'.")
    if min_curvature <= 0 or not np.isfinite(min_curvature):
        raise ValueError("min_curvature must be finite and positive.")

    if mask is None:
        mask_arr = np.ones(arr.shape, dtype=bool)
    else:
        mask_arr = validate_3d_mask(mask)
        if mask_arr.shape != arr.shape:
            raise ValueError("mask shape does not match reference shape.")

    hess = hessian_matrix(arr, spacing=sp, sigma_mm=sigma_mm, mask=mask_arr)
    values, vectors = hessian_eigh(hess, sort_by_abs=True)
    index = 2 if eigenvector == "largest_abs" else 0
    selected_values = values[..., index]
    selected_vectors = vectors[..., index, :]
    confidence = np.abs(selected_values)
    normals = normalise_vectors(selected_vectors)
    if canonicalise_sign:
        normals = canonicalise_vector_sign(normals)

    low_confidence = confidence < min_curvature
    valid = mask_arr & ~low_confidence
    endpoints, junctions = _topology_masks(arr.shape, skeleton)
    normals = np.where(valid[..., None], normals, 0.0)
    return NormalFieldResult(
        normals=normals,
        confidence=confidence,
        valid=valid,
        low_confidence=low_confidence,
        endpoints=endpoints,
        junctions=junctions,
        method=f"hessian_{eigenvector}",
    )


def estimate_normals_from_reference(
    reference: ArrayLike,
    *,
    spacing: Iterable[float] = (1.0, 1.0, 1.0),
    mask: ArrayLike | None = None,
    skeleton: ArrayLike | None = None,
    sigma_mm: float = 1.0,
    prefer: str = "hessian",
    min_gradient: float = 1e-8,
    min_curvature: float = 1e-10,
) -> NormalFieldResult:
    """Estimate normals using Hessian axes with gradient fallback.

    This is a pragmatic default for early TraCSS development. Hessian axes
    provide local curvature-based directions; gradient directions fill regions
    where curvature confidence is insufficient.
    """

    if prefer not in {"hessian", "gradient"}:
        raise ValueError("prefer must be 'hessian' or 'gradient'.")

    if prefer == "gradient" or sigma_mm <= 0:
        return estimate_normals_from_gradient(
            reference,
            spacing=spacing,
            mask=mask,
            skeleton=skeleton,
            sigma_mm=max(float(sigma_mm), 0.0),
            min_gradient=min_gradient,
        )

    hessian = estimate_normals_from_hessian(
        reference,
        spacing=spacing,
        mask=mask,
        skeleton=skeleton,
        sigma_mm=sigma_mm,
        eigenvector="largest_abs",
        min_curvature=min_curvature,
    )
    gradient = estimate_normals_from_gradient(
        reference,
        spacing=spacing,
        mask=mask,
        skeleton=skeleton,
        sigma_mm=sigma_mm,
        min_gradient=min_gradient,
    )
    fill = ~hessian.valid & gradient.valid
    normals = hessian.normals.copy()
    normals[fill] = gradient.normals[fill]
    normals = align_vector_signs(normals, gradient.normals)
    normals = normalise_vectors(normals)
    normals = canonicalise_vector_sign(normals)
    valid = hessian.valid | fill
    confidence = np.maximum(hessian.confidence, gradient.confidence)
    low_confidence = ~valid
    return NormalFieldResult(
        normals=np.where(valid[..., None], normals, 0.0),
        confidence=confidence,
        valid=valid,
        low_confidence=low_confidence,
        endpoints=hessian.endpoints,
        junctions=hessian.junctions,
        method="hessian_with_gradient_fallback",
    )


def regularise_normal_field(
    normals: ArrayLike,
    *,
    mask: ArrayLike | None = None,
    iterations: int = 2,
    size: int = 3,
    preserve_sign_against: ArrayLike | None = None,
) -> FloatArray:
    """Spatially regularise a vector field by local sign-aligned averaging.

    The operation is intentionally simple and deterministic:

    1. normalise input vectors;
    2. optionally align all updates to a reference field;
    3. average components in a local cubic neighbourhood;
    4. re-normalise.

    It should be regarded as a regularisation primitive, not as proof that the
    local direction field is anatomically correct.
    """

    vec = np.asarray(normals, dtype=float)
    if vec.ndim != 4 or vec.shape[-1] != 3:
        raise ValueError("normals must have shape (x, y, z, 3).")
    if iterations < 0:
        raise ValueError("iterations must be non-negative.")
    if size < 1 or size % 2 == 0:
        raise ValueError("size must be a positive odd integer.")

    if mask is None:
        mask_arr = vector_norm(vec) > 0
    else:
        mask_arr = validate_3d_mask(mask)
        if mask_arr.shape != vec.shape[:3]:
            raise ValueError("mask shape does not match normals shape.")

    out = normalise_vectors(vec)
    reference = (
        out
        if preserve_sign_against is None
        else np.asarray(preserve_sign_against, dtype=float)
    )
    if reference.shape != vec.shape:
        raise ValueError("preserve_sign_against shape does not match normals.")

    from scipy import ndimage

    for _ in range(iterations):
        aligned = align_vector_signs(out, reference)
        count = ndimage.uniform_filter(
            mask_arr.astype(float), size=size, mode="constant", cval=0.0
        )
        smoothed = np.zeros_like(aligned)
        for axis in range(3):
            numerator = ndimage.uniform_filter(
                aligned[..., axis] * mask_arr, size=size, mode="constant", cval=0.0
            )
            smoothed[..., axis] = np.divide(
                numerator, count, out=np.zeros_like(numerator), where=count > 0
            )
        out = normalise_vectors(smoothed)
        out = align_vector_signs(out, reference)
        out = np.where(mask_arr[..., None], out, 0.0)

    return canonicalise_vector_sign(out)


def normals_at_coordinates(
    normals: ArrayLike,
    coordinates: ArrayLike,
    *,
    require_valid: bool = True,
) -> FloatArray:
    """Extract normal vectors at integer voxel coordinates."""

    field = np.asarray(normals, dtype=float)
    if field.ndim != 4 or field.shape[-1] != 3:
        raise ValueError("normals must have shape (x, y, z, 3).")

    coords = np.asarray(coordinates, dtype=int)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError("coordinates must have shape (n, 3).")

    if np.any(coords < 0) or np.any(coords >= np.asarray(field.shape[:3])):
        raise ValueError("coordinates contain out-of-bounds indices.")

    values = field[tuple(coords.T)]
    norms = vector_norm(values)
    if require_valid and np.any(norms == 0):
        bad = int(np.sum(norms == 0))
        raise ValueError(f"{bad} coordinates have zero-length normals.")

    return values


def make_plane_basis_from_normal(
    normal: ArrayLike,
    *,
    reference_axis: ArrayLike = (1.0, 0.0, 0.0),
) -> tuple[FloatArray, FloatArray]:
    """Construct an orthonormal plane basis perpendicular to a normal vector.

    This is useful for future 2D cross-sectional sampling. The current core
    profile code samples along one axis, but validation and visualisation often
    need a full local plane basis.
    """

    n = normalise_vectors(np.asarray(normal, dtype=float))
    if n.shape[-1] != 3:
        raise ValueError("normal must have final dimension of length 3.")

    ref = np.asarray(reference_axis, dtype=float)
    if ref.shape != (3,):
        raise ValueError("reference_axis must have shape (3,).")

    ref = normalise_vectors(ref)
    alt = np.asarray((0.0, 1.0, 0.0), dtype=float)
    dot = np.abs(np.sum(n * ref, axis=-1))
    ref_field = np.broadcast_to(ref, n.shape).copy()
    ref_field[dot > 0.95] = alt
    basis1 = np.cross(n, ref_field)
    basis1 = normalise_vectors(basis1)
    basis2 = np.cross(n, basis1)
    basis2 = normalise_vectors(basis2)
    return basis1, basis2


def _topology_masks(
    shape: tuple[int, int, int],
    skeleton: ArrayLike | None,
) -> tuple[BoolArray, BoolArray]:
    if skeleton is None:
        return np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool)

    skel = validate_3d_mask(skeleton, name="skeleton")
    if skel.shape != shape:
        raise ValueError("skeleton shape does not match reference shape.")

    _, endpoints, junctions = classify_skeleton_topology(skel)
    return endpoints, junctions
