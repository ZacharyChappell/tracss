"""Image, mask, skeleton, and QC overlay plotting for TraCSS."""

from __future__ import annotations

from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import ArrayLike

from tracss.core.geometry import validate_3d_array, validate_3d_mask

SliceAxis = Literal[0, 1, 2]


def plot_image_slice(
    image: ArrayLike,
    *,
    axis: SliceAxis = 0,
    index: int | None = None,
    ax: Axes | None = None,
    title: str | None = None,
    show_colorbar: bool = True,
) -> tuple[Figure, Axes]:
    """Plot a single 2D slice from a 3D image."""

    arr = validate_3d_array(image, allow_nan=True)
    slice_2d, resolved_index = extract_slice(arr, axis=axis, index=index)

    fig, ax = _get_figure_axes(ax)
    im = ax.imshow(slice_2d.T, origin="lower")
    ax.set_xlabel(_axis_label(axis, horizontal=True))
    ax.set_ylabel(_axis_label(axis, horizontal=False))
    ax.set_title(title or f"Image slice axis={axis}, index={resolved_index}")
    if show_colorbar:
        fig.colorbar(im, ax=ax)
    return fig, ax


def plot_mask_overlay(
    image: ArrayLike,
    mask: ArrayLike,
    *,
    axis: SliceAxis = 0,
    index: int | None = None,
    ax: Axes | None = None,
    title: str | None = None,
    mask_alpha: float = 0.35,
    show_colorbar: bool = True,
) -> tuple[Figure, Axes]:
    """Plot an image slice with a binary mask overlay."""

    if not 0 <= mask_alpha <= 1:
        raise ValueError("mask_alpha must lie in [0, 1].")

    arr = validate_3d_array(image, allow_nan=True)
    m = validate_3d_mask(mask)
    _require_same_shape(arr, m)

    img_slice, resolved_index = extract_slice(arr, axis=axis, index=index)
    mask_slice, _ = extract_slice(m.astype(float), axis=axis, index=resolved_index)

    fig, ax = _get_figure_axes(ax)
    im = ax.imshow(img_slice.T, origin="lower")
    masked = np.ma.masked_where(mask_slice <= 0, mask_slice)
    ax.imshow(masked.T, origin="lower", alpha=mask_alpha)
    ax.set_xlabel(_axis_label(axis, horizontal=True))
    ax.set_ylabel(_axis_label(axis, horizontal=False))
    ax.set_title(title or f"Mask overlay axis={axis}, index={resolved_index}")
    if show_colorbar:
        fig.colorbar(im, ax=ax)
    return fig, ax


def plot_skeleton_overlay(
    image: ArrayLike,
    skeleton: ArrayLike,
    *,
    mask: ArrayLike | None = None,
    axis: SliceAxis = 0,
    index: int | None = None,
    ax: Axes | None = None,
    title: str | None = None,
    skeleton_marker_size: float = 18.0,
    show_colorbar: bool = True,
) -> tuple[Figure, Axes]:
    """Plot an image slice with skeleton voxels overlaid."""

    if skeleton_marker_size <= 0:
        raise ValueError("skeleton_marker_size must be positive.")

    arr = validate_3d_array(image, allow_nan=True)
    skel = validate_3d_mask(skeleton, name="skeleton")
    _require_same_shape(arr, skel)

    fig, ax = (
        plot_mask_overlay(
            arr,
            mask,
            axis=axis,
            index=index,
            ax=ax,
            title=title,
            show_colorbar=show_colorbar,
        )
        if mask is not None
        else plot_image_slice(
            arr,
            axis=axis,
            index=index,
            ax=ax,
            title=title,
            show_colorbar=show_colorbar,
        )
    )

    resolved_index = _resolve_slice_index(arr.shape, axis=axis, index=index)
    coords = _slice_coordinates_from_mask(skel, axis=axis, index=resolved_index)
    if coords.size:
        ax.scatter(coords[:, 0], coords[:, 1], s=skeleton_marker_size, marker=".")

    ax.set_title(title or f"Skeleton overlay axis={axis}, index={resolved_index}")
    return fig, ax


def plot_qc_flag_overlay(
    image: ArrayLike,
    flag: ArrayLike,
    *,
    skeleton: ArrayLike | None = None,
    axis: SliceAxis = 0,
    index: int | None = None,
    ax: Axes | None = None,
    title: str | None = None,
    flag_alpha: float = 0.45,
    show_colorbar: bool = True,
) -> tuple[Figure, Axes]:
    """Plot an image slice with one QC flag mask overlaid."""

    if not 0 <= flag_alpha <= 1:
        raise ValueError("flag_alpha must lie in [0, 1].")

    arr = validate_3d_array(image, allow_nan=True)
    flag_mask = validate_3d_mask(flag, name="flag")
    _require_same_shape(arr, flag_mask)

    img_slice, resolved_index = extract_slice(arr, axis=axis, index=index)
    flag_slice, _ = extract_slice(
        flag_mask.astype(float),
        axis=axis,
        index=resolved_index,
    )

    fig, ax = _get_figure_axes(ax)
    im = ax.imshow(img_slice.T, origin="lower")
    masked = np.ma.masked_where(flag_slice <= 0, flag_slice)
    ax.imshow(masked.T, origin="lower", alpha=flag_alpha)

    if skeleton is not None:
        skel = validate_3d_mask(skeleton, name="skeleton")
        _require_same_shape(arr, skel)
        coords = _slice_coordinates_from_mask(skel, axis=axis, index=resolved_index)
        if coords.size:
            ax.scatter(coords[:, 0], coords[:, 1], marker=".", s=12.0)

    ax.set_xlabel(_axis_label(axis, horizontal=True))
    ax.set_ylabel(_axis_label(axis, horizontal=False))
    ax.set_title(title or f"QC flag overlay axis={axis}, index={resolved_index}")
    if show_colorbar:
        fig.colorbar(im, ax=ax)
    return fig, ax


def plot_sampling_points_overlay(
    image: ArrayLike,
    sample_coordinates: ArrayLike,
    *,
    axis: SliceAxis = 0,
    index: int | None = None,
    tolerance: float = 0.5,
    ax: Axes | None = None,
    title: str | None = None,
    point_size: float = 8.0,
    show_colorbar: bool = True,
) -> tuple[Figure, Axes]:
    """Overlay sampled profile coordinates on an image slice."""

    if tolerance < 0 or not np.isfinite(tolerance):
        raise ValueError("tolerance must be finite and non-negative.")
    if point_size <= 0:
        raise ValueError("point_size must be positive.")

    arr = validate_3d_array(image, allow_nan=True)
    coords = np.asarray(sample_coordinates, dtype=float)
    if coords.shape[-1] != 3:
        raise ValueError("sample_coordinates must have final dimension length 3.")
    coords = coords.reshape(-1, 3)

    fig, ax = plot_image_slice(
        arr,
        axis=axis,
        index=index,
        ax=ax,
        title=title,
        show_colorbar=show_colorbar,
    )
    resolved_index = _resolve_slice_index(arr.shape, axis=axis, index=index)
    in_slice = np.abs(coords[:, axis] - resolved_index) <= tolerance
    slice_coords = _project_coordinates_to_slice(coords[in_slice], axis=axis)
    if slice_coords.size:
        ax.scatter(slice_coords[:, 0], slice_coords[:, 1], s=point_size, marker=".")

    ax.set_title(title or f"Sampling points axis={axis}, index={resolved_index}")
    return fig, ax


def extract_slice(
    array: ArrayLike,
    *,
    axis: SliceAxis,
    index: int | None,
) -> tuple[np.ndarray, int]:
    """Extract a 2D slice from a 3D array."""

    arr = np.asarray(array)
    if arr.ndim != 3:
        raise ValueError("array must be 3D.")
    resolved = _resolve_slice_index(arr.shape, axis=axis, index=index)

    if axis == 0:
        return arr[resolved, :, :], resolved
    if axis == 1:
        return arr[:, resolved, :], resolved
    if axis == 2:
        return arr[:, :, resolved], resolved
    raise ValueError("axis must be 0, 1, or 2.")


def _resolve_slice_index(
    shape: tuple[int, int, int],
    *,
    axis: SliceAxis,
    index: int | None,
) -> int:
    if axis not in {0, 1, 2}:
        raise ValueError("axis must be 0, 1, or 2.")
    if index is None:
        return int(shape[axis] // 2)
    resolved = int(index)
    if resolved < 0 or resolved >= shape[axis]:
        raise ValueError(
            f"slice index {resolved} is out of bounds for axis {axis} "
            f"with length {shape[axis]}."
        )
    return resolved


def _slice_coordinates_from_mask(
    mask: np.ndarray,
    *,
    axis: SliceAxis,
    index: int,
) -> np.ndarray:
    coords = np.argwhere(mask)
    if coords.size == 0:
        return np.empty((0, 2), dtype=float)
    in_slice = coords[:, axis] == index
    return _project_coordinates_to_slice(coords[in_slice].astype(float), axis=axis)


def _project_coordinates_to_slice(coords: np.ndarray, *, axis: SliceAxis) -> np.ndarray:
    if coords.size == 0:
        return np.empty((0, 2), dtype=float)
    if axis == 0:
        return coords[:, [1, 2]]
    if axis == 1:
        return coords[:, [0, 2]]
    if axis == 2:
        return coords[:, [0, 1]]
    raise ValueError("axis must be 0, 1, or 2.")


def _axis_label(axis: SliceAxis, *, horizontal: bool) -> str:
    labels = {
        0: ("j", "k"),
        1: ("i", "k"),
        2: ("i", "j"),
    }
    return labels[axis][0 if horizontal else 1]


def _require_same_shape(a: np.ndarray, b: np.ndarray) -> None:
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} != {b.shape}")


def _get_figure_axes(ax: Axes | None = None) -> tuple[Figure, Axes]:
    if ax is None:
        fig, ax_new = plt.subplots()
        return fig, ax_new
    return ax.figure, ax
