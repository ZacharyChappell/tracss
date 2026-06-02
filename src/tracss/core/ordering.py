"""Skeleton ordering utilities for tract-centred TraCSS frames.

Signed cross-sectional features require an ordered tract segment. A branched or
 unordered skeleton mask is not sufficient because frame continuity, left/right
 asymmetry, and skeleton-wise cluster interpretation depend on a consistent
 within-tract coordinate.

This module, therefore, provides a strict single-path ordering primitive. It is
 appropriate for synthetic phantoms, tract-specific skeleton masks, or already
 segmented tract branches. It intentionally rejects junctions and disconnected
 skeletons.

"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from tracss.core.geometry import validate_3d_mask

IntArray = NDArray[np.integer]


@dataclass(frozen=True)
class OrderedSkeletonPath:
    """Ordered coordinates and graph diagnostics for one skeleton path."""

    coordinates: IntArray
    degrees: IntArray
    endpoint_indices: IntArray
    start_coordinate: IntArray
    end_coordinate: IntArray

    @property
    def n_points(self) -> int:
        """Number of ordered skeleton points."""

        return int(self.coordinates.shape[0])


def order_single_path_skeleton(
    skeleton: ArrayLike,
    *,
    connectivity: int = 26,
    require_endpoints: bool = True,
) -> OrderedSkeletonPath:
    """Order a single unbranched skeleton path.

    Parameters
    ----------
    skeleton:
        3D binary skeleton mask.
    connectivity:
        Either 6, 18, or 26. The default, 26, is most tolerant of diagonal
        voxel connections.
    require_endpoints:
        If true, require exactly two degree-1 endpoints. Closed loops are
        rejected. Closed loops are not currently acceptable for signed TraCSS
        asymmetry because they do not define a unique start/end convention.

    Returns
    -------
    OrderedSkeletonPath
        Ordered coordinates following the skeleton path.

    Raises
    ------
    ValueError
        If the skeleton is empty, disconnected, branched, or a loop.
    """

    mask = validate_3d_mask(skeleton, name="skeleton")
    coords = np.argwhere(mask).astype(int)
    if coords.shape[0] < 2:
        raise ValueError("At least two skeleton voxels are required.")

    offsets = _neighbour_offsets(connectivity)
    index_by_coord = {tuple(coord): idx for idx, coord in enumerate(coords)}

    neighbours: list[list[int]] = [[] for _ in range(coords.shape[0])]
    for idx, coord in enumerate(coords):
        for offset in offsets:
            candidate = tuple((coord + offset).tolist())
            neighbour_idx = index_by_coord.get(candidate)
            if neighbour_idx is not None:
                neighbours[idx].append(neighbour_idx)

    degrees = np.asarray([len(item) for item in neighbours], dtype=int)
    endpoints = np.flatnonzero(degrees == 1)
    branchpoints = np.flatnonzero(degrees > 2)

    if branchpoints.size:
        raise ValueError(
            "Skeleton contains branch/junction voxels; signed TraCSS frames "
            "require a pre-segmented unbranched tract path."
        )

    if require_endpoints and endpoints.size != 2:
        raise ValueError(
            "Skeleton must contain exactly two endpoints for single-path ordering."
        )

    if endpoints.size == 0:
        raise ValueError("Closed-loop skeletons are not currently supported.")

    start = int(_choose_start_endpoint(coords, endpoints))
    ordered_indices = _walk_unbranched_path(start, neighbours)

    if len(ordered_indices) != coords.shape[0]:
        raise ValueError("Skeleton is disconnected or contains an unvisited segment.")

    ordered = coords[np.asarray(ordered_indices, dtype=int)]
    ordered_degrees = degrees[np.asarray(ordered_indices, dtype=int)]
    ordered_endpoint_indices = np.flatnonzero(ordered_degrees == 1).astype(int)

    return OrderedSkeletonPath(
        coordinates=ordered.astype(int),
        degrees=ordered_degrees.astype(int),
        endpoint_indices=ordered_endpoint_indices,
        start_coordinate=ordered[0].astype(int),
        end_coordinate=ordered[-1].astype(int),
    )


def _walk_unbranched_path(
    start: int,
    neighbours: list[list[int]],
) -> list[int]:
    ordered = [start]
    previous = -1
    current = start

    while True:
        next_candidates = [idx for idx in neighbours[current] if idx != previous]
        if not next_candidates:
            break
        if len(next_candidates) > 1:
            raise ValueError("Skeleton path is ambiguous despite no branchpoint.")
        nxt = next_candidates[0]
        previous, current = current, nxt
        ordered.append(current)

    return ordered


def _choose_start_endpoint(coords: IntArray, endpoints: IntArray) -> int:
    """Choose a deterministic start endpoint.

    The lexicographically smallest endpoint is used so that repeated runs are
    deterministic. If anatomical start/end semantics are needed, users should
    provide ordered tract coordinates from a tract-specific source.
    """

    endpoint_coords = coords[endpoints]
    order = np.lexsort(
        (
            endpoint_coords[:, 2],
            endpoint_coords[:, 1],
            endpoint_coords[:, 0],
        )
    )
    return int(endpoints[order[0]])


def _neighbour_offsets(connectivity: int) -> IntArray:
    if connectivity not in {6, 18, 26}:
        raise ValueError("connectivity must be one of 6, 18, or 26.")

    offsets = []
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            for dk in (-1, 0, 1):
                if di == dj == dk == 0:
                    continue
                manhattan = abs(di) + abs(dj) + abs(dk)
                if connectivity == 6 and manhattan != 1:
                    continue
                if connectivity == 18 and manhattan > 2:
                    continue
                offsets.append((di, dj, dk))

    return np.asarray(offsets, dtype=int)
