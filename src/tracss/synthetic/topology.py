"""Topology-rich synthetic phantoms for graph-frame TraCSS validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import distance_transform_edt

from tracss.core.frames import estimate_ordered_tangents
from tracss.core.geometry import normalise_vectors, validate_shape, validate_spacing
from tracss.core.tract_graph import build_skeleton_graph
from tracss.synthetic.ground_truth import PhantomGroundTruth, SyntheticPhantom
from tracss.synthetic.scalar_fields import ScalarProfile

TopologyKind = Literal[
    "topology_line",
    "topology_curve",
    "topology_y_junction",
    "topology_t_junction",
    "topology_plus_junction",
    "topology_x_crossing",
    "topology_parallel",
    "topology_short_branch",
]


@dataclass(frozen=True)
class TopologyPhantomConfig:
    """Configuration for graph/topology synthetic phantoms."""

    kind: TopologyKind = "topology_y_junction"
    shape: tuple[int, int, int] = (48, 48, 48)
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)
    radius_mm: float = 4.0
    profile: ScalarProfile | None = None
    reference_centre_value: float = 1.0
    reference_edge_value: float = 0.15

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", validate_shape(self.shape))
        object.__setattr__(self, "spacing", validate_spacing(self.spacing))
        if self.kind not in {
            "topology_line",
            "topology_curve",
            "topology_y_junction",
            "topology_t_junction",
            "topology_plus_junction",
            "topology_x_crossing",
            "topology_parallel",
            "topology_short_branch",
        }:
            raise ValueError(f"Unknown topology phantom kind: {self.kind!r}.")
        if not np.isfinite(self.radius_mm) or self.radius_mm <= 0:
            raise ValueError("radius_mm must be finite and positive.")
        if self.profile is None:
            object.__setattr__(
                self,
                "profile",
                ScalarProfile(
                    kind="linear_radial_decay",
                    centre_value=1.0,
                    edge_value=0.2,
                    radius_mm=self.radius_mm,
                ),
            )
        else:
            object.__setattr__(
                self, "profile", self.profile.with_radius(self.radius_mm)
            )


def make_topology_phantom(config: TopologyPhantomConfig) -> SyntheticPhantom:
    """Create a graph-topology image phantom."""

    skeleton = topology_skeleton(config.kind, shape=config.shape)
    coords = np.argwhere(skeleton).astype(int)
    graph = build_skeleton_graph(skeleton, connectivity=6)

    radial_distance = distance_transform_edt(~skeleton, sampling=config.spacing)
    mask = radial_distance <= config.radius_mm

    reference_profile = ScalarProfile(
        kind="linear_radial_decay",
        centre_value=config.reference_centre_value,
        edge_value=config.reference_edge_value,
        background_value=0.0,
        radius_mm=config.radius_mm,
    )
    reference = reference_profile.evaluate(radial_distance)
    scalar = config.profile.evaluate(radial_distance, signed_axis_mm=None)
    reference = np.where(mask, reference, 0.0)
    scalar = np.where(mask, scalar, 0.0)

    tangents = _graph_local_tangents(coords, graph, config.spacing)
    normals = _stable_default_normals(tangents)

    gt = PhantomGroundTruth(
        skeleton_coordinates=coords,
        tangents=tangents,
        normals=normals,
        radial_distance_mm=radial_distance,
        longitudinal_position_mm=np.arange(coords.shape[0], dtype=float),
        tract_mask=mask,
        skeleton_mask=skeleton,
        scalar_profile_name=config.profile.kind,
        metadata={
            "kind": config.kind,
            "radius_mm": config.radius_mm,
            "n_graph_nodes": graph.n_nodes,
            "n_graph_edges": graph.n_edges,
            "n_endpoints": int(graph.endpoints.size),
            "n_junctions": int(graph.junctions.size),
        },
    )

    return SyntheticPhantom(
        reference=reference,
        scalar=scalar,
        mask=mask,
        spacing=config.spacing,
        ground_truth=gt,
    )


def topology_skeleton(
    kind: TopologyKind,
    *,
    shape: tuple[int, int, int] = (48, 48, 48),
) -> NDArray[np.bool_]:
    """Return a binary skeleton mask for a named graph topology."""

    shape = validate_shape(shape)
    skel = np.zeros(shape, dtype=bool)
    c = np.asarray(shape, dtype=int) // 2
    i0, j0, k0 = c.tolist()

    if kind == "topology_line":
        _draw_axis_line(skel, (8, j0, k0), (shape[0] - 9, j0, k0))
    elif kind == "topology_curve":
        for ii in range(8, shape[0] - 8):
            phase = (ii - 8) / max(shape[0] - 16, 1)
            jj = int(round(j0 + 5.0 * np.sin(2 * np.pi * phase)))
            skel[ii, jj, k0] = True
    elif kind == "topology_y_junction":
        _draw_axis_line(skel, (8, j0, k0), (i0, j0, k0))
        _draw_axis_line(skel, (i0, j0, k0), (i0, j0 + 12, k0))
        _draw_axis_line(skel, (i0, j0, k0), (i0, j0, k0 + 12))
    elif kind == "topology_t_junction":
        _draw_axis_line(skel, (8, j0, k0), (shape[0] - 9, j0, k0))
        _draw_axis_line(skel, (i0, j0, k0), (i0, j0 + 12, k0))
    elif kind == "topology_plus_junction":
        _draw_axis_line(skel, (8, j0, k0), (shape[0] - 9, j0, k0))
        _draw_axis_line(skel, (i0, j0 - 12, k0), (i0, j0 + 12, k0))
    elif kind == "topology_x_crossing":
        _draw_axis_line(skel, (8, j0, k0), (shape[0] - 9, j0, k0))
        _draw_axis_line(skel, (i0, j0, k0 - 12), (i0, j0, k0 + 12))
    elif kind == "topology_parallel":
        _draw_axis_line(skel, (8, j0 - 4, k0), (shape[0] - 9, j0 - 4, k0))
        _draw_axis_line(skel, (8, j0 + 4, k0), (shape[0] - 9, j0 + 4, k0))
    elif kind == "topology_short_branch":
        _draw_axis_line(skel, (8, j0, k0), (shape[0] - 9, j0, k0))
        _draw_axis_line(skel, (i0, j0, k0), (i0, j0 + 2, k0))
    else:
        raise ValueError(f"Unknown topology phantom kind: {kind!r}.")

    return skel


def _draw_axis_line(
    skel: NDArray[np.bool_],
    start: tuple[int, int, int],
    stop: tuple[int, int, int],
) -> None:
    start_arr = np.asarray(start, dtype=float)
    stop_arr = np.asarray(stop, dtype=float)
    n_steps = int(np.max(np.abs(stop_arr - start_arr))) + 1
    for t in np.linspace(0.0, 1.0, n_steps):
        coord = np.rint(start_arr + t * (stop_arr - start_arr)).astype(int)
        if np.all(coord >= 0) and np.all(coord < np.asarray(skel.shape)):
            skel[tuple(coord)] = True


def _graph_local_tangents(
    coords: NDArray[np.integer],
    graph,
    spacing: tuple[float, float, float],
) -> NDArray[np.floating]:
    tangents = np.zeros((coords.shape[0], 3), dtype=float)
    spacing_arr = np.asarray(spacing, dtype=float)
    for node, neighbours in enumerate(graph.neighbours):
        if neighbours:
            centre = graph.coordinates[node].astype(float) * spacing_arr
            neigh = graph.coordinates[list(neighbours)].astype(float) * spacing_arr
            tangent = np.mean(neigh - centre, axis=0)
            if np.linalg.norm(tangent) == 0 and len(neighbours) >= 2:
                tangent = neigh[-1] - neigh[0]
            tangents[node] = tangent
    bad = np.linalg.norm(tangents, axis=1) == 0
    if np.any(bad) and coords.shape[0] >= 2:
        fallback = estimate_ordered_tangents(coords, spacing=spacing)
        tangents[bad] = fallback[bad]
    return normalise_vectors(tangents)


def _stable_default_normals(tangents: NDArray[np.floating]) -> NDArray[np.floating]:
    refs = np.asarray(
        [
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    normals = np.zeros_like(tangents)
    for idx, tangent in enumerate(tangents):
        best = None
        best_norm = -np.inf
        for ref in refs:
            projected = ref - np.dot(ref, tangent) * tangent
            norm = np.linalg.norm(projected)
            if norm > best_norm:
                best = projected
                best_norm = norm
        normals[idx] = best
    return normalise_vectors(normals)
