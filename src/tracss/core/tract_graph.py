"""Graph-based skeleton segmentation for TraCSS.

Signed TraCSS features require consistent local coordinate frames. A whole
skeleton mask may contain branches, junctions, and crossing-like graph
configurations. Treating such a mask as one ordered path makes asymmetry and
cluster interpretation ambiguous.

This module converts a skeleton mask into a voxel graph and extracts maximal
unbranched segments. Stable cross-sectional frames can then be built per
segment, while junction voxels are flagged or excluded from signed sampling.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from tracss.core.frames import CrossSectionFrame, build_reference_guided_frame
from tracss.core.geometry import validate_3d_mask, validate_spacing

IntArray = NDArray[np.integer]
FloatArray = NDArray[np.floating]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class SkeletonGraph:
    """Voxel graph representation of a skeleton mask."""

    skeleton: BoolArray
    coordinates: IntArray
    neighbours: tuple[tuple[int, ...], ...]
    degrees: IntArray
    endpoints: IntArray
    junctions: IntArray
    isolated: IntArray
    index_image: IntArray
    connectivity: int

    @property
    def n_nodes(self) -> int:
        """Number of skeleton graph nodes."""

        return int(self.coordinates.shape[0])

    @property
    def n_edges(self) -> int:
        """Number of undirected graph edges."""

        return int(sum(len(item) for item in self.neighbours) // 2)

    @property
    def has_junctions(self) -> bool:
        """Return True if any node has graph degree > 2."""

        return bool(self.junctions.size > 0)

    def node_table(self) -> pd.DataFrame:
        """Return graph nodes and topology labels."""

        node_type = np.full(self.n_nodes, "interior", dtype=object)
        node_type[self.endpoints] = "endpoint"
        node_type[self.junctions] = "junction"
        node_type[self.isolated] = "isolated"

        return pd.DataFrame(
            {
                "node": np.arange(self.n_nodes, dtype=int),
                "i": self.coordinates[:, 0],
                "j": self.coordinates[:, 1],
                "k": self.coordinates[:, 2],
                "degree": self.degrees,
                "node_type": node_type,
            }
        )


@dataclass(frozen=True)
class SkeletonSegment:
    """One maximal unbranched skeleton graph segment."""

    segment_id: int
    node_indices: IntArray
    coordinates: IntArray
    sample_node_indices: IntArray
    sample_coordinates: IntArray
    start_node: int
    end_node: int
    start_degree: int
    end_degree: int
    closed_loop: bool
    length_mm: float

    @property
    def n_nodes(self) -> int:
        """Number of nodes in the full segment path."""

        return int(self.node_indices.shape[0])

    @property
    def n_sample_nodes(self) -> int:
        """Number of nodes used for signed sampling."""

        return int(self.sample_node_indices.shape[0])


@dataclass(frozen=True)
class SegmentedSkeleton:
    """Skeleton graph plus extracted unbranched segments."""

    graph: SkeletonGraph
    segments: tuple[SkeletonSegment, ...]
    segment_image: IntArray
    sample_segment_image: IntArray

    @property
    def n_segments(self) -> int:
        """Number of extracted segments."""

        return int(len(self.segments))

    @property
    def n_sample_nodes(self) -> int:
        """Total number of sample nodes across segments."""

        return int(sum(segment.n_sample_nodes for segment in self.segments))

    def segment_table(self) -> pd.DataFrame:
        """Return one row per extracted segment."""

        rows = []
        for segment in self.segments:
            rows.append(
                {
                    "segment_id": segment.segment_id,
                    "n_nodes": segment.n_nodes,
                    "n_sample_nodes": segment.n_sample_nodes,
                    "start_node": segment.start_node,
                    "end_node": segment.end_node,
                    "start_degree": segment.start_degree,
                    "end_degree": segment.end_degree,
                    "closed_loop": segment.closed_loop,
                    "length_mm": segment.length_mm,
                    "start_i": segment.coordinates[0, 0],
                    "start_j": segment.coordinates[0, 1],
                    "start_k": segment.coordinates[0, 2],
                    "end_i": segment.coordinates[-1, 0],
                    "end_j": segment.coordinates[-1, 1],
                    "end_k": segment.coordinates[-1, 2],
                }
            )
        return pd.DataFrame.from_records(rows)


@dataclass(frozen=True)
class GraphFrameResult:
    """Stable frames constructed over graph skeleton segments."""

    segmented: SegmentedSkeleton
    frames: tuple[CrossSectionFrame, ...]
    coordinates: IntArray
    normals: FloatArray
    segment_ids: IntArray
    segment_indices: IntArray
    normal_field: FloatArray
    frame_table: pd.DataFrame
    segment_table: pd.DataFrame
    summary: dict[str, float | int | bool]


def build_skeleton_graph(
    skeleton: ArrayLike,
    *,
    connectivity: int = 26,
) -> SkeletonGraph:
    """Build a voxel-neighbour graph from a 3D skeleton mask."""

    mask = validate_3d_mask(skeleton, name="skeleton")
    coords = np.argwhere(mask).astype(int)
    if coords.size == 0:
        raise ValueError("skeleton is empty.")

    offsets = neighbour_offsets(connectivity)
    index_image = np.full(mask.shape, -1, dtype=int)
    index_image[tuple(coords.T)] = np.arange(coords.shape[0], dtype=int)

    neighbours: list[tuple[int, ...]] = []
    shape = np.asarray(mask.shape, dtype=int)
    for coord in coords:
        current = []
        for offset in offsets:
            candidate = coord + offset
            if np.any(candidate < 0) or np.any(candidate >= shape):
                continue
            node = int(index_image[tuple(candidate)])
            if node >= 0:
                current.append(node)
        neighbours.append(tuple(sorted(set(current))))

    degrees = np.asarray([len(item) for item in neighbours], dtype=int)

    return SkeletonGraph(
        skeleton=mask,
        coordinates=coords,
        neighbours=tuple(neighbours),
        degrees=degrees,
        endpoints=np.flatnonzero(degrees == 1).astype(int),
        junctions=np.flatnonzero(degrees > 2).astype(int),
        isolated=np.flatnonzero(degrees == 0).astype(int),
        index_image=index_image,
        connectivity=connectivity,
    )


def segment_skeleton_graph(
    skeleton: ArrayLike,
    *,
    spacing: Iterable[float] = (1.0, 1.0, 1.0),
    connectivity: int = 26,
    exclude_junction_samples: bool = True,
    min_sample_nodes: int = 2,
    allow_closed_loops: bool = False,
) -> SegmentedSkeleton:
    """Extract maximal unbranched graph segments from a skeleton mask.

    Segments are paths between graph key nodes. Key nodes are endpoints,
    junctions, isolated nodes, and loop starts. Degree-2 nodes are interior
    points.

    Junction voxels are retained in the full path for topology, but are excluded
    from signed sampling by default.
    """

    if min_sample_nodes < 2:
        raise ValueError("min_sample_nodes must be at least 2.")

    graph = build_skeleton_graph(skeleton, connectivity=connectivity)
    spacing_tuple = validate_spacing(spacing)

    segments: list[SkeletonSegment] = []
    visited_edges: set[tuple[int, int]] = set()

    key_nodes = set(
        np.flatnonzero((graph.degrees != 2) & (graph.degrees > 0)).astype(int).tolist()
    )

    for start in sorted(key_nodes):
        for neighbour in graph.neighbours[start]:
            edge = _edge_key(start, neighbour)
            if edge in visited_edges:
                continue
            path = _walk_segment_from_key_node(
                graph,
                start=start,
                first=neighbour,
                key_nodes=key_nodes,
                visited_edges=visited_edges,
            )
            segment = _make_segment(
                graph=graph,
                node_indices=np.asarray(path, dtype=int),
                segment_id=len(segments),
                spacing=spacing_tuple,
                exclude_junction_samples=exclude_junction_samples,
                closed_loop=False,
            )
            if segment.n_sample_nodes >= min_sample_nodes:
                segments.append(segment)

    unvisited_nodes = _unvisited_degree_two_nodes(graph, visited_edges)
    while unvisited_nodes.size:
        if not allow_closed_loops:
            raise ValueError(
                "Skeleton contains a closed loop or disconnected degree-2 "
                "component. Closed-loop signed frames are not enabled."
            )
        loop_path = _walk_closed_loop(graph, start=int(unvisited_nodes[0]))
        for a, b in zip(loop_path[:-1], loop_path[1:], strict=False):
            visited_edges.add(_edge_key(a, b))
        segment = _make_segment(
            graph=graph,
            node_indices=np.asarray(loop_path[:-1], dtype=int),
            segment_id=len(segments),
            spacing=spacing_tuple,
            exclude_junction_samples=exclude_junction_samples,
            closed_loop=True,
        )
        if segment.n_sample_nodes >= min_sample_nodes:
            segments.append(segment)
        unvisited_nodes = _unvisited_degree_two_nodes(graph, visited_edges)

    if not segments:
        raise ValueError("No valid unbranched skeleton segments were extracted.")

    segment_image = np.full(graph.skeleton.shape, -1, dtype=int)
    sample_segment_image = np.full(graph.skeleton.shape, -1, dtype=int)
    for segment in segments:
        segment_image[tuple(segment.coordinates.T)] = segment.segment_id
        if segment.sample_coordinates.size:
            sample_segment_image[tuple(segment.sample_coordinates.T)] = (
                segment.segment_id
            )

    return SegmentedSkeleton(
        graph=graph,
        segments=tuple(segments),
        segment_image=segment_image,
        sample_segment_image=sample_segment_image,
    )


def build_graph_segment_frames(
    skeleton: ArrayLike,
    *,
    spacing: Iterable[float] = (1.0, 1.0, 1.0),
    connectivity: int = 26,
    reference_axes: ArrayLike = (
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 0.0),
    ),
    exclude_junction_samples: bool = True,
    min_sample_nodes: int = 2,
    max_twist_degrees: float = 45.0,
) -> GraphFrameResult:
    """Build stable frame axes for all unbranched graph segments."""

    if not np.isfinite(max_twist_degrees) or max_twist_degrees < 0:
        raise ValueError("max_twist_degrees must be finite and non-negative.")

    segmented = segment_skeleton_graph(
        skeleton,
        spacing=spacing,
        connectivity=connectivity,
        exclude_junction_samples=exclude_junction_samples,
        min_sample_nodes=min_sample_nodes,
    )

    frames: list[CrossSectionFrame] = []
    coordinate_rows = []
    normal_rows = []
    segment_ids = []
    segment_indices = []
    frame_tables = []
    segment_quality_rows = []

    normal_field = np.zeros(segmented.graph.skeleton.shape + (3,), dtype=float)

    for segment in segmented.segments:
        frame = build_reference_guided_frame(
            segment.sample_coordinates,
            spacing=spacing,
            reference_axes=reference_axes,
        )
        if frame.n_points != segment.n_sample_nodes:
            raise RuntimeError("Frame/sample-node size mismatch.")

        twist = frame.twist_angle_degrees[frame.valid]
        max_twist = float(np.max(twist)) if twist.size else np.nan
        if np.isfinite(max_twist) and max_twist > max_twist_degrees:
            raise ValueError(
                f"Segment {segment.segment_id} exceeded max_twist_degrees; "
                "signed features would be ambiguous."
            )

        frames.append(frame)
        normal_field[tuple(segment.sample_coordinates.T)] = frame.primary_axis

        coordinate_rows.append(segment.sample_coordinates)
        normal_rows.append(frame.primary_axis)
        segment_ids.append(
            np.full(segment.n_sample_nodes, segment.segment_id, dtype=int)
        )
        segment_indices.append(np.arange(segment.n_sample_nodes, dtype=int))

        table = frame.as_table()
        table.insert(0, "segment_id", segment.segment_id)
        table["node_index"] = segment.sample_node_indices
        frame_tables.append(table)

        segment_quality_rows.append(
            {
                "segment_id": segment.segment_id,
                "frame_valid_fraction": float(np.mean(frame.valid)),
                "frame_max_twist_angle_degrees": max_twist,
                "frame_mean_twist_angle_degrees": float(np.mean(twist))
                if twist.size
                else np.nan,
                "frame_p95_twist_angle_degrees": float(np.quantile(twist, 0.95))
                if twist.size
                else np.nan,
            }
        )

    coordinates = np.vstack(coordinate_rows).astype(int)
    normals = np.vstack(normal_rows).astype(float)
    all_segment_ids = np.concatenate(segment_ids).astype(int)
    all_segment_indices = np.concatenate(segment_indices).astype(int)
    frame_table = pd.concat(frame_tables, axis=0, ignore_index=True)

    segment_table = segmented.segment_table().merge(
        pd.DataFrame.from_records(segment_quality_rows),
        on="segment_id",
        how="left",
    )

    summary = {
        "n_graph_nodes": segmented.graph.n_nodes,
        "n_graph_edges": segmented.graph.n_edges,
        "n_segments": segmented.n_segments,
        "n_sample_nodes": segmented.n_sample_nodes,
        "n_endpoints": int(segmented.graph.endpoints.size),
        "n_junctions": int(segmented.graph.junctions.size),
        "has_junctions": bool(segmented.graph.has_junctions),
        "sample_fraction": float(segmented.n_sample_nodes / segmented.graph.n_nodes),
        "max_segment_twist_degrees": float(
            np.nanmax(segment_table["frame_max_twist_angle_degrees"])
        ),
    }

    return GraphFrameResult(
        segmented=segmented,
        frames=tuple(frames),
        coordinates=coordinates,
        normals=normals,
        segment_ids=all_segment_ids,
        segment_indices=all_segment_indices,
        normal_field=normal_field,
        frame_table=frame_table,
        segment_table=segment_table,
        summary=summary,
    )


def neighbour_offsets(connectivity: int) -> IntArray:
    """Return voxel offsets for 6-, 18-, or 26-connectivity."""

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


def _walk_segment_from_key_node(
    graph: SkeletonGraph,
    *,
    start: int,
    first: int,
    key_nodes: set[int],
    visited_edges: set[tuple[int, int]],
) -> list[int]:
    path = [start, first]
    visited_edges.add(_edge_key(start, first))

    previous = start
    current = first

    while current not in key_nodes:
        candidates = [node for node in graph.neighbours[current] if node != previous]
        if not candidates:
            break
        if len(candidates) > 1:
            raise ValueError("Encountered branch inside nominal unbranched segment.")
        nxt = candidates[0]
        visited_edges.add(_edge_key(current, nxt))
        path.append(nxt)
        previous, current = current, nxt

    return path


def _walk_closed_loop(graph: SkeletonGraph, *, start: int) -> list[int]:
    path = [start]
    previous = -1
    current = start

    while True:
        candidates = [node for node in graph.neighbours[current] if node != previous]
        if not candidates:
            raise ValueError("Unexpected open end while walking closed loop.")
        nxt = candidates[0]
        path.append(nxt)
        if nxt == start:
            break
        previous, current = current, nxt
        if len(path) > graph.n_nodes + 1:
            raise RuntimeError("Closed-loop walk exceeded graph size.")

    return path


def _make_segment(
    *,
    graph: SkeletonGraph,
    node_indices: IntArray,
    segment_id: int,
    spacing: tuple[float, float, float],
    exclude_junction_samples: bool,
    closed_loop: bool,
) -> SkeletonSegment:
    coords = graph.coordinates[node_indices]
    sample_mask = np.ones(node_indices.shape[0], dtype=bool)
    if exclude_junction_samples:
        sample_mask &= graph.degrees[node_indices] <= 2
    sample_node_indices = node_indices[sample_mask]
    sample_coordinates = graph.coordinates[sample_node_indices]

    return SkeletonSegment(
        segment_id=segment_id,
        node_indices=node_indices.astype(int),
        coordinates=coords.astype(int),
        sample_node_indices=sample_node_indices.astype(int),
        sample_coordinates=sample_coordinates.astype(int),
        start_node=int(node_indices[0]),
        end_node=int(node_indices[-1]),
        start_degree=int(graph.degrees[node_indices[0]]),
        end_degree=int(graph.degrees[node_indices[-1]]),
        closed_loop=closed_loop,
        length_mm=_path_length_mm(coords, spacing),
    )


def _path_length_mm(
    coordinates: IntArray,
    spacing: tuple[float, float, float],
) -> float:
    if coordinates.shape[0] < 2:
        return 0.0
    spacing_arr = np.asarray(spacing, dtype=float)
    coords_mm = coordinates.astype(float) * spacing_arr
    diff = np.diff(coords_mm, axis=0)
    return float(np.sum(np.linalg.norm(diff, axis=1)))


def _unvisited_degree_two_nodes(
    graph: SkeletonGraph,
    visited_edges: set[tuple[int, int]],
) -> IntArray:
    nodes = []
    for node, degree in enumerate(graph.degrees):
        if degree != 2:
            continue
        incident = [_edge_key(node, neighbour) for neighbour in graph.neighbours[node]]
        if any(edge not in visited_edges for edge in incident):
            nodes.append(node)
    return np.asarray(nodes, dtype=int)


def _edge_key(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)
