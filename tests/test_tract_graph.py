from __future__ import annotations

import numpy as np

from tracss.core.tract_graph import (
    build_graph_segment_frames,
    build_skeleton_graph,
    segment_skeleton_graph,
)


def test_build_skeleton_graph_identifies_line_endpoints() -> None:
    skeleton = np.zeros((7, 5, 5), dtype=bool)
    skeleton[1:6, 2, 2] = True

    graph = build_skeleton_graph(skeleton, connectivity=26)

    assert graph.n_nodes == 5
    assert graph.n_edges == 4
    assert graph.endpoints.size == 2
    assert graph.junctions.size == 0


def test_segment_skeleton_graph_extracts_single_line_segment() -> None:
    skeleton = np.zeros((7, 5, 5), dtype=bool)
    skeleton[1:6, 2, 2] = True

    segmented = segment_skeleton_graph(skeleton)

    assert segmented.n_segments == 1
    segment = segmented.segments[0]
    assert segment.n_nodes == 5
    assert segment.n_sample_nodes == 5
    np.testing.assert_array_equal(segment.coordinates[:, 0], np.arange(1, 6))


def test_segment_skeleton_graph_splits_y_junction_into_three_segments() -> None:
    skeleton = np.zeros((7, 7, 7), dtype=bool)
    skeleton[1:4, 3, 3] = True
    skeleton[3, 4:6, 3] = True
    skeleton[3, 3, 4:6] = True

    segmented = segment_skeleton_graph(
        skeleton,
        connectivity=6,
        exclude_junction_samples=True,
        min_sample_nodes=2,
    )

    assert segmented.graph.junctions.size == 1
    assert segmented.n_segments == 3
    assert all(segment.n_sample_nodes >= 2 for segment in segmented.segments)

    junction_coord = segmented.graph.coordinates[segmented.graph.junctions[0]]
    for segment in segmented.segments:
        assert not np.any(np.all(segment.sample_coordinates == junction_coord, axis=1))


def test_build_graph_segment_frames_excludes_junction_and_builds_axes() -> None:
    skeleton = np.zeros((7, 7, 7), dtype=bool)
    skeleton[1:4, 3, 3] = True
    skeleton[3, 4:6, 3] = True
    skeleton[3, 3, 4:6] = True

    result = build_graph_segment_frames(
        skeleton,
        connectivity=6,
        exclude_junction_samples=True,
        min_sample_nodes=2,
    )

    assert result.summary["n_segments"] == 3
    assert result.summary["has_junctions"] is True
    assert result.coordinates.shape[0] == result.normals.shape[0]
    assert result.frame_table["frame_valid"].all()
    assert np.isfinite(result.normals).all()


def test_build_graph_segment_frames_for_simple_line_has_zero_twist() -> None:
    skeleton = np.zeros((8, 5, 5), dtype=bool)
    skeleton[1:7, 2, 2] = True

    result = build_graph_segment_frames(skeleton)

    assert result.summary["n_segments"] == 1
    assert result.summary["n_junctions"] == 0
    assert result.summary["max_segment_twist_degrees"] == 0.0
    assert result.segment_ids.tolist() == [0] * 6
    assert result.segment_indices.tolist() == list(range(6))
