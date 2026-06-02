from __future__ import annotations

import numpy as np

from tracss.core import build_graph_segment_frames
from tracss.synthetic import TopologyPhantomConfig, make_topology_phantom


def test_topology_y_junction_has_junction_and_segments() -> None:
    phantom = make_topology_phantom(
        TopologyPhantomConfig(kind="topology_y_junction", shape=(48, 48, 48))
    )

    result = build_graph_segment_frames(
        phantom.ground_truth.skeleton_mask,
        connectivity=6,
        min_sample_nodes=2,
    )

    assert result.summary["n_junctions"] >= 1
    assert result.summary["n_segments"] == 3
    assert result.summary["sample_fraction"] < 1.0
    assert np.all(np.isfinite(result.normals))


def test_topology_plus_junction_has_four_segments() -> None:
    phantom = make_topology_phantom(
        TopologyPhantomConfig(kind="topology_plus_junction", shape=(48, 48, 48))
    )

    result = build_graph_segment_frames(
        phantom.ground_truth.skeleton_mask,
        connectivity=6,
        min_sample_nodes=2,
    )

    assert result.summary["n_junctions"] >= 1
    assert result.summary["n_segments"] == 4
    assert result.segment_table["n_sample_nodes"].min() >= 2


def test_topology_parallel_has_two_disconnected_segments() -> None:
    phantom = make_topology_phantom(
        TopologyPhantomConfig(kind="topology_parallel", shape=(48, 48, 48))
    )

    result = build_graph_segment_frames(
        phantom.ground_truth.skeleton_mask,
        connectivity=6,
        min_sample_nodes=2,
    )

    assert result.summary["n_junctions"] == 0
    assert result.summary["n_segments"] == 2
    assert result.segment_ids.max() == 1


def test_topology_phantom_scalar_is_mask_limited() -> None:
    phantom = make_topology_phantom(
        TopologyPhantomConfig(kind="topology_line", shape=(32, 32, 32))
    )

    assert phantom.scalar.shape == (32, 32, 32)
    assert phantom.mask.dtype == bool
    assert np.all(phantom.scalar[~phantom.mask] == 0.0)
    assert np.sum(phantom.mask) > np.sum(phantom.ground_truth.skeleton_mask)
