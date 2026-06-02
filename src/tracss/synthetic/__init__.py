"""Synthetic phantoms and perturbations for TraCSS validation."""

from tracss.synthetic.ground_truth import PhantomGroundTruth, SyntheticPhantom
from tracss.synthetic.perturbations import (
    add_gaussian_noise,
    add_partial_volume_shell,
    bias_field,
    shift_image,
)
from tracss.synthetic.phantoms import (
    PhantomConfig,
    make_crossing_cylinders,
    make_curved_cylinder,
    make_phantom,
    make_straight_cylinder,
    make_variable_width_cylinder,
)
from tracss.synthetic.scalar_fields import ScalarProfile
from tracss.synthetic.topology import (
    TopologyPhantomConfig,
    make_topology_phantom,
    topology_skeleton,
)

__all__ = [
    "PhantomConfig",
    "PhantomGroundTruth",
    "ScalarProfile",
    "SyntheticPhantom",
    "TopologyPhantomConfig",
    "add_gaussian_noise",
    "add_partial_volume_shell",
    "bias_field",
    "make_crossing_cylinders",
    "make_curved_cylinder",
    "make_phantom",
    "make_straight_cylinder",
    "make_topology_phantom",
    "make_variable_width_cylinder",
    "shift_image",
    "topology_skeleton",
]
