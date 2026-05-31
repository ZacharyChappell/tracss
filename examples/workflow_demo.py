"""End-to-end TraCSS workflow demo using synthetic NIfTI files.

This example writes a tiny synthetic phantom to disk, creates a one-subject
manifest, runs the subject workflow using provided ground-truth skeleton and
normal directions, and writes standard TraCSS outputs.

It does not require private data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from tracss.io import manifest_from_dataframe, save_nifti
from tracss.synthetic import PhantomConfig, ScalarProfile, make_straight_cylinder
from tracss.workflows import run_group_tracss


def main() -> None:
    root = Path("outputs/workflow_demo")
    image_dir = root / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    phantom = make_straight_cylinder(
        PhantomConfig(
            kind="straight_cylinder",
            shape=(32, 32, 32),
            radius_mm=4.0,
            profile=ScalarProfile(
                kind="linear_radial_decay",
                radius_mm=4.0,
                centre_value=1.0,
                edge_value=0.2,
            ),
        )
    )

    affine = np.diag([*phantom.spacing, 1.0]).astype(float)

    reference_path = save_nifti(
        phantom.reference,
        image_dir / "sub-001_reference.nii.gz",
        affine=affine,
        overwrite=True,
    )
    mask_path = save_nifti(
        phantom.mask.astype(float),
        image_dir / "sub-001_mask.nii.gz",
        affine=affine,
        overwrite=True,
    )
    scalar_path = save_nifti(
        phantom.scalar,
        image_dir / "sub-001_qsm.nii.gz",
        affine=affine,
        overwrite=True,
    )
    skeleton_path = save_nifti(
        phantom.ground_truth.skeleton_mask.astype(float),
        image_dir / "sub-001_skeleton.nii.gz",
        affine=affine,
        overwrite=True,
    )

    normal_paths = {}
    coords = phantom.ground_truth.skeleton_coordinates
    for component, name in enumerate(("i", "j", "k")):
        normal_image = np.zeros(phantom.shape, dtype=float)
        normal_image[tuple(coords.T)] = phantom.ground_truth.normals[:, component]
        normal_paths[name] = save_nifti(
            normal_image,
            image_dir / f"sub-001_normal_{name}.nii.gz",
            affine=affine,
            overwrite=True,
        )

    manifest = manifest_from_dataframe(
        pd.DataFrame(
            {
                "subject_id": ["sub-001"],
                "reference_image": [reference_path],
                "mask_image": [mask_path],
                "skeleton_image": [skeleton_path],
                "normal_i_image": [normal_paths["i"]],
                "normal_j_image": [normal_paths["j"]],
                "normal_k_image": [normal_paths["k"]],
                "scalar:qsm": [scalar_path],
            }
        ),
        require_exists=True,
    )

    result = run_group_tracss(
        manifest,
        output_root=root / "tracss_outputs",
        config=None,
        overwrite=True,
    )

    # The default group config estimates geometry from the mask/reference. For
    # this demo, the provided geometry is present in the manifest but not used
    # unless explicitly requested. Running with estimated geometry exercises the
    # public workflow defaults.
    print(result.group_metadata)
    print(result.feature_table.head())


if __name__ == "__main__":
    main()
