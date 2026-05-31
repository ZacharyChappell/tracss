"""Minimal TraCSS I/O and manifest demo.

This example creates tiny synthetic NIfTI files, writes a manifest, validates
that the images share a grid, and writes standard subject-level outputs. It is
public-safe and does not require private data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from tracss.io import (
    load_nifti,
    manifest_from_dataframe,
    provenance_payload,
    save_nifti,
    validate_manifest_images,
    write_manifest,
    write_subject_outputs,
)


def main() -> None:
    root = Path("outputs/io_manifest_demo")
    image_dir = root / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    reference = np.zeros((8, 8, 8), dtype=float)
    mask = np.zeros((8, 8, 8), dtype=float)
    scalar = np.zeros((8, 8, 8), dtype=float)

    reference[2:6, 2:6, 2:6] = 1.0
    mask[2:6, 2:6, 2:6] = 1.0
    scalar[2:6, 2:6, 2:6] = 0.5

    reference_path = save_nifti(
        reference,
        image_dir / "sub-001_reference.nii.gz",
        affine=affine,
        overwrite=True,
    )
    mask_path = save_nifti(
        mask,
        image_dir / "sub-001_mask.nii.gz",
        affine=affine,
        overwrite=True,
    )
    scalar_path = save_nifti(
        scalar,
        image_dir / "sub-001_qsm.nii.gz",
        affine=affine,
        overwrite=True,
    )

    manifest_table = pd.DataFrame(
        {
            "subject_id": ["sub-001"],
            "reference_image": [reference_path],
            "mask_image": [mask_path],
            "scalar:qsm": [scalar_path],
        }
    )

    manifest_path = write_manifest(
        manifest_table,
        root / "manifest.tsv",
        overwrite=True,
    )
    manifest = manifest_from_dataframe(
        manifest_table,
        require_exists=True,
        path=manifest_path,
    )

    report = validate_manifest_images(manifest)
    report.raise_for_errors()

    loaded_reference = load_nifti(reference_path)
    print("Loaded reference:", loaded_reference.metadata)

    feature_table = pd.DataFrame(
        {
            "subject_id": ["sub-001"],
            "skeleton_index": [0],
            "centre_value": [0.5],
            "qc_pass": [True],
        }
    )
    profile_table = pd.DataFrame(
        {
            "subject_id": ["sub-001"],
            "skeleton_index": [0],
            "offset_mm": [0.0],
            "value": [0.5],
            "valid": [True],
        }
    )

    layout = write_subject_outputs(
        output_root=root / "subjects",
        subject=manifest.records[0],
        feature_table=feature_table,
        profile_table=profile_table,
        metadata=provenance_payload(
            command="python examples/io_manifest_demo.py",
            extra={"manifest": str(manifest_path)},
        ),
        overwrite=True,
    )

    print("Wrote subject outputs to:", layout.subject_dir)


if __name__ == "__main__":
    main()
