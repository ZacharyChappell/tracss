"""Image I/O utilities for TraCSS.

This module deliberately keeps I/O small, explicit, and testable. It wraps
Nibabel image loading/saving while preserving enough spatial metadata for
TraCSS geometry checks.

All arrays are represented in NumPy voxel-index order. World-space orientation
interpretation is left to the image affine; TraCSS core methods operate on
already-aligned images.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel import Nifti1Image
from numpy.typing import ArrayLike, NDArray

from tracss.core.geometry import validate_spacing, voxel_sizes_from_affine

FloatArray = NDArray[np.floating]
BoolArray = NDArray[np.bool_]


NIFTI_SUFFIXES = (".nii", ".nii.gz")


@dataclass(frozen=True)
class ImageMetadata:
    """Spatial metadata for a 3D NIfTI image."""

    path: Path | None
    shape: tuple[int, int, int]
    affine: FloatArray
    spacing: tuple[float, float, float]
    dtype: str
    description: str = ""

    def same_grid(
        self,
        other: ImageMetadata,
        *,
        affine_atol: float = 1e-5,
        spacing_atol: float = 1e-6,
    ) -> bool:
        """Return whether two image metadata objects describe the same grid."""

        return (
            self.shape == other.shape
            and np.allclose(self.affine, other.affine, atol=affine_atol)
            and np.allclose(self.spacing, other.spacing, atol=spacing_atol)
        )


@dataclass(frozen=True)
class LoadedImage:
    """Loaded 3D image array plus metadata."""

    data: FloatArray
    metadata: ImageMetadata
    header: nib.Nifti1Header | None = None

    @property
    def shape(self) -> tuple[int, int, int]:
        """Image shape."""

        return self.metadata.shape

    @property
    def affine(self) -> FloatArray:
        """Voxel-to-world affine."""

        return self.metadata.affine

    @property
    def spacing(self) -> tuple[float, float, float]:
        """Voxel spacing in millimetres."""

        return self.metadata.spacing

    def with_data(
        self, data: ArrayLike, *, description: str | None = None
    ) -> LoadedImage:
        """Return a copy with replaced data and preserved grid metadata."""

        arr = _validate_image_array(data, name="data")
        if arr.shape != self.shape:
            raise ValueError("replacement data shape does not match image grid.")
        metadata = self.metadata
        if description is not None:
            metadata = replace(metadata, description=description)
        return LoadedImage(data=arr, metadata=metadata, header=self.header)


def is_nifti_path(path: str | Path) -> bool:
    """Return whether a path looks like a NIfTI image path."""

    p = Path(path)
    name = p.name.lower()
    return name.endswith(NIFTI_SUFFIXES)


def require_nifti_path(path: str | Path) -> Path:
    """Validate that a path has a NIfTI suffix."""

    p = Path(path)
    if not is_nifti_path(p):
        raise ValueError(f"Expected a NIfTI path ending with {NIFTI_SUFFIXES}: {p}")
    return p


def load_nifti(
    path: str | Path,
    *,
    dtype: type | str = np.float64,
    allow_nan: bool = True,
    ensure_3d: bool = True,
) -> LoadedImage:
    """Load a NIfTI image into a ``LoadedImage`` container."""

    p = require_nifti_path(path)
    if not p.exists():
        raise FileNotFoundError(f"Image file does not exist: {p}")

    img = nib.load(str(p))
    data = np.asarray(img.get_fdata(dtype=dtype), dtype=dtype)

    if ensure_3d and data.ndim != 3:
        raise ValueError(f"Expected a 3D image, got shape {data.shape} from {p}.")
    if data.ndim < 3:
        raise ValueError(f"Image must have at least 3 dimensions, got {data.ndim}.")
    if data.ndim > 3:
        data = np.squeeze(data)
        if ensure_3d and data.ndim != 3:
            raise ValueError(
                f"Image cannot be squeezed to 3D; original path was {p}, "
                f"squeezed shape is {data.shape}."
            )

    if not allow_nan and not np.all(np.isfinite(data)):
        raise ValueError(f"Image contains non-finite values: {p}")

    affine = np.asarray(img.affine, dtype=float)
    metadata = ImageMetadata(
        path=p,
        shape=tuple(int(x) for x in data.shape),
        affine=affine,
        spacing=voxel_sizes_from_affine(affine),
        dtype=str(data.dtype),
        description=str(img.header.get("descrip", b"")).strip(),
    )
    return LoadedImage(data=data, metadata=metadata, header=img.header.copy())


def load_mask(
    path: str | Path,
    *,
    threshold: float = 0.5,
    allow_empty: bool = False,
) -> tuple[BoolArray, ImageMetadata]:
    """Load a NIfTI mask and binarise it by threshold."""

    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite.")

    loaded = load_nifti(path, allow_nan=False)
    mask = loaded.data >= threshold
    if not allow_empty and not np.any(mask):
        raise ValueError(f"Mask contains no foreground voxels: {path}")
    return mask, loaded.metadata


def save_nifti(
    data: ArrayLike,
    path: str | Path,
    *,
    affine: ArrayLike,
    header: nib.Nifti1Header | None = None,
    dtype: type | str | None = np.float32,
    overwrite: bool = False,
    description: str | None = None,
) -> Path:
    """Save an array as a NIfTI image."""

    p = require_nifti_path(path)
    if p.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing image: {p}")
    p.parent.mkdir(parents=True, exist_ok=True)

    arr = _validate_image_array(data, name="data", allow_nan=True)
    if dtype is not None:
        arr = arr.astype(dtype)

    aff = np.asarray(affine, dtype=float)
    if aff.shape != (4, 4):
        raise ValueError("affine must have shape (4, 4).")
    if not np.all(np.isfinite(aff)):
        raise ValueError("affine contains non-finite values.")

    out_header = header.copy() if header is not None else None
    img = Nifti1Image(arr, aff, header=out_header)
    if description is not None:
        img.header["descrip"] = description[:79]

    nib.save(img, str(p))
    return p


def save_like(
    data: ArrayLike,
    reference: LoadedImage | ImageMetadata | str | Path,
    path: str | Path,
    *,
    dtype: type | str | None = np.float32,
    overwrite: bool = False,
    description: str | None = None,
) -> Path:
    """Save data using the affine/header from a reference image."""

    if isinstance(reference, LoadedImage):
        affine = reference.affine
        header = reference.header
        shape = reference.shape
    elif isinstance(reference, ImageMetadata):
        affine = reference.affine
        header = None
        shape = reference.shape
    else:
        loaded = load_nifti(reference)
        affine = loaded.affine
        header = loaded.header
        shape = loaded.shape

    arr = _validate_image_array(data, name="data", allow_nan=True)
    if arr.shape != shape:
        raise ValueError(
            f"data shape {arr.shape} does not match reference shape {shape}."
        )

    return save_nifti(
        arr,
        path,
        affine=affine,
        header=header,
        dtype=dtype,
        overwrite=overwrite,
        description=description,
    )


def image_metadata_from_array(
    data: ArrayLike,
    *,
    affine: ArrayLike | None = None,
    spacing: Iterable[float] | None = None,
    description: str = "",
) -> ImageMetadata:
    """Create image metadata for synthetic or in-memory arrays."""

    arr = _validate_image_array(data, name="data", allow_nan=True)
    if affine is None:
        if spacing is None:
            spacing_tuple = (1.0, 1.0, 1.0)
        else:
            spacing_tuple = validate_spacing(spacing)
        aff = np.diag([*spacing_tuple, 1.0]).astype(float)
    else:
        aff = np.asarray(affine, dtype=float)
        if aff.shape != (4, 4):
            raise ValueError("affine must have shape (4, 4).")
        spacing_tuple = voxel_sizes_from_affine(aff)

    return ImageMetadata(
        path=None,
        shape=tuple(int(x) for x in arr.shape),
        affine=aff,
        spacing=spacing_tuple,
        dtype=str(arr.dtype),
        description=description,
    )


def assert_same_grid(
    images: Iterable[LoadedImage | ImageMetadata],
    *,
    affine_atol: float = 1e-5,
    spacing_atol: float = 1e-6,
) -> ImageMetadata:
    """Validate that all images share shape, affine, and spacing."""

    items = list(images)
    if not items:
        raise ValueError("No images provided for grid comparison.")

    metadata = [
        item.metadata if isinstance(item, LoadedImage) else item for item in items
    ]
    reference = metadata[0]
    for idx, meta in enumerate(metadata[1:], start=1):
        if not reference.same_grid(
            meta,
            affine_atol=affine_atol,
            spacing_atol=spacing_atol,
        ):
            raise ValueError(
                "Image grid mismatch at item "
                f"{idx}: reference shape={reference.shape}, shape={meta.shape}."
            )
    return reference


def coerce_image_data(
    image: LoadedImage | ArrayLike,
    *,
    name: str = "image",
) -> FloatArray:
    """Return image data from either a LoadedImage or array-like input."""

    if isinstance(image, LoadedImage):
        return image.data
    return _validate_image_array(image, name=name, allow_nan=True)


def _validate_image_array(
    data: ArrayLike,
    *,
    name: str,
    allow_nan: bool = True,
) -> FloatArray:
    arr = np.asarray(data, dtype=float)
    if arr.ndim != 3:
        raise ValueError(f"{name} must be a 3D array.")
    if not allow_nan and not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values.")
    return arr
