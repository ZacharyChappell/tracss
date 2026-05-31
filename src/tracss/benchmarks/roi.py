"""ROI benchmark comparators for TraCSS.

ROI summaries are intentionally simple baselines. They test whether TraCSS
profile features recover cross-sectional structure beyond what is captured by
ordinary mask-level or atlas-label means.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from tracss.core.geometry import validate_3d_array, validate_3d_mask

FloatArray = NDArray[np.floating]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class ROISummary:
    """Summary statistics for one ROI."""

    roi_name: str
    n_voxels: int
    mean: float
    std: float
    median: float
    minimum: float
    maximum: float

    def as_dict(self) -> dict[str, float | int | str]:
        """Return summary as a plain dictionary."""

        return {
            "roi_name": self.roi_name,
            "n_voxels": self.n_voxels,
            "mean": self.mean,
            "std": self.std,
            "median": self.median,
            "min": self.minimum,
            "max": self.maximum,
        }


def summarise_roi(
    image: ArrayLike,
    mask: ArrayLike,
    *,
    roi_name: str = "roi",
    require_nonempty: bool = True,
) -> ROISummary:
    """Summarise image values inside a binary ROI mask."""

    arr = validate_3d_array(image, allow_nan=True)
    m = validate_3d_mask(mask)
    if arr.shape != m.shape:
        raise ValueError("image and mask shapes do not match.")

    values = arr[m]
    values = values[np.isfinite(values)]

    if values.size == 0:
        if require_nonempty:
            raise ValueError(f"ROI {roi_name!r} contains no finite voxels.")
        return ROISummary(
            roi_name=roi_name,
            n_voxels=0,
            mean=np.nan,
            std=np.nan,
            median=np.nan,
            minimum=np.nan,
            maximum=np.nan,
        )

    return ROISummary(
        roi_name=roi_name,
        n_voxels=int(values.size),
        mean=float(np.mean(values)),
        std=float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
        median=float(np.median(values)),
        minimum=float(np.min(values)),
        maximum=float(np.max(values)),
    )


def summarise_label_rois(
    image: ArrayLike,
    labels: ArrayLike,
    *,
    label_names: Mapping[int, str] | None = None,
    include_zero: bool = False,
    require_nonempty: bool = False,
) -> pd.DataFrame:
    """Summarise values inside integer-labelled ROIs."""

    arr = validate_3d_array(image, allow_nan=True)
    lab = np.asarray(labels)
    if lab.shape != arr.shape:
        raise ValueError("labels shape does not match image shape.")
    if lab.ndim != 3:
        raise ValueError("labels must be a 3D image.")

    rows = []
    for label in sorted(np.unique(lab.astype(int))):
        if label == 0 and not include_zero:
            continue
        roi_name = label_names.get(label, str(label)) if label_names else str(label)
        summary = summarise_roi(
            arr,
            lab == label,
            roi_name=roi_name,
            require_nonempty=require_nonempty,
        ).as_dict()
        rows.append({"label": int(label), **summary})

    return pd.DataFrame.from_records(rows)


def roi_benchmark_for_maps(
    images: Mapping[str, ArrayLike],
    mask: ArrayLike,
    *,
    case: str | None = None,
    roi_name: str = "mask",
    method_name: str = "roi_mean",
) -> pd.DataFrame:
    """Compute ROI summaries for multiple scalar maps."""

    if not images:
        raise ValueError("images mapping is empty.")

    rows = []
    for map_name, image in images.items():
        summary = summarise_roi(image, mask, roi_name=roi_name).as_dict()
        rows.append(
            {
                "method": method_name,
                "case": case,
                "map_name": map_name,
                **summary,
                "benchmark_estimate": summary["mean"],
                "benchmark_feature": "roi_mean",
            }
        )

    return pd.DataFrame.from_records(rows)


def labelled_roi_benchmark_for_maps(
    images: Mapping[str, ArrayLike],
    labels: ArrayLike,
    *,
    case: str | None = None,
    label_names: Mapping[int, str] | None = None,
    include_zero: bool = False,
    method_name: str = "labelled_roi_mean",
) -> pd.DataFrame:
    """Compute labelled-ROI benchmark summaries for multiple maps."""

    if not images:
        raise ValueError("images mapping is empty.")

    frames = []
    for map_name, image in images.items():
        table = summarise_label_rois(
            image,
            labels,
            label_names=label_names,
            include_zero=include_zero,
        )
        table.insert(0, "method", method_name)
        table.insert(1, "case", case)
        table.insert(2, "map_name", map_name)
        table["benchmark_estimate"] = table["mean"]
        table["benchmark_feature"] = "labelled_roi_mean"
        frames.append(table)

    return pd.concat(frames, axis=0, ignore_index=True)


def roi_null_shuffle(
    image: ArrayLike,
    mask: ArrayLike,
    *,
    n_permutations: int = 100,
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate a simple ROI null by shuffling finite values within the mask.

    This preserves the marginal value distribution but destroys spatial
    structure. It is useful as a low-level negative-control baseline.
    """

    if n_permutations <= 0:
        raise ValueError("n_permutations must be positive.")

    arr = validate_3d_array(image, allow_nan=True)
    m = validate_3d_mask(mask)
    if arr.shape != m.shape:
        raise ValueError("image and mask shapes do not match.")

    values = arr[m]
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("mask contains no finite image values.")

    rng = np.random.default_rng(seed)
    rows = []
    for permutation in range(n_permutations):
        shuffled = rng.permutation(values)
        rows.append(
            {
                "permutation": permutation,
                "method": "roi_value_shuffle_null",
                "benchmark_feature": "roi_mean",
                "benchmark_estimate": float(np.mean(shuffled)),
                "std": float(np.std(shuffled, ddof=1)) if shuffled.size > 1 else 0.0,
            }
        )
    return pd.DataFrame.from_records(rows)
