"""Scalar-field models for TraCSS synthetic phantoms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.floating]
ProfileKind = Literal[
    "constant",
    "linear_radial_decay",
    "gaussian_radial",
    "edge_enhanced",
    "asymmetric_linear",
    "hollow_core",
]


@dataclass(frozen=True)
class ScalarProfile:
    """Parametric scalar profile for a synthetic tract."""

    kind: ProfileKind = "linear_radial_decay"
    centre_value: float = 1.0
    edge_value: float = 0.2
    background_value: float = 0.0
    radius_mm: float = 5.0
    asymmetry: float = 0.0
    gaussian_sigma_fraction: float = 0.45
    edge_width_fraction: float = 0.15

    def __post_init__(self) -> None:
        if self.kind not in {
            "constant",
            "linear_radial_decay",
            "gaussian_radial",
            "edge_enhanced",
            "asymmetric_linear",
            "hollow_core",
        }:
            raise ValueError(f"Unknown scalar profile kind: {self.kind!r}.")
        if not np.isfinite(self.radius_mm) or self.radius_mm <= 0:
            raise ValueError("radius_mm must be finite and positive.")
        for name in ("centre_value", "edge_value", "background_value", "asymmetry"):
            value = float(getattr(self, name))
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite.")
        if not 0 < self.gaussian_sigma_fraction <= 2:
            raise ValueError("gaussian_sigma_fraction must lie in (0, 2].")
        if not 0 < self.edge_width_fraction <= 1:
            raise ValueError("edge_width_fraction must lie in (0, 1].")

    def evaluate(
        self,
        radial_distance_mm: ArrayLike,
        *,
        signed_axis_mm: ArrayLike | None = None,
        longitudinal_position_mm: ArrayLike | None = None,
    ) -> FloatArray:
        """Evaluate the scalar profile at radial distances."""

        radius = self.radius_mm
        r = np.asarray(radial_distance_mm, dtype=float)
        if not np.all(np.isfinite(r)):
            raise ValueError("radial_distance_mm contains non-finite values.")
        if np.any(r < 0):
            raise ValueError("radial_distance_mm cannot be negative.")

        inside = r <= radius
        scaled = np.clip(r / radius, 0.0, 1.0)
        values = np.full(r.shape, self.background_value, dtype=float)

        if self.kind == "constant":
            tract_values = np.full(r.shape, self.centre_value, dtype=float)

        elif self.kind == "linear_radial_decay":
            tract_values = (
                self.centre_value + (self.edge_value - self.centre_value) * scaled
            )

        elif self.kind == "gaussian_radial":
            sigma = self.gaussian_sigma_fraction * radius
            tract_values = self.edge_value + (
                self.centre_value - self.edge_value
            ) * np.exp(-0.5 * (r / sigma) ** 2)

        elif self.kind == "edge_enhanced":
            width = self.edge_width_fraction * radius
            edge_peak = np.exp(-0.5 * ((r - radius) / width) ** 2)
            tract_values = (
                self.centre_value + (self.edge_value - self.centre_value) * edge_peak
            )

        elif self.kind == "asymmetric_linear":
            tract_values = (
                self.centre_value + (self.edge_value - self.centre_value) * scaled
            )
            if signed_axis_mm is None:
                raise ValueError(
                    "signed_axis_mm is required for asymmetric_linear profiles."
                )
            signed = np.asarray(signed_axis_mm, dtype=float)
            if signed.shape != r.shape:
                raise ValueError("signed_axis_mm shape must match radial distances.")
            tract_values = tract_values + self.asymmetry * np.clip(
                signed / radius,
                -1.0,
                1.0,
            )

        elif self.kind == "hollow_core":
            tract_values = (
                self.edge_value + (self.centre_value - self.edge_value) * scaled**2
            )

        else:  # pragma: no cover - guarded in __post_init__
            raise ValueError(f"Unknown scalar profile kind: {self.kind!r}.")

        if longitudinal_position_mm is not None:
            _ = np.asarray(longitudinal_position_mm, dtype=float)

        values[inside] = tract_values[inside]
        return values
