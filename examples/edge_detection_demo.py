"""Interactive profile-edge detection demo for TraCSS.

This example compares the implemented profile-level edge strategies on simple
1D synthetic profiles. It is intended for Spyder/manual inspection.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from tracss.core.edges import detect_profile_edges


def main() -> None:
    offsets = np.array([-4, -3, -2, -1, 0, 1, 2, 3, 4], dtype=float)
    valid = np.ones_like(offsets, dtype=bool)

    profiles = {
        "linear_decay": np.array([0.2, 0.4, 0.6, 0.8, 1.0, 0.8, 0.6, 0.4, 0.2]),
        "sharp_transition": np.array([0.2, 0.2, 0.2, 0.6, 1.0, 0.6, 0.2, 0.2, 0.2]),
        "asymmetric": np.array([0.1, 0.2, 0.3, 0.7, 1.0, 0.9, 0.7, 0.5, 0.4]),
    }
    strategies = ["valid_extent", "gradient_peak", "half_max"]

    for name, values in profiles.items():
        fig, ax = plt.subplots()
        ax.plot(offsets, values, marker="o", label=name)
        ax.axvline(0.0, linestyle="--", linewidth=1.0)

        for strategy in strategies:
            edges = detect_profile_edges(
                values,
                valid,
                offsets,
                strategy=strategy,
            )
            print(name, strategy, edges)
            if edges.left is not None:
                ax.scatter(
                    [edges.left.offset_mm],
                    [edges.left.value],
                    marker="x",
                    s=80,
                    label=f"{strategy} left",
                )
            if edges.right is not None:
                ax.scatter(
                    [edges.right.offset_mm],
                    [edges.right.value],
                    marker="+",
                    s=80,
                    label=f"{strategy} right",
                )

        ax.set_xlabel("Offset from skeleton (mm)")
        ax.set_ylabel("Scalar value")
        ax.set_title(f"Profile-edge strategies: {name}")
        ax.legend(loc="best")
        ax.grid(True)

    plt.show()


if __name__ == "__main__":
    main()
