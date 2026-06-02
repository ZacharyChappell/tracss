"""Run canonical TraCSS geometry validation.

Canonical geometry validation tests the deployable TraCSS geometry model:

    skeleton mask
      -> skeleton graph
      -> unbranched graph segments
      -> reference-guided continuous frame per segment
      -> junction-aware signed sampling support

Legacy Hessian/reference normal-axis checks are intentionally not part of
 the canonical geometry validation because I found those axes to be
 unstable for signed anatomical asymmetry.

"""

from __future__ import annotations

# ruff: noqa: E402
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from validation.synthetic.scripts.run_graph_frame_validation import main

if __name__ == "__main__":
    raise SystemExit(main())
