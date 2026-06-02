# TraCSS

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20511199.svg)](https://doi.org/10.5281/zenodo.20511199)
TraCSS is a Python package for tract-centred cross-sectional profiling of white-matter MRI scalar maps.

The method represents white-matter structure using skeleton or centreline-like support points, estimates local cross-sectional sampling frames, samples scalar maps around each support point, and summarises the resulting profiles as interpretable features. The current implementation focuses on method development, synthetic validation, benchmark comparisons, and reproducible analysis scripts for a first methods paper.

## Current status

TraCSS is under active development. The core package, synthetic phantoms, profile sampling, feature extraction, QC summaries, benchmark utilities, and paper-analysis scripts are in place. The main remaining work is to run the full validation matrix, review the resulting figures and tables, and refine the manuscript-facing analyses.

## Installation

Clone the repository and install it in editable mode:

```bash
git clone git@github.com:ZacharyChappell/tracss.git
cd tracss
pip install -e .
```

For development, install the optional test dependencies listed in `pyproject.toml`, then run:

```bash
ruff check .
python -m pytest -q
```

## Repository structure

* `src/tracss/`: reusable Python package.
* `tests/`: unit and workflow tests.
* `examples/`: small synthetic examples and API demonstrations.
* `configs/`: default and example configuration files.
* `validation/`: synthetic validation and benchmark workflows.
* `paper_analyses/`: analysis scripts for manuscript figures, tables, and readiness checks.
* `paper/`: manuscript outline and figure/table manifests.
* `docs/`: method notes, input assumptions, and validation plans.

## Method overview

TraCSS is built around four steps:

1. define skeleton or tract-centred support points;
2. estimate local sampling directions or cross-sectional frames;
3. sample scalar MRI maps across each local profile;
4. extract centre, edge, width, gradient, asymmetry, distribution, polarity, and QC features.

The method is intended for already preprocessed and spatially aligned scalar maps, such as diffusion-derived metrics, QSM, R2*, MT, or other white-matter MRI contrasts. It is not a reconstruction pipeline for diffusion MRI, GRE, or QSM data.

## Validation

The validation code uses synthetic phantoms with known ground truth, including straight and curved tracts, topology stress tests, controlled noise, misregistration, sampling sensitivity analyses, edge-strategy comparisons, and effect-injection experiments. Benchmark utilities include ROI, centreline, voxelwise, and TBSS-like skeleton-table comparators.

## Paper analyses

The `paper_analyses/` folder contains scripts for the first TraCSS methods and validation paper. These scripts use the package as a downstream user would, rather than defining reusable method code.

## Citation

The initial public development snapshot of TraCSS is archived on Zenodo:

> Chappell, Z. (2026). *TraCSS: Tract-Centred Compressed Spatial Statistics* (v0.1.0-alpha.2). Zenodo. https://doi.org/10.5281/zenodo.20511199

A methods paper citation will be added once the manuscript is available.

## Licence

MIT Licence.
