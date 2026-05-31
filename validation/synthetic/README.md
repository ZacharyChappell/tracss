# TraCSS synthetic validation

This directory contains public-safe synthetic validation recipes for TraCSS.

The validation suite is intended to test whether TraCSS recovers known
cross-sectional profile structure under controlled conditions. It should be run
before real-data demonstrations or biological claims.

## Core workflow

From the repository root:

```bash
python validation/synthetic/scripts/run_synthetic_grid.py \
  --config validation/synthetic/configs/core_validation.yml \
  --overwrite

python validation/synthetic/scripts/summarise_validation.py \
  --input-root validation/synthetic/results/core_validation \
  --overwrite

python validation/synthetic/scripts/make_validation_figures.py \
  --input-root validation/synthetic/results/core_validation \
  --formats png \
  --overwrite
```

Outputs are written under:

```text
validation/synthetic/results/core_validation/
  tables/
  metadata/
  summary/
  figures/
```

## Public-release boundary

This directory should contain only synthetic configs, scripts, summary outputs
that are safe to regenerate, and documentation. Do not add private images,
subject identifiers, HPC paths, private cohort metadata, or derived private
NIfTI outputs.

