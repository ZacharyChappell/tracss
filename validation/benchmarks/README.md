# TraCSS benchmark comparators

This directory contains public-safe benchmark-comparator scripts.

Implemented comparators:

- ROI mean summaries;
- centreline-only skeleton values;
- voxelwise masked summaries with optional smoothing;
- TBSS output ingestion/wrapper boundaries.

The TBSS utilities do not implement TBSS and do not copy FSL/TBSS code. They
only help users check external command availability, write reviewable command
templates, or ingest externally generated TBSS skeleton outputs.

## Synthetic benchmark run

From the repository root:

```bash
python validation/benchmarks/scripts/run_synthetic_benchmarks.py \
  --config validation/synthetic/configs/core_validation.yml \
  --overwrite

python validation/benchmarks/scripts/summarise_benchmarks.py \
  --input-root validation/synthetic/results/core_validation/benchmarks \
  --overwrite

```

Outputs are written under:

```text
validation/synthetic/results/core_validation/benchmarks/
  tables/
  metadata/
  summary/
```

## Public-release boundary

Do not commit private images, subject identifiers, local-path manifests, derived private NIfTI outputs, copied FSL code, or old exploratory outputs.

