#!/usr/bin/env bash
set -euo pipefail

tracss --version
tracss run-synthetic-validation --config examples/cli_synthetic_validation.yml --overwrite
