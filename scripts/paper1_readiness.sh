#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-bundle}"
ZC_ROOT="${2:-}"

case "${MODE}" in
  bundle)
    python paper_analyses/paper1_methods_validation/scripts/build_paper1_readiness_bundle.py \
      --copy-figures
    ;;

  zc-mni-inputs)
    if [[ -z "${ZC_ROOT}" ]]; then
      echo "Usage: $0 zc-mni-inputs /path/to/ZC"
      exit 2
    fi

    python paper_analyses/paper1_methods_validation/scripts/make_single_subject_multimodal_inputs.py \
      --data-root "${ZC_ROOT}" \
      --space mni \
      --subject-id single_subject_demo \
      --overwrite

    python paper_analyses/paper1_methods_validation/scripts/run_single_subject_multimodal.py \
      --config local/single_subject_multimodal.yml \
      --validate-only
    ;;

  zc-mni-run)
    if [[ -z "${ZC_ROOT}" ]]; then
      echo "Usage: $0 zc-mni-run /path/to/ZC"
      exit 2
    fi

    python paper_analyses/paper1_methods_validation/scripts/make_single_subject_multimodal_inputs.py \
      --data-root "${ZC_ROOT}" \
      --space mni \
      --subject-id single_subject_demo \
      --overwrite

    python paper_analyses/paper1_methods_validation/scripts/run_single_subject_multimodal.py \
      --config local/single_subject_multimodal.yml \
      --overwrite

    python paper_analyses/paper1_methods_validation/scripts/build_paper1_readiness_bundle.py \
      --copy-figures
    ;;

  zc-dmri-inputs)
    if [[ -z "${ZC_ROOT}" ]]; then
      echo "Usage: $0 zc-dmri-inputs /path/to/ZC"
      exit 2
    fi

    python paper_analyses/paper1_methods_validation/scripts/make_single_subject_multimodal_inputs.py \
      --data-root "${ZC_ROOT}" \
      --space dmri \
      --subject-id single_subject_demo \
      --overwrite

    python paper_analyses/paper1_methods_validation/scripts/run_single_subject_multimodal.py \
      --config local/single_subject_multimodal.yml \
      --validate-only
    ;;

  zc-dmri-run)
    if [[ -z "${ZC_ROOT}" ]]; then
      echo "Usage: $0 zc-dmri-run /path/to/ZC"
      exit 2
    fi

    python paper_analyses/paper1_methods_validation/scripts/make_single_subject_multimodal_inputs.py \
      --data-root "${ZC_ROOT}" \
      --space dmri \
      --subject-id single_subject_demo \
      --overwrite

    python paper_analyses/paper1_methods_validation/scripts/run_single_subject_multimodal.py \
      --config local/single_subject_multimodal.yml \
      --overwrite

    python paper_analyses/paper1_methods_validation/scripts/build_paper1_readiness_bundle.py \
      --copy-figures
    ;;

  *)
    echo "Unknown mode: ${MODE}"
    echo "Valid modes:"
    echo "  bundle"
    echo "  zc-mni-inputs /path/to/ZC"
    echo "  zc-mni-run /path/to/ZC"
    echo "  zc-dmri-inputs /path/to/ZC"
    echo "  zc-dmri-run /path/to/ZC"
    exit 2
    ;;
esac
