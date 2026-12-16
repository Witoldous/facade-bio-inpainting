#!/usr/bin/env bash
# The whole pipeline on synthetic data in /tmp (no real photos), about 1-2 min on CPU.
#   bash scripts/smoke_test.sh
set -euo pipefail
cd "$(dirname "$0")/.."
T=${1:-/tmp/fbi_smoke}
rm -rf "$T" && mkdir -p "$T"
python scripts/make_toy_dataset.py --out "$T/raw" --n 60
sed -e "s#^raw_dir:.*#raw_dir: $T/raw#" -e "s#^processed_dir:.*#processed_dir: $T/processed#" \
    -e "s#^benchmarks_dir:.*#benchmarks_dir: $T/benchmarks#" -e "s#^results_dir:.*#results_dir: $T/results#" \
    -e "s#^splits_dir:.*#splits_dir: $T/splits#" -e 's#group_regex: null.*#group_regex: "^(bud\\\\d+)_"#' \
    configs/data.yaml > "$T/data.yaml"
C="--config $T/data.yaml"
python scripts/prepare_data.py $C
python scripts/make_splits.py $C
python scripts/make_benchmarks.py $C
python scripts/run_inference.py $C --model telea --bench synthetic_test real_test
python scripts/run_inference.py $C --model navier_stokes --bench synthetic_test real_test
python scripts/evaluate.py $C --runs telea navier_stokes --bench synthetic_test real_test
echo "OK - results in $T/results/summary"
