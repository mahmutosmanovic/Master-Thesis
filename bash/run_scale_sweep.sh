#!/bin/bash
set -e

export WANDB_MODE=disabled
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}

cd "$(dirname "$0")/.."

all_configs=(
    "CRW_sac__GSD"
    "CRW_sac__GSD__XY16_Z12"
    "CRW_sac__GSD__XY32_Z24"
    "CRW_sac__GSD__XY48_Z36"
    "CRW_sac__GSD__XY64_Z48"
    "CRW_sac__GSD__XY96_Z72"
    "CRW_sac__GSD__XY112_Z84"
    "CRW_sac__GSD__XY128_Z96"
    "CRW_sac__GSD__XY16_Z60"
    "CRW_sac__GSD__XY32_Z60"
    "CRW_sac__GSD__XY48_Z60"
    "CRW_sac__GSD__XY64_Z60"
    "CRW_sac__GSD__XY96_Z60"
    "CRW_sac__GSD__XY112_Z60"
    "CRW_sac__GSD__XY128_Z60"
    "CRW_sac__GSD__XY80_Z12"
    "CRW_sac__GSD__XY80_Z24"
    "CRW_sac__GSD__XY80_Z36"
    "CRW_sac__GSD__XY80_Z48"
    "CRW_sac__GSD__XY80_Z72"
    "CRW_sac__GSD__XY80_Z84"
    "CRW_sac__GSD__XY80_Z96"
)

if [ -n "${CONFIGS:-}" ]; then
    configs=(${CONFIGS})
else
    configs=("${all_configs[@]}")
fi

seeds=(${SEEDS:-42})
max_jobs=${MAX_JOBS:-11}
summary_dir="table/scale_sweep_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$summary_dir"

for seed in "${seeds[@]}"
do
for cfg in "${configs[@]}"
do
(
    echo "Training config: $cfg (seed $seed)"

    run_name=$(python -m scripts.train_agent \
        --config "$cfg" \
        --agent sac \
        --seed "$seed" | tee -a /dev/stderr | grep "RUN_DIR::" | cut -d':' -f3)

    eval_name=$(python -m scripts.eval_models \
        --run "$run_name" \
        --baseline centroid \
        --num-episodes 100 \
        --start-seed 42 \
        --weights last | tee -a /dev/stderr | grep "EVAL_DIR::" | cut -d':' -f3)

    echo "Evaluation created: $eval_name"

    python -m scripts.gsd_analysis "evals/$(basename "$eval_name")" \
        --out "$summary_dir/${cfg}_seed${seed}.csv"

    echo "Finished config: $cfg (seed $seed)"
) &

while [ "$(jobs -rp | wc -l)" -ge "$max_jobs" ]; do
    sleep 2
done

done
done

wait

python - "$summary_dir" <<'EOF'
import sys, glob, pandas as pd
d = sys.argv[1]
files = sorted(glob.glob(f"{d}/*_seed*.csv"))
if files:
    pd.concat([pd.read_csv(f) for f in files]).to_csv(f"{d}/all.csv", index=False)
    print(f"Combined summary: {d}/all.csv")
EOF

echo ">>>> Experiment Finished."
