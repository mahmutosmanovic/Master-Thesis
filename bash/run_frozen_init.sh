#!/bin/bash
set -e

export WANDB_MODE=disabled
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}

cd "$(dirname "$0")/.."

wait_for=${WAIT_FOR:-bash/run_morf_gsd.sh}
while pgrep -f "$wait_for" > /dev/null; do
    sleep 60
done
echo "Started: $(date '+%Y-%m-%d %H:%M:%S')"

configs=(${CONFIGS:-CRW_MAPPO__2A_2D_M2x2__GSD__frozen CRW_MAPPO__3A_3D_M2x3__GSD__frozen})
seed=${SEED:-42}
num_episodes=${NUM_EPISODES:-100}
summary_dir="table/frozen_init_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$summary_dir"

for cfg in "${configs[@]}"
do
(
    run_name=$(python -m scripts.train_frozen_init \
        --config "$cfg" \
        --seed "$seed" | tee -a /dev/stderr | grep "RUN_DIR::" | cut -d':' -f3)

    eval_name=$(python -m scripts.eval_frozen_init \
        --run "$run_name" \
        --baseline centroid \
        --num-episodes "$num_episodes" \
        --plot-rewards \
        --plot-heatmaps \
        --start-seed 42 \
        --weights last | tee -a /dev/stderr | grep "EVAL_DIR::" | cut -d':' -f3)

    python -m scripts.gsd_analysis "evals/$(basename "$eval_name")" \
        --out "$summary_dir/${cfg}_seed${seed}.csv"

    echo "Finished config: $cfg ($run_name, $eval_name)"
) &
done

wait

python - "$summary_dir" <<'EOF'
import sys, glob, pandas as pd
d = sys.argv[1]
files = sorted(glob.glob(f"{d}/*.csv"))
if files:
    pd.concat([pd.read_csv(f) for f in files]).to_csv(f"{d}/all.csv", index=False)
    print(f"Combined summary: {d}/all.csv")
EOF

echo ">>>> Experiment Finished."
