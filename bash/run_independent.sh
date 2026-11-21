#!/bin/bash
set -e

export WANDB_MODE=disabled
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}

cd "$(dirname "$0")/.."

single_run=${SINGLE_RUN:-CRW_MAPPO__1A_1D_M2x1__GSD_seed42_2026-11-13_13-33-45}
joint_runs=(${JOINT_RUNS:-CRW_MAPPO__2A_2D_M2x2__GSD_seed42_2026-11-19_21-10-31 CRW_MAPPO__3A_3D_M2x3__GSD_seed42_2026-11-19_21-10-31})
num_episodes=${NUM_EPISODES:-100}
summary_dir="table/independent"
mkdir -p "$summary_dir/logs"

for run in "${joint_runs[@]}"
do
(
    python -m scripts.eval_independent \
        --single-run "$single_run" \
        --run "$run" \
        --baseline centroid \
        --num-episodes "$num_episodes" \
        --start-seed 42 \
        --weights last > "$summary_dir/logs/${run}.log" 2>&1
    eval_name="$(grep -a "EVAL_DIR::" "$summary_dir/logs/${run}.log" | cut -d':' -f3)"
    python -m scripts.gsd_analysis "evals/$(basename "$eval_name")" --out "$summary_dir/${run}.csv"
    echo "[$run] $eval_name"
) &
done

wait

echo ">>>> Experiment Finished."
