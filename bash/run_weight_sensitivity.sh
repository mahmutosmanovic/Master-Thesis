#!/bin/bash
set -e

export WANDB_MODE=disabled
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export NUMBA_NUM_THREADS=${NUMBA_NUM_THREADS:-1}

cd "$(dirname "$0")/.."
repo_dir="$(pwd)"

paper_commit=${PAPER_COMMIT:-c61ee27}
source_eval=${SOURCE_EVAL:-CRW_sac_seed42_2026-04-10_18-19-32}
seed=${SEED:-42}
num_episodes=${NUM_EPISODES:-100}
weights=${WEIGHTS:-last}
max_jobs=${MAX_JOBS:-7}
total_timesteps=${TOTAL_TIMESTEPS:-}
variants=(${VARIANTS:-control w_axis=0 w_axis=1.0 w_heading=0 w_heading=2.0 w_angle=0 w_angle=2.0})

summary_dir="${SUMMARY_DIR:-$repo_dir/table/weight_sensitivity_$(date +%Y%m%d_%H%M%S)}"
log_dir="$summary_dir/logs"
manifest="$summary_dir/runs_manifest.csv"
code_dir="$repo_dir/tmp/sensitivity_code_${paper_commit}"
mkdir -p "$summary_dir" "$log_dir"
[ -f "$manifest" ] || echo "variant,run_name,eval_dir" > "$manifest"

rm -rf "$code_dir"
mkdir -p "$code_dir"
git archive "$paper_commit" | tar -x -C "$code_dir"
cp scripts/baselines.py scripts/eval_baselines.py scripts/eval_perception.py scripts/train_variant.py "$code_dir/scripts/"
for data_dir in runs evals behaviors_t5 data track_segments; do
    [ -e "$code_dir/$data_dir" ] || ln -s "$repo_dir/$data_dir" "$code_dir/$data_dir"
done

for variant in "${variants[@]}"
do
grep -q "^$variant," "$manifest" && continue
(
    set_args=()
    [ "$variant" != "control" ] && set_args=(--set "$variant")
    cd "$code_dir"
    python -m scripts.train_variant \
        --config-from "$repo_dir/evals/$source_eval" \
        "${set_args[@]}" \
        --seed "$seed" \
        ${total_timesteps:+--total-timesteps "$total_timesteps"} > "$log_dir/train_${variant}.log" 2>&1 \
        || { echo "[$variant] training failed, see $log_dir/train_${variant}.log"; exit 1; }
    run_name="$(grep -a "RUN_DIR::" "$log_dir/train_${variant}.log" | cut -d':' -f3)"
    python -m scripts.eval_models \
        --run "$run_name" \
        --baseline centroid \
        --num-episodes "$num_episodes" \
        --start-seed 42 \
        --weights "$weights" > "$log_dir/eval_${variant}.log" 2>&1 \
        || { echo "[$variant] evaluation failed, see $log_dir/eval_${variant}.log"; exit 1; }
    eval_dir="$(grep -a "EVAL_DIR::" "$log_dir/eval_${variant}.log" | cut -d':' -f3)"
    {
        flock 200
        echo "$variant,$run_name,$eval_dir" >> "$manifest"
    } 200>"$manifest.lock"
    echo "[$variant] trained $run_name, evaluated $eval_dir"
) &

while [ "$(jobs -rp | wc -l)" -ge "$max_jobs" ]; do
    sleep 2
done

done

wait

python -m scripts.weight_sensitivity_tables --summary-dir "$summary_dir" --repo-dir "$repo_dir"

echo ">>>> Experiment Finished."
