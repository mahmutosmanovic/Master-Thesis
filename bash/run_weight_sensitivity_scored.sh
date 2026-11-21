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
num_episodes=${NUM_EPISODES:-100}
weights=${WEIGHTS:-last}
max_jobs=${MAX_JOBS:-7}

summary_dir="${SUMMARY_DIR:-$repo_dir/table/weight_sensitivity}"
log_dir="$summary_dir/logs"
manifest="$summary_dir/runs_manifest.csv"
scored_manifest="$summary_dir/scored_manifest.csv"
code_dir="$repo_dir/tmp/sensitivity_code_${paper_commit}"
mkdir -p "$log_dir"
[ -f "$scored_manifest" ] || echo "variant,run_name,eval_dir" > "$scored_manifest"

cp scripts/eval_variant.py "$code_dir/scripts/"

while IFS=, read -r variant run_name _
do
grep -q "^$variant," "$scored_manifest" && continue
(
    cd "$code_dir"
    python -m scripts.eval_variant \
        --score-under "$repo_dir/evals/$source_eval" \
        --run "$run_name" \
        --baseline centroid \
        --num-episodes "$num_episodes" \
        --start-seed 42 \
        --weights "$weights" > "$log_dir/scored_${variant}.log" 2>&1 \
        || { echo "[$variant] scored evaluation failed, see $log_dir/scored_${variant}.log"; exit 1; }
    eval_dir="$(grep -a "EVAL_DIR::" "$log_dir/scored_${variant}.log" | cut -d':' -f3)"
    {
        flock 200
        echo "$variant,$run_name,$eval_dir" >> "$scored_manifest"
    } 200>"$scored_manifest.lock"
    echo "[$variant] scored $eval_dir"
) &

while [ "$(jobs -rp | wc -l)" -ge "$max_jobs" ]; do
    sleep 2
done

done < <(tail -n +2 "$manifest")

wait

python -m scripts.weight_sensitivity_tables --summary-dir "$summary_dir" --repo-dir "$repo_dir"

echo ">>>> Experiment Finished."
