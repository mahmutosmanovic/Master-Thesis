#!/bin/bash
set -e

export WANDB_MODE=disabled
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export NUMBA_NUM_THREADS=${NUMBA_NUM_THREADS:-1}

cd "$(dirname "$0")/.."
repo_dir="$(pwd)"

paper_commit=${PAPER_COMMIT:-c61ee27}
max_jobs=${MAX_JOBS:-11}
num_episodes=${NUM_EPISODES:-100}
weights=${WEIGHTS:-last}
predict=${PREDICT:-}
settings=(${SETTINGS:-CRW EE POI LPOI})
methods=(${METHODS:-sac ppo dqn centroid wildwing_yaw kline2024_yaw bennitt2019 duporge2021})

declare -A condition_groups=(
    [clean]="clean"
    [miss]="miss_p10 miss_p25 miss_p50"
    [burst]="burst_p10 burst_p25 burst_p50"
    [pos]="pos_2m pos_5m pos_10m"
    [vel]="vel_1ms vel_2ms vel_4ms vel_none"
)
groups=(${GROUPS_TO_RUN:-clean miss burst pos vel})

declare -A baseline_runs=(
    [CRW]="CRW_sac_seed42_2026-04-21_14-10-28"
    [EE]="EE_sac_seed42_2026-04-21_15-20-11"
    [POI]="POI_sac_seed42_2026-04-20_23-31-15"
    [LPOI]="LPOI_sac_seed42_2026-04-21_18-24-00"
)
declare -A agent_evals=(
    [CRW_sac]="CRW_sac_seed42_2026-04-10_18-19-32"
    [CRW_ppo]="CRW_ppo_seed42_2026-04-10_18-49-50"
    [CRW_dqn]="CRW_dqn_seed42_2026-04-10_18-35-34"
    [EE_sac]="EE_sac_seed42_2026-04-10_19-38-31"
    [EE_ppo]="EE_ppo_seed42_2026-04-10_20-32-55"
    [EE_dqn]="EE_dqn_seed42_2026-04-10_19-52-15"
    [POI_sac]="POI_sac_seed42_2026-04-21_17-36-15"
    [POI_ppo]="POI_ppo_seed42_2026-04-21_18-17-54"
    [POI_dqn]="POI_dqn_seed42_2026-04-21_17-39-46"
    [LPOI_sac]="LPOI_sac_seed42_2026-04-11_00-45-32"
    [LPOI_ppo]="LPOI_ppo_seed42_2026-04-11_01-37-08"
    [LPOI_dqn]="LPOI_dqn_seed42_2026-04-11_00-40-01"
)

summary_dir="${SUMMARY_DIR:-$repo_dir/table/perception_$(date +%Y%m%d_%H%M%S)}"
code_dir="$repo_dir/tmp/perception_code_${paper_commit}"
mkdir -p "$summary_dir"

rm -rf "$code_dir"
mkdir -p "$code_dir"
git archive "$paper_commit" | tar -x -C "$code_dir"
cp scripts/baselines.py scripts/eval_baselines.py scripts/eval_perception.py "$code_dir/scripts/"
for data_dir in runs behaviors_t5 data track_segments; do
    [ -e "$code_dir/$data_dir" ] || ln -s "$repo_dir/$data_dir" "$code_dir/$data_dir"
done

for group in "${groups[@]}"
do
for setting in "${settings[@]}"
do
for method in "${methods[@]}"
do
[ -f "$summary_dir/$setting/${method}__${group}/${method}_episodes.csv" ] && continue
(
    eval_name="${agent_evals[${setting}_${method}]:-}"
    if [ -n "$eval_name" ]; then
        eval_dir="$repo_dir/evals/$eval_name"
        run_name="$(basename "$(python -c "import yaml; print(yaml.safe_load(open('$eval_dir/config.yaml'))['run_dir'])")")"
        method_args=(--run "$run_name" --config-from "$eval_dir" --weights "$weights" --prefix-baseline centroid)
    else
        method_args=(--run "${baseline_runs[$setting]}" --baseline "$method")
    fi
    cd "$code_dir"
    python -m scripts.eval_perception \
        "${method_args[@]}" \
        --conditions ${condition_groups[$group]} \
        --num-episodes "$num_episodes" \
        --start-seed 42 \
        ${predict:+--predict} \
        --out "$summary_dir/$setting/${method}__${group}" 2>&1 | grep -a ">>>\|Error\|Traceback" | sed "s/^/[$setting] /"
) &

while [ "$(jobs -rp | wc -l)" -ge "$max_jobs" ]; do
    sleep 2
done

done
done
done

wait

python - "$summary_dir" <<'EOF'
import sys, glob, os, pandas as pd
d = sys.argv[1]
frames = []
for f in sorted(glob.glob(f"{d}/*/*/*_episodes.csv")):
    frame = pd.read_csv(f)
    frame.insert(0, "setting", os.path.basename(os.path.dirname(os.path.dirname(f))))
    frames.append(frame)
episodes = pd.concat(frames, ignore_index=True)
episodes.to_csv(f"{d}/episodes.csv", index=False)
summary = episodes.groupby(["setting", "method", "condition"]).agg(
    reward=("reward", "mean"), reward_std=("reward", "std"), target_loss=("target_lost", "mean"), n=("reward", "size")
).reset_index()
summary["target_loss"] *= 100
summary.to_csv(f"{d}/summary.csv", index=False)
print(summary.to_string(index=False))
print(f"Combined episodes: {d}/episodes.csv")
EOF

echo ">>>> Experiment Finished."
