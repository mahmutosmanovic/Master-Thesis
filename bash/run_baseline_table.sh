#!/bin/bash
set -e

export WANDB_MODE=disabled
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}

cd "$(dirname "$0")/.."
repo_dir="$(pwd)"

paper_commit=${PAPER_COMMIT:-c61ee27}
baselines=(${BASELINES:-centroid wildwing kline2024 bennitt2019 duporge2021})
max_jobs=${MAX_JOBS:-2}

synthetic_runs=(
    "CRW:CRW_sac_seed42_2026-04-21_14-10-28"
    "EE:EE_sac_seed42_2026-04-21_15-20-11"
    "POI:POI_sac_seed42_2026-04-20_23-31-15"
    "LPOI:LPOI_sac_seed42_2026-04-21_18-24-00"
)
replay_run="CRW_sac_seed42_2026-04-21_14-10-28"
animals=(
    "JACKALS:behaviors_t5/jackals_km_sm"
    "PIGEONS:behaviors_t5/pigeons_km_sm"
    "SPUR:behaviors_paper/spur_winged_lapwings_km_sm"
    "ZEBRAS:behaviors_t5/zebras_km_sm"
)

summary_dir="${SUMMARY_DIR:-$repo_dir/table/baseline_table_$(date +%Y%m%d_%H%M%S)}"
settings=(${SETTINGS:-CRW EE POI LPOI JACKALS PIGEONS SPUR})
code_dir=${CODE_DIR:-$repo_dir/tmp/paper_code_${paper_commit}}
mkdir -p "$summary_dir"

rm -rf "$code_dir"
mkdir -p "$code_dir"
git archive "$paper_commit" | tar -x -C "$code_dir"
cp scripts/baselines.py scripts/eval_baselines.py "$code_dir/scripts/"
for data_dir in runs behaviors_t5 data track_segments; do
    [ -e "$code_dir/$data_dir" ] || ln -s "$repo_dir/$data_dir" "$code_dir/$data_dir"
done
mkdir -p "$code_dir/behaviors_paper/spur_winged_lapwings_km_sm"
sed "s#episodes/all/manifest#full/manifest#" behaviors_t5/spur_winged_lapwings_km_sm/behaviors.yaml \
    > "$code_dir/behaviors_paper/spur_winged_lapwings_km_sm/behaviors.yaml"

jobs_list=()
for entry in "${synthetic_runs[@]}"; do
    jobs_list+=("${entry%%:*}|${entry#*:}|")
done
for entry in "${animals[@]}"; do
    jobs_list+=("${entry%%:*}|$replay_run|${entry#*:}")
done

for job in "${jobs_list[@]}"
do
IFS='|' read -r setting run behavior_cfg <<< "$job"
[[ " ${settings[*]} " == *" $setting "* ]] || continue
(
    echo "Baselines on $setting ($run ${behavior_cfg})"
    cd "$code_dir"
    replay_args=()
    [ -n "$behavior_cfg" ] && replay_args=(--behavior-cfg "$behavior_cfg")
    python -m scripts.eval_baselines \
        --run "$run" \
        "${replay_args[@]}" \
        --baselines "${baselines[@]}" \
        --num-episodes 100 \
        --start-seed 42 \
        --step-logs \
        --out "$summary_dir/$setting" 2>&1 | grep -a ">>>\|Error\|Traceback" | sed "s/^/[$setting] /"
    echo "Finished $setting"
) &

while [ "$(jobs -rp | wc -l)" -ge "$max_jobs" ]; do
    sleep 2
done

done

wait

python - "$summary_dir" <<'EOF'
import sys, glob, os, pandas as pd
d = sys.argv[1]
frames = []
for f in sorted(glob.glob(f"{d}/*/baseline_summary.csv")):
    frame = pd.read_csv(f)
    frame.insert(0, "setting", os.path.basename(os.path.dirname(f)))
    frames.append(frame)
table = pd.concat(frames)
table["Rtot"] = table.reward_mean.round(3).astype(str) + " ± " + table.reward_std.round(3).astype(str)
table["Rdist"] = (1 + table.r_dist_mean).round(3).astype(str) + " ± " + table.r_dist_std.round(3).astype(str)
table["Pdisturb"] = table.p_disturbance_mean.round(3).astype(str) + " ± " + table.p_disturbance_std.round(3).astype(str)
table.to_csv(f"{d}/all.csv", index=False)
print(table[["setting", "baseline", "Rtot", "Rdist", "Pdisturb", "calm_frac_mean", "flee_frac_mean"]].to_string(index=False))
print(f"Combined summary: {d}/all.csv")
EOF

echo ">>>> Experiment Finished."
