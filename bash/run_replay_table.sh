#!/bin/bash
set -e

export WANDB_MODE=disabled
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}

cd "$(dirname "$0")/.."
repo_dir="$(pwd)"

paper_commit=${PAPER_COMMIT:-c61ee27}
behavior_cfg=${BEHAVIOR_CFG:-behaviors_t5/zebras_km_sm}
animal=${ANIMAL:-ZEBRAS}
max_jobs=${MAX_JOBS:-6}
runs=(${RUNS:-
    CRW_dqn_seed42_2026-04-10_17-40-59
    EE_dqn_seed42_2026-04-10_18-38-54
    POI_dqn_seed42_2026-04-21_16-26-48
    LPOI_dqn_seed42_2026-04-10_22-08-36
    CRW_ppo_seed42_2026-04-10_18-25-49
    EE_ppo_seed42_2026-04-10_19-47-18
    POI_ppo_seed42_2026-04-21_17-42-23
    LPOI_ppo_seed42_2026-04-11_00-47-49
    CRW_sac_seed42_2026-04-10_17-40-59
    EE_sac_seed42_2026-04-10_18-55-25
    POI_sac_seed42_2026-04-21_16-55-04
    LPOI_sac_seed42_2026-04-10_22-56-29
})

code_dir=${CODE_DIR:-$repo_dir/tmp/replay_code_${paper_commit}_${animal}}
dest_dir=${DEST_DIR:-$repo_dir/evals/eval_animals_actual/$behavior_cfg}
manifest=$(realpath -m "${MANIFEST:-$repo_dir/table/replay_manifest_${animal}_$(date +%Y%m%d_%H%M%S).csv}")

rm -rf "$code_dir"
mkdir -p "$code_dir/runs" "$dest_dir"
git archive "$paper_commit" | tar -x -C "$code_dir"
for data_dir in behaviors_t5 data track_segments; do
    [ -e "$code_dir/$data_dir" ] || ln -s "$repo_dir/$data_dir" "$code_dir/$data_dir"
done

for run in "${runs[@]}"; do
    mkdir -p "$code_dir/runs/$run"
    for f in "$repo_dir/runs/$run"/*; do
        [ "$(basename "$f")" = "config.yaml" ] || ln -s "$f" "$code_dir/runs/$run/"
    done
    python - "$repo_dir/runs/$run/config.yaml" "$code_dir/runs/$run/config.yaml" "$behavior_cfg" <<'EOF'
import sys, yaml
with open(sys.argv[1]) as f:
    config = yaml.safe_load(f)
config["behavior_cfg"] = sys.argv[3]
config["animal"]["init"]["behavior"] = "REPLAY_CFG"
with open(sys.argv[2], "w") as f:
    yaml.safe_dump(config, f, sort_keys=False)
EOF
done

echo "animal,column,model,run_name,eval_dir" > "$manifest"

for run in "${runs[@]}"
do
(
    cd "$code_dir"
    eval_name=$(python -m scripts.eval_models \
        --run "$run" \
        --baseline centroid \
        --num-episodes 100 \
        --plot-rewards \
        --plot-heatmaps \
        --start-seed 42 2>&1 | grep -a "EVAL_DIR::" | cut -d':' -f3)
    mv "$code_dir/evals/$eval_name" "$dest_dir/$eval_name"
    column=${run%%_*}
    model=${run#*_}
    model=${model%%_*}
    {
        flock 200
        echo "$animal,$column,$model,$run,${dest_dir#$repo_dir/}/$eval_name" >> "$manifest"
    } 200>"$manifest.lock"
    echo "Finished $run -> $eval_name"
) &

while [ "$(jobs -rp | wc -l)" -ge "$max_jobs" ]; do
    sleep 2
done
done

wait
rm -f "$manifest.lock"
echo "Manifest: $manifest"
echo ">>>> Experiment Finished."
