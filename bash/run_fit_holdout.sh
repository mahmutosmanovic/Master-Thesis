#!/bin/bash
set -e

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export NUMBA_NUM_THREADS=${NUMBA_NUM_THREADS:-1}

cd "$(dirname "$0")/.."

animals=(${ANIMALS:-pigeons spur_winged_lapwings jackals})
folds=${FOLDS:-5}
global_eval=${GLOBAL_EVAL:-}
suffix=${global_eval:+_global}
summary_dir="${SUMMARY_DIR:-table/fit_holdout_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$summary_dir"

declare -A arrive_dist=([pigeons]=15 [jackals]=50 [spur_winged_lapwings]=50 [zebras]=15)
declare -A poi_eps=([pigeons]=5 [jackals]=75 [spur_winged_lapwings]=75 [zebras]=10)

for animal in "${animals[@]}"
do
    for mode in in_sample holdout
    do
        [ -f "$summary_dir/$animal/${mode}${suffix}_scores.csv" ] && continue
        mode_args=(--folds "$folds")
        [ "$mode" = "in_sample" ] && mode_args=(--in-sample)
        echo "Fitting $animal ($mode)"
        /usr/bin/time -v python -m scripts.gps_holdout \
            --manifest "./track_segments/$animal/full/manifest.parquet" \
            --out "$summary_dir/$animal" \
            "${mode_args[@]}" \
            --n_steps 50000 \
            --n_seeds 20 \
            --poi_arrive_dist "${arrive_dist[$animal]}" \
            --poi_bias_gain 0.2 \
            --poi_eps "${poi_eps[$animal]}" \
            ${global_eval:+--global-eval} 2> "$summary_dir/${animal}_${mode}${suffix}_time.txt"
        grep -a "Maximum resident\|Elapsed" "$summary_dir/${animal}_${mode}${suffix}_time.txt"
    done
done

echo ">>>> Experiment Finished."
