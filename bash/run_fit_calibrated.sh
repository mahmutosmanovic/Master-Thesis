#!/bin/bash
set -e

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export NUMBA_NUM_THREADS=${NUMBA_NUM_THREADS:-1}

cd "$(dirname "$0")/.."

animals=(${ANIMALS:-pigeons spur_winged_lapwings jackals})
folds=${FOLDS:-5}
maxfev=${MAXFEV:-60}
summary_dir="${SUMMARY_DIR:-table/fit_calibrated_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$summary_dir"

declare -A arrive_dist=([pigeons]=15 [jackals]=50 [spur_winged_lapwings]=50)
declare -A poi_eps=([pigeons]=5 [jackals]=75 [spur_winged_lapwings]=75)

for animal in "${animals[@]}"
do
[ -f "$summary_dir/$animal/calibrated_scores.csv" ] && continue
(
    /usr/bin/time -v python -m scripts.gps_fit_calibrated \
        --manifest "./track_segments/$animal/full/manifest.parquet" \
        --out "$summary_dir/$animal" \
        --folds "$folds" \
        --maxfev "$maxfev" \
        --poi_arrive_dist "${arrive_dist[$animal]}" \
        --poi_bias_gain 0.2 \
        --poi_eps "${poi_eps[$animal]}" > "$summary_dir/${animal}.log" 2> "$summary_dir/${animal}_time.txt"
    echo "[$animal] $(grep -a 'Maximum resident\|Elapsed' "$summary_dir/${animal}_time.txt" | tr -s ' ' | tr '\n' ' ')"
) &
done

wait
echo ">>>> Experiment Finished."
