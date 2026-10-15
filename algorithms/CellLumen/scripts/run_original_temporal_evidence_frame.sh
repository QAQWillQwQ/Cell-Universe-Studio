#!/bin/sh
frame="$1"
output_root="${CELL_TEMPORAL_OUTPUT_ROOT:-/private/tmp/original_temporal_evidence_missing}"
output="${output_root}/frame${frame}"
binary="${CELL_TEMPORAL_BINARY:-/Users/wangyiding/CellUniverse/C++/build/celluniverse}"
if [ -n "${CELL_TEMPORAL_CONFIG:-}" ]; then
  config="$CELL_TEMPORAL_CONFIG"
else
  config="/Users/wangyiding/CellUniverse/C++/config/Dr.Pavac's Datasets/Original_LowQuiality_Dataset/Cell_illuminate_yaml/LowQualityTailRoute_FineTopologyContinuousBoundV3_TemporalMedianRecall_EXPERIMENTAL_v3.yaml"
fi
mkdir -p "$output"
exec "$binary" --cell-lumen \
  "/Volumes/T9/🦠Cell Universe/💿Data/PAVAK_2026/original_data 5.57G/frame${frame}.tif" \
  "$output" \
  "$config" \
  "$output/frame${frame}.csv" \
  > "$output/run.log" 2>&1
