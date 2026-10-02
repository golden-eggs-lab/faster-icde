#!/bin/bash

if [ $# -lt 2 ]; then
  echo "Error: Missing arguments."
  echo "Usage: bash build.sh <data_type> <mode: fstogen|faster> [run_id]"
  exit 1
fi

DATA_TYPE="$1"
MODE="$2"
RUN_ID="$3"  # Optional

if [[ "$MODE" != "fstogen" && "$MODE" != "faster" ]]; then
  echo "Error: Invalid mode. Must be 'fstogen' or 'faster'."
  exit 1
fi

LOG_DIR="assets/${DATA_TYPE}/graph"
mkdir -p "$LOG_DIR"

if [ -z "$RUN_ID" ]; then
  python -u build_graph.py --data_type="$DATA_TYPE" --mode="$MODE" \
    | tee "${LOG_DIR}/${DATA_TYPE}_${MODE}_build.log"
else
  python -u build_graph.py --data_type="$DATA_TYPE" --mode="$MODE" --run_id="$RUN_ID" \
    | tee "${LOG_DIR}/${DATA_TYPE}_${MODE}_run${RUN_ID}_build.log"
fi
