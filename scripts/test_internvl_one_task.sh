#!/bin/bash
BASE_DIR="/gemini/space/telemem/ljx/MLLM-CL"
cd $BASE_DIR

MODEL_CONFIG="configs/model_configs/InternVL/MLLM-DCL/eval/task1.json"
DATA_CONFIG="configs/data_configs/MLLM-DCL/Fin.json"
DATA_NAME="Fin"
LOG_FILE="parallel_logs_internvl/test_dcl_task1_Fin.log"

echo "Starting single task test..."
bash scripts/Eval_MLLM_DCL/eval_fin.sh $MODEL_CONFIG $DATA_CONFIG > "$LOG_FILE" 2>&1 &
PID=$!
echo "Process started with PID $PID. Log: $LOG_FILE"
wait $PID
echo "Process finished."
cat "$LOG_FILE"
