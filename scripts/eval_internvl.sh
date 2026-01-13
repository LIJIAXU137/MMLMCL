#!/bin/bash

BASE_DIR="/gemini/space/telemem/ljx/MLLM-CL"
cd $BASE_DIR

# 使用 8 张 GPU
GPUS=(0 1 2 3 4 5 6 7)
NUM_GPUS=${#GPUS[@]}

# --- 定义任务 ---
dcl_names=("RS" "Med" "AD" "Sci" "Fin")
dcl_scripts=("eval_rs.sh" "eval_med.sh" "eval_ad.sh" "eval_sci.sh" "eval_fin.sh")

# 创建日志目录
mkdir -p parallel_logs_internvl

# 构造任务列表
commands=()
log_files=()
task_info=()
check_files=()

# DCL Tasks (5x5 = 25)
for task_idx in {1..5}; do
    MODEL_CONFIG="configs/model_configs/InternVL/MLLM-DCL/eval/task${task_idx}.json"
    STAGE=$(python3 -c "import json; print(json.load(open('$MODEL_CONFIG'))['stage'])")
    for i in "${!dcl_names[@]}"; do
        DATA_NAME="${dcl_names[$i]}"
        EVAL_SCRIPT="${dcl_scripts[$i]}"
        DATA_CONFIG="configs/data_configs/MLLM-DCL/${DATA_NAME}.json"
        commands+=("bash scripts/Eval_MLLM_DCL/${EVAL_SCRIPT} $MODEL_CONFIG $DATA_CONFIG")
        log_files+=("parallel_logs_internvl/dcl_task${task_idx}_${DATA_NAME}.log")
        task_info+=("DCL Task${task_idx} on ${DATA_NAME}")
        check_files+=("results/DCL/each_dataset/${DATA_NAME}/${STAGE}/merge.jsonl")
    done
done

TOTAL_TASKS=${#commands[@]}
echo "检测到 $NUM_GPUS 张 GPU: ${GPUS[*]}"
echo "准备并行执行 $TOTAL_TASKS 个 InternVL 任务..."

#每张卡并发数。InternVL (13B) 比 LLaVA (7B) 大，设置保守一点
CONCURRENCY_PER_GPU=4
TOTAL_WORKERS=$((NUM_GPUS * CONCURRENCY_PER_GPU))

# 分发任务
for rank in $(seq 0 $((TOTAL_WORKERS - 1))); do
    (
        GPU_ID=${GPUS[$((rank % NUM_GPUS))]}
        # 轮询分发任务
        for (( i=$rank; i<$TOTAL_TASKS; i+=$TOTAL_WORKERS )); do
            CMD=${commands[$i]}
            LOG=${log_files[$i]}
            INFO=${task_info[$i]}
            CHECK=${check_files[$i]}
            
            # 断点检查
            if [ -s "$CHECK" ]; then
                echo "[$(date +'%H:%M:%S')] [SKIP] $INFO 已完成"
                continue
            fi

            echo "[$(date +'%H:%M:%S')] [GPU $GPU_ID] 开始: $INFO"
            CUDA_VISIBLE_DEVICES=$GPU_ID $CMD > "$LOG" 2>&1
            
            if [ $? -eq 0 ]; then
                echo "[$(date +'%H:%M:%S')] [GPU $GPU_ID] 完成: $INFO"
            else
                echo "[$(date +'%H:%M:%S')] [GPU $GPU_ID] 失败: $INFO (检查 $LOG)"
            fi
        done
    ) &
done

wait
echo "所以评测完成。"
