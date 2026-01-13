#!/bin/bash

BASE_DIR="/gemini/space/telemem/ljx/MLLM-CL"
cd $BASE_DIR

# 使用 8 张 H200 GPU 进行推理
GPUS=(0 1 2 3 4 5 6 7)
NUM_GPUS=${#GPUS[@]}

# --- 定义任务 ---
dcl_names=("RS" "Med" "AD" "Sci" "Fin")
dcl_scripts=("eval_rs.sh" "eval_med.sh" "eval_ad.sh" "eval_sci.sh" "eval_fin.sh")

acl_names=("OCR" "Math" "VP" "APP")
acl_scripts=("eval_OCR.sh" "eval_Math.sh" "eval_VP.sh" "eval_APP.sh")

# 创建日志目录
mkdir -p parallel_logs

# 构造任务列表
commands=()
log_files=()
task_info=()
check_files=()

# DCL 任务 (5x5 = 25)
for task_idx in {1..5}; do
    MODEL_CONFIG="configs/model_configs/LLaVA/MLLM-DCL/eval/task${task_idx}.json"
    STAGE=$(python3 -c "import json; print(json.load(open('$MODEL_CONFIG'))['stage'])")
    for i in "${!dcl_names[@]}"; do
        DATA_NAME="${dcl_names[$i]}"
        EVAL_SCRIPT="${dcl_scripts[$i]}"
        DATA_CONFIG="configs/data_configs/MLLM-DCL/${DATA_NAME}.json"
        commands+=("bash scripts/Eval_MLLM_DCL/${EVAL_SCRIPT} $MODEL_CONFIG $DATA_CONFIG")
        log_files+=("parallel_logs/dcl_task${task_idx}_${DATA_NAME}.log")
        task_info+=("DCL Task${task_idx} on ${DATA_NAME}")
        check_files+=("results/DCL/each_dataset/${DATA_NAME}/${STAGE}/merge.jsonl")
    done
done

# ACL 任务 (4x4 = 16)
for task_idx in {1..4}; do
    MODEL_CONFIG="configs/model_configs/LLaVA/MLLM-ACL/eval/task${task_idx}.json"
    STAGE=$(python3 -c "import json; print(json.load(open('$MODEL_CONFIG'))['stage'])")
    for i in "${!acl_names[@]}"; do
        DATA_NAME="${acl_names[$i]}"
        EVAL_SCRIPT="${acl_scripts[$i]}"
        DATA_CONFIG="configs/data_configs/MLLM-ACL/${DATA_NAME}.json"
        commands+=("bash scripts/Eval_MLLM_ACL/${EVAL_SCRIPT} $MODEL_CONFIG $DATA_CONFIG")
        log_files+=("parallel_logs/acl_task${task_idx}_${DATA_NAME}.log")
        task_info+=("ACL Task${task_idx} on ${DATA_NAME}")
        check_files+=("results/ACL/each_dataset/${DATA_NAME}/${STAGE}/merge.jsonl")
    done
done

TOTAL_TASKS=${#commands[@]}
echo "检测到 $NUM_GPUS 张 GPU: ${GPUS[*]}"
echo "并发设置: 每张卡跑 1 个任务，共 $NUM_GPUS 个并发"
echo "准备并行执行 $TOTAL_TASKS 个任务 (自动跳过已完成任务)..."
echo "日志将实时保存到 parallel_logs/ 目录下。"

# 每张卡开启 1 个 worker
CONCURRENCY_PER_GPU=6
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
            
            # 断点检查：如果结果文件已存在且大小大于 0，则跳过
            if [ -s "$CHECK" ]; then
                echo "[$(date +'%H:%M:%S')] [SKIP] $INFO 已完成 (检测到 $CHECK)"
                continue
            fi

            echo "[$(date +'%H:%M:%S')] [GPU $GPU_ID | Worker $rank] 开始: $INFO"
            # 由于 H200 VRAM 极大（141GB），单卡多路并行非常安全
            CUDA_VISIBLE_DEVICES=$GPU_ID $CMD > "$LOG" 2>&1
            
            if [ $? -eq 0 ]; then
                echo "[$(date +'%H:%M:%S')] [GPU $GPU_ID | Worker $rank] 完成: $INFO"
            else
                echo "[$(date +'%H:%M:%S')] [GPU $GPU_ID | Worker $rank] 失败: $INFO (检查 $LOG)"
            fi
        done
    ) &
done

# 等待所有子进程结束
wait

echo "========================================"
echo "所有测试已完成！"
echo "你可以通过以下命令快速查看结果分数："
echo "grep -r \"Accuracy\" parallel_logs/"
echo "========================================"
