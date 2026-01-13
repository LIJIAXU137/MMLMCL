#!/bin/bash

BASE_DIR="/gemini/space/telemem/ljx/MLLM-CL"
cd $BASE_DIR

# 使用 0,1 号 GPU 进行推理
export CUDA_VISIBLE_DEVICES="0,1"

# --- Domain Continual Learning (DCL) 跨领域测试 (5x5 = 25) ---
echo "开始 DCL 跨领域全量测试..."

# DCL 数据集与脚本对应关系
dcl_names=("RS" "Med" "AD" "Sci" "Fin")
dcl_scripts=("eval_rs.sh" "eval_med.sh" "eval_ad.sh" "eval_sci.sh" "eval_fin.sh")

# 遍历 5 个专家模型
for task_idx in {1..5}; do
    MODEL_CONFIG="configs/model_configs/LLaVA/MLLM-DCL/eval/task${task_idx}.json"
    
    # 遍历 5 个测试数据集
    for i in "${!dcl_names[@]}"; do
        DATA_NAME="${dcl_names[$i]}"
        EVAL_SCRIPT="${dcl_scripts[$i]}"
        DATA_CONFIG="configs/data_configs/MLLM-DCL/${DATA_NAME}.json"
        
        echo "Testing Expert Task${task_idx} on Dataset ${DATA_NAME}..."
        bash "scripts/Eval_MLLM_DCL/${EVAL_SCRIPT}" "$MODEL_CONFIG" "$DATA_CONFIG"
    done
done

# --- Ability Continual Learning (ACL) 跨能力测试 (4x4 = 16) ---
echo "开始 ACL 跨能力全量测试..."

# ACL 数据集与脚本对应关系
acl_names=("OCR" "Math" "VP" "APP")
acl_scripts=("eval_OCR.sh" "eval_Math.sh" "eval_VP.sh" "eval_APP.sh")

# 遍历 4 个专家模型
for task_idx in {1..4}; do
    MODEL_CONFIG="configs/model_configs/LLaVA/MLLM-ACL/eval/task${task_idx}.json"
    
    # 遍历 4 个测试数据集
    for i in "${!acl_names[@]}"; do
        DATA_NAME="${acl_names[$i]}"
        EVAL_SCRIPT="${acl_scripts[$i]}"
        DATA_CONFIG="configs/data_configs/MLLM-ACL/${DATA_NAME}.json"
        
        echo "Testing Expert Task${task_idx} on Dataset ${DATA_NAME}..."
        bash "scripts/Eval_MLLM_ACL/${EVAL_SCRIPT}" "$MODEL_CONFIG" "$DATA_CONFIG"
    done
done

echo "===== 跨领域全量测试完成 ====="