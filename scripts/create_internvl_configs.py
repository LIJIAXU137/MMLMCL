
import json
import os

base_dir = "/gemini/space/telemem/ljx/MLLM-CL"
config_dir = os.path.join(base_dir, "configs/model_configs/InternVL/MLLM-DCL/eval")
os.makedirs(config_dir, exist_ok=True)

for task_id in range(1, 6):
    config = {
        "gpu_num": 8,
        "stage": f"InternVL-LoRA-task{task_id}",
        "model_path": os.path.join(base_dir, f"checkpoints/MRLoRA_Experts/DCL_InternVL/Task{task_id}_internvl_lora"),
        "model_base": os.path.join(base_dir, "checkpoints/InternVL-Chat-ViT-6B-Vicuna-7B")
    }
    with open(os.path.join(config_dir, f"task{task_id}.json"), "w") as f:
        json.dump(config, f, indent=2)

print(f"Created configs in {config_dir}")
