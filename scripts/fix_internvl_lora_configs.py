
import json
import os

base_dir = "/gemini/space/telemem/ljx/MLLM-CL/checkpoints/MRLoRA_Experts/DCL_InternVL"

tasks = [f"Task{i}_internvl_lora" for i in range(1, 6)]

for task in tasks:
    config_path = os.path.join(base_dir, task, "config.json")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            data = json.load(f)
        
        old_val = data.get("mm_vision_tower")
        if old_val and "InternViT-6B-224px" in old_val:
            print(f"Fixing {config_path}: {old_val} -> OpenGVLab/InternViT-6B-224px")
            data["mm_vision_tower"] = "OpenGVLab/InternViT-6B-224px"
            
            with open(config_path, "w") as f:
                json.dump(data, f, indent=2)
    else:
        print(f"Warning: {config_path} not found")
