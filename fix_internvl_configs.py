
import os
import json

base_dir = "/gemini/space/telemem/ljx/MLLM-CL/checkpoints/MRLoRA_Experts/DCL_InternVL"
folders = ["Task1_internvl_lora", "Task2_internvl_lora", "Task3_internvl_lora", "Task4_internvl_lora", "Task5_internvl_lora"]

for folder in folders:
    config_path = os.path.join(base_dir, folder, "config.json")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            data = json.load(f)
        
        if data.get("model_type") == "llava_llama":
            print(f"Updating {config_path}: Changing 'llava_llama' to 'llava'")
            data["model_type"] = "llava"
            
            with open(config_path, "w") as f:
                json.dump(data, f, indent=2)
        else:
            print(f"Skipping {config_path}: model_type is {data.get('model_type')}")
    else:
        print(f"File not found: {config_path}")
