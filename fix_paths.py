import os
import json
import glob

# 基础路径
base_dir = "/gemini/space/telemem/ljx/MLLM-CL"
model_base = os.path.join(base_dir, "checkpoints/LLaVA/Vicuna/llava-7b-v1.5")
expert_dir = os.path.join(base_dir, "checkpoints/MRLoRA_Experts")
data_dir = os.path.join(base_dir, "data")

print(f"Base Directory: {base_dir}")

# 1. 修正 Model Configs
model_configs = glob.glob(f"{base_dir}/configs/model_configs/**/*.json", recursive=True)
print(f"Found {len(model_configs)} model configs.")

for config_file in model_configs:
    with open(config_file, 'r') as f:
        config = json.load(f)
    
    # 自动识别是 ACL 还是 DCL
    if "MLLM-ACL" in config_file:
        type_str = "ACL_LLaVA"
    elif "MLLM-DCL" in config_file:
        type_str = "DCL_LLaVA"
    else:
        continue

    task_filename = os.path.basename(config_file).replace(".json", "")
    task_num = task_filename.replace("task", "")
    
    # 修改模型路径
    expert_path = os.path.join(expert_dir, type_str, f"Task{task_num}_llava_lora")
    
    config['model_path'] = expert_path
    config['model_base'] = model_base
    
    with open(config_file, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"Updated model config: {config_file}")

# 2. 修正 Data Configs
data_configs = glob.glob(f"{base_dir}/configs/data_configs/**/*.json", recursive=True)
print(f"Found {len(data_configs)} data configs.")

for config_file in data_configs:
    with open(config_file, 'r') as f:
        config = json.load(f)
    
    name = os.path.basename(config_file).replace(".json", "")
    if "MLLM-DCL" in config_file:
        subfolder = "domain"
        test_folder_name = name
    else:
        subfolder = "ability"
        test_folder_name = f"{name}_test"
    
    path = os.path.join(data_dir, subfolder, name)
    test_path = os.path.join(data_dir, subfolder, test_folder_name)
    
    config['train_path'] = os.path.join(path, "train.json")
    config['test_path'] = os.path.join(test_path, "test.json")
    config['train_folder'] = path
    config['test_folder'] = test_path
    
    with open(config_file, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"Updated data config: {config_file}")

# 3. 修正 Checkpoints 中的硬编码路径 (Vision Tower & Model Base)
# 这里的路径包含了作者环境下的根目录，需要替换为当前环境
old_prefix = "/home/hongbo_zhao/ghy-cl-codebase"
new_prefix = os.path.join(base_dir, "checkpoints/LLaVA")

for config_file in glob.glob(f"{expert_dir}/**/config.json", recursive=True):
    with open(config_file, 'r') as f:
        content = f.read()
    
    if old_prefix in content:
        # 特别是 clip-vit-large-patch14-336 这一段
        new_content = content.replace(old_prefix, new_prefix)
        with open(config_file, 'w') as f:
            f.write(new_content)
        print(f"Fixed vision tower/base path in expert checkpoint: {config_file}")

print("路径配置修正完成！")
