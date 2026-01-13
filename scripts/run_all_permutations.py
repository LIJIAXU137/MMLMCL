import torch
import os
import json
import numpy as np
import itertools
from tqdm import tqdm
import pandas as pd
import sys

# Add the project root to sys.path to import llava
sys.path.append(os.getcwd())

from llava.eval.train_recursive_router import load_features, load_all_expert_scores, get_domain_scores
from llava.model.recursive_linear import RecursiveLinear

DOMAINS = ["RS", "Med", "AD", "Sci", "Fin"]

def run_experiment(model_name, feature_dir, expert_prefix, gamma=0.1, batch_size=1024):
    print(f"Running experiments for {model_name}...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    log_file = f"results/router_permutations/{model_name.lower()}_detailed_log.txt"
    with open(log_file, "w") as f_log:
        f_log.write(f"Experiment: {model_name}\n")
        f_log.write(f"Feature Dir: {feature_dir}\n")
        f_log.write(f"Expert Prefix: {expert_prefix}\n")
        f_log.write(f"Device: {device}\n")
        f_log.write("="*50 + "\n\n")

    # Load all possible features once
    train_features = load_features(feature_dir, DOMAINS, "train")
    test_features = load_features(feature_dir, DOMAINS, "test")
    
    # Move features to device
    for domain in DOMAINS:
        if domain in train_features:
            train_features[domain]["features"] = train_features[domain]["features"].to(device).double()
        if domain in test_features:
            test_features[domain]["features"] = test_features[domain]["features"].to(device).double()

    # Load all expert scores once
    all_expert_scores = load_all_expert_scores(DOMAINS, expert_prefix)
    
    # Load raw test data once
    raw_test_data = {}
    for domain in DOMAINS:
        path = f"data/domain/{domain}/test.json"
        if os.path.exists(path):
            with open(path, "r") as f:
                raw_test_data[domain] = json.load(f)

    permutations = list(itertools.permutations(DOMAINS))
    detailed_results = []

    for p_idx, p in enumerate(tqdm(permutations, desc=f"Permutations {model_name}")):
        learned_domains = []
        router = None
        current_p_order = ",".join(p)
        
        with open(log_file, "a") as f_log:
            f_log.write(f"\nOrder: {current_p_order}\n")
            f_log.write("-" * 30 + "\n")
        
        # Stage-by-stage learning and evaluation
        for stage_idx, domain in enumerate(p):
            if domain in train_features:
                features = train_features[domain]["features"]
                
                if router is None:
                    router = RecursiveLinear(in_features=features.shape[1], gamma=gamma, bias=True, device=device)
                
                total_samples = features.shape[0]
                for i in range(0, total_samples, batch_size):
                    feat = features[i:i+batch_size]
                    Y = torch.zeros((feat.shape[0], stage_idx + 1), device=device).double()
                    Y[:, stage_idx] = 1.0
                    router.fit(feat, Y)
                
                learned_domains.append(domain)
            else:
                learned_domains.append(domain)

            # Evaluate at each stage
            with open(log_file, "a") as f_log:
                f_log.write(f"Stage {stage_idx + 1}: Learning {domain}\n")
                f_log.write(f"{'Domain':<12} | {'Router Acc':<12} | {'Expert Acc':<12}\n")
                f_log.write("-" * 45 + "\n")
            
            stage_avg_router_acc = 0
            stage_avg_expert_acc = 0
            valid_domains = 0

            for eval_domain in learned_domains:
                if eval_domain not in test_features:
                    continue
                
                test_feat = test_features[eval_domain]["features"]
                
                with torch.no_grad():
                    logits = router(test_feat)
                    preds = torch.argmax(logits, dim=1)
                
                # Router Accuracy
                true_domain_idx = learned_domains.index(eval_domain)
                router_acc = (preds == true_domain_idx).float().mean().item()
                
                # Expert Accuracy
                dataset_scores = []
                if eval_domain in raw_test_data:
                    domain_raw = raw_test_data[eval_domain]
                    for i in range(len(preds)):
                        pred_expert_idx = preds[i].item()
                        expert_domain = learned_domains[pred_expert_idx]
                        actual_task_id = DOMAINS.index(expert_domain) + 1
                        
                        img_path = domain_raw[i]["image"]
                        if (actual_task_id - 1) in all_expert_scores[eval_domain]:
                            score = all_expert_scores[eval_domain][actual_task_id - 1].get(img_path, 0)
                            dataset_scores.append(score)
                
                expert_acc = np.mean(dataset_scores) if dataset_scores else 0
                
                detailed_results.append({
                    "order": current_p_order,
                    "stage": stage_idx + 1,
                    "learned_domain": domain,
                    "eval_domain": eval_domain,
                    "router_acc": router_acc,
                    "expert_acc": expert_acc
                })
                
                with open(log_file, "a") as f_log:
                    f_log.write(f"{eval_domain:<12} | {router_acc:<12.4f} | {expert_acc:<12.4f}\n")
                
                stage_avg_router_acc += router_acc
                stage_avg_expert_acc += expert_acc
                valid_domains += 1
            
            if valid_domains > 0:
                avg_r = stage_avg_router_acc / valid_domains
                avg_e = stage_avg_expert_acc / valid_domains
                with open(log_file, "a") as f_log:
                    f_log.write("-" * 45 + "\n")
                    f_log.write(f"{'AVERAGE':<12} | {avg_r:<12.4f} | {avg_e:<12.4f}\n\n")

    return detailed_results

def main():
    os.makedirs("results/router_permutations", exist_ok=True)

    # LLaVA
    llava_results = run_experiment(
        "LLaVA", 
        "data/features/DCL", 
        "LoRA-task"
    )
    df_llava = pd.DataFrame(llava_results)
    df_llava.to_csv("results/router_permutations/llava_detailed_results.csv", index=False)
    print("Saved detailed LLaVA results to results/router_permutations/llava_detailed_results.csv")

    # InternVL
    internvl_results = run_experiment(
        "InternVL", 
        "data/features/DCL_InternVL", 
        "InternVL-LoRA-task"
    )
    df_internvl = pd.DataFrame(internvl_results)
    df_internvl.to_csv("results/router_permutations/internvl_detailed_results.csv", index=False)
    print("Saved detailed InternVL results to results/router_permutations/internvl_detailed_results.csv")

if __name__ == "__main__":
    main()
