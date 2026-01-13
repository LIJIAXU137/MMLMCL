import torch
import os
import json
import argparse
import numpy as np
import sys

# Add the project root to sys.path to import llava
sys.path.append(os.getcwd())

from llava.model.recursive_linear import RecursiveLinear

# from llava.model.recursive_linear import RecursiveLinear

ORIGINAL_DOMAINS = ["RS", "Med", "AD", "Sci", "Fin"] # Permutations will be based on these

def load_features(feature_dir, domains, split):
    all_features = {}
    for domain in domains:
        path = os.path.join(feature_dir, f"{domain}_{split}.pt")
        if os.path.exists(path):
            data = torch.load(path)
            all_features[domain] = data
        else:
            print(f"Warning: Feature file {path} not found.")
    return all_features

def get_domain_scores(domain, task_id, expert_prefix):
    # Try multiple result files
    res_dir = f"results/DCL/each_dataset/{domain}/{expert_prefix}{task_id}"
    res_json = os.path.join(res_dir, "Result.json")
    merge_jsonl = os.path.join(res_dir, "merge.jsonl")
    test_json = f"data/domain/{domain}/test.json"
    
    if os.path.exists(res_json):
        with open(res_json, "r") as f:
            data = [json.loads(l) for l in f.readlines()]
        return {item["image"]: item["score"] for item in data}
    
    if os.path.exists(merge_jsonl) and os.path.exists(test_json):
        # Fallback: compute accuracy manually (useful for Med or InternVL)
        with open(test_json, "r") as f:
            test_data = json.load(f)
        with open(merge_jsonl, "r") as f:
            preds = [json.loads(l) for l in f.readlines()]
        
        pred_map = {str(p["question_id"]): p["text"] for p in preds}
        scores = {}
        for item in test_data:
            qid = str(item["question_id"])
            img = item["image"]
            gt = str(item.get("answer", item.get("ground_truth", ""))).lower().strip(".")
            pred = str(pred_map.get(qid, "")).lower().strip(".")
            score = 1 if pred == gt else 0
            scores[img] = score
        return scores
    
    print(f"Warning: Scores not found for {domain} {expert_prefix}{task_id}")
    return {}

def load_all_expert_scores(domains, expert_prefix):
    scores = {}
    for domain in domains:
        scores[domain] = {}
        for i in range(5):
            task_id = i + 1
            scores[domain][i] = get_domain_scores(domain, task_id, expert_prefix)
    return scores

def main(args):
    domains = args.domains.split(",")
    # Load features
    print(f"Loading features from {args.feature_dir}...")
    train_features = load_features(args.feature_dir, domains, "train")
    test_features = load_features(args.feature_dir, domains, "test")

    # Load expert scores
    print(f"Loading expert scores with prefix: {args.expert_prefix}...")
    all_expert_scores = load_all_expert_scores(domains, args.expert_prefix)

    # Load raw test data for image mapping
    raw_test_data = {}
    for domain in domains:
        path = f"data/domain/{domain}/test.json"
        if os.path.exists(path):
            with open(path, "r") as f:
                raw_test_data[domain] = json.load(f)

    learned_domains = []
    router = None
    
    # To store final stage results for output file
    final_results = {}

    for stage_idx, domain in enumerate(domains):
        print(f"\n{'='*20} Stage {stage_idx + 1}: Learning {domain} {'='*20}")
        
        # 1. Training Phase
        if domain in train_features:
            features = train_features[domain]["features"].double()
            
            # Initialize Router if not already done using actual feature dimension
            if router is None:
                print(f"Initializing router with input dimension: {features.shape[1]}")
                router = RecursiveLinear(in_features=features.shape[1], gamma=args.gamma, bias=True)
            
            total_samples = features.shape[0]
            batch_size = args.batch_size
            
            for i in range(0, total_samples, batch_size):
                feat = features[i:i+batch_size]
                # Labels: one-hot for the current domains (columns grow with stages)
                Y = torch.zeros((feat.shape[0], stage_idx + 1)).double()
                Y[:, stage_idx] = 1.0
                router.fit(feat, Y)
            
            learned_domains.append(domain)
            print(f"Incremental learning completed for {domain}. Current router output size: {router.out_features}")
        else:
            print(f"Warning: No training features for {domain}. Skipping training...")
            learned_domains.append(domain)

        # 2. Evaluation Phase (on all learned domains)
        if router is None:
            print("Router not initialized yet. Skipping evaluation...")
            continue

        print(f"Results for Stage {stage_idx + 1}:")
        print(f"{'Domain':<12} | {'Router Acc':<12} | {'Expert Acc':<12}")
        print("-" * 45)
        
        avg_router_acc = 0
        avg_expert_acc = 0
        valid_domains = 0

        for eval_domain in learned_domains:
            if eval_domain not in test_features:
                continue
            
            test_feat = test_features[eval_domain]["features"].double()
            test_qids = test_features[eval_domain]["qids"]
            
            with torch.no_grad():
                logits = router(test_feat)
                # logits: [N, current_out_features]
                # Predictions are indices in learned_domains (0 to stage_idx)
                preds = torch.argmax(logits, dim=1)
            
            # Router Accuracy (Classification accuracy)
            true_domain_idx = learned_domains.index(eval_domain)
            router_acc = (preds == true_domain_idx).float().mean().item()
            
            # Dataset Accuracy (The score obtained by the selected experts)
            dataset_scores = []
            if eval_domain in raw_test_data:
                domain_raw = raw_test_data[eval_domain]
                for i in range(len(preds)):
                    pred_expert_idx = preds[i].item() # 0 to stage_idx
                    # The expert to use is the one trained on the domain at learned_domains[pred_expert_idx]
                    expert_domain = learned_domains[pred_expert_idx]
                    # Map expert_domain to its original task_id (1-5)
                    actual_task_id = ORIGINAL_DOMAINS.index(expert_domain) + 1
                    
                    img_path = domain_raw[i]["image"]
                    
                    # all_expert_scores[eval_domain] keys are 0-4 (task_id - 1)
                    if (actual_task_id - 1) in all_expert_scores[eval_domain]:
                        score = all_expert_scores[eval_domain][actual_task_id - 1].get(img_path, 0)
                        dataset_scores.append(score)
            
            expert_acc = np.mean(dataset_scores) if dataset_scores else 0
            
            print(f"{eval_domain:<12} | {router_acc:<12.4f} | {expert_acc:<12.4f}")
            
            avg_router_acc += router_acc
            avg_expert_acc += expert_acc
            valid_domains += 1
        
        if valid_domains > 0:
            avg_r = avg_router_acc / valid_domains
            avg_e = avg_expert_acc / valid_domains
            print("-" * 45)
            print(f"{'AVERAGE':<12} | {avg_r:<12.4f} | {avg_e:<12.4f}")
            
            if stage_idx == len(domains) - 1:
                final_results = {"avg_router_acc": avg_r, "avg_expert_acc": avg_e}

    if args.output_file and final_results:
        with open(args.output_file, "w") as f:
            json.dump(final_results, f)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-dir", type=str, default="data/features/DCL", help="Path to features (pt files)")
    parser.add_argument("--expert-prefix", type=str, default="LoRA-task", help="Prefix for expert result folders (e.g. LoRA-task or InternVL-LoRA-task)")
    parser.add_argument("--domains", type=str, default="RS,Med,AD,Sci,Fin", help="Comma separated learning order")
    parser.add_argument("--output-file", type=str, default=None, help="Path to save final average results")
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=1024, help="Batch size for recursive fitting to avoid OOM.")
    args = parser.parse_args()
    main(args)
