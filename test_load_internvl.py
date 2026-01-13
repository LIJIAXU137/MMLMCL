
import sys
import os
sys.path.append(os.getcwd())
from llava.model.builder import load_pretrained_model
import torch

model_path = "checkpoints/InternVL-Chat-ViT-6B-Vicuna-7B"
try:
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path=model_path,
        model_base=None,
        model_name="InternVL-Chat-ViT-6B-Vicuna-7B",
        device_map="cpu" # Use CPU to avoid OOM in this test environment if possible, or just to test loading structure/config
    )
    print("Successfully loaded model!")
    print(f"Vision tower type: {type(model.get_vision_tower())}")
except Exception as e:
    print(f"Failed to load model: {e}")
