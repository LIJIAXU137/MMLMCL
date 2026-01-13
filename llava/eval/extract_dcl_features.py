import argparse
import os
import json
import torch
from tqdm import tqdm
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from llava.model.builder import load_pretrained_model
from llava.mm_utils import tokenizer_image_token, process_images, get_model_name_from_path
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates

class DCLFeatureDataset(Dataset):
    def __init__(self, data, image_folder, tokenizer, image_processor, model_config, conv_mode):
        self.data = data
        self.image_folder = image_folder
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.model_config = model_config
        self.conv_mode = conv_mode

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        item = self.data[index]
        qid = item.get("question_id", item.get("id", None))
        image_file = item.get("image", None)
        
        if "text" in item:
            qs = item["text"]
        elif "conversations" in item:
            qs = item["conversations"][0]["value"]
        else:
            qs = ""

        if image_file:
            if DEFAULT_IMAGE_TOKEN not in qs:
                if self.model_config.mm_use_im_start_end:
                    qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + "\n" + qs
                else:
                    qs = DEFAULT_IMAGE_TOKEN + "\n" + qs
            
            image = Image.open(os.path.join(self.image_folder, image_file)).convert("RGB")
            image_tensor = process_images([image], self.image_processor, self.model_config)[0]
        else:
            # Create a black image as placeholder if no image
            if hasattr(self.image_processor, 'crop_size'):
                h, w = self.image_processor.crop_size['height'], self.image_processor.crop_size['width']
            elif hasattr(self.image_processor, 'size'):
                h, w = self.image_processor.size['height'], self.image_processor.size['width']
            else:
                h, w = 336, 336
            image_tensor = torch.zeros(3, h, w)

        conv = conv_templates[self.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        input_ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")

        return input_ids, image_tensor, qid

def collate_fn(batch):
    input_ids, image_tensors, qids = zip(*batch)
    
    max_len = max([ids.shape[0] for ids in input_ids])
    padded_input_ids = []
    attention_mask = []
    
    for ids in input_ids:
        pad_len = max_len - ids.shape[0]
        padded_input_ids.append(torch.cat([ids, torch.zeros(pad_len, dtype=ids.dtype)]))
        attention_mask.append(torch.cat([torch.ones(ids.shape[0], dtype=torch.long), torch.zeros(pad_len, dtype=torch.long)]))
    
    return torch.stack(padded_input_ids), torch.stack(attention_mask), torch.stack(image_tensors), qids

def extract_features(args):
    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)
    
    # Support for InternVL might require trust_remote_code=True
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path, args.model_base, model_name, trust_remote_code=True
    )
    model.eval()

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    domains = ["RS", "Med", "AD", "Sci", "Fin"]
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    for domain in domains:
        for split in ["train", "test"]:
            data_path = f"data/domain/{domain}/{split}.json"
            image_folder = f"data/domain/{domain}"
            
            if not os.path.exists(data_path):
                print(f"Skipping {domain} {split}, path not found: {data_path}")
                continue

            print(f"Extracting features for {domain} {split}...")
            with open(data_path, "r") as f:
                data = json.load(f)

            if args.num_samples > 0:
                data = data[:args.num_samples]

            dataset = DCLFeatureDataset(data, image_folder, tokenizer, image_processor, model.config, args.conv_mode)
            dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_fn)

            all_features = []
            all_qids = []

            for input_ids, attention_mask, image_tensors, qids in tqdm(dataloader):
                input_ids = input_ids.cuda()
                attention_mask = attention_mask.cuda()
                image_tensors = image_tensors.half().cuda()

                with torch.inference_mode():
                    outputs = model(
                        input_ids,
                        attention_mask=attention_mask,
                        images=image_tensors,
                        output_hidden_states=True,
                        return_dict=True
                    )
                    last_hidden = outputs.hidden_states[-1]
                    # Simple mean over the sequence length
                    features = last_hidden.mean(dim=1).cpu()
                
                all_features.append(features)
                all_qids.extend(qids)

            all_features = torch.cat(all_features, dim=0)
            output_file = os.path.join(output_dir, f"{domain}_{split}.pt")
            torch.save({"features": all_features, "qids": all_qids}, output_file)
            print(f"Saved {len(all_features)} features to {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="checkpoints/LLaVA/Vicuna/llava-7b-v1.5")
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--conv-mode", type=str, default="llava_v1")
    parser.add_argument("--output-dir", type=str, default="data/features/DCL")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--num-samples", type=int, default=-1, help="Number of samples to extract per split per domain. -1 for all.")
    args = parser.parse_args()
    extract_features(args)
