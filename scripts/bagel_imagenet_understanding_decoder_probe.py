import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

SCRIPTS_ROOT = os.path.abspath(os.path.dirname(__file__))
if SCRIPTS_ROOT not in sys.path:
    sys.path.insert(0, SCRIPTS_ROOT)

from data.data_utils import pil_img2rgb
from imagenet_core_token_heatmap_utils import (
    choose_class_entry,
    load_single_imagenet_sample,
    save_selected_sample_image,
)


DEFAULT_IMAGENET_ROOT = "/home/Datasets/imagenet-1k"
DEFAULT_MODEL_PATH = "/home/elvin/Projects/Bagel-test/models/BAGEL-7B-MoT"
DEFAULT_OUTPUT_DIR = os.path.join(REPO_ROOT, "outputs", "bagel_imagenet_understanding_decoder_probe")
DEFAULT_QUESTION = "What object category is shown in this image?"


def load_bagel_modules():
    import bagel_cifar10_case_study as case_study
    from data.transforms import ImageTransform
    from modeling.bagel.qwen2_navit import NaiveCache

    return case_study, ImageTransform, NaiveCache


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--imagenet_root", type=str, default=DEFAULT_IMAGENET_ROOT)
    parser.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--split", type=str, default="validation", choices=["validation", "train", "test"])
    parser.add_argument("--class_index", type=int, default=319)
    parser.add_argument("--question", type=str, default=DEFAULT_QUESTION)
    parser.add_argument("--max_new_tokens", type=int, default=16)
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--mode", type=int, default=1, choices=[1, 2, 3])
    return parser.parse_args()


def move_generation_input_to_device(generation_input, device):
    for key, value in generation_input.items():
        if torch.is_tensor(value):
            generation_input[key] = value.to(device)
    return generation_input


def move_new_token_ids_to_device(new_token_ids, device):
    if isinstance(new_token_ids, dict):
        for key, value in new_token_ids.items():
            if torch.is_tensor(value):
                new_token_ids[key] = value.to(device)
    return new_token_ids


def token_to_text(tokenizer, token_id):
    token_text = tokenizer.decode([int(token_id)], skip_special_tokens=False)
    if token_text:
        return token_text
    return tokenizer.convert_ids_to_tokens([int(token_id)])[0]


def clean_generated_text(tokenizer, token_ids):
    if not token_ids:
        return ""
    text = tokenizer.decode(token_ids, skip_special_tokens=False)
    text = text.replace("<|im_start|>", "").replace("<|im_end|>", "")
    return text.strip()


def build_understanding_prompt(question):
    return f"Question: {question}\nAnswer:"


def prefill_understanding_context(model, tokenizer, new_token_ids, image_transform, image, prompt, NaiveCache):
    device = next(model.parameters()).device
    new_token_ids = move_new_token_ids_to_device(new_token_ids, device)

    past_key_values = NaiveCache(model.config.llm_config.num_hidden_layers)
    newlens = [0]
    new_rope = [0]

    vit_input, newlens, new_rope = model.prepare_vit_images(
        curr_kvlens=newlens,
        curr_rope=new_rope,
        images=[image],
        transforms=image_transform,
        new_token_ids=new_token_ids,
    )
    vit_input = move_generation_input_to_device(vit_input, device)
    with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16):
        past_key_values = model.forward_cache_update_vit(past_key_values, **vit_input)

    text_input, newlens, new_rope = model.prepare_prompts(
        curr_kvlens=newlens,
        curr_rope=new_rope,
        prompts=[prompt],
        tokenizer=tokenizer,
        new_token_ids=new_token_ids,
    )
    text_input = move_generation_input_to_device(text_input, device)
    with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16):
        past_key_values = model.forward_cache_update_text(past_key_values, **text_input)

    return new_token_ids, past_key_values, newlens, new_rope


def probe_decoder(model, tokenizer, new_token_ids, past_key_values, newlens, new_rope, max_new_tokens, top_k):
    device = next(model.parameters()).device
    decode_input = model.prepare_start_tokens(newlens, new_rope, new_token_ids)
    decode_input = move_generation_input_to_device(decode_input, device)

    packed_key_value_indexes = decode_input["packed_key_value_indexes"]
    key_values_lens = decode_input["key_values_lens"]
    curr_tokens = decode_input["packed_start_tokens"]
    packed_query_position_ids = decode_input["packed_query_position_ids"]

    generated_token_ids = []
    step_rows = []
    topk_prob_rows = []

    for step in range(int(max_new_tokens)):
        packed_text_embedding = model.language_model.model.embed_tokens(curr_tokens)
        query_lens = torch.ones_like(curr_tokens)
        packed_query_indexes = torch.cumsum(key_values_lens, dim=0) + torch.arange(
            0,
            len(key_values_lens),
            device=key_values_lens.device,
            dtype=key_values_lens.dtype,
        )

        unpacked = list(packed_key_value_indexes.split(key_values_lens.tolist(), dim=0))
        for idx in range(len(unpacked)):
            unpacked[idx] += idx
        packed_key_value_indexes_for_step = torch.cat(unpacked, dim=0)

        extra_inputs = {"mode": "und"} if model.use_moe else {}
        with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16):
            output = model.language_model.forward_inference(
                packed_query_sequence=packed_text_embedding,
                query_lens=query_lens,
                packed_query_position_ids=packed_query_position_ids,
                packed_query_indexes=packed_query_indexes,
                past_key_values=past_key_values,
                key_values_lens=key_values_lens,
                packed_key_value_indexes=packed_key_value_indexes_for_step,
                update_past_key_values=True,
                is_causal=True,
                **extra_inputs,
            )
            logits = model.language_model.lm_head(output.packed_query_sequence)
            probs = torch.softmax(logits.float(), dim=-1)

        past_key_values = output.past_key_values
        topk_probs, topk_ids = probs.topk(k=int(top_k), dim=-1)
        pred_token_id = int(topk_ids[0, 0].item())
        pred_token_text = token_to_text(tokenizer, pred_token_id)
        generated_token_ids.append(pred_token_id)

        topk_items = []
        for rank in range(int(top_k)):
            token_id = int(topk_ids[0, rank].item())
            token_prob = float(topk_probs[0, rank].item())
            token_logit = float(logits[0, token_id].float().item())
            token_text = token_to_text(tokenizer, token_id)
            topk_items.append(
                {
                    "rank": rank + 1,
                    "token_id": token_id,
                    "token_text": token_text,
                    "prob": token_prob,
                    "logit": token_logit,
                }
            )
        topk_prob_rows.append([float(topk_probs[0, rank].item()) for rank in range(int(top_k))])

        step_rows.append(
            {
                "step": step,
                "pred_token_id": pred_token_id,
                "pred_token_text": pred_token_text,
                "pred_prob": float(topk_probs[0, 0].item()),
                "pred_logit": float(logits[0, pred_token_id].float().item()),
                "topk": json.dumps(topk_items, ensure_ascii=False),
            }
        )

        curr_tokens = topk_ids[:, 0]

        unpacked = list(packed_key_value_indexes.split(key_values_lens.tolist(), dim=0))
        for idx in range(len(unpacked)):
            unpacked[idx] = torch.cat(
                [unpacked[idx], torch.tensor([unpacked[idx][-1] + 1], device=unpacked[idx].device)],
                dim=0,
            )
        packed_key_value_indexes = torch.cat(unpacked, dim=0)
        key_values_lens = key_values_lens + 1
        packed_query_position_ids = packed_query_position_ids + 1

        if pred_token_id == int(new_token_ids["eos_token_id"]):
            break

    return generated_token_ids, step_rows, topk_prob_rows


def save_rank_heatmap(output_dir, topk_prob_rows):
    if not topk_prob_rows:
        return
    matrix = np.asarray(topk_prob_rows, dtype=np.float32)
    plt.figure(figsize=(max(6, matrix.shape[1] * 0.8), max(3, matrix.shape[0] * 0.5)))
    plt.imshow(matrix, aspect="auto", cmap="Blues", vmin=0.0, vmax=1.0)
    plt.colorbar(label="Probability")
    plt.xticks(np.arange(matrix.shape[1]), [f"rank_{i+1}" for i in range(matrix.shape[1])], rotation=45, ha="right")
    plt.yticks(np.arange(matrix.shape[0]), [f"step_{i}" for i in range(matrix.shape[0])])
    plt.title("BAGEL Understanding Decoder Top-k Probabilities")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "understanding_decoder_topk_prob_heatmap.png"), dpi=220)
    plt.close()


def main():
    args = parse_args()
    case_study, ImageTransform, NaiveCache = load_bagel_modules()
    os.makedirs(args.output_dir, exist_ok=True)

    class_entry = choose_class_entry(args.imagenet_root, class_index=args.class_index)
    sample = load_single_imagenet_sample(args.imagenet_root, args.split, class_entry["class_index"])
    sample_image_path = save_selected_sample_image(args.output_dir, class_entry, sample)
    prompt = build_understanding_prompt(args.question)

    print("Step 1: load BAGEL")
    model, _, tokenizer, new_token_ids, _, _ = case_study.build_model(args.model_path, args.mode)
    image_transform = ImageTransform(
        case_study.UNDERSTANDING_IMAGE_SIZE,
        case_study.UNDERSTANDING_IMAGE_SIZE,
        14,
        max_pixels=case_study.UNDERSTANDING_IMAGE_SIZE * case_study.UNDERSTANDING_IMAGE_SIZE,
    )

    print("Step 2: prefill understanding context")
    image = pil_img2rgb(sample["image"])
    new_token_ids, past_key_values, newlens, new_rope = prefill_understanding_context(
        model=model,
        tokenizer=tokenizer,
        new_token_ids=new_token_ids,
        image_transform=image_transform,
        image=image,
        prompt=prompt,
        NaiveCache=NaiveCache,
    )

    print("Step 3: probe decoder")
    generated_token_ids, step_rows, topk_prob_rows = probe_decoder(
        model=model,
        tokenizer=tokenizer,
        new_token_ids=new_token_ids,
        past_key_values=past_key_values,
        newlens=newlens,
        new_rope=new_rope,
        max_new_tokens=args.max_new_tokens,
        top_k=args.top_k,
    )

    generated_text = clean_generated_text(tokenizer, generated_token_ids)
    pd.DataFrame(step_rows).to_csv(os.path.join(args.output_dir, "understanding_decoder_steps.csv"), index=False)
    with open(os.path.join(args.output_dir, "understanding_generated_text.txt"), "w", encoding="utf-8") as handle:
        handle.write(generated_text + "\n")
    with open(os.path.join(args.output_dir, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(
            {
                "config": {
                    "imagenet_root": args.imagenet_root,
                    "model_path": args.model_path,
                    "split": args.split,
                    "class_index": class_entry["class_index"],
                    "primary_name": class_entry["primary_name"],
                    "question": args.question,
                    "max_new_tokens": args.max_new_tokens,
                    "top_k": args.top_k,
                    "mode": args.mode,
                },
                "sample": {
                    "sample_index": sample["sample_index"],
                    "source_parquet": sample["source_parquet"],
                    "saved_image_path": sample_image_path,
                },
                "generated_text": generated_text,
                "num_decode_steps": len(step_rows),
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
    save_rank_heatmap(args.output_dir, topk_prob_rows)

    print("class_index =", class_entry["class_index"])
    print("primary_name =", class_entry["primary_name"])
    print("prompt =", prompt)
    print("generated_text =", generated_text)
    print("output_dir =", args.output_dir)


if __name__ == "__main__":
    main()
