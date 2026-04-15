import argparse
import json
import os
import random
import sys
import time
from functools import partial

import numpy as np
import pandas as pd
import torch

print = partial(print, flush=True)


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

SCRIPTS_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if SCRIPTS_ROOT not in sys.path:
    sys.path.insert(0, SCRIPTS_ROOT)

import run_prestudy as base_prestudy
from janus_pro_imagenet_tsne import load_janus_model, masked_mean, resolve_dtype


DEFAULT_MODEL_PATH = "/home/Models/Janus-Pro-1B"
DEFAULT_OUTPUT_DIR = os.path.join(REPO_ROOT, "outputs", "sentence_cosine_prestudy_janus_pro")


def format_seconds(seconds):
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, rem = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m {rem:.1f}s"
    hours, rem = divmod(minutes, 60)
    return f"{int(hours)}h {int(rem)}m"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples_per_dataset", type=int, default=2)
    parser.add_argument("--max_text_chars", type=int, default=600)
    parser.add_argument("--max_candidates_per_source", type=int, default=5000)
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--janus_source_dir", type=str, default=os.path.join(REPO_ROOT, ".cache", "janus_official"))
    parser.add_argument(
        "--understanding_datasets",
        type=str,
        default="GQA,VQAv2,TextVQA",
        help="逗号分隔，可选 GQA,VQAv2,TextVQA,VizWiz",
    )
    parser.add_argument(
        "--generation_datasets",
        type=str,
        default="DOCCI,BLIP3o-short,BLIP3o-long",
        help="逗号分隔，可选 DOCCI,BLIP3o-short,BLIP3o-long,CC3M",
    )
    return parser.parse_args()


def l2_normalize(tensor):
    return torch.nn.functional.normalize(tensor, dim=-1)


def mean_pool_sequence(sequence):
    attention_mask = torch.ones(
        sequence.shape[:2],
        dtype=torch.long,
        device=sequence.device,
    )
    pooled = masked_mean(sequence, attention_mask)
    return l2_normalize(pooled)[0].float().cpu()


@torch.inference_mode()
def build_understanding_representations(model, processor, sample, device, dtype):
    question = "Question: " + sample["text"] + "\nAnswer:"
    tokenized = processor.tokenizer(question, return_tensors="pt", add_special_tokens=False)
    input_ids = tokenized["input_ids"].to(device)
    text_embeds = model.language_model.get_input_embeddings()(input_ids).to(dtype)

    pixel_values = processor.image_processor([sample["image"]], return_tensors="pt").pixel_values
    pixel_values = pixel_values.to(device=device, dtype=dtype)
    image_embeds = model.aligner(model.vision_model(pixel_values))

    full_input = torch.cat([image_embeds, text_embeds], dim=1)
    attention_mask = torch.ones(full_input.shape[:2], dtype=torch.long, device=device)
    outputs = model.language_model.model(
        inputs_embeds=full_input,
        attention_mask=attention_mask,
        return_dict=True,
        use_cache=False,
    )

    return mean_pool_sequence(full_input), mean_pool_sequence(outputs.last_hidden_state)


@torch.inference_mode()
def build_generation_representations(model, processor, sample, device, dtype):
    prompt = sample["text"]
    tokenized = processor.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = tokenized["input_ids"].to(device)
    text_embeds = model.language_model.get_input_embeddings()(input_ids).to(dtype)
    attention_mask = torch.ones(text_embeds.shape[:2], dtype=torch.long, device=device)

    outputs = model.language_model.model(
        inputs_embeds=text_embeds,
        attention_mask=attention_mask,
        return_dict=True,
        use_cache=False,
    )

    return mean_pool_sequence(text_embeds), mean_pool_sequence(outputs.last_hidden_state)


def main():
    total_start_time = time.perf_counter()
    args = parse_args()
    rng = random.Random(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    understanding_names = base_prestudy.parse_dataset_names(args.understanding_datasets)
    generation_names = base_prestudy.parse_dataset_names(args.generation_datasets)
    device = torch.device(args.device)
    dtype = resolve_dtype(args.dtype, args.device)

    step_start_time = time.perf_counter()
    print("Step 1: Loading samples")
    understanding_samples = base_prestudy.load_understanding_samples(
        understanding_names,
        args.samples_per_dataset,
        args.max_text_chars,
        rng,
        args.max_candidates_per_source,
    )
    generation_samples = base_prestudy.load_generation_samples(
        generation_names,
        args.samples_per_dataset,
        args.max_text_chars,
        rng,
        args.max_candidates_per_source,
    )
    all_samples = understanding_samples + generation_samples
    print("understanding_samples =", len(understanding_samples))
    print("generation_samples =", len(generation_samples))
    print("total_samples =", len(all_samples))
    print(f"Step 1 done in {format_seconds(time.perf_counter() - step_start_time)}")

    step_start_time = time.perf_counter()
    print("\nStep 2: Loading Janus-Pro")
    print("device =", device)
    print("dtype =", dtype)
    processor, model = load_janus_model(
        model_path=args.model_path,
        janus_source_dir=args.janus_source_dir,
        device=device,
        dtype=dtype,
    )
    print("hidden_size =", model.language_model.config.hidden_size)
    print("generation_side = text-only prompt sequence")
    print("understanding_side = image tokens + question tokens")
    print(f"Step 2 done in {format_seconds(time.perf_counter() - step_start_time)}")

    metadata = []
    input_reps = []
    output_reps = []

    step_start_time = time.perf_counter()
    print("\nStep 3: Extracting input/output representations")
    with torch.no_grad():
        with torch.autocast(device_type="cuda", enabled=torch.cuda.is_available() and device.type == "cuda", dtype=torch.bfloat16):
            for sample_idx, sample in enumerate(all_samples, start=1):
                sample_start_time = time.perf_counter()
                print(f"[{sample_idx}/{len(all_samples)}] start {sample['sample_id']} ({sample['task']})")
                if sample["task"] == "understanding":
                    input_rep, output_rep = build_understanding_representations(
                        model=model,
                        processor=processor,
                        sample=sample,
                        device=device,
                        dtype=dtype,
                    )
                else:
                    input_rep, output_rep = build_generation_representations(
                        model=model,
                        processor=processor,
                        sample=sample,
                        device=device,
                        dtype=dtype,
                    )
                input_reps.append(input_rep)
                output_reps.append(output_rep)
                metadata.append(
                    {
                        "sample_id": sample["sample_id"],
                        "dataset": sample["dataset"],
                        "task": sample["task"],
                        "text": sample["text"],
                        "source": sample["source"],
                    }
                )
                elapsed = time.perf_counter() - sample_start_time
                avg_time = (time.perf_counter() - step_start_time) / sample_idx
                remaining = avg_time * (len(all_samples) - sample_idx)
                print(
                    f"[{sample_idx}/{len(all_samples)}] done  {sample['sample_id']} "
                    f"sample_time={format_seconds(elapsed)} "
                    f"avg={format_seconds(avg_time)} "
                    f"eta={format_seconds(remaining)}"
                )
    print(f"Step 3 done in {format_seconds(time.perf_counter() - step_start_time)}")

    step_start_time = time.perf_counter()
    print("\nStep 4: Building cosine matrices")
    input_matrix = base_prestudy.cosine_matrix_from_representations(input_reps)
    output_matrix = base_prestudy.cosine_matrix_from_representations(output_reps)
    labels = [item["sample_id"] for item in metadata]
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Step 4 done in {format_seconds(time.perf_counter() - step_start_time)}")

    step_start_time = time.perf_counter()
    print("\nStep 5: Saving outputs")
    input_frame = pd.DataFrame(input_matrix, index=labels, columns=labels)
    output_frame = pd.DataFrame(output_matrix, index=labels, columns=labels)
    input_matrix_path = base_prestudy.tagged_output_path(args.output_dir, "input_cosine_matrix.csv", args.samples_per_dataset)
    output_matrix_path = base_prestudy.tagged_output_path(args.output_dir, "output_cosine_matrix.csv", args.samples_per_dataset)
    metadata_path = base_prestudy.tagged_output_path(args.output_dir, "sample_metadata.csv", args.samples_per_dataset)
    block_summary_path = base_prestudy.tagged_output_path(args.output_dir, "block_summary.csv", args.samples_per_dataset)
    input_pairs_path = base_prestudy.tagged_output_path(args.output_dir, "input_pairwise_values.csv", args.samples_per_dataset)
    output_pairs_path = base_prestudy.tagged_output_path(args.output_dir, "output_pairwise_values.csv", args.samples_per_dataset)
    input_heatmap_path = base_prestudy.tagged_output_path(args.output_dir, "input_cosine_heatmap.png", args.samples_per_dataset)
    output_heatmap_path = base_prestudy.tagged_output_path(args.output_dir, "output_cosine_heatmap.png", args.samples_per_dataset)
    summary_path = base_prestudy.tagged_output_path(args.output_dir, "summary.json", args.samples_per_dataset)

    input_frame.to_csv(input_matrix_path)
    input_frame.to_csv(os.path.join(args.output_dir, "input_cosine_matrix.csv"))
    output_frame.to_csv(output_matrix_path)
    output_frame.to_csv(os.path.join(args.output_dir, "output_cosine_matrix.csv"))
    pd.DataFrame(metadata).to_csv(metadata_path, index=False)
    pd.DataFrame(metadata).to_csv(os.path.join(args.output_dir, "sample_metadata.csv"), index=False)

    input_summary, input_pairs = base_prestudy.build_block_summary(input_matrix, metadata)
    output_summary, output_pairs = base_prestudy.build_block_summary(output_matrix, metadata)
    input_summary.insert(0, "stage", "input")
    output_summary.insert(0, "stage", "output")
    pd.concat([input_summary, output_summary], ignore_index=True).to_csv(
        block_summary_path,
        index=False,
    )
    pd.concat([input_summary, output_summary], ignore_index=True).to_csv(
        os.path.join(args.output_dir, "block_summary.csv"),
        index=False,
    )
    input_pairs.to_csv(input_pairs_path, index=False)
    input_pairs.to_csv(os.path.join(args.output_dir, "input_pairwise_values.csv"), index=False)
    output_pairs.to_csv(output_pairs_path, index=False)
    output_pairs.to_csv(os.path.join(args.output_dir, "output_pairwise_values.csv"), index=False)

    base_prestudy.plot_heatmap(
        input_matrix,
        labels,
        input_heatmap_path,
        "Janus-Pro Input-Level Task-Sequence Cosine Similarity",
    )
    base_prestudy.plot_heatmap(
        input_matrix,
        labels,
        os.path.join(args.output_dir, "input_cosine_heatmap.png"),
        "Janus-Pro Input-Level Task-Sequence Cosine Similarity",
    )
    base_prestudy.plot_heatmap(
        output_matrix,
        labels,
        output_heatmap_path,
        "Janus-Pro Output-Level Task-Sequence Cosine Similarity",
    )
    base_prestudy.plot_heatmap(
        output_matrix,
        labels,
        os.path.join(args.output_dir, "output_cosine_heatmap.png"),
        "Janus-Pro Output-Level Task-Sequence Cosine Similarity",
    )

    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "config": {
                    "model_path": args.model_path,
                    "seed": args.seed,
                    "samples_per_dataset": args.samples_per_dataset,
                    "understanding_datasets": understanding_names,
                    "generation_datasets": generation_names,
                    "device": args.device,
                    "dtype": args.dtype,
                },
                "counts": {
                    "understanding_samples": len(understanding_samples),
                    "generation_samples": len(generation_samples),
                    "total_samples": len(all_samples),
                },
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
    with open(os.path.join(args.output_dir, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(
            {
                "config": {
                    "model_path": args.model_path,
                    "seed": args.seed,
                    "samples_per_dataset": args.samples_per_dataset,
                    "understanding_datasets": understanding_names,
                    "generation_datasets": generation_names,
                    "device": args.device,
                    "dtype": args.dtype,
                },
                "counts": {
                    "understanding_samples": len(understanding_samples),
                    "generation_samples": len(generation_samples),
                    "total_samples": len(all_samples),
                },
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Step 5 done in {format_seconds(time.perf_counter() - step_start_time)}")
    print(f"Total runtime = {format_seconds(time.perf_counter() - total_start_time)}")
    print("output_dir =", args.output_dir)


if __name__ == "__main__":
    main()
