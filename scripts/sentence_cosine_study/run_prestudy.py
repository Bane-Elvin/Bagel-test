import argparse
import io
import json
import os
import random
import sys
import time
from collections import defaultdict
from functools import partial

import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
import torch
from PIL import Image

print = partial(print, flush=True)


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

SCRIPTS_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if SCRIPTS_ROOT not in sys.path:
    sys.path.insert(0, SCRIPTS_ROOT)

import bagel_cifar10_case_study as case_study

from data.data_utils import pil_img2rgb
from modeling.bagel.qwen2_navit import NaiveCache


DEFAULT_OUTPUT_DIR = os.path.join(REPO_ROOT, "outputs", "sentence_cosine_prestudy")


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
    parser.add_argument("--model_path", type=str, default=case_study.DEFAULT_MODEL_PATH)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", type=int, default=1, choices=[1, 2, 3])
    parser.add_argument("--samples_per_dataset", type=int, default=2)
    parser.add_argument("--max_text_chars", type=int, default=600)
    parser.add_argument("--max_candidates_per_source", type=int, default=5000)
    parser.add_argument(
        "--understanding_datasets",
        type=str,
        default="GQA,VQAv2,TextVQA",
        help="逗号分隔，可选 GQA,VQAv2,TextVQA,VizWiz",
    )
    parser.add_argument(
        "--generation_datasets",
        type=str,
        default="DOCCI,BLIP3o-short",
        help="逗号分隔，可选 DOCCI,BLIP3o-short,BLIP3o-long,CC3M",
    )
    return parser.parse_args()


def parse_dataset_names(text):
    return [item.strip() for item in text.split(",") if item.strip()]


def reservoir_sample(iterable, k, rng):
    sample = []
    for idx, item in enumerate(iterable):
        if idx < k:
            sample.append(item)
            continue
        j = rng.randint(0, idx)
        if j < k:
            sample[j] = item
    return sample


def reservoir_sample_limited(iterable, k, rng, max_candidates=None):
    if max_candidates is None:
        return reservoir_sample(iterable, k, rng)
    sample = []
    for idx, item in enumerate(iterable):
        if idx >= max_candidates:
            break
        if idx < k:
            sample.append(item)
            continue
        j = rng.randint(0, idx)
        if j < k:
            sample[j] = item
    return sample


def truncate_text(text, max_text_chars):
    text = " ".join(str(text).strip().split())
    if len(text) <= max_text_chars:
        return text
    return text[:max_text_chars].rstrip() + "..."


def load_image_from_struct(image_struct):
    if image_struct.get("bytes") is not None:
        return Image.open(io.BytesIO(image_struct["bytes"])).convert("RGB")
    return Image.open(image_struct["path"]).convert("RGB")


def iter_arrow_rows(path):
    with pa.memory_map(path, "r") as source:
        try:
            reader = ipc.RecordBatchStreamReader(source)
        except pa.ArrowInvalid:
            reader = ipc.RecordBatchFileReader(source)
        for batch_idx in range(reader.num_record_batches if hasattr(reader, "num_record_batches") else 10**12):
            try:
                batch = reader.get_batch(batch_idx) if hasattr(reader, "get_batch") else reader.read_next_batch()
            except (StopIteration, pa.ArrowInvalid):
                break
            for row in batch.to_pylist():
                yield row


def iter_parquet_rows(paths, columns=None):
    for path in paths:
        parquet_file = pq.ParquetFile(path)
        for batch in parquet_file.iter_batches(columns=columns, batch_size=512):
            for row in batch.to_pylist():
                yield row


def sample_gqa(samples_per_dataset, max_text_chars, rng, max_candidates_per_source):
    print("  [GQA] 开始采样 understanding 样本")
    inst_dir = "/home/Datasets/GQA/train_all_instructions"
    image_dir = "/home/Datasets/GQA/train_all_images"

    inst_files = sorted(
        os.path.join(inst_dir, name)
        for name in os.listdir(inst_dir)
        if name.endswith(".parquet")
    )
    inst_rows = reservoir_sample_limited(
        (
            {
                "question_id": row["id"],
                "image_id": row["imageId"],
                "text": truncate_text(row["question"], max_text_chars),
            }
            for row in iter_parquet_rows(inst_files, columns=["id", "imageId", "question"])
            if row.get("question")
        ),
        samples_per_dataset,
        rng,
        max_candidates=max_candidates_per_source,
    )

    needed_image_ids = {row["image_id"] for row in inst_rows}
    image_files = sorted(
        os.path.join(image_dir, name)
        for name in os.listdir(image_dir)
        if name.endswith(".parquet")
    )

    image_shard_by_id = {}
    for path in image_files:
        for row in iter_parquet_rows([path], columns=["id"]):
            image_id = row["id"]
            if image_id in needed_image_ids:
                image_shard_by_id[image_id] = path
        if len(image_shard_by_id) == len(needed_image_ids):
            break

    image_by_id = {}
    shards_to_scan = sorted(set(image_shard_by_id.values()))
    for path in shards_to_scan:
        for row in iter_parquet_rows([path], columns=["id", "image"]):
            if row["id"] in needed_image_ids:
                image_by_id[row["id"]] = load_image_from_struct(row["image"])

    samples = []
    for idx, row in enumerate(inst_rows):
        image = image_by_id.get(row["image_id"])
        if image is None:
            continue
        samples.append(
            {
                "dataset": "GQA",
                "task": "understanding",
                "sample_id": f"GQA-u{idx:03d}",
                "text": row["text"],
                "image": image,
                "source": "GQA/train_all_instructions",
            }
        )
    print(f"  [GQA] 采样完成: {len(samples)}")
    return samples


def sample_vqav2(samples_per_dataset, max_text_chars, rng, max_candidates_per_source):
    print("  [VQAv2] 开始采样 understanding 样本")
    arrow_path = "/home/Datasets/VQAv2/HuggingFaceM4___vq_av2/default/1.0.0/e4d008385143be7a6bd81e99483e671d5096942bcb987542217121a5ac2cb420/vq_av2-train.arrow"
    rows = reservoir_sample_limited(
        (
            {
                "question_id": row["question_id"],
                "text": truncate_text(row["question"], max_text_chars),
                "image": load_image_from_struct(row["image"]),
            }
            for row in iter_arrow_rows(arrow_path)
            if row.get("question")
        ),
        samples_per_dataset,
        rng,
        max_candidates=max_candidates_per_source,
    )
    samples = [
        {
            "dataset": "VQAv2",
            "task": "understanding",
            "sample_id": f"VQAv2-u{idx:03d}",
            "text": row["text"],
            "image": row["image"],
            "source": "VQAv2/vq_av2-train.arrow",
        }
        for idx, row in enumerate(rows)
    ]
    print(f"  [VQAv2] 采样完成: {len(samples)}")
    return samples


def sample_textvqa(samples_per_dataset, max_text_chars, rng, max_candidates_per_source):
    print("  [TextVQA] 开始采样 understanding 样本")
    data_dir = "/home/Datasets/textvqa/data"
    files = sorted(
        os.path.join(data_dir, name)
        for name in os.listdir(data_dir)
        if name.startswith("train-") and name.endswith(".parquet")
    )
    rows = reservoir_sample_limited(
        (
            {
                "question_id": row["question_id"],
                "text": truncate_text(row["question"], max_text_chars),
                "image": load_image_from_struct(row["image"]),
            }
            for row in iter_parquet_rows(files, columns=["question_id", "question", "image"])
            if row.get("question")
        ),
        samples_per_dataset,
        rng,
        max_candidates=max_candidates_per_source,
    )
    samples = [
        {
            "dataset": "TextVQA",
            "task": "understanding",
            "sample_id": f"TextVQA-u{idx:03d}",
            "text": row["text"],
            "image": row["image"],
            "source": "textvqa/train parquet",
        }
        for idx, row in enumerate(rows)
    ]
    print(f"  [TextVQA] 采样完成: {len(samples)}")
    return samples


def sample_vizwiz(samples_per_dataset, max_text_chars, rng, max_candidates_per_source):
    print("  [VizWiz] 开始采样 understanding 样本")
    data_dir = "/home/Datasets/VizWiz-VQA/data"
    files = sorted(
        os.path.join(data_dir, name)
        for name in os.listdir(data_dir)
        if name.startswith("val-") and name.endswith(".parquet")
    )
    rows = reservoir_sample_limited(
        (
            {
                "text": truncate_text(row["question"], max_text_chars),
                "image": load_image_from_struct(row["image"]),
            }
            for row in iter_parquet_rows(files, columns=["question", "image"])
            if row.get("question")
        ),
        samples_per_dataset,
        rng,
        max_candidates=max_candidates_per_source,
    )
    samples = [
        {
            "dataset": "VizWiz",
            "task": "understanding",
            "sample_id": f"VizWiz-u{idx:03d}",
            "text": row["text"],
            "image": row["image"],
            "source": "VizWiz/val parquet",
        }
        for idx, row in enumerate(rows)
    ]
    print(f"  [VizWiz] 采样完成: {len(samples)}")
    return samples


def sample_docci(samples_per_dataset, max_text_chars, rng, max_candidates_per_source):
    print("  [DOCCI] 开始采样 generation 样本")
    path = "/home/Datasets/docci/docci_descriptions.jsonlines"
    rows = reservoir_sample_limited(
        (
            {
                "example_id": obj["example_id"],
                "text": truncate_text(obj["description"], max_text_chars),
            }
            for obj in (json.loads(line) for line in open(path, "r", encoding="utf-8"))
            if obj.get("description")
        ),
        samples_per_dataset,
        rng,
        max_candidates=max_candidates_per_source,
    )
    samples = [
        {
            "dataset": "DOCCI",
            "task": "generation",
            "sample_id": f"DOCCI-g{idx:03d}",
            "text": row["text"],
            "source": "docci/docci_descriptions.jsonlines",
        }
        for idx, row in enumerate(rows)
    ]
    print(f"  [DOCCI] 采样完成: {len(samples)}")
    return samples


def sample_blip3o_short(samples_per_dataset, max_text_chars, rng, max_candidates_per_source):
    print("  [BLIP3o-short] 开始采样 generation 样本")
    path = "/home/Datasets/BLIP3o-60k/geneval_train.txt"
    with open(path, "r", encoding="utf-8") as handle:
        rows = reservoir_sample_limited(
            (
                {
                    "text": truncate_text(line.strip(), max_text_chars),
                }
                for line in handle
                if line.strip()
            ),
            samples_per_dataset,
            rng,
            max_candidates=max_candidates_per_source,
        )
    samples = [
        {
            "dataset": "BLIP3o-short",
            "task": "generation",
            "sample_id": f"BLIP3oS-g{idx:03d}",
            "text": row["text"],
            "source": "BLIP3o-60k/geneval_train.txt",
        }
        for idx, row in enumerate(rows)
    ]
    print(f"  [BLIP3o-short] 采样完成: {len(samples)}")
    return samples


def sample_blip3o_long(samples_per_dataset, max_text_chars, rng, max_candidates_per_source):
    print("  [BLIP3o-long] 开始采样 generation 样本")
    path = "/home/Datasets/BLIP3o-60k/dalle3.txt"
    with open(path, "r", encoding="utf-8") as handle:
        rows = reservoir_sample_limited(
            (
                {
                    "text": truncate_text(line.strip(), max_text_chars),
                }
                for line in handle
                if line.strip()
            ),
            samples_per_dataset,
            rng,
            max_candidates=max_candidates_per_source,
        )
    samples = [
        {
            "dataset": "BLIP3o-long",
            "task": "generation",
            "sample_id": f"BLIP3oL-g{idx:03d}",
            "text": row["text"],
            "source": "BLIP3o-60k/dalle3.txt",
        }
        for idx, row in enumerate(rows)
    ]
    print(f"  [BLIP3o-long] 采样完成: {len(samples)}")
    return samples


def sample_cc3m(samples_per_dataset, max_text_chars, rng, max_candidates_per_source):
    print("  [CC3M] 开始采样 generation 样本")
    path = "/home/Datasets/CC3M/cc3m.json"
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    rows = reservoir_sample_limited(
        (
            {
                "text": truncate_text(row["caption"], max_text_chars),
            }
            for row in data
            if row.get("caption")
        ),
        samples_per_dataset,
        rng,
        max_candidates=max_candidates_per_source,
    )
    samples = [
        {
            "dataset": "CC3M",
            "task": "generation",
            "sample_id": f"CC3M-g{idx:03d}",
            "text": row["text"],
            "source": "CC3M/cc3m.json",
        }
        for idx, row in enumerate(rows)
    ]
    print(f"  [CC3M] 采样完成: {len(samples)}")
    return samples


def load_understanding_samples(dataset_names, samples_per_dataset, max_text_chars, rng, max_candidates_per_source):
    samples = []
    for name in dataset_names:
        if name == "GQA":
            samples.extend(sample_gqa(samples_per_dataset, max_text_chars, rng, max_candidates_per_source))
        elif name == "VQAv2":
            samples.extend(sample_vqav2(samples_per_dataset, max_text_chars, rng, max_candidates_per_source))
        elif name == "TextVQA":
            samples.extend(sample_textvqa(samples_per_dataset, max_text_chars, rng, max_candidates_per_source))
        elif name == "VizWiz":
            samples.extend(sample_vizwiz(samples_per_dataset, max_text_chars, rng, max_candidates_per_source))
        else:
            raise ValueError(f"Unsupported understanding dataset: {name}")
    return samples


def load_generation_samples(dataset_names, samples_per_dataset, max_text_chars, rng, max_candidates_per_source):
    samples = []
    for name in dataset_names:
        if name == "DOCCI":
            samples.extend(sample_docci(samples_per_dataset, max_text_chars, rng, max_candidates_per_source))
        elif name == "BLIP3o-short":
            samples.extend(sample_blip3o_short(samples_per_dataset, max_text_chars, rng, max_candidates_per_source))
        elif name == "BLIP3o-long":
            samples.extend(sample_blip3o_long(samples_per_dataset, max_text_chars, rng, max_candidates_per_source))
        elif name == "CC3M":
            samples.extend(sample_cc3m(samples_per_dataset, max_text_chars, rng, max_candidates_per_source))
        else:
            raise ValueError(f"Unsupported generation dataset: {name}")
    return samples


def masked_mean(hidden_states, attention_mask):
    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    return (hidden_states * mask).sum(dim=0) / mask.sum(dim=0).clamp(min=1.0)


def cosine_matrix_from_representations(representations):
    matrix = torch.stack(representations, dim=0).float()
    matrix = torch.nn.functional.normalize(matrix, dim=-1)
    return (matrix @ matrix.T).cpu().numpy()


def build_understanding_representations(model, tokenizer, new_token_ids, vit_transform, sample):
    image = pil_img2rgb(sample["image"])
    prompt = "Question: " + sample["text"] + "\nAnswer:"

    vit_stage_input, vit_newlens, vit_newrope, vit_input_sequence = case_study.make_vit_stage_input(
        model, image, vit_transform, new_token_ids
    )
    vit_output = case_study.run_vit_stage(model, vit_stage_input, vit_input_sequence)

    text_stage_input, _, _, text_input = case_study.make_text_stage_input(
        model,
        tokenizer,
        new_token_ids,
        prompt,
        curr_kvlens=vit_newlens,
        curr_rope=vit_newrope,
    )
    text_output = case_study.run_text_stage(
        model,
        text_stage_input,
        text_input,
        vit_output.past_key_values,
    )

    input_sequence = torch.cat([vit_input_sequence.float(), text_input.float()], dim=0)
    output_sequence = torch.cat(
        [vit_output.packed_query_sequence.float(), text_output.packed_query_sequence.float()],
        dim=0,
    )
    input_rep = masked_mean(
        input_sequence,
        torch.ones(input_sequence.shape[0], dtype=torch.float32, device=input_sequence.device),
    )
    output_rep = masked_mean(
        output_sequence,
        torch.ones(output_sequence.shape[0], dtype=torch.float32, device=output_sequence.device),
    )
    return input_rep.detach().cpu(), output_rep.detach().cpu()


def build_generation_representations(model, tokenizer, new_token_ids, sample):
    prompt = sample["text"]

    text_stage_input, text_newlens, text_newrope, text_input = case_study.make_text_stage_input(
        model,
        tokenizer,
        new_token_ids,
        prompt,
        curr_kvlens=[0],
        curr_rope=[0],
    )
    text_output = case_study.run_text_stage(
        model,
        text_stage_input,
        text_input,
        NaiveCache(model.config.llm_config.num_hidden_layers),
    )

    image_stage_input, image_input = case_study.make_generation_image_stage_input(
        model,
        image_size=(case_study.GENERATION_IMAGE_SIZE, case_study.GENERATION_IMAGE_SIZE),
        curr_kvlens=text_newlens,
        curr_rope=text_newrope,
        new_token_ids=new_token_ids,
    )
    image_output = case_study.run_generation_image_stage(
        model,
        image_stage_input,
        image_input,
        text_output.past_key_values,
    )

    input_sequence = torch.cat([text_input.float(), image_input.float()], dim=0)
    output_sequence = torch.cat(
        [text_output.packed_query_sequence.float(), image_output.packed_query_sequence.float()],
        dim=0,
    )
    input_rep = masked_mean(
        input_sequence,
        torch.ones(input_sequence.shape[0], dtype=torch.float32, device=input_sequence.device),
    )
    output_rep = masked_mean(
        output_sequence,
        torch.ones(output_sequence.shape[0], dtype=torch.float32, device=output_sequence.device),
    )
    return input_rep.detach().cpu(), output_rep.detach().cpu()


def plot_heatmap(matrix, labels, output_path, title):
    fig_size = max(10, len(labels) * 0.25)
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "cosine_red_white_blue",
        [
            (0.0, "#b91c1c"),
            (0.25, "#fecaca"),
            (0.5, "#ffffff"),
            (0.75, "#bfdbfe"),
            (1.0, "#1d4ed8"),
        ],
    )
    norm = mcolors.TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
    plt.figure(figsize=(fig_size, fig_size))
    plt.imshow(matrix, cmap=cmap, norm=norm, aspect="auto")
    plt.colorbar(label="Cosine Similarity")
    ticks = np.arange(len(labels))
    plt.xticks(ticks, labels, rotation=90, fontsize=6)
    plt.yticks(ticks, labels, fontsize=6)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def tagged_output_path(output_dir, filename, samples_per_dataset):
    stem, ext = os.path.splitext(filename)
    return os.path.join(output_dir, f"{stem}_spd{int(samples_per_dataset)}{ext}")


def build_block_summary(matrix, metadata):
    rows = []
    n = len(metadata)
    for i in range(n):
        for j in range(i + 1, n):
            rows.append(
                {
                    "dataset_a": metadata[i]["dataset"],
                    "dataset_b": metadata[j]["dataset"],
                    "task_a": metadata[i]["task"],
                    "task_b": metadata[j]["task"],
                    "group": (
                        "UU"
                        if metadata[i]["task"] == "understanding" and metadata[j]["task"] == "understanding"
                        else "GG"
                        if metadata[i]["task"] == "generation" and metadata[j]["task"] == "generation"
                        else "UG"
                    ),
                    "cosine": float(matrix[i, j]),
                }
            )
    frame = pd.DataFrame(rows)
    summaries = []
    for key, group in frame.groupby(["dataset_a", "dataset_b", "task_a", "task_b", "group"], dropna=False):
        values = group["cosine"].to_numpy()
        summaries.append(
            {
                "dataset_a": key[0],
                "dataset_b": key[1],
                "task_a": key[2],
                "task_b": key[3],
                "group": key[4],
                "count": len(values),
                "mean_cosine": float(np.mean(values)),
                "std_cosine": float(np.std(values)),
                "median_cosine": float(np.median(values)),
                "p25_cosine": float(np.quantile(values, 0.25)),
                "p75_cosine": float(np.quantile(values, 0.75)),
                "near_orth_ratio": float(np.mean((values >= -0.05) & (values <= 0.05))),
            }
        )
    return pd.DataFrame(summaries), frame


def main():
    total_start_time = time.perf_counter()
    args = parse_args()
    rng = random.Random(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    understanding_names = parse_dataset_names(args.understanding_datasets)
    generation_names = parse_dataset_names(args.generation_datasets)

    step_start_time = time.perf_counter()
    print("Step 1: Loading samples")
    understanding_samples = load_understanding_samples(
        understanding_names,
        args.samples_per_dataset,
        args.max_text_chars,
        rng,
        args.max_candidates_per_source,
    )
    generation_samples = load_generation_samples(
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
    print("\nStep 2: Loading BAGEL")
    model, _, tokenizer, new_token_ids, _, _ = case_study.build_model(args.model_path, args.mode)
    vit_transform = case_study.ImageTransform(
        case_study.UNDERSTANDING_IMAGE_SIZE,
        case_study.UNDERSTANDING_IMAGE_SIZE,
        14,
        max_pixels=case_study.UNDERSTANDING_IMAGE_SIZE * case_study.UNDERSTANDING_IMAGE_SIZE,
    )
    print(f"Step 2 done in {format_seconds(time.perf_counter() - step_start_time)}")

    metadata = []
    input_reps = []
    output_reps = []

    autocast_device_type = "cuda" if torch.cuda.is_available() else "cpu"
    step_start_time = time.perf_counter()
    print("\nStep 3: Extracting input/output representations")
    with torch.no_grad():
        with torch.autocast(device_type=autocast_device_type, enabled=torch.cuda.is_available(), dtype=torch.bfloat16):
            for sample_idx, sample in enumerate(all_samples, start=1):
                sample_start_time = time.perf_counter()
                print(f"[{sample_idx}/{len(all_samples)}] start {sample['sample_id']} ({sample['task']})")
                if sample["task"] == "understanding":
                    input_rep, output_rep = build_understanding_representations(
                        model=model,
                        tokenizer=tokenizer,
                        new_token_ids=new_token_ids,
                        vit_transform=vit_transform,
                        sample=sample,
                    )
                else:
                    input_rep, output_rep = build_generation_representations(
                        model=model,
                        tokenizer=tokenizer,
                        new_token_ids=new_token_ids,
                        sample=sample,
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
    input_matrix = cosine_matrix_from_representations(input_reps)
    output_matrix = cosine_matrix_from_representations(output_reps)
    labels = [item["sample_id"] for item in metadata]

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Step 4 done in {format_seconds(time.perf_counter() - step_start_time)}")

    step_start_time = time.perf_counter()
    print("\nStep 5: Saving outputs")
    input_frame = pd.DataFrame(input_matrix, index=labels, columns=labels)
    output_frame = pd.DataFrame(output_matrix, index=labels, columns=labels)
    input_matrix_path = tagged_output_path(args.output_dir, "input_cosine_matrix.csv", args.samples_per_dataset)
    output_matrix_path = tagged_output_path(args.output_dir, "output_cosine_matrix.csv", args.samples_per_dataset)
    metadata_path = tagged_output_path(args.output_dir, "sample_metadata.csv", args.samples_per_dataset)
    block_summary_path = tagged_output_path(args.output_dir, "block_summary.csv", args.samples_per_dataset)
    input_pairs_path = tagged_output_path(args.output_dir, "input_pairwise_values.csv", args.samples_per_dataset)
    output_pairs_path = tagged_output_path(args.output_dir, "output_pairwise_values.csv", args.samples_per_dataset)
    input_heatmap_path = tagged_output_path(args.output_dir, "input_cosine_heatmap.png", args.samples_per_dataset)
    output_heatmap_path = tagged_output_path(args.output_dir, "output_cosine_heatmap.png", args.samples_per_dataset)
    summary_path = tagged_output_path(args.output_dir, "summary.json", args.samples_per_dataset)

    input_frame.to_csv(input_matrix_path)
    input_frame.to_csv(os.path.join(args.output_dir, "input_cosine_matrix.csv"))
    output_frame.to_csv(output_matrix_path)
    output_frame.to_csv(os.path.join(args.output_dir, "output_cosine_matrix.csv"))
    pd.DataFrame(metadata).to_csv(metadata_path, index=False)
    pd.DataFrame(metadata).to_csv(os.path.join(args.output_dir, "sample_metadata.csv"), index=False)

    input_summary, input_pairs = build_block_summary(input_matrix, metadata)
    output_summary, output_pairs = build_block_summary(output_matrix, metadata)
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

    plot_heatmap(
        input_matrix,
        labels,
        input_heatmap_path,
        "BAGEL Input-Level Task-Sequence Cosine Similarity",
    )
    plot_heatmap(
        input_matrix,
        labels,
        os.path.join(args.output_dir, "input_cosine_heatmap.png"),
        "BAGEL Input-Level Task-Sequence Cosine Similarity",
    )
    plot_heatmap(
        output_matrix,
        labels,
        output_heatmap_path,
        "BAGEL Output-Level Task-Sequence Cosine Similarity",
    )
    plot_heatmap(
        output_matrix,
        labels,
        os.path.join(args.output_dir, "output_cosine_heatmap.png"),
        "BAGEL Output-Level Task-Sequence Cosine Similarity",
    )

    summary = {
        "config": {
            "model_path": args.model_path,
            "seed": args.seed,
            "mode": args.mode,
            "samples_per_dataset": args.samples_per_dataset,
            "understanding_datasets": understanding_names,
            "generation_datasets": generation_names,
        },
        "counts": {
            "understanding_samples": len(understanding_samples),
            "generation_samples": len(generation_samples),
            "total_samples": len(all_samples),
        },
    }
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    with open(os.path.join(args.output_dir, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print(f"Step 5 done in {format_seconds(time.perf_counter() - step_start_time)}")
    print(f"Total runtime = {format_seconds(time.perf_counter() - total_start_time)}")
    print("输出目录 =", args.output_dir)


if __name__ == "__main__":
    main()
