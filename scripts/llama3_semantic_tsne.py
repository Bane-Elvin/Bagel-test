import argparse
import inspect
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.manifold import TSNE
from transformers import AutoModelForCausalLM, AutoTokenizer


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


DEFAULT_MODEL_PATH = "/home/Models/Meta-Llama-3-8B"
DEFAULT_OUTPUT_DIR = os.path.join(REPO_ROOT, "outputs", "llama3_semantic_tsne")

DEFAULT_GROUPS = {
    "animal": [
        "cat",
        "dog",
        "horse",
        "rabbit",
        "lion",
        "tiger",
        "elephant",
        "monkey",
        "deer",
        "dolphin",
    ],
    "plant": [
        "rose",
        "sunflower",
        "tulip",
        "oak tree",
        "pine tree",
        "cactus",
        "bamboo",
        "fern",
        "moss",
        "maple tree",
    ],
    "furniture": [
        "chair",
        "table",
        "sofa",
        "bed",
        "desk",
        "cabinet",
        "bookshelf",
        "dresser",
        "stool",
        "bench",
    ],
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--stages", type=str, default="input,output")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--tsne_perplexity", type=float, default=8.0)
    parser.add_argument("--tsne_iterations", type=int, default=1500)
    parser.add_argument(
        "--template",
        type=str,
        default="{}",
        help="可选模板，例如 'a {}' 或 'a common {}'。默认直接使用词本身。",
    )
    return parser.parse_args()


def resolve_dtype(dtype_name, device):
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "bfloat16":
        return torch.bfloat16
    if dtype_name == "float32":
        return torch.float32
    if device.startswith("cuda"):
        return torch.bfloat16
    return torch.float32


def parse_stages(stages_text):
    requested = []
    for part in stages_text.split(","):
        part = part.strip()
        if not part:
            continue
        if part not in {"input", "output"}:
            raise ValueError(f"Unsupported stage: {part}")
        if part not in requested:
            requested.append(part)
    if not requested:
        raise ValueError("At least one stage must be requested.")
    return requested


def build_items(template):
    items = []
    for group_name, terms in DEFAULT_GROUPS.items():
        for term in terms:
            items.append(
                {
                    "group": group_name,
                    "term": term,
                    "text": template.format(term),
                }
            )
    return items


def masked_mean(hidden_states, attention_mask):
    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    return (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)


def l2_normalize(tensor):
    return torch.nn.functional.normalize(tensor, dim=-1)


def load_model_and_tokenizer(model_path, device, dtype):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model = model.to(device).eval()
    return tokenizer, model


@torch.inference_mode()
def encode_input_stage(items, tokenizer, model, device):
    vectors = []
    for item in items:
        tokenized = tokenizer(item["text"], return_tensors="pt", add_special_tokens=False)
        input_ids = tokenized["input_ids"].to(device)
        attention_mask = tokenized["attention_mask"].to(device)
        inputs_embeds = model.get_input_embeddings()(input_ids)
        pooled = masked_mean(inputs_embeds, attention_mask)
        vectors.append(l2_normalize(pooled)[0].float().cpu().numpy())
    return vectors


@torch.inference_mode()
def encode_output_stage(items, tokenizer, model, device, dtype):
    vectors = []
    for item in items:
        tokenized = tokenizer(item["text"], return_tensors="pt", add_special_tokens=False)
        input_ids = tokenized["input_ids"].to(device)
        attention_mask = tokenized["attention_mask"].to(device)
        inputs_embeds = model.get_input_embeddings()(input_ids).to(dtype)
        outputs = model.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            return_dict=True,
            use_cache=False,
        )
        pooled = masked_mean(outputs.last_hidden_state, attention_mask)
        vectors.append(l2_normalize(pooled)[0].float().cpu().numpy())
    return vectors


def build_tsne_frame(items, vectors, seed, perplexity, iterations):
    matrix = np.stack(vectors, axis=0)
    point_count = len(vectors)
    effective_perplexity = min(perplexity, max(1.0, point_count - 1.0))

    tsne_kwargs = {
        "n_components": 2,
        "perplexity": effective_perplexity,
        "random_state": seed,
        "init": "pca",
        "learning_rate": "auto",
    }
    tsne_signature = inspect.signature(TSNE.__init__)
    if "max_iter" in tsne_signature.parameters:
        tsne_kwargs["max_iter"] = iterations
    else:
        tsne_kwargs["n_iter"] = iterations

    coords = TSNE(**tsne_kwargs).fit_transform(matrix)
    frame = pd.DataFrame(items)
    frame["x"] = coords[:, 0]
    frame["y"] = coords[:, 1]
    return frame


def compute_summary(items, vectors):
    frame = pd.DataFrame(items)
    matrix = np.stack(vectors, axis=0)
    similarity = matrix @ matrix.T
    same_group = []
    diff_group = []

    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if frame.iloc[i]["group"] == frame.iloc[j]["group"]:
                same_group.append(float(similarity[i, j]))
            else:
                diff_group.append(float(similarity[i, j]))

    return {
        "num_terms": len(items),
        "groups": sorted(frame["group"].unique().tolist()),
        "mean_same_group_cosine": float(np.mean(same_group)),
        "mean_diff_group_cosine": float(np.mean(diff_group)),
        "same_minus_diff_gap": float(np.mean(same_group) - np.mean(diff_group)),
    }


def plot_tsne(frame, output_path, title):
    groups = sorted(frame["group"].unique())
    cmap = plt.get_cmap("tab10", len(groups))
    group_to_color = {group: cmap(idx) for idx, group in enumerate(groups)}
    group_to_marker = {"animal": "o", "plant": "s", "furniture": "^"}

    plt.figure(figsize=(14, 10))
    for group in groups:
        subset = frame[frame["group"] == group]
        plt.scatter(
            subset["x"],
            subset["y"],
            color=group_to_color[group],
            marker=group_to_marker.get(group, "o"),
            s=80,
            alpha=0.8,
            label=group,
        )
        for _, row in subset.iterrows():
            plt.annotate(
                row["term"],
                (row["x"], row["y"]),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=9,
            )

    plt.title(title)
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    plt.grid(alpha=0.2)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def save_outputs(output_dir, args, tsne_frames, summaries):
    os.makedirs(output_dir, exist_ok=True)
    for stage_name, frame in tsne_frames.items():
        frame.to_csv(os.path.join(output_dir, f"tsne_points_{stage_name}.csv"), index=False)
    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": {
                    "model_path": args.model_path,
                    "template": args.template,
                    "stages": args.stages,
                },
                "results": summaries,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )


def main():
    args = parse_args()
    requested_stages = parse_stages(args.stages)
    device = torch.device(args.device)
    dtype = resolve_dtype(args.dtype, args.device)
    items = build_items(args.template)

    print("Step 1: 加载模型")
    print("device =", device)
    print("dtype =", dtype)
    print("model_path =", args.model_path)
    tokenizer, model = load_model_and_tokenizer(args.model_path, device, dtype)

    print("\nStep 2: 构造语义词表")
    print("num_terms =", len(items))
    print("groups =", list(DEFAULT_GROUPS.keys()))
    print("template =", args.template)
    print("requested_stages =", requested_stages)

    print("\nStep 3: 提取表征")
    stage_vectors = {}
    if "input" in requested_stages:
        stage_vectors["input"] = encode_input_stage(items, tokenizer, model, device)
    if "output" in requested_stages:
        stage_vectors["output"] = encode_output_stage(items, tokenizer, model, device, dtype)

    print("\nStep 4: 计算 t-SNE 和统计")
    tsne_frames = {}
    summaries = {}
    for stage_name, vectors in stage_vectors.items():
        tsne_frames[stage_name] = build_tsne_frame(
            items=items,
            vectors=vectors,
            seed=args.seed,
            perplexity=args.tsne_perplexity,
            iterations=args.tsne_iterations,
        )
        summaries[stage_name] = compute_summary(items, vectors)

    print("\nStep 5: 保存结果")
    save_outputs(args.output_dir, args, tsne_frames, summaries)
    for stage_name, frame in tsne_frames.items():
        plot_tsne(
            frame,
            os.path.join(args.output_dir, f"tsne_plot_{stage_name}.png"),
            title=f"Llama-3-8B semantic terms ({stage_name} stage)",
        )

    print("\nFinal Summary")
    for stage_name in requested_stages:
        summary = summaries[stage_name]
        print(f"[{stage_name}] mean_same_group_cosine =", round(summary["mean_same_group_cosine"], 6))
        print(f"[{stage_name}] mean_diff_group_cosine =", round(summary["mean_diff_group_cosine"], 6))
        print(f"[{stage_name}] same_minus_diff_gap =", round(summary["same_minus_diff_gap"], 6))
    print("输出目录 =", args.output_dir)


if __name__ == "__main__":
    main()
