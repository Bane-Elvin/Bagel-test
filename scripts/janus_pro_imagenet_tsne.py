import argparse
import io
import json
import os
import random
import subprocess
import sys
import types
import inspect
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from PIL import Image
from sklearn.manifold import TSNE
from transformers import AutoModelForCausalLM


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


DEFAULT_IMAGENET_ROOT = "/home/Datasets/imagenet-1k"
DEFAULT_MODEL_PATH = "/home/Models/Janus-Pro-1B"
DEFAULT_OUTPUT_DIR = os.path.join(REPO_ROOT, "outputs", "janus_pro_imagenet_tsne")
OFFICIAL_JANUS_REPO = "https://github.com/deepseek-ai/Janus"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--imagenet_root", type=str, default=DEFAULT_IMAGENET_ROOT)
    parser.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num_classes", type=int, default=20)
    parser.add_argument("--samples_per_class", type=int, default=1)
    parser.add_argument("--split", type=str, default="validation", choices=["validation", "train", "test"])
    parser.add_argument(
        "--label_template",
        type=str,
        default="{}",
        help="默认使用纯类别词作为 core_text；如需模板化文本可手动传入。",
    )
    parser.add_argument(
        "--text_embedding_mode",
        type=str,
        default="input",
        choices=["input", "last_hidden"],
        help="默认使用输入到主干网络前的文本 embedding；last_hidden 仅作对照实验。",
    )
    parser.add_argument(
        "--stages",
        type=str,
        default="input,output",
        help="逗号分隔，可选 input,output；默认同时导出输入侧和最后一层表征。",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--tsne_perplexity", type=float, default=10.0)
    parser.add_argument("--tsne_iterations", type=int, default=1500)
    parser.add_argument("--janus_source_dir", type=str, default=os.path.join(REPO_ROOT, ".cache", "janus_official"))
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


def install_attrdict_shim():
    if "attrdict" in sys.modules:
        return

    module = types.ModuleType("attrdict")

    class AttrDict(dict):
        def __getattr__(self, key):
            try:
                return self[key]
            except KeyError as exc:
                raise AttributeError(key) from exc

        def __setattr__(self, key, value):
            self[key] = value

    module.AttrDict = AttrDict
    sys.modules["attrdict"] = module


def ensure_janus_importable(janus_source_dir):
    try:
        import janus  # noqa: F401
        return
    except ImportError:
        pass

    install_attrdict_shim()
    janus_source_dir = os.path.abspath(janus_source_dir)
    if not os.path.exists(janus_source_dir):
        os.makedirs(os.path.dirname(janus_source_dir), exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", OFFICIAL_JANUS_REPO, janus_source_dir],
            check=True,
        )

    if janus_source_dir not in sys.path:
        sys.path.insert(0, janus_source_dir)

    import janus  # noqa: F401


def load_imagenet_classes(imagenet_root):
    imagenet_module_path = os.path.join(imagenet_root, "classes.py")
    spec = __import__("importlib.util").util.spec_from_file_location("imagenet_classes_local", imagenet_module_path)
    imagenet_classes_module = __import__("importlib.util").util.module_from_spec(spec)
    spec.loader.exec_module(imagenet_classes_module)
    return list(imagenet_classes_module.IMAGENET2012_CLASSES.values())


def load_imagenet_case_study(imagenet_root, split, num_classes, samples_per_class, seed):
    class_names = load_imagenet_classes(imagenet_root)
    parquet_pattern = os.path.join(imagenet_root, "data", f"{split}-*.parquet")
    parquet_files = sorted(Path(imagenet_root, "data").glob(f"{split}-*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found for split={split} under {os.path.join(imagenet_root, 'data')}")

    rng = random.Random(seed)
    label_buckets = {}
    global_index = 0

    for parquet_path in parquet_files:
        table = pq.read_table(str(parquet_path), columns=["image", "label"])
        for row in table.to_pylist():
            label = int(row["label"])
            if label < 0:
                global_index += 1
                continue

            image_bytes = row["image"]["bytes"]
            if image_bytes is None:
                global_index += 1
                continue

            bucket = label_buckets.setdefault(label, [])
            if len(bucket) >= samples_per_class:
                global_index += 1
                continue

            class_name = class_names[label].split(",")[0].strip()
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            bucket.append(
                {
                    "sample_index": global_index,
                    "label": label,
                    "class_name": class_name,
                    "image": image,
                    "source_parquet": str(parquet_path),
                }
            )
            global_index += 1

        if len(label_buckets) >= num_classes and all(len(v) >= samples_per_class for v in label_buckets.values()):
            break

    available_labels = list(label_buckets.keys())
    if len(available_labels) < num_classes:
        print(f"警告: 仅收集到 {len(available_labels)} 个类别，少于请求的 {num_classes} 个。")
        chosen_labels = sorted(available_labels)
    else:
        rng.shuffle(available_labels)
        chosen_labels = sorted(available_labels[:num_classes])

    samples = []
    for label in chosen_labels:
        samples.extend(label_buckets[label][:samples_per_class])

    if not samples:
        raise ValueError("No valid ImageNet samples were collected.")
    return samples


def masked_mean(hidden_states, attention_mask):
    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    return (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)


def l2_normalize(tensor):
    return torch.nn.functional.normalize(tensor, dim=-1)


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


def load_janus_model(model_path, janus_source_dir, device, dtype):
    ensure_janus_importable(janus_source_dir)
    from janus.models import VLChatProcessor  # type: ignore

    processor = VLChatProcessor.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        torch_dtype=dtype,
    )
    model = model.to(device).eval()
    return processor, model


@torch.inference_mode()
def encode_label_embeddings(model, tokenizer, class_names, label_template, mode, device):
    embeddings = {}
    for class_name in class_names:
        prompt = label_template.format(class_name)
        tokenized = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = tokenized["input_ids"].to(device)
        attention_mask = tokenized["attention_mask"].to(device)

        if mode == "input":
            hidden_states = model.language_model.get_input_embeddings()(input_ids)
        else:
            outputs = model.language_model.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
            )
            hidden_states = outputs.last_hidden_state

        pooled = masked_mean(hidden_states, attention_mask)
        embeddings[class_name] = l2_normalize(pooled)[0].float().cpu().numpy()
    return embeddings


@torch.inference_mode()
def encode_image_embeddings(model, processor, samples, device, dtype):
    image_vectors = []
    for sample in samples:
        pixel_values = processor.image_processor([sample["image"]], return_tensors="pt").pixel_values
        pixel_values = pixel_values.to(device=device, dtype=dtype)
        patch_embeddings = model.aligner(model.vision_model(pixel_values))
        pooled = patch_embeddings.mean(dim=1)
        image_vectors.append(l2_normalize(pooled)[0].float().cpu().numpy())
    return image_vectors


@torch.inference_mode()
def encode_label_output_embeddings(model, tokenizer, class_names, label_template, device, dtype):
    embeddings = {}
    for class_name in class_names:
        prompt = label_template.format(class_name)
        tokenized = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = tokenized["input_ids"].to(device)
        attention_mask = tokenized["attention_mask"].to(device)
        inputs_embeds = model.language_model.get_input_embeddings()(input_ids).to(dtype)
        outputs = model.language_model.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            return_dict=True,
            use_cache=False,
        )
        pooled = masked_mean(outputs.last_hidden_state, attention_mask)
        embeddings[class_name] = l2_normalize(pooled)[0].float().cpu().numpy()
    return embeddings


@torch.inference_mode()
def encode_image_output_embeddings(model, processor, samples, device, dtype):
    image_vectors = []
    for sample in samples:
        pixel_values = processor.image_processor([sample["image"]], return_tensors="pt").pixel_values
        pixel_values = pixel_values.to(device=device, dtype=dtype)
        image_inputs = model.aligner(model.vision_model(pixel_values))
        attention_mask = torch.ones(
            image_inputs.shape[:2],
            dtype=torch.long,
            device=device,
        )
        outputs = model.language_model.model(
            inputs_embeds=image_inputs,
            attention_mask=attention_mask,
            return_dict=True,
            use_cache=False,
        )
        pooled = masked_mean(outputs.last_hidden_state, attention_mask)
        image_vectors.append(l2_normalize(pooled)[0].float().cpu().numpy())
    return image_vectors


def build_tsne_frame(samples, image_vectors, label_vectors, seed, perplexity, iterations):
    rows = []
    all_vectors = []

    for sample, vector in zip(samples, image_vectors):
        rows.append(
            {
                "kind": "image",
                "class_name": sample["class_name"],
                "label": sample["label"],
                "sample_index": sample["sample_index"],
                "source_parquet": sample["source_parquet"],
            }
        )
        all_vectors.append(vector)

    for class_name, vector in label_vectors.items():
        rows.append(
            {
                "kind": "label_text",
                "class_name": class_name,
                "label": -1,
                "sample_index": -1,
                "source_parquet": "",
            }
        )
        all_vectors.append(vector)

    matrix = np.stack(all_vectors, axis=0)
    point_count = len(all_vectors)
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

    tsne = TSNE(**tsne_kwargs)
    coords = tsne.fit_transform(matrix)
    frame = pd.DataFrame(rows)
    frame["x"] = coords[:, 0]
    frame["y"] = coords[:, 1]
    return frame


def compute_similarity_summary(samples, image_vectors, label_vectors):
    class_names = sorted(label_vectors)
    text_matrix = np.stack([label_vectors[class_name] for class_name in class_names], axis=0)
    class_name_to_index = {class_name: idx for idx, class_name in enumerate(class_names)}

    same_scores = []
    different_scores = []
    top1_correct = 0
    per_image = []

    for sample, image_vector in zip(samples, image_vectors):
        scores = text_matrix @ image_vector
        true_index = class_name_to_index[sample["class_name"]]
        pred_index = int(np.argmax(scores))
        pred_class_name = class_names[pred_index]
        true_score = float(scores[true_index])
        negative_scores = [float(score) for idx, score in enumerate(scores) if idx != true_index]

        same_scores.append(true_score)
        different_scores.extend(negative_scores)
        top1_correct += int(pred_class_name == sample["class_name"])
        per_image.append(
            {
                "sample_index": sample["sample_index"],
                "label": sample["label"],
                "class_name": sample["class_name"],
                "predicted_class_name": pred_class_name,
                "true_label_score": true_score,
                "best_score": float(scores[pred_index]),
            }
        )

    return {
        "num_images": len(samples),
        "num_classes": len(class_names),
        "image_to_label_top1_accuracy": top1_correct / max(1, len(samples)),
        "mean_same_label_cosine": float(np.mean(same_scores)),
        "mean_different_label_cosine": float(np.mean(different_scores)),
        "same_minus_different_gap": float(np.mean(same_scores) - np.mean(different_scores)),
        "all_same_label_cosines": [float(x) for x in same_scores],
        "per_image": per_image,
    }


def plot_tsne(tsne_frame, output_path):
    class_names = sorted(tsne_frame["class_name"].unique())
    cmap = plt.get_cmap("tab20", len(class_names))
    class_to_color = {class_name: cmap(idx) for idx, class_name in enumerate(class_names)}

    plt.figure(figsize=(14, 10))
    for class_name in class_names:
        subset = tsne_frame[tsne_frame["class_name"] == class_name]
        image_subset = subset[subset["kind"] == "image"]
        text_subset = subset[subset["kind"] == "label_text"]

        if not image_subset.empty:
            plt.scatter(
                image_subset["x"],
                image_subset["y"],
                color=class_to_color[class_name],
                marker="o",
                alpha=0.7,
                s=50,
            )
        if not text_subset.empty:
            plt.scatter(
                text_subset["x"],
                text_subset["y"],
                color=class_to_color[class_name],
                marker="X",
                s=220,
                edgecolors="black",
                linewidths=0.8,
            )
            row = text_subset.iloc[0]
            plt.annotate(
                class_name,
                (row["x"], row["y"]),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=9,
            )

    plt.title("Janus-Pro-1B on ImageNet-1K: image embeddings vs label embeddings (t-SNE)")
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def save_outputs(output_dir, args, tsne_frames, summaries):
    os.makedirs(output_dir, exist_ok=True)
    for stage_name, tsne_frame in tsne_frames.items():
        tsne_frame.to_csv(os.path.join(output_dir, f"tsne_points_{stage_name}.csv"), index=False)
    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": {
                    "imagenet_root": args.imagenet_root,
                    "model_path": args.model_path,
                    "split": args.split,
                    "num_classes": args.num_classes,
                    "samples_per_class": args.samples_per_class,
                    "label_template": args.label_template,
                    "text_embedding_mode": args.text_embedding_mode,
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

    print("Step 1: 选择设备")
    device = torch.device(args.device)
    dtype = resolve_dtype(args.dtype, args.device)
    print("device =", device)
    print("dtype =", dtype)

    print("\nStep 2: 加载 ImageNet-1K case study 数据")
    print("imagenet_root =", args.imagenet_root)
    print("split =", args.split)
    samples = load_imagenet_case_study(
        imagenet_root=args.imagenet_root,
        split=args.split,
        num_classes=args.num_classes,
        samples_per_class=args.samples_per_class,
        seed=args.seed,
    )
    class_names = sorted({sample["class_name"] for sample in samples})
    print("num_samples =", len(samples))
    print("num_classes =", len(class_names))
    print("class_names =", class_names)

    print("\nStep 3: 加载 Janus-Pro-1B")
    processor, model = load_janus_model(
        model_path=args.model_path,
        janus_source_dir=args.janus_source_dir,
        device=device,
        dtype=dtype,
    )
    print("hidden_size =", model.language_model.config.hidden_size)
    print("说明 1: input 阶段使用 core_image input，对比 core_text input。")
    print("说明 2: output 阶段把同样的 core_image/core_text token 序列分别送入同一个语言主干，再取最后一层 pooled 表征。")
    print(f"说明 3: 当前 core_text 模板 = `{args.label_template}`")
    print("说明 4: t-SNE 用来看局部聚类趋势，是否更接近仍以高维余弦相似度统计为准。")
    print("requested_stages =", requested_stages)

    print("\nStep 4: 提取 embedding")
    with torch.no_grad():
        stage_vectors = {}
        if "input" in requested_stages:
            label_vectors = encode_label_embeddings(
                model=model,
                tokenizer=processor.tokenizer,
                class_names=class_names,
                label_template=args.label_template,
                mode="input",
                device=device,
            )
            image_vectors = encode_image_embeddings(
                model=model,
                processor=processor,
                samples=samples,
                device=device,
                dtype=dtype,
            )
            stage_vectors["input"] = (image_vectors, label_vectors)

        if "output" in requested_stages:
            label_vectors = encode_label_output_embeddings(
                model=model,
                tokenizer=processor.tokenizer,
                class_names=class_names,
                label_template=args.label_template,
                device=device,
                dtype=dtype,
            )
            image_vectors = encode_image_output_embeddings(
                model=model,
                processor=processor,
                samples=samples,
                device=device,
                dtype=dtype,
            )
            stage_vectors["output"] = (image_vectors, label_vectors)

    print("\nStep 5: 计算 t-SNE 和相似度统计")
    tsne_frames = {}
    summaries = {}
    for stage_name, (image_vectors, label_vectors) in stage_vectors.items():
        tsne_frames[stage_name] = build_tsne_frame(
            samples=samples,
            image_vectors=image_vectors,
            label_vectors=label_vectors,
            seed=args.seed,
            perplexity=args.tsne_perplexity,
            iterations=args.tsne_iterations,
        )
        summaries[stage_name] = compute_similarity_summary(
            samples=samples,
            image_vectors=image_vectors,
            label_vectors=label_vectors,
        )

    print("\nStep 6: 保存结果")
    save_outputs(args.output_dir, args, tsne_frames, summaries)
    for stage_name, tsne_frame in tsne_frames.items():
        plot_tsne(tsne_frame, os.path.join(args.output_dir, f"tsne_plot_{stage_name}.png"))

    print("\nFinal Summary")
    for stage_name in requested_stages:
        summary = summaries[stage_name]
        print(f"[{stage_name}] image_to_label_top1_accuracy =", round(summary["image_to_label_top1_accuracy"], 6))
        print(f"[{stage_name}] mean_same_label_cosine =", round(summary["mean_same_label_cosine"], 6))
        print(f"[{stage_name}] mean_different_label_cosine =", round(summary["mean_different_label_cosine"], 6))
        print(f"[{stage_name}] same_minus_different_gap =", round(summary["same_minus_different_gap"], 6))
    print("输出目录 =", args.output_dir)


if __name__ == "__main__":
    main()
