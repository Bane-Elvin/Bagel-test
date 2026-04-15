import io
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

PREFERRED_CLASS_INDEX_BY_ALIAS_COUNT = {
    5: 829,
    8: 319,
}


def load_imagenet_class_entries(imagenet_root):
    imagenet_module_path = os.path.join(imagenet_root, "classes.py")
    spec = __import__("importlib.util").util.spec_from_file_location("imagenet_classes_local", imagenet_module_path)
    imagenet_classes_module = __import__("importlib.util").util.module_from_spec(spec)
    spec.loader.exec_module(imagenet_classes_module)

    entries = []
    for class_index, raw_name in enumerate(imagenet_classes_module.IMAGENET2012_CLASSES.values()):
        aliases = [item.strip() for item in raw_name.split(",") if item.strip()]
        entries.append(
            {
                "class_index": class_index,
                "raw_name": raw_name,
                "aliases": aliases,
                "alias_count": len(aliases),
                "primary_name": aliases[0],
            }
        )
    return entries


def choose_class_entry(imagenet_root, class_index=None, target_alias_count=9):
    entries = load_imagenet_class_entries(imagenet_root)
    if class_index is not None:
        return entries[int(class_index)]

    preferred_class_index = PREFERRED_CLASS_INDEX_BY_ALIAS_COUNT.get(int(target_alias_count))
    if preferred_class_index is not None:
        preferred_entry = entries[int(preferred_class_index)]
        if preferred_entry["alias_count"] == int(target_alias_count):
            return preferred_entry

    ranked = sorted(
        entries,
        key=lambda item: (
            abs(item["alias_count"] - int(target_alias_count)),
            0 if item["alias_count"] <= int(target_alias_count) else 1,
            -item["alias_count"],
            item["class_index"],
        ),
    )
    return ranked[0]


def normalize_words(text):
    return {piece for piece in text.lower().replace("-", " ").replace("/", " ").split() if piece}


def select_distractor_entries(imagenet_root, target_entry, num_distractors):
    if int(num_distractors) <= 0:
        return []

    entries = load_imagenet_class_entries(imagenet_root)
    target_words = set()
    for alias in target_entry["aliases"]:
        target_words.update(normalize_words(alias))

    preferred_indices = [954, 411, 130, 779, 414, 604, 836, 887, 526, 701]
    chosen = []
    chosen_indices = set()

    def consider(entry):
        if len(chosen) >= int(num_distractors):
            return
        if entry["class_index"] == target_entry["class_index"] or entry["class_index"] in chosen_indices:
            return
        if normalize_words(entry["primary_name"]) & target_words:
            return
        if entry["alias_count"] != 1:
            return
        chosen.append(entry)
        chosen_indices.add(entry["class_index"])

    for class_index in preferred_indices:
        if 0 <= class_index < len(entries):
            consider(entries[class_index])

    for entry in entries:
        consider(entry)
        if len(chosen) >= int(num_distractors):
            break
    return chosen


def load_single_imagenet_sample(imagenet_root, split, class_index):
    parquet_files = sorted(Path(imagenet_root, "data").glob(f"{split}-*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found for split={split} under {os.path.join(imagenet_root, 'data')}")

    global_index = 0
    for parquet_path in parquet_files:
        table = pq.read_table(str(parquet_path), columns=["image", "label"])
        for row in table.to_pylist():
            label = int(row["label"])
            if label != int(class_index):
                global_index += 1
                continue

            image_bytes = row["image"]["bytes"]
            if image_bytes is None:
                global_index += 1
                continue

            return {
                "sample_index": global_index,
                "label": label,
                "image": Image.open(io.BytesIO(image_bytes)).convert("RGB"),
                "source_parquet": str(parquet_path),
            }
    raise ValueError(f"No valid ImageNet sample found for class_index={class_index} in split={split}.")


def slugify(text):
    return text.replace(" ", "_").replace("/", "_")


def save_selected_sample_image(output_dir, class_entry, sample):
    os.makedirs(output_dir, exist_ok=True)
    filename = f"selected_sample_{class_entry['class_index']}_{slugify(class_entry['primary_name'])}.png"
    path = os.path.join(output_dir, filename)
    sample["image"].save(path)
    return path


def cosine_matrix_from_vectors(vectors):
    matrix = np.stack(vectors, axis=0)
    return matrix @ matrix.T


def create_red_white_blue_cmap():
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
    return cmap, norm


def plot_heatmap(matrix, labels, output_path, title):
    fig_size = max(6, len(labels) * 0.9)
    cmap, norm = create_red_white_blue_cmap()
    plt.figure(figsize=(fig_size, fig_size))
    plt.imshow(matrix, cmap=cmap, norm=norm, aspect="equal")
    plt.colorbar(label="Cosine Similarity")
    ticks = np.arange(len(labels))
    plt.xticks(ticks, labels, rotation=45, ha="right", fontsize=9)
    plt.yticks(ticks, labels, fontsize=9)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def build_pairwise_summary(matrix, metadata):
    rows = []
    for i in range(len(metadata)):
        for j in range(i + 1, len(metadata)):
            item_a = metadata[i]
            item_b = metadata[j]
            kind_a, kind_b = sorted([item_a["kind"], item_b["kind"]])
            group_a, group_b = sorted([item_a.get("group", item_a["kind"]), item_b.get("group", item_b["kind"])])
            rows.append(
                {
                    "kind_a": kind_a,
                    "kind_b": kind_b,
                    "group_a": group_a,
                    "group_b": group_b,
                    "same_alias": item_a["alias_text"] == item_b["alias_text"],
                    "cosine": float(matrix[i, j]),
                }
            )

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame, frame

    summary_rows = []
    for key, group in frame.groupby(["kind_a", "kind_b", "group_a", "group_b", "same_alias"], dropna=False):
        values = group["cosine"].to_numpy()
        summary_rows.append(
            {
                "kind_a": key[0],
                "kind_b": key[1],
                "group_a": key[2],
                "group_b": key[3],
                "same_alias": bool(key[4]),
                "count": int(values.size),
                "mean": float(values.mean()),
                "std": float(values.std(ddof=0)),
                "median": float(np.median(values)),
                "q25": float(np.quantile(values, 0.25)),
                "q75": float(np.quantile(values, 0.75)),
            }
        )
    return pd.DataFrame(summary_rows), frame


def save_stage_outputs(output_dir, stage_name, matrix, metadata, title, artifact_tag="alias"):
    os.makedirs(output_dir, exist_ok=True)
    labels = [item["label"] for item in metadata]
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(
        os.path.join(output_dir, f"{stage_name}_{artifact_tag}_cosine_matrix.csv")
    )
    plot_heatmap(
        matrix=matrix,
        labels=labels,
        output_path=os.path.join(output_dir, f"{stage_name}_{artifact_tag}_cosine_heatmap.png"),
        title=title,
    )
    summary_frame, pairwise_frame = build_pairwise_summary(matrix, metadata)
    summary_frame.to_csv(os.path.join(output_dir, f"{stage_name}_{artifact_tag}_pairwise_summary.csv"), index=False)
    pairwise_frame.to_csv(os.path.join(output_dir, f"{stage_name}_{artifact_tag}_pairwise_values.csv"), index=False)


def save_common_outputs(output_dir, args_dict, metadata):
    os.makedirs(output_dir, exist_ok=True)
    pd.DataFrame(metadata).to_csv(os.path.join(output_dir, "item_metadata.csv"), index=False)
    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(args_dict, handle, ensure_ascii=False, indent=2)
