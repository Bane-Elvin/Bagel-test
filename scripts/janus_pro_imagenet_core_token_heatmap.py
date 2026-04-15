import argparse
import os
import sys

import torch


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

SCRIPTS_ROOT = os.path.abspath(os.path.dirname(__file__))
if SCRIPTS_ROOT not in sys.path:
    sys.path.insert(0, SCRIPTS_ROOT)

from imagenet_core_token_heatmap_utils import (
    choose_class_entry,
    cosine_matrix_from_vectors,
    load_single_imagenet_sample,
    save_common_outputs,
    save_selected_sample_image,
    save_stage_outputs,
    select_distractor_entries,
)
from janus_pro_imagenet_tsne import load_janus_model, masked_mean, resolve_dtype


DEFAULT_IMAGENET_ROOT = "/home/Datasets/imagenet-1k"
DEFAULT_MODEL_PATH = "/home/Models/Janus-Pro-1B"
DEFAULT_OUTPUT_DIR = os.path.join(REPO_ROOT, "outputs", "janus_pro_imagenet_core_token_heatmap")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--imagenet_root", type=str, default=DEFAULT_IMAGENET_ROOT)
    parser.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--split", type=str, default="validation", choices=["validation", "train", "test"])
    parser.add_argument("--class_index", type=int, default=None)
    parser.add_argument("--target_alias_count", type=int, default=5)
    parser.add_argument("--num_distractors", type=int, default=3)
    parser.add_argument("--semantic_controls", type=str, default="")
    parser.add_argument("--stages", type=str, default="input,output")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--janus_source_dir", type=str, default=os.path.join(REPO_ROOT, ".cache", "janus_official"))
    return parser.parse_args()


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


def parse_label_list(labels_text):
    labels = []
    for part in labels_text.split(","):
        label = part.strip()
        if not label:
            continue
        if label not in labels:
            labels.append(label)
    return labels


def normalize_vector(tensor):
    return torch.nn.functional.normalize(tensor, dim=0).float().cpu().numpy()


@torch.inference_mode()
def encode_image_vectors(model, processor, sample, device, dtype):
    pixel_values = processor.image_processor([sample["image"]], return_tensors="pt").pixel_values
    pixel_values = pixel_values.to(device=device, dtype=dtype)
    image_inputs = model.aligner(model.vision_model(pixel_values))
    input_vector = normalize_vector(image_inputs.mean(dim=1)[0])

    attention_mask = torch.ones(image_inputs.shape[:2], dtype=torch.long, device=device)
    outputs = model.language_model.model(
        inputs_embeds=image_inputs,
        attention_mask=attention_mask,
        return_dict=True,
        use_cache=False,
    )
    output_vector = normalize_vector(masked_mean(outputs.last_hidden_state, attention_mask)[0])
    return input_vector, output_vector


@torch.inference_mode()
def encode_alias_vectors(model, tokenizer, aliases, device, dtype):
    alias_vectors = []
    for alias in aliases:
        tokenized = tokenizer(alias, return_tensors="pt", add_special_tokens=False)
        input_ids = tokenized["input_ids"].to(device)
        attention_mask = tokenized["attention_mask"].to(device)
        input_states = model.language_model.get_input_embeddings()(input_ids).to(dtype)
        output_states = model.language_model.model(
            inputs_embeds=input_states,
            attention_mask=attention_mask,
            return_dict=True,
            use_cache=False,
        ).last_hidden_state
        alias_vectors.append(
            {
                "alias_text": alias,
                "input_vector": normalize_vector(masked_mean(input_states, attention_mask)[0]),
                "output_vector": normalize_vector(masked_mean(output_states, attention_mask)[0]),
            }
        )
    return alias_vectors


def make_stage_metadata(
    sample,
    related_aliases,
    distractor_labels,
    semantic_control_labels,
    image_vector,
    alias_vectors,
    distractor_vectors,
    semantic_control_vectors,
    vector_key,
):
    metadata = [
        {
            "kind": "image",
            "label": f"image:{sample['sample_index']}",
            "alias_text": "",
            "group": "image",
            "sample_index": int(sample["sample_index"]),
            "source_parquet": sample["source_parquet"],
        }
    ]
    vectors = [image_vector]
    for alias, alias_entry in zip(related_aliases, alias_vectors):
        metadata.append(
            {
                "kind": "label_text",
                "label": alias,
                "alias_text": alias,
                "group": "related_alias",
                "sample_index": -1,
                "source_parquet": "",
            }
        )
        vectors.append(alias_entry[vector_key])
    for label_text, alias_entry in zip(distractor_labels, distractor_vectors):
        metadata.append(
            {
                "kind": "label_text",
                "label": label_text,
                "alias_text": label_text,
                "group": "distractor_label",
                "sample_index": -1,
                "source_parquet": "",
            }
        )
        vectors.append(alias_entry[vector_key])
    for label_text, alias_entry in zip(semantic_control_labels, semantic_control_vectors):
        metadata.append(
            {
                "kind": "label_text",
                "label": label_text,
                "alias_text": label_text,
                "group": "semantic_control",
                "sample_index": -1,
                "source_parquet": "",
            }
        )
        vectors.append(alias_entry[vector_key])
    return metadata, vectors


def main():
    args = parse_args()
    requested_stages = parse_stages(args.stages)

    print("Step 1: 选择类别与样本")
    class_entry = choose_class_entry(
        imagenet_root=args.imagenet_root,
        class_index=args.class_index,
        target_alias_count=args.target_alias_count,
    )
    sample = load_single_imagenet_sample(
        imagenet_root=args.imagenet_root,
        split=args.split,
        class_index=class_entry["class_index"],
    )
    sample_image_path = save_selected_sample_image(args.output_dir, class_entry, sample)
    related_aliases = class_entry["aliases"]
    distractor_entries = select_distractor_entries(args.imagenet_root, class_entry, args.num_distractors)
    distractor_labels = [entry["primary_name"] for entry in distractor_entries]
    semantic_control_labels = parse_label_list(args.semantic_controls)
    print("class_index =", class_entry["class_index"])
    print("primary_name =", class_entry["primary_name"])
    print("alias_count =", class_entry["alias_count"])
    print("related_aliases =", related_aliases)
    print("distractor_labels =", distractor_labels)
    print("semantic_control_labels =", semantic_control_labels)
    print("sample_index =", sample["sample_index"])
    print("saved_sample_image =", sample_image_path)

    print("\nStep 2: 加载 Janus-Pro")
    device = torch.device(args.device)
    dtype = resolve_dtype(args.dtype, args.device)
    processor, model = load_janus_model(
        model_path=args.model_path,
        janus_source_dir=args.janus_source_dir,
        device=device,
        dtype=dtype,
    )
    print("device =", device)
    print("dtype =", dtype)
    print("hidden_size =", model.language_model.config.hidden_size)
    print("requested_stages =", requested_stages)

    print("\nStep 3: 提取 image / alias embedding")
    with torch.no_grad():
        image_input_vector, image_output_vector = encode_image_vectors(
            model=model,
            processor=processor,
            sample=sample,
            device=device,
            dtype=dtype,
        )
        alias_vectors = encode_alias_vectors(
            model=model,
            tokenizer=processor.tokenizer,
            aliases=related_aliases,
            device=device,
            dtype=dtype,
        )
        distractor_vectors = encode_alias_vectors(
            model=model,
            tokenizer=processor.tokenizer,
            aliases=distractor_labels,
            device=device,
            dtype=dtype,
        )
        semantic_control_vectors = encode_alias_vectors(
            model=model,
            tokenizer=processor.tokenizer,
            aliases=semantic_control_labels,
            device=device,
            dtype=dtype,
        )

    print("\nStep 4: 保存 heatmap")
    stage_counts = {}
    metadata_for_disk = None
    artifact_tag = "related_context" if distractor_labels or semantic_control_labels else "alias_only"
    for stage_name, image_vector, vector_key in [
        ("input", image_input_vector, "input_vector"),
        ("output", image_output_vector, "output_vector"),
    ]:
        if stage_name not in requested_stages:
            continue
        metadata, vectors = make_stage_metadata(
            sample=sample,
            related_aliases=related_aliases,
            distractor_labels=distractor_labels,
            semantic_control_labels=semantic_control_labels,
            image_vector=image_vector,
            alias_vectors=alias_vectors,
            distractor_vectors=distractor_vectors,
            semantic_control_vectors=semantic_control_vectors,
            vector_key=vector_key,
        )
        if metadata_for_disk is None:
            metadata_for_disk = metadata
        matrix = cosine_matrix_from_vectors(vectors)
        stage_counts[stage_name] = {
            "num_items": len(metadata),
            "num_related_aliases": len(related_aliases),
            "num_distractors": len(distractor_labels),
            "num_semantic_controls": len(semantic_control_labels),
        }
        save_stage_outputs(
            output_dir=args.output_dir,
            stage_name=stage_name,
            matrix=matrix,
            metadata=metadata,
            title=f"Janus-Pro ImageNet Alias Cosine Heatmap ({stage_name})",
            artifact_tag=artifact_tag,
        )

    save_common_outputs(
        output_dir=args.output_dir,
        args_dict={
            "config": {
                "imagenet_root": args.imagenet_root,
                "model_path": args.model_path,
                "split": args.split,
                "class_index": class_entry["class_index"],
                "primary_name": class_entry["primary_name"],
                "related_aliases": related_aliases,
                "distractor_labels": distractor_labels,
                "semantic_control_labels": semantic_control_labels,
                "target_alias_count": args.target_alias_count,
                "num_distractors": args.num_distractors,
                "stages": requested_stages,
                "device": args.device,
                "dtype": args.dtype,
            },
            "sample": {
                "sample_index": sample["sample_index"],
                "source_parquet": sample["source_parquet"],
                "saved_image_path": sample_image_path,
            },
            "counts": stage_counts,
        },
        metadata=metadata_for_disk or [],
    )

    print("\nFinal Summary")
    for stage_name in requested_stages:
        counts = stage_counts[stage_name]
        print(
            f"[{stage_name}] num_items = {counts['num_items']} "
            f"(1 image + {counts['num_related_aliases']} related aliases + "
            f"{counts['num_distractors']} distractors + {counts['num_semantic_controls']} semantic controls)"
        )
    print("输出目录 =", args.output_dir)


if __name__ == "__main__":
    main()
