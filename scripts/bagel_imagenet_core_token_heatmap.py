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

from data.data_utils import pil_img2rgb
from imagenet_core_token_heatmap_utils import (
    choose_class_entry,
    cosine_matrix_from_vectors,
    load_single_imagenet_sample,
    save_common_outputs,
    save_selected_sample_image,
    save_stage_outputs,
    select_distractor_entries,
)


DEFAULT_IMAGENET_ROOT = "/home/Datasets/imagenet-1k"
DEFAULT_MODEL_PATH = "/home/elvin/Projects/Bagel-test/models/BAGEL-7B-MoT"
DEFAULT_OUTPUT_DIR = os.path.join(REPO_ROOT, "outputs", "bagel_imagenet_core_token_heatmap")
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
    parser.add_argument("--class_index", type=int, default=None)
    parser.add_argument("--target_alias_count", type=int, default=5)
    parser.add_argument("--num_distractors", type=int, default=3)
    parser.add_argument("--semantic_controls", type=str, default="")
    parser.add_argument("--understanding_question", type=str, default=DEFAULT_QUESTION)
    parser.add_argument("--target_output_token", type=str, default="insect")
    parser.add_argument("--max_decode_steps", type=int, default=16)
    parser.add_argument("--mode", type=int, default=1, choices=[1, 2, 3])
    parser.add_argument("--stages", type=str, default="input,output")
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
def encode_image_input_vector(case_study, model, new_token_ids, vit_transform, sample):
    image = pil_img2rgb(sample["image"])
    _, _, _, vit_input_sequence = case_study.make_vit_stage_input(
        model=model,
        image=image,
        vit_transform=vit_transform,
        new_token_ids=new_token_ids,
    )
    input_vector = normalize_vector(
        case_study.masked_mean(
            vit_input_sequence.float(),
            torch.ones(vit_input_sequence.shape[0], dtype=torch.float32, device=vit_input_sequence.device),
        )
    )
    return input_vector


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


def normalize_token_text(token_text):
    return token_text.strip().lower()


def build_understanding_prompt(question):
    return f"Question: {question}\nAnswer:"


@torch.inference_mode()
def extract_understanding_output_vector_for_token(
    model,
    tokenizer,
    new_token_ids,
    vit_transform,
    sample,
    question,
    target_output_token,
    max_decode_steps,
    NaiveCache,
):
    device = next(model.parameters()).device
    image = pil_img2rgb(sample["image"])
    prompt = build_understanding_prompt(question)
    new_token_ids = move_new_token_ids_to_device(new_token_ids, device)
    target_token_norm = normalize_token_text(target_output_token)

    past_key_values = NaiveCache(model.config.llm_config.num_hidden_layers)
    newlens = [0]
    new_rope = [0]

    vit_input, newlens, new_rope = model.prepare_vit_images(
        curr_kvlens=newlens,
        curr_rope=new_rope,
        images=[image],
        transforms=vit_transform,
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

    decode_input = model.prepare_start_tokens(newlens, new_rope, new_token_ids)
    decode_input = move_generation_input_to_device(decode_input, device)
    packed_key_value_indexes = decode_input["packed_key_value_indexes"]
    key_values_lens = decode_input["key_values_lens"]
    curr_tokens = decode_input["packed_start_tokens"]
    packed_query_position_ids = decode_input["packed_query_position_ids"]

    generated_token_ids = []
    for step in range(int(max_decode_steps)):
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

        past_key_values = output.past_key_values
        pred_token_id = int(logits.argmax(dim=-1)[0].item())
        pred_token_text = token_to_text(tokenizer, pred_token_id)
        generated_token_ids.append(pred_token_id)

        if normalize_token_text(pred_token_text) == target_token_norm:
            return {
                "vector": normalize_vector(output.packed_query_sequence.float()[0]),
                "step": step,
                "pred_token_id": pred_token_id,
                "pred_token_text": pred_token_text,
                "generated_text": clean_generated_text(tokenizer, generated_token_ids),
                "prompt": prompt,
            }

        curr_tokens = torch.tensor([pred_token_id], device=curr_tokens.device, dtype=curr_tokens.dtype)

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

    raise ValueError(
        "Target output token not found in understanding decoding. "
        f"target={target_output_token!r}, generated_text={clean_generated_text(tokenizer, generated_token_ids)!r}"
    )


@torch.inference_mode()
def encode_alias_vectors(case_study, NaiveCache, model, tokenizer, new_token_ids, aliases):
    alias_vectors = []
    for alias in aliases:
        text_stage_input, _, _, text_input = case_study.make_text_stage_input(
            model=model,
            tokenizer=tokenizer,
            new_token_ids=new_token_ids,
            prompt=alias,
            curr_kvlens=[0],
            curr_rope=[0],
        )
        text_output = case_study.run_text_stage(
            model=model,
            generation_input=text_stage_input,
            packed_text_embedding=text_input,
            past_key_values=NaiveCache(model.config.llm_config.num_hidden_layers),
        )
        inner_input_states = text_input.float().detach().cpu()[1:-1]
        inner_output_states = text_output.packed_query_sequence.float().detach().cpu()[1:-1]
        input_vector = normalize_vector(inner_input_states.mean(dim=0))
        output_vector = normalize_vector(inner_output_states.mean(dim=0))
        alias_vectors.append(
            {
                "alias_text": alias,
                "input_vector": input_vector,
                "output_vector": output_vector,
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
    case_study, ImageTransform, NaiveCache = load_bagel_modules()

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

    print("\nStep 2: 加载 BAGEL")
    model, _, tokenizer, new_token_ids, _, _ = case_study.build_model(args.model_path, args.mode)
    vit_transform = ImageTransform(
        case_study.UNDERSTANDING_IMAGE_SIZE,
        case_study.UNDERSTANDING_IMAGE_SIZE,
        14,
        max_pixels=case_study.UNDERSTANDING_IMAGE_SIZE * case_study.UNDERSTANDING_IMAGE_SIZE,
    )
    print("hidden_size =", model.hidden_size)
    print("requested_stages =", requested_stages)
    print("说明 1: heatmap 只包含 1 张图和同一类别的多个别名短语。")
    print("说明 2: label 侧用整段别名短语的 pooled embedding，而不是逐 token 分裂。")
    print(
        "说明 3: image output 向量取自理解任务中预测目标 token 时，最后一层 transformer 的 hidden state。"
    )

    print("\nStep 3: 提取 image / alias embedding")
    autocast_enabled = torch.cuda.is_available()
    with torch.no_grad():
        with torch.autocast(device_type="cuda", enabled=autocast_enabled, dtype=torch.bfloat16):
            image_input_vector = encode_image_input_vector(
                case_study=case_study,
                model=model,
                new_token_ids=new_token_ids,
                vit_transform=vit_transform,
                sample=sample,
            )
            image_output_info = extract_understanding_output_vector_for_token(
                model=model,
                tokenizer=tokenizer,
                new_token_ids=new_token_ids,
                vit_transform=vit_transform,
                sample=sample,
                question=args.understanding_question,
                target_output_token=args.target_output_token,
                max_decode_steps=args.max_decode_steps,
                NaiveCache=NaiveCache,
            )
            image_output_vector = image_output_info["vector"]
            alias_vectors = encode_alias_vectors(
                case_study=case_study,
                NaiveCache=NaiveCache,
                model=model,
                tokenizer=tokenizer,
                new_token_ids=new_token_ids,
                aliases=related_aliases,
            )
            distractor_vectors = encode_alias_vectors(
                case_study=case_study,
                NaiveCache=NaiveCache,
                model=model,
                tokenizer=tokenizer,
                new_token_ids=new_token_ids,
                aliases=distractor_labels,
            )
            semantic_control_vectors = encode_alias_vectors(
                case_study=case_study,
                NaiveCache=NaiveCache,
                model=model,
                tokenizer=tokenizer,
                new_token_ids=new_token_ids,
                aliases=semantic_control_labels,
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
        stage_title = f"BAGEL ImageNet Alias Cosine Heatmap ({stage_name})"
        if stage_name == "output":
            stage_title = (
                "BAGEL ImageNet Alias Cosine Heatmap "
                f"(output token={image_output_info['pred_token_text'].strip() or image_output_info['pred_token_text']})"
            )
        save_stage_outputs(
            output_dir=args.output_dir,
            stage_name=stage_name,
            matrix=matrix,
            metadata=metadata,
            title=stage_title,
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
                "understanding_question": args.understanding_question,
                "target_output_token": args.target_output_token,
                "max_decode_steps": args.max_decode_steps,
                "mode": args.mode,
                "stages": requested_stages,
            },
            "sample": {
                "sample_index": sample["sample_index"],
                "source_parquet": sample["source_parquet"],
                "saved_image_path": sample_image_path,
            },
            "image_output_selection": {
                key: value for key, value in image_output_info.items() if key != "vector"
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
    print("selected_output_token =", image_output_info["pred_token_text"])
    print("selected_output_step =", image_output_info["step"])
    print("understanding_generated_text =", image_output_info["generated_text"])
    print("输出目录 =", args.output_dir)


if __name__ == "__main__":
    main()
