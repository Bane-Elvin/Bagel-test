import argparse
import glob
import io
import os
import pickle
import sys

import torch
from accelerate import infer_auto_device_map, init_empty_weights, load_checkpoint_and_dispatch
from accelerate.utils import BnbQuantizationConfig, load_and_quantize_model
from PIL import Image
import pyarrow.parquet as pq


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from data.data_utils import add_special_tokens, pil_img2rgb
from data.transforms import ImageTransform
from modeling.autoencoder import load_ae
from modeling.bagel import (
    Bagel,
    BagelConfig,
    Qwen2Config,
    Qwen2ForCausalLM,
    SiglipVisionConfig,
    SiglipVisionModel,
)
from modeling.bagel.qwen2_navit import NaiveCache
from modeling.qwen2 import Qwen2Tokenizer


DEFAULT_MODEL_PATH = "/home/elvin/Projects/Bagel-test/models/BAGEL-7B-MoT"
DEFAULT_CIFAR10_ROOT = "/home/Datasets/CIFAR-10/cifar-10-batches-py"
DEFAULT_IMAGENET_ROOT = "/home/Datasets/imagenet-1k"
UNDERSTANDING_IMAGE_SIZE = 224
GENERATION_IMAGE_SIZE = 512


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "imagenet"])
    parser.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--cifar10_root", type=str, default=DEFAULT_CIFAR10_ROOT)
    parser.add_argument("--imagenet_root", type=str, default=DEFAULT_IMAGENET_ROOT)
    parser.add_argument("--num_samples", type=int, default=5)
    parser.add_argument("--mode", type=int, default=1, choices=[1, 2, 3])
    return parser.parse_args()


def load_case_study(cifar10_root, num_samples):
    with open(os.path.join(cifar10_root, "batches.meta"), "rb") as f:
        meta = pickle.load(f, encoding="bytes")
    class_names = [name.decode("utf-8") for name in meta[b"label_names"]]

    with open(os.path.join(cifar10_root, "test_batch"), "rb") as f:
        batch = pickle.load(f, encoding="bytes")
    images = batch[b"data"]
    labels = batch[b"labels"]

    seen_labels = set()
    samples = []
    for index, (flat_image, label) in enumerate(zip(images, labels)):
        if label in seen_labels:
            continue
        seen_labels.add(label)

        image_array = flat_image.reshape(3, 32, 32).transpose(1, 2, 0)
        image = Image.fromarray(image_array)
        class_name = class_names[label]

        samples.append(
            {
                "sample_index": index,
                "label": label,
                "class_name": class_name,
                "image": image,
                "understanding_question": "What object category is shown in this image?",
                "generation_prompt_text": "Generate an image of a " + class_name + ".",
            }
        )
        if len(samples) == num_samples:
            break

    return samples


def load_imagenet_case_study(imagenet_root, num_samples):
    imagenet_module_path = os.path.join(imagenet_root, "classes.py")
    spec = __import__("importlib.util").util.spec_from_file_location("imagenet_classes_local", imagenet_module_path)
    imagenet_classes_module = __import__("importlib.util").util.module_from_spec(spec)
    spec.loader.exec_module(imagenet_classes_module)

    class_names = list(imagenet_classes_module.IMAGENET2012_CLASSES.values())
    validation_files = sorted(glob.glob(os.path.join(imagenet_root, "data", "validation-*.parquet")))
    if not validation_files:
        raise FileNotFoundError(f"No validation parquet files found under {os.path.join(imagenet_root, 'data')}")

    seen_labels = set()
    samples = []
    global_index = 0

    for parquet_path in validation_files:
        table = pq.read_table(parquet_path, columns=["image", "label"])
        for row in table.to_pylist():
            label = int(row["label"])
            if label in seen_labels:
                global_index += 1
                continue

            image_bytes = row["image"]["bytes"]
            if image_bytes is None:
                global_index += 1
                continue

            class_name = class_names[label]
            class_name = class_name.split(",")[0].strip()
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

            seen_labels.add(label)
            samples.append(
                {
                    "sample_index": global_index,
                    "label": label,
                    "class_name": class_name,
                    "image": image,
                    "understanding_question": "What object category is shown in this image?",
                    "generation_prompt_text": "Generate an image of a " + class_name + ".",
                }
            )
            if len(samples) == num_samples:
                return samples

            global_index += 1

    return samples


def masked_mean(hidden_states, attention_mask):
    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    return (hidden_states * mask).sum(dim=0) / mask.sum(dim=0).clamp(min=1.0)


def cosine_similarity(vector_a, vector_b):
    return torch.nn.functional.cosine_similarity(vector_a, vector_b, dim=0).item()


def build_model(model_path, mode):
    if torch.cuda.device_count() == 0:
        raise RuntimeError("This script currently expects at least one CUDA device, matching BAGEL's inference path.")

    llm_config = Qwen2Config.from_json_file(os.path.join(model_path, "llm_config.json"))
    llm_config.qk_norm = True
    llm_config.tie_word_embeddings = False
    llm_config.layer_module = "Qwen2MoTDecoderLayer"

    vit_config = SiglipVisionConfig.from_json_file(os.path.join(model_path, "vit_config.json"))
    vit_config.rope = False
    vit_config.num_hidden_layers -= 1

    vae_model, vae_config = load_ae(local_path=os.path.join(model_path, "ae.safetensors"))

    config = BagelConfig(
        visual_gen=True,
        visual_und=True,
        llm_config=llm_config,
        vit_config=vit_config,
        vae_config=vae_config,
        vit_max_num_patch_per_side=70,
        connector_act="gelu_pytorch_tanh",
        latent_patch_size=2,
        max_latent_size=64,
    )

    with init_empty_weights():
        language_model = Qwen2ForCausalLM(llm_config)
        vit_model = SiglipVisionModel(vit_config)
        model = Bagel(language_model, vit_model, config)
        model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config, meta=True)

    tokenizer = Qwen2Tokenizer.from_pretrained(model_path)
    tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)

    device_map = infer_auto_device_map(
        model,
        max_memory={i: "80GiB" for i in range(torch.cuda.device_count())},
        no_split_module_classes=["Bagel", "Qwen2MoTDecoderLayer"],
    )

    same_device_modules = [
        "language_model.model.embed_tokens",
        "time_embedder",
        "latent_pos_embed",
        "vae2llm",
        "llm2vae",
        "connector",
        "vit_pos_embed",
    ]

    if torch.cuda.device_count() == 1:
        first_device = device_map.get(same_device_modules[0], "cuda:0")
        for key in same_device_modules:
            device_map[key] = first_device
    else:
        first_device = device_map.get(same_device_modules[0])
        for key in same_device_modules:
            if key in device_map:
                device_map[key] = first_device

    if mode == 1:
        model = load_checkpoint_and_dispatch(
            model,
            checkpoint=os.path.join(model_path, "ema.safetensors"),
            device_map=device_map,
            offload_buffers=True,
            offload_folder="offload",
            dtype=torch.bfloat16,
            force_hooks=True,
        ).eval()
    elif mode == 2:
        bnb_quantization_config = BnbQuantizationConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=False,
            bnb_4bit_quant_type="nf4",
        )
        model = load_and_quantize_model(
            model,
            weights_location=os.path.join(model_path, "ema.safetensors"),
            bnb_quantization_config=bnb_quantization_config,
            device_map=device_map,
            offload_folder="offload",
        ).eval()
    else:
        bnb_quantization_config = BnbQuantizationConfig(load_in_8bit=True, torch_dtype=torch.float32)
        model = load_and_quantize_model(
            model,
            weights_location=os.path.join(model_path, "ema.safetensors"),
            bnb_quantization_config=bnb_quantization_config,
            device_map=device_map,
            offload_folder="offload",
        ).eval()

    vae_transform = ImageTransform(1024, 512, 16)
    vit_transform = ImageTransform(980, 224, 14)

    return model, vae_model, tokenizer, new_token_ids, vae_transform, vit_transform


def build_understanding_prompt(sample):
    return "Question: " + sample["understanding_question"] + "\nAnswer:"


def build_generation_prompt(sample):
    return sample["generation_prompt_text"]


def build_core_text_prompt(sample):
    return sample["class_name"]

def make_vit_stage_input(model, image, vit_transform, new_token_ids):
    generation_input, newlens, newrope = model.prepare_vit_images(
        curr_kvlens=[0],
        curr_rope=[0],
        images=[image],
        transforms=vit_transform,
        new_token_ids=new_token_ids,
    )

    packed_text_embedding = model.language_model.model.embed_tokens(generation_input["packed_text_ids"])
    sequence_length = int(generation_input["packed_seqlens"].sum().item())
    packed_sequence = packed_text_embedding.new_zeros((sequence_length, model.hidden_size))
    packed_sequence[generation_input["packed_text_indexes"]] = packed_text_embedding

    vit_token_seqlens = generation_input["vit_token_seqlens"]
    cu_seqlens = torch.nn.functional.pad(torch.cumsum(vit_token_seqlens, dim=0), (1, 0)).to(torch.int32)
    max_seqlen = int(vit_token_seqlens.max().item())
    packed_vit_token_embed = model.vit_model(
        packed_pixel_values=generation_input["packed_vit_tokens"],
        packed_flattened_position_ids=generation_input["packed_vit_position_ids"],
        cu_seqlens=cu_seqlens,
        max_seqlen=max_seqlen,
    )
    packed_vit_token_embed = model.connector(packed_vit_token_embed)
    packed_vit_token_embed = packed_vit_token_embed + model.vit_pos_embed(generation_input["packed_vit_position_ids"])
    if packed_vit_token_embed.dtype != packed_sequence.dtype:
        packed_vit_token_embed = packed_vit_token_embed.to(packed_sequence.dtype)
    packed_sequence[generation_input["packed_vit_token_indexes"]] = packed_vit_token_embed

    return generation_input, newlens, newrope, packed_sequence


def run_vit_stage(model, generation_input, packed_sequence):
    extra_inputs = {}
    if model.use_moe:
        extra_inputs["mode"] = "und"

    output = model.language_model.forward_inference(
        packed_query_sequence=packed_sequence,
        query_lens=generation_input["packed_seqlens"],
        packed_query_position_ids=generation_input["packed_position_ids"],
        packed_query_indexes=generation_input["packed_indexes"],
        past_key_values=NaiveCache(model.config.llm_config.num_hidden_layers),
        packed_key_value_indexes=generation_input["packed_key_value_indexes"],
        key_values_lens=generation_input["key_values_lens"],
        update_past_key_values=True,
        is_causal=False,
        **extra_inputs,
    )
    return output


def make_text_stage_input(model, tokenizer, new_token_ids, prompt, curr_kvlens, curr_rope):
    generation_input, newlens, newrope = model.prepare_prompts(
        curr_kvlens=curr_kvlens,
        curr_rope=curr_rope,
        prompts=[prompt],
        tokenizer=tokenizer,
        new_token_ids=new_token_ids,
    )
    packed_text_embedding = model.language_model.model.embed_tokens(generation_input["packed_text_ids"])
    return generation_input, newlens, newrope, packed_text_embedding


def run_text_stage(model, generation_input, packed_text_embedding, past_key_values):
    extra_inputs = {}
    if model.use_moe:
        extra_inputs["mode"] = "und"

    output = model.language_model.forward_inference(
        packed_query_sequence=packed_text_embedding,
        query_lens=generation_input["text_token_lens"],
        packed_query_position_ids=generation_input["packed_text_position_ids"],
        packed_query_indexes=generation_input["packed_text_indexes"],
        past_key_values=past_key_values,
        packed_key_value_indexes=generation_input["packed_key_value_indexes"],
        key_values_lens=generation_input["key_values_lens"],
        update_past_key_values=True,
        is_causal=True,
        **extra_inputs,
    )
    return output


def make_generation_image_stage_input(model, image_size, curr_kvlens, curr_rope, new_token_ids):
    generation_input = model.prepare_vae_latent(
        curr_kvlens=curr_kvlens,
        curr_rope=curr_rope,
        image_sizes=[image_size],
        new_token_ids=new_token_ids,
    )

    packed_text_embedding = model.language_model.model.embed_tokens(generation_input["packed_text_ids"])
    sequence_length = int(generation_input["packed_seqlens"].sum().item())
    packed_sequence = packed_text_embedding.new_zeros((sequence_length, model.hidden_size))
    packed_sequence[generation_input["packed_text_indexes"]] = packed_text_embedding

    # Use the initial denoising step t=1.0 so the representation reflects the actual
    # start of BAGEL's generation trajectory rather than a clean-image encoding.
    timestep = torch.ones(
        generation_input["packed_init_noises"].shape[0],
        dtype=packed_sequence.dtype,
        device=generation_input["packed_init_noises"].device,
    )
    packed_latent = model.vae2llm(generation_input["packed_init_noises"])
    packed_latent = packed_latent + model.time_embedder(timestep)
    packed_latent = packed_latent + model.latent_pos_embed(generation_input["packed_vae_position_ids"])
    if packed_latent.dtype != packed_sequence.dtype:
        packed_latent = packed_latent.to(packed_sequence.dtype)
    packed_sequence[generation_input["packed_vae_token_indexes"]] = packed_latent

    return generation_input, packed_sequence


def run_generation_image_stage(model, generation_input, packed_sequence, past_key_values):
    extra_inputs = {}
    if model.use_moe:
        extra_inputs = {
            "mode": "gen",
            "packed_vae_token_indexes": generation_input["packed_vae_token_indexes"],
            "packed_text_indexes": generation_input["packed_text_indexes"],
        }

    output = model.language_model.forward_inference(
        packed_query_sequence=packed_sequence,
        query_lens=generation_input["packed_seqlens"],
        packed_query_position_ids=generation_input["packed_position_ids"],
        packed_query_indexes=generation_input["packed_indexes"],
        past_key_values=past_key_values,
        key_values_lens=generation_input["key_values_lens"],
        packed_key_value_indexes=generation_input["packed_key_value_indexes"],
        update_past_key_values=False,
        is_causal=False,
        **extra_inputs,
    )
    return output


def summarize_understanding_tokens(tokenizer, prompt, text_stage_input, vit_stage_input):
    decoded_text = tokenizer.decode(text_stage_input["packed_text_ids"].detach().cpu().tolist(), skip_special_tokens=False)
    return {
        "prompt": prompt,
        "decoded_text_without_image_slots": decoded_text,
        "text_token_count": int(text_stage_input["packed_text_ids"].numel()),
        "image_token_count": int(vit_stage_input["packed_vit_token_indexes"].numel()),
        "wrapper_token_count": int(vit_stage_input["packed_text_ids"].numel()),
    }


def summarize_generation_tokens(tokenizer, prompt, text_stage_input, image_stage_input):
    decoded_text = tokenizer.decode(text_stage_input["packed_text_ids"].detach().cpu().tolist(), skip_special_tokens=False)
    return {
        "prompt": prompt,
        "decoded_text": decoded_text,
        "text_token_count": int(text_stage_input["packed_text_ids"].numel()),
        "image_token_count": int(image_stage_input["packed_vae_token_indexes"].numel()),
        "wrapper_token_count": int(image_stage_input["packed_text_ids"].numel()),
    }


def summarize_core_text_tokens(tokenizer, prompt, text_stage_input):
    decoded_text = tokenizer.decode(text_stage_input["packed_text_ids"].detach().cpu().tolist(), skip_special_tokens=False)
    return {
        "prompt": prompt,
        "decoded_text": decoded_text,
        "text_token_count": int(text_stage_input["packed_text_ids"].numel()),
    }


def compute_sample_metrics(
    model,
    tokenizer,
    new_token_ids,
    vit_transform,
    sample,
):
    image = pil_img2rgb(sample["image"])
    understanding_prompt = build_understanding_prompt(sample)
    generation_prompt = build_generation_prompt(sample)
    core_text_prompt = build_core_text_prompt(sample)

    vit_stage_input, vit_newlens, vit_newrope, vit_input_sequence = make_vit_stage_input(
        model, image, vit_transform, new_token_ids
    )
    vit_output = run_vit_stage(model, vit_stage_input, vit_input_sequence)

    understanding_text_stage_input, _, _, understanding_text_input = make_text_stage_input(
        model,
        tokenizer,
        new_token_ids,
        understanding_prompt,
        curr_kvlens=vit_newlens,
        curr_rope=vit_newrope,
    )
    understanding_text_output = run_text_stage(
        model,
        understanding_text_stage_input,
        understanding_text_input,
        vit_output.past_key_values,
    )

    generation_text_stage_input, generation_text_newlens, generation_text_newrope, generation_text_input = make_text_stage_input(
        model,
        tokenizer,
        new_token_ids,
        generation_prompt,
        curr_kvlens=[0],
        curr_rope=[0],
    )
    generation_text_output = run_text_stage(
        model,
        generation_text_stage_input,
        generation_text_input,
        NaiveCache(model.config.llm_config.num_hidden_layers),
    )

    core_text_stage_input, _, _, core_text_input = make_text_stage_input(
        model,
        tokenizer,
        new_token_ids,
        core_text_prompt,
        curr_kvlens=[0],
        curr_rope=[0],
    )
    core_text_output = run_text_stage(
        model,
        core_text_stage_input,
        core_text_input,
        NaiveCache(model.config.llm_config.num_hidden_layers),
    )

    generation_image_stage_input, generation_image_input = make_generation_image_stage_input(
        model,
        image_size=(GENERATION_IMAGE_SIZE, GENERATION_IMAGE_SIZE),
        curr_kvlens=generation_text_newlens,
        curr_rope=generation_text_newrope,
        new_token_ids=new_token_ids,
    )
    generation_image_output = run_generation_image_stage(
        model,
        generation_image_stage_input,
        generation_image_input,
        generation_text_output.past_key_values,
    )

    understanding_input_sequence = torch.cat([vit_input_sequence.float(), understanding_text_input.float()], dim=0)
    understanding_output_sequence = torch.cat(
        [vit_output.packed_query_sequence.float(), understanding_text_output.packed_query_sequence.float()],
        dim=0,
    )
    understanding_attention_mask = torch.ones(
        understanding_input_sequence.shape[0],
        dtype=torch.float32,
        device=understanding_input_sequence.device,
    )

    generation_input_sequence = torch.cat([generation_text_input.float(), generation_image_input.float()], dim=0)
    generation_output_sequence = torch.cat(
        [generation_text_output.packed_query_sequence.float(), generation_image_output.packed_query_sequence.float()],
        dim=0,
    )
    generation_attention_mask = torch.ones(
        generation_input_sequence.shape[0],
        dtype=torch.float32,
        device=generation_input_sequence.device,
    )

    understanding_input_rep = masked_mean(understanding_input_sequence, understanding_attention_mask)
    understanding_output_rep = masked_mean(understanding_output_sequence, understanding_attention_mask)
    generation_input_rep = masked_mean(generation_input_sequence, generation_attention_mask)
    generation_output_rep = masked_mean(generation_output_sequence, generation_attention_mask)

    image_only_input_rep = masked_mean(
        vit_input_sequence.float(),
        torch.ones(vit_input_sequence.shape[0], dtype=torch.float32, device=vit_input_sequence.device),
    )
    image_only_output_rep = masked_mean(
        vit_output.packed_query_sequence.float(),
        torch.ones(
            vit_output.packed_query_sequence.shape[0],
            dtype=torch.float32,
            device=vit_output.packed_query_sequence.device,
        ),
    )
    core_text_input_rep = masked_mean(
        core_text_input.float(),
        torch.ones(core_text_input.shape[0], dtype=torch.float32, device=core_text_input.device),
    )
    core_text_output_rep = masked_mean(
        core_text_output.packed_query_sequence.float(),
        torch.ones(
            core_text_output.packed_query_sequence.shape[0],
            dtype=torch.float32,
            device=core_text_output.packed_query_sequence.device,
        ),
    )

    return {
        "understanding_summary": summarize_understanding_tokens(
            tokenizer, understanding_prompt, understanding_text_stage_input, vit_stage_input
        ),
        "generation_summary": summarize_generation_tokens(
            tokenizer, generation_prompt, generation_text_stage_input, generation_image_stage_input
        ),
        "core_text_summary": summarize_core_text_tokens(
            tokenizer, core_text_prompt, core_text_stage_input
        ),
        "input_cos": cosine_similarity(understanding_input_rep, generation_input_rep),
        "output_cos": cosine_similarity(understanding_output_rep, generation_output_rep),
        "core_image_input_cos": cosine_similarity(image_only_input_rep, core_text_input_rep),
        "core_image_output_cos": cosine_similarity(image_only_output_rep, core_text_output_rep),
        "image_only_input_length": int(vit_input_sequence.shape[0]),
        "image_only_output_length": int(vit_output.packed_query_sequence.shape[0]),
        "core_text_input_length": int(core_text_input.shape[0]),
        "core_text_output_length": int(core_text_output.packed_query_sequence.shape[0]),
        "understanding_input_length": int(understanding_attention_mask.sum().item()),
        "generation_input_length": int(generation_attention_mask.sum().item()),
    }


def main():
    args = parse_args()

    print("Step 1: 选择设备")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    print("device =", device)
    print("dtype =", dtype)

    print("\nStep 2: 加载 BAGEL")
    model, _, tokenizer, new_token_ids, _, _ = build_model(args.model_path, args.mode)
    vit_transform = ImageTransform(
        UNDERSTANDING_IMAGE_SIZE,
        UNDERSTANDING_IMAGE_SIZE,
        14,
        max_pixels=UNDERSTANDING_IMAGE_SIZE * UNDERSTANDING_IMAGE_SIZE,
    )
    print("language hidden size =", model.hidden_size)
    print("dataset =", args.dataset)
    print("说明: 理解任务输入 = 图像理解路径(ViT tokens) + 分类问题文本。")
    print("说明: 生成任务输入 = 文本 prompt + 生成路径(VAE latent slots)。")
    print("说明: BAGEL 的理解和生成不是同一条打包输入，而是两段式上下文更新。")
    print("说明: 这里把每条路径进入主干前后的所有序列表征拼接，再做 mean pooling。")
    print("understanding_image_size =", UNDERSTANDING_IMAGE_SIZE)
    print("generation_image_size =", GENERATION_IMAGE_SIZE)

    print("\nStep 3: 读取 case study 数据")
    if args.dataset == "cifar10":
        print("cifar10_root =", args.cifar10_root)
        samples = load_case_study(args.cifar10_root, args.num_samples)
    else:
        print("imagenet_root =", args.imagenet_root)
        samples = load_imagenet_case_study(args.imagenet_root, args.num_samples)
    print("num_samples =", len(samples))

    input_scores = []
    output_scores = []
    core_image_input_scores = []
    core_image_output_scores = []

    autocast_enabled = device.type == "cuda"
    with torch.no_grad():
        with torch.autocast(device_type="cuda", enabled=autocast_enabled, dtype=torch.bfloat16):
            for index, sample in enumerate(samples, start=1):
                print("\n" + "=" * 100)
                print("Sample", index)
                print("sample_index =", sample["sample_index"])
                print("label =", sample["label"])
                print("class_name =", sample["class_name"])

                metrics = compute_sample_metrics(
                    model=model,
                    tokenizer=tokenizer,
                    new_token_ids=new_token_ids,
                    vit_transform=vit_transform,
                    sample=sample,
                )

                understanding_summary = metrics["understanding_summary"]
                generation_summary = metrics["generation_summary"]
                core_text_summary = metrics["core_text_summary"]
                input_cos = metrics["input_cos"]
                output_cos = metrics["output_cos"]
                core_image_input_cos = metrics["core_image_input_cos"]
                core_image_output_cos = metrics["core_image_output_cos"]

                input_scores.append(input_cos)
                output_scores.append(output_cos)
                core_image_input_scores.append(core_image_input_cos)
                core_image_output_scores.append(core_image_output_cos)

                print("\n理解任务 prompt:")
                print(understanding_summary["prompt"])
                print("\n生成任务 prompt:")
                print(generation_summary["prompt"])
                print("\n理解输入去掉图像槽位后的文本:")
                print(understanding_summary["decoded_text_without_image_slots"])
                print("\n生成输入解码后的文本:")
                print(generation_summary["decoded_text"])
                print("\n去模板核心词输入解码后的文本:")
                print(core_text_summary["decoded_text"])
                print("\n理解输入长度 =", metrics["understanding_input_length"])
                print("生成输入长度 =", metrics["generation_input_length"])
                print("图片-only 输入长度 =", metrics["image_only_input_length"])
                print("图片-only 输出长度 =", metrics["image_only_output_length"])
                print("核心词-only 输入长度 =", metrics["core_text_input_length"])
                print("核心词-only 输出长度 =", metrics["core_text_output_length"])
                print("理解文本 token 数 =", understanding_summary["text_token_count"])
                print("理解图像 token 数 =", understanding_summary["image_token_count"])
                print("理解图像包裹 token 数 =", understanding_summary["wrapper_token_count"])
                print("生成文本 token 数 =", generation_summary["text_token_count"])
                print("生成图像 token 数 =", generation_summary["image_token_count"])
                print("生成图像包裹 token 数 =", generation_summary["wrapper_token_count"])
                print("核心词文本 token 数 =", core_text_summary["text_token_count"])
                print("input cosine similarity =", round(input_cos, 6))
                print("output cosine similarity =", round(output_cos, 6))
                print("core-image input cosine similarity =", round(core_image_input_cos, 6))
                print("core-image output cosine similarity =", round(core_image_output_cos, 6))
                print("解释 1: 这里仍然围绕同一个类别语义，例如 airplane 图像 vs airplane 生成 prompt。")
                print("解释 2: 但 BAGEL 的生成侧包含大量 VAE latent 槽位，理解侧包含大量 ViT token。")
                print("解释 3: 去模板对照只保留图片路径和类别词路径，更接近你想看的核心语义对齐。")

    mean_input = sum(input_scores) / len(input_scores)
    mean_output = sum(output_scores) / len(output_scores)
    mean_core_image_input = sum(core_image_input_scores) / len(core_image_input_scores)
    mean_core_image_output = sum(core_image_output_scores) / len(core_image_output_scores)

    print("\n" + "=" * 100)
    print("Final Summary")
    print("mean input cosine similarity =", round(mean_input, 6))
    print("mean output cosine similarity =", round(mean_output, 6))
    print("mean core-image input cosine similarity =", round(mean_core_image_input, 6))
    print("mean core-image output cosine similarity =", round(mean_core_image_output, 6))
    print("all input cosine similarity =", [round(x, 6) for x in input_scores])
    print("all output cosine similarity =", [round(x, 6) for x in output_scores])
    print("all core-image input cosine similarity =", [round(x, 6) for x in core_image_input_scores])
    print("all core-image output cosine similarity =", [round(x, 6) for x in core_image_output_scores])
    print("结论 1: 在 BAGEL 上，这个实验比较的是理解路径和生成路径的整体序列表征。")
    print("结论 2: 去模板对照比较的是 image-only 和 class-name-only，更接近图文核心语义。")
    print("结论 3: 因为生成侧必须显式带上 latent slots，所以 whole-sentence 对照仍然更接近真正的 BAGEL 任务输入。")


if __name__ == "__main__":
    main()
