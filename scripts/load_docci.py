import argparse
import json
import os
from urllib.request import urlopen

from PIL import Image


LOCAL_DATASET_PATH = "/home/Datasets/docci"
DESCRIPTIONS_URL = "https://storage.googleapis.com/docci/data/docci_descriptions.jsonlines"
THUMBNAIL_URL = "https://storage.googleapis.com/docci/thumbnails/{example_id}.jpg"


def iter_description_rows(split=None):
    with urlopen(DESCRIPTIONS_URL) as response:
        for raw_line in response:
            row = json.loads(raw_line.decode("utf-8"))
            if split is None or row["split"] == split:
                yield row


def preview_samples(split, num_samples):
    print(f"[preview] split={split} num_samples={num_samples}")
    print("[preview] This mode only reads the text annotations and thumbnail URLs.")
    print("[preview] It does not download the 7.59 GB image archive.")
    print()

    rows = []
    for row in iter_description_rows(split=split):
        rows.append(row)
        if len(rows) >= num_samples:
            break

    if not rows:
        raise ValueError(f"No rows found for split={split!r}")

    for idx, row in enumerate(rows):
        print(f"sample[{idx}]")
        print(f"  example_id : {row['example_id']}")
        print(f"  split      : {row['split']}")
        print(f"  image_file : {row['image_file']}")
        print(f"  thumbnail  : {THUMBNAIL_URL.format(example_id=row['example_id'])}")
        print(f"  description: {row['description']}")
        print("  t2i usage  : text prompt -> generate the matching image")
        print("  i2t usage  : image -> generate/score the matching description")
        print()


def load_full_dataset(dataset_path, config_name):
    raise NotImplementedError("This script now uses direct local loading instead of datasets.load_dataset.")


def inspect_full_samples(dataset_path, config_name, split, num_samples):
    print("[full] Loading local DOCCI files directly from disk.")
    print("[full] This mode uses the downloaded files in /home/Datasets/docci and opens images with PIL.")
    print()

    if config_name != "docci":
        raise ValueError(f"Unsupported config for this script: {config_name!r}. Expected 'docci'.")

    description_path = os.path.join(dataset_path, "docci_descriptions.jsonlines")
    image_dir = os.path.join(dataset_path, "images")
    if not os.path.isfile(description_path):
        raise FileNotFoundError(f"Missing description file: {description_path}")
    if not os.path.isdir(image_dir):
        raise FileNotFoundError(f"Missing image directory: {image_dir}")

    rows = []
    with open(description_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["split"] == split:
                rows.append(row)
            if len(rows) >= num_samples:
                break

    if not rows:
        raise ValueError(f"No rows found for split={split!r}")

    for idx, row in enumerate(rows):
        image_path = os.path.join(image_dir, row["image_file"])
        image = Image.open(image_path)
        print(f"sample[{idx}]")
        print(f"  example_id : {row['example_id']}")
        print(f"  split      : {row['split']}")
        print(f"  image_path : {image_path}")
        print(f"  description: {row['description']}")
        print(f"  image_type : {type(image)}")
        print(f"  image_size : {getattr(image, 'size', None)}")
        print(f"  image_mode : {getattr(image, 'mode', None)}")
        print()
        image.close()


def parse_args():
    parser = argparse.ArgumentParser(description="Inspect the DOCCI dataset.")
    parser.add_argument(
        "--mode",
        choices=("preview", "full"),
        default="preview",
        help="preview: fast metadata-only check; full: load images through datasets.load_dataset",
    )
    parser.add_argument("--dataset-path", default=LOCAL_DATASET_PATH)
    parser.add_argument("--config", default="docci", help="docci or docci_aar")
    parser.add_argument("--split", default="qual_dev")
    parser.add_argument("--num-samples", type=int, default=3)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.mode == "preview":
        preview_samples(split=args.split, num_samples=args.num_samples)
    else:
        inspect_full_samples(
            dataset_path=args.dataset_path,
            config_name=args.config,
            split=args.split,
            num_samples=args.num_samples,
        )


if __name__ == "__main__":
    main()
