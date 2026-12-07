"""Build a reproducible four-class YOLO dataset from credited public photos."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
from pathlib import Path
import random
from urllib.request import Request, urlopen

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("pen", "cell phone", "comb", "phone case")
SOURCES = {"oid": "open-images-pen-phone", "commons": "commons-combs-phone-cases"}
SEED = 17


def manifest():
    for prefix, name in SOURCES.items():
        rows = json.loads((ROOT / "backend" / "data" / f"{name}.json").read_text(encoding="utf-8"))
        for row in rows:
            yield {**row, "key": f"{prefix}-{row['id']}",
                   "url": row.get("url") or
                   f"https://open-images-dataset.s3.amazonaws.com/validation/{row['id']}.jpg"}


def yolo_labels(boxes):
    lines = []
    for name, x0, y0, x1, y1 in boxes:
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError(f"Invalid normalized box: {name, x0, y0, x1, y1}")
        coords = ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0)
        lines.append(f"{NAMES.index(name)} " + " ".join(f"{v:.8f}" for v in coords))
    return "\n".join(lines) + "\n"


def split_rows(rows, seed=SEED):
    by_class = defaultdict(list)
    seen = set()
    for row in sorted(rows, key=lambda row: row["key"]):
        digest = row["image_digest"]
        labels = {box[0] for box in row["boxes"]}
        if digest in seen:
            raise ValueError(f"Duplicate photo: {row['key']}")
        seen.add(digest)
        if len(labels) != 1:
            raise ValueError(f"Expected a single annotated class per source photo: {row['key']}")
        by_class[labels.pop()].append(row)
    rng = random.Random(seed)
    for name in NAMES:
        examples = by_class[name]
        if len(examples) < 3:
            raise ValueError(f"Need at least three distinct photos for {name}")
        rng.shuffle(examples)
        held_out = max(1, len(examples) // 5)
        for split, group in (("train", examples[:-2 * held_out]),
                             ("val", examples[-2 * held_out:-held_out]),
                             ("test", examples[-held_out:])):
            yield from ((split, row) for row in group)


def read_photo(row, cache):
    key = row["key"] + ".jpg"
    path = cache / key if cache else None
    if path and path.is_file():
        raw = path.read_bytes()
    else:
        request = Request(row["url"], headers={"User-Agent": "VisionDataset/1.0 (computer-vision capstone)"})
        with urlopen(request, timeout=30) as result:
            raw = result.read(20 * 1024 * 1024 + 1)
        if path:
            path.write_bytes(raw)
    if len(raw) > 20 * 1024 * 1024:
        raise ValueError(f"{key} exceeds 20 MB")
    # Do not rotate/flip: source annotations use the original pixel orientation.
    with Image.open(io.BytesIO(raw)) as original:
        image = original.convert("RGB")
    image.thumbnail((640, 640))
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=82)
    data = out.getvalue()
    return {**row, "image_digest": sha256(data).hexdigest(), "data": data}


def build(output, cache=None):
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(lambda row: read_photo(row, cache), manifest()))
    assignments = list(split_rows(rows))
    output.mkdir(parents=True, exist_ok=False)
    counts = defaultdict(Counter)
    credits = []
    for split, row in assignments:
        imgs, labels = output / "images" / split, output / "labels" / split
        for d in (imgs, labels):
            d.mkdir(parents=True, exist_ok=True)
        key = row["key"]
        (imgs / f"{key}.jpg").write_bytes(row["data"])
        (labels / f"{key}.txt").write_text(yolo_labels(row["boxes"]), encoding="utf-8")
        counts[split].update({box[0] for box in row["boxes"]})
        credits.append({k: row[k] for k in ("key", "author", "source", "license", "image_digest")} | {"split": split})
    (output / "data.yaml").write_text(json.dumps({
        "train": "images/train", "val": "images/val", "test": "images/test",
        "names": list(NAMES),
    }, indent=2) + "\n", encoding="utf-8")
    (output / "photo-credits.json").write_text(json.dumps(credits, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "README.md").write_text(
        "# Small everyday objects\n\n"
        "Photographs are resized and re-encoded for this YOLO dataset. "
        "Keep photo-credits.json with any copies; those entries provide the work, creator, source and individual license. "
        "Open Images annotation licensing: CC BY 4.0. Wikimedia bounding boxes come from the project's reviewed sample manifest.\n\n"
        "Splits are fixed by seed 17 and separated by photo. The set has sparse coverage for combs and phone cases, "
        "and no verified background images. It is a starter, not a production accuracy benchmark. "
        "For additional photos, label every visible target object of the four classes before training.\n",
        encoding="utf-8")
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="A new dataset directory")
    parser.add_argument("--cache", type=Path, help="Optional cache of the downloaded source photos")
    args = parser.parse_args()
    print(json.dumps(build(args.output, args.cache), indent=2))
