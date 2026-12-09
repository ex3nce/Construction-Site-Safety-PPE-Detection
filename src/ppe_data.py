"""Получение исходных изображений, группировка и подготовка YOLO-разметки."""
import argparse
import collections
import hashlib
import json
import random
import re
import shutil
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "runs/source"
TARGET = ROOT / "datasets/ppe"
MANIFEST = ROOT / "data/ppe-split.json"
MIRROR = "https://huggingface.co/datasets/keremberke/construction-safety-object-detection"
REVISION = "a19eace121442bce60da9f5036dc16bf9f2f6fa6"
FILES = ("train", "valid", "test")
SPLITS = ("train", "val", "test")
NAMES = ("hardhat", "no-hardhat", "safety vest")
SEED = 42


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Image unreadable: {path}")
    return image


def save_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError(f"Encoding failed: {path}")
    encoded.tofile(path)


def download():
    CACHE.mkdir(parents=True, exist_ok=True)
    for split in FILES:
        archive = CACHE / f"{split}.zip"
        if not archive.is_file():
            urlretrieve(f"{MIRROR}/resolve/{REVISION}/data/{split}.zip", archive)
        if not (CACHE / split / "_annotations.coco.json").is_file():
            with zipfile.ZipFile(archive) as z:
                z.extractall(CACHE / split)


def origin_group(name):
    """Имена роликов и серии с общим префиксом держим вместе с запасом."""
    stem = name.lower().split(".rf.")[0]
    if re.match(r"^construction-\d+-", stem):
        return "construction-series"
    clip = re.match(r"(.*_(?:mp4|mov|avi))-\d+", stem)
    if clip:
        return clip[1]
    family = re.fullmatch(r"(youtube-|front_crawling_|image_|img_|ppe_|helmet|pos_|n5h_img_|nhh_img_|nx_img_)\d+_jpg", stem)
    if family:
        return f"series:{family[1]}"
    # Эти три фотографии показывают похожий выезд группы в красных касках.
    # Остальные нумерованные фотографии просмотрены как отдельные сцены.
    if stem in {"005376_jpg", "005451_jpg", "005453_jpg"}:
        return "red-helmet-visit"
    return stem


def fingerprint(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    h = np.packbits(small[:, 1:] > small[:, :-1])
    return int.from_bytes(h.tobytes(), "big")


def convert_box(box, width, height):
    x, y, w, h = box
    xa, xb = max(0, x), min(width, x + w)
    ya, yb = max(0, y), min(height, y + h)
    if xb <= xa or yb <= ya:
        return None
    return ((xa + xb) / (2 * width), (ya + yb) / (2 * height),
            (xb - xa) / width, (yb - ya) / height)


def collect():
    entries, seen, duplicates = [], set(), []
    for split in FILES:
        f = CACHE / split
        source = json.loads((f / "_annotations.coco.json").read_text(encoding="utf-8"))
        classes = {c["id"]: NAMES.index(c["name"]) for c in source["categories"] if c["name"] in NAMES}
        boxes = collections.defaultdict(list)
        for obj in source["annotations"]:
            if obj["category_id"] in classes:
                boxes[obj["image_id"]].append((classes[obj["category_id"]], obj["bbox"]))
        for meta in sorted(source["images"], key=lambda x: x["file_name"]):
            file = f / meta["file_name"]
            sha = digest(file)
            if sha in seen:
                duplicates.append(meta["file_name"])
                continue
            seen.add(sha)
            image = read_image(file)
            h, w = image.shape[:2]
            if (h, w) != (meta["height"], meta["width"]):
                raise ValueError(f"COCO/image size differs: {file}")
            labels = []
            for cid, box in boxes[meta["id"]]:
                normal = convert_box(box, w, h)
                if normal:
                    labels.append([cid, *normal])
            entries.append(dict(name=file.name, source=split, sha256=sha, source_group=origin_group(file.name),
                                hash=fingerprint(image), labels=labels, height=h, width=w))
    return entries, duplicates


def assign_groups(entries):
    parent = list(range(len(entries)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(entries):
        for j, b in enumerate(entries[:i]):
            if a["source_group"] == b["source_group"] or (a["hash"] ^ b["hash"]).bit_count() <= 5:
                x, y = sorted((find(i), find(j)))
                parent[y] = x
    for i, a in enumerate(entries):
        a["group"] = f"g{find(i):03}"
        del a["hash"]


def partition(entries):
    grouped = collections.defaultdict(list)
    for e in entries:
        grouped[e["group"]].append(e)
    groups = sorted(grouped)
    counts = np.asarray([[len(grouped[g]), *np.bincount(
        [box[0] for e in grouped[g] for box in e["labels"]], minlength=len(NAMES))] for g in groups])
    target = np.array([0.70, 0.15, 0.15])[:, None] * counts.sum(axis=0)
    rng = np.random.default_rng(SEED)
    best = None
    # Сравниваем только число кадров и распределение меток, без прогнозов модели.
    for _ in range(16000):
        allocation = rng.choice(3, size=len(groups), p=[.70, .15, .15])
        actual = np.zeros_like(target)
        np.add.at(actual, allocation, counts)
        if (actual == 0).any():
            continue
        score = (((actual - target) / target) ** 2).sum()
        if best is None or score < best[0]:
            best = (score, allocation)
    if best is None:
        raise ValueError("No split with every class present in all subsets")
    lookup = dict(zip(groups, best[1]))
    for e in entries:
        e["split"] = SPLITS[lookup[e["group"]]]


def prepare():
    download()
    if MANIFEST.exists():
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    else:
        entries, duplicates = collect()
        assign_groups(entries)
        partition(entries)
        manifest = {"revision": REVISION, "duplicates_removed": duplicates, "images": entries}
        MANIFEST.write_text(json.dumps(manifest, separators=(",", ":"), ensure_ascii=False) + "\n", encoding="utf-8")
    for e in manifest["images"]:
        source = CACHE / e["source"] / e["name"]
        if digest(source) != e["sha256"]:
            raise ValueError(f"Image checksum differs: {source}")
        image = TARGET / "images" / e["split"] / e["name"]
        label = (TARGET / "labels" / e["split"] / e["name"]).with_suffix(".txt")
        image.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, image)
        label.write_text("".join(f"{r[0]} " + " ".join(f"{v:.8f}" for v in r[1:]) + "\n"
                                  for r in e["labels"]), encoding="utf-8")
    validate()
    return manifest


def validate():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    entries = manifest["images"]
    for field in ("name", "sha256", "group"):
        split_sets = [{e[field] for e in entries if e["split"] == s} for s in SPLITS]
        if any(a & b for i, a in enumerate(split_sets) for b in split_sets[i + 1:]):
            raise ValueError(f"Split overlap by {field}")
    config = yaml.safe_load((ROOT / "configs/ppe.yaml").read_text(encoding="utf-8"))
    if tuple(config["names"].values()) != NAMES:
        raise ValueError("Class map differs")
    for s in SPLITS:
        expected = {e["name"]: e for e in entries if e["split"] == s}
        path = ROOT / config["path"] / config[s]
        actual = {f.name for f in path.iterdir() if f.is_file()}
        if set(expected) != actual:
            raise ValueError(f"Unexpected images in {path}")
        for name, e in expected.items():
            if digest(path / name) != e["sha256"]:
                raise ValueError(f"Unexpected content: {name}")
            file = (TARGET / "labels" / s / name).with_suffix(".txt")
            for row in file.read_text(encoding="utf-8").splitlines():
                cid, x, y, w, h = map(float, row.split())
                if (cid not in range(len(NAMES)) or not all(0 <= n <= 1 for n in (x, y, w, h))
                        or min(w, h) <= 0 or min(x-w/2, y-h/2) < -1e-7
                        or max(x+w/2, y+h/2) > 1+1e-7):
                    raise ValueError(f"Invalid YOLO box: {file}")
    return manifest


def audit_entries(manifest):
    pool = [e for e in manifest["images"] if e["split"] == "train"]
    rng = random.Random(SEED)
    standard = rng.sample(pool, 30)
    picked = {e["name"] for e in standard}
    small = [e for e in pool if e["name"] not in picked
             and any(box[3] * box[4] <= 0.012 for box in e["labels"])]
    return standard + rng.sample(small, 10)


def annotate(image, labels):
    canvas = image.copy()
    h, w = image.shape[:2]
    colors = [(80, 200, 245), (55, 75, 235), (70, 220, 100)]
    for cid, x, y, bw, bh in labels:
        a = (round((x-bw/2)*w), round((y-bh/2)*h))
        b = (round((x+bw/2)*w), round((y+bh/2)*h))
        cv2.rectangle(canvas, a, b, colors[cid], 2)
        cv2.putText(canvas, NAMES[cid], (a[0], max(12, a[1]-3)),
                    cv2.FONT_HERSHEY_SIMPLEX, .43, colors[cid], 1, cv2.LINE_AA)
    return canvas


def audit_sheets(manifest):
    entries = audit_entries(manifest)
    for start in range(0, len(entries), 10):
        sheet = np.full((2 * 245, 5 * 300, 3), 34, dtype=np.uint8)
        for offset, e in enumerate(entries[start:start + 10]):
            img = annotate(read_image(TARGET / "images" / e["split"] / e["name"]), e["labels"])
            h, w = img.shape[:2]
            scale = min(296/w, 220/h)
            img = cv2.resize(img, (round(w*scale), round(h*scale)))
            x, y = (offset % 5) * 300, (offset // 5) * 245
            sheet[y:y+len(img), x:x+img.shape[1]] = img
            cv2.putText(sheet, f"{start+offset+1:02} {e['name'].split('.rf.')[0][:25]}",
                        (x+3, y+238), cv2.FONT_HERSHEY_SIMPLEX, .48, (245, 245, 245), 1)
        save_image(ROOT / "runs/audit" / f"sheet-{start//10+1}.jpg", sheet)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    manifest = prepare()
    for s in SPLITS:
        selected = [e for e in manifest["images"] if e["split"] == s]
        print(s, len(selected), len({e["group"] for e in selected}),
              collections.Counter(NAMES[b[0]] for e in selected for b in e["labels"]))
    if args.audit:
        audit_sheets(manifest)
