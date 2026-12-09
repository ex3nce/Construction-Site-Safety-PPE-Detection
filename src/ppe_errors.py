"""Сопоставление с разметкой и сохранение примеров ошибок."""
import csv
from collections import defaultdict

import cv2
import numpy as np

from .ppe_data import NAMES, save_image


def iou(a, b):
    lo = np.maximum(a[:2], b[:2])
    hi = np.minimum(a[2:], b[2:])
    intersection = np.prod(np.maximum(hi - lo, 0))
    union = np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - intersection
    return float(intersection / union) if union else 0.0


def ground_truth(entry):
    output = []
    w, h = entry["width"], entry["height"]
    for cid, x, y, bw, bh in entry["labels"]:
        output.append((cid, np.array([(x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h]),
                       bw * bh))
    return output


def errors_for_frame(truth, predicted, threshold):
    """Перебираем прогнозы по уверенности. Каждый эталон засчитывается один раз."""
    used, errors = set(), []
    for j in sorted(range(len(predicted)), key=lambda k: -predicted[k][1]):
        cid, confidence, box = predicted[j]
        eligible = [(iou(b, box), k) for k, (c, b, _) in enumerate(truth) if c == cid and k not in used]
        score, match = max(eligible, default=(0., -1))
        if score >= threshold:
            used.add(match)
            continue
        overlap, closest = max(((iou(b, box), k) for k, (_, b, _) in enumerate(truth)), default=(0., -1))
        if closest >= 0 and overlap >= threshold and truth[closest][0] != cid:
            kind = "class-confusion"
        elif closest >= 0 and 0.10 <= overlap < threshold and truth[closest][0] == cid:
            kind = "low-iou"
        else:
            kind = "false-positive"
        errors.append((kind, j, closest, overlap))
        # Очередь для визуального просмотра, а не утверждение, что эталон ошибочен.
        if overlap < 0.10 and confidence >= 0.55:
            errors.append(("review-label", j, -1, overlap))
    for k, (cid, _, area) in enumerate(truth):
        if k not in used:
            if cid == 1:  # no-hardhat
                errors.append(("critical-miss", -1, k, 0.))
            if area <= .012:
                errors.append(("small-miss", -1, k, 0.))
            if cid != 1 and area > .012:
                errors.append(("other-miss", -1, k, 0.))
    return errors


def overlay(image, truth, predicted, j=-1, k=-1):
    """Зелёный — эталон, красный — прогноз; жирная рамка выделяет пример."""
    result = image.copy()
    for prefix, rows, color, focus in (("GT", truth, (30, 220, 80), k),
                                        ("PR", predicted, (65, 75, 255), j)):
        for idx, row in enumerate(rows):
            cid, box = (row[0], row[1]) if prefix == "GT" else (row[0], row[2])
            x, y, r, b = map(int, box)
            label = f"{prefix} {NAMES[cid]}" + (f" {row[1]:.2f}" if prefix == "PR" else "")
            cv2.rectangle(result, (x, y), (r, b), color, 3 if idx == focus else 1)
            dy = -5 if prefix == "GT" else 14
            cv2.putText(result, label, (max(x, 0), min(max(14, y+dy), len(result)-1)),
                        cv2.FONT_HERSHEY_SIMPLEX, .43, color, 1, cv2.LINE_AA)
    return result


def make_gallery(records, out):
    groups = defaultdict(list)
    for entry, image, truth, predicted, errors in records:
        for kind, j, k, overlap in errors:
            confidence = predicted[j][1] if j >= 0 else None
            groups[kind].append((confidence, overlap, entry, image, truth, predicted, j, k))
    rows = []
    for kind, items in sorted(groups.items()):
        selected = sorted(items, key=lambda x: (-(x[0] or 0), -x[1], x[2]["name"]))
        if kind == "low-iou":
            selected = sorted(items, key=lambda x: (-x[1], -(x[0] or 0), x[2]["name"]))
        unique = set()
        for confidence, overlap, e, image, truth, predicted, j, k in selected:
            if e["name"] in unique or len(unique) >= 10:
                continue
            unique.add(e["name"])
            path = out / kind / e["name"]
            save_image(path, overlay(image, truth, predicted, j, k))
            rows.append(dict(kind=kind, file=path.relative_to(out).as_posix(), original=e["name"],
                             source_group=e["source_group"], group=e["group"],
                             predicted=NAMES[predicted[j][0]] if j >= 0 else "",
                             expected=NAMES[truth[k][0]] if k >= 0 else "",
                             confidence=confidence, iou=round(overlap, 3)))
    out.mkdir(parents=True, exist_ok=True)
    keys = ["kind", "file", "original", "source_group", "group", "predicted", "expected", "confidence", "iou"]
    with (out / "index.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, keys)
        writer.writeheader()
        writer.writerows(rows)
    return {kind: len({r["file"] for r in rows if r["kind"] == kind}) for kind in sorted(groups)}
