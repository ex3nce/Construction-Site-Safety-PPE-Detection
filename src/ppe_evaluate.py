"""Оценка на общем тесте, измерения, галереи и экспорт ONNX."""
import argparse
import collections
import json
import platform
import shutil
import time

import cv2
import numpy as np
import psutil
import torch
import ultralytics
from ultralytics import YOLO

from .ppe_data import NAMES, ROOT, TARGET, read_image, save_image, validate
from .ppe_errors import errors_for_frame, ground_truth, make_gallery
from .ppe_train import RUNS, SETTINGS, WEIGHTS_SHA256, dataset_path

RESULTS = ROOT / "runs/submission"


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def synchronizer(device):
    return torch.cuda.synchronize if device != "cpu" else lambda: None


def predict_args(device, size):
    cfg = SETTINGS["evaluation"]
    return dict(device=device, imgsz=size, conf=cfg["confidence"], iou=cfg["nms_iou"],
                verbose=False, rect=False)


def get_records(model, entries, device, size):
    args = predict_args(device, size)
    records, json_rows = [], []
    for e in entries:
        image = read_image(TARGET / "images/test" / e["name"])
        result = model.predict(image, **args)[0]
        if result.orig_shape != image.shape[:2]:
            raise ValueError("Prediction shape differs from input")
        predictions = [(int(c), float(s), np.asarray(b)) for c, s, b in zip(
            result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.xyxy.tolist())]
        truth = ground_truth(e)
        errors = errors_for_frame(truth, predictions, SETTINGS["evaluation"]["match_iou"])
        records.append((e, image, truth, predictions, errors))
        json_rows.append({"image": e["name"], "group": e["group"],
                          "predictions": [{"class_id": c, "score": s, "xyxy": b.tolist()} for c, s, b in predictions],
                          "errors": [list(err) for err in errors]})
    return records, json_rows


@torch.inference_mode()
def benchmark(model, entries, device, size, loops=2):
    paths = [TARGET / "images/test" / e["name"] for e in entries]
    args = predict_args(device, size)
    sync = synchronizer(device)
    for path in paths[:5]:
        model.predict(read_image(path), **args)
    sync()
    if device != "cpu":
        torch.cuda.reset_peak_memory_stats()
    measured = []
    rss = []
    process = psutil.Process()
    for _ in range(loops):
        for path in paths:
            start = time.perf_counter()
            image = read_image(path)
            model.predict(image, **args)
            sync()
            measured.append(1000 * (time.perf_counter() - start))
            rss.append(process.memory_info().rss / 1024**2)
    result = {"n": len(measured), "median_ms": float(np.median(measured)),
              "p95_ms": float(np.quantile(measured, .95)),
              "images_per_second": float(1000 / np.mean(measured)),
              "process_rss_mib_sampled_max": max(rss)}
    if device != "cpu":
        result["cuda_peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 1024**2
    # Отдельная серия измерений, синхронизация по этапам, batch=1.
    predictor = model.predictor
    stages = collections.defaultdict(list)
    for path in paths:
        t = time.perf_counter()
        image = read_image(path)
        stages["read_decode"].append(1000 * (time.perf_counter() - t))
        t = time.perf_counter()
        inputs = predictor.preprocess([image])
        sync()
        stages["resize_normalize_transfer"].append(1000 * (time.perf_counter() - t))
        t = time.perf_counter()
        raw = predictor.inference(inputs)
        sync()
        stages["forward"].append(1000 * (time.perf_counter() - t))
        t = time.perf_counter()
        predictor.postprocess(raw, inputs, [image])
        sync()
        stages["postprocess"].append(1000 * (time.perf_counter() - t))
    result["component_medians_ms"] = {name: float(np.median(values)) for name, values in stages.items()}
    return result


@torch.inference_mode()
def onnx_comparison(path, entries, size):
    import onnxruntime as ort

    # Оба формата на CPU и на одном тензоре. Сравнение сырого выхода до NMS.
    model = YOLO(str(path))
    export = model.export(format="onnx", imgsz=size, device="cpu", dynamic=False,
                          simplify=False, opset=17, nms=False)
    onnx_copy = RESULTS / "onnx/best.onnx"
    onnx_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(export, onnx_copy)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    torch.set_num_threads(2)
    session = ort.InferenceSession(str(onnx_copy), sess_options=opts, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    # Экспорт Ultralytics выполняет Conv+BN fusion; PyTorch также запускаем с fusion.
    model.predict(read_image(TARGET / "images/test" / entries[0]["name"]),
                  **predict_args("cpu", size))
    detector = model.predictor.model.model
    def torch_out(x):
        raw = detector(x)
        return (raw[0] if isinstance(raw, (tuple, list)) else raw).detach().numpy()
    def ort_out(x):
        return session.run(None, {input_name: x.numpy()})[0]
    prepared = [model.predictor.preprocess([read_image(TARGET / "images/test" / e["name"])])
                for e in entries[:12]]
    for x in prepared[:3]:
        torch_out(x)
        ort_out(x)
    torch_ms, onnx_ms, abs_errors = [], [], []
    for x in prepared:
        start = time.perf_counter()
        a = torch_out(x)
        torch_ms.append(1000 * (time.perf_counter() - start))
        start = time.perf_counter()
        b = ort_out(x)
        onnx_ms.append(1000 * (time.perf_counter() - start))
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Unexpected ONNX output")
        abs_errors.append(float(np.abs(a-b).max()))
    return {"device": "CPU", "torch_threads": 2, "images": len(prepared),
            "torch_median_ms": float(np.median(torch_ms)), "onnx_median_ms": float(np.median(onnx_ms)),
            "max_absolute_difference": max(abs_errors),
            "note": "Сырой выход и время прямого прохода; одинаковые входы без декодирования и NMS."}


def evaluate(device, export):
    manifest = validate()
    test = [e for e in manifest["images"] if e["split"] == "test"]
    counts = collections.Counter(NAMES[b[0]] for e in test for b in e["labels"])
    # Используем только уже полученные результаты validation для выбора.
    import csv
    selection = {}
    for run in ("e1", "e2"):
        result = RUNS / run / "results.csv"
        with result.open(newline="") as file:
            rows = [{k.strip(): v for k, v in row.items()} for row in csv.DictReader(file)]
        selection[run] = max(float(r["metrics/mAP50-95(B)"]) for r in rows)
    winner = max(selection, key=selection.get)
    dump(RESULTS / "selection.json", {"validation_map50_95_peak": selection, "winner": winner})
    e0 = RUNS / "e0"
    if e0.is_dir():
        shutil.copytree(e0, RESULTS / "e0", dirs_exist_ok=True)
    hardware = {"platform": platform.platform(), "python": platform.python_version(),
                "pytorch": torch.__version__, "ultralytics": ultralytics.__version__,
                "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if device != "cpu" else None,
                "device": device, "initial_weights_sha256": WEIGHTS_SHA256}
    dump(RESULTS / "environment.json", hardware)
    lines = {"winner_validation": winner, "test_images": len(test), "test_counts": counts,
             "validation_selection": selection, "models": {}}
    for run in ("e1", "e2"):
        path = RUNS / run / "weights/best.pt"
        model = YOLO(str(path))
        size = SETTINGS[run]["imgsz"]
        evaluation = model.val(data=dataset_path(), split="test", device=device,
                               imgsz=size, batch=SETTINGS["common"]["batch"],
                               workers=SETTINGS["common"]["workers"], plots=True,
                               project=str(RESULTS), name=run, exist_ok=True)
        box = evaluation.box
        per_class = [{"class": NAMES[int(c)], "objects": counts[NAMES[int(c)]],
                      "precision": float(box.p[i]), "recall": float(box.r[i]),
                      "ap50": float(box.ap50[i]), "ap50_95": float(box.ap[i])}
                     for i, c in enumerate(box.ap_class_index)]
        records, raw = get_records(model, test, device, size)
        dump(RESULTS / run / "predictions.json", raw)
        raw_mistakes = [err[0] for _, _, _, _, errors in records for err in errors]
        small_total = sum(area <= .012 for _, _, truth, _, _ in records for _, _, area in truth)
        small_missed = raw_mistakes.count("small-miss")
        fp = sum(k in {"false-positive", "low-iou", "class-confusion"} for k in raw_mistakes)
        critical_fp = sum(r[3][j][0] == 1 for r in records for kind, j, _, _ in r[4]
                          if j >= 0 and kind in {"false-positive", "low-iou", "class-confusion"})
        lines["models"][run] = {"map50": float(box.map50), "map50_95": float(box.map),
                                "class_metrics": per_class, "latency": benchmark(model, test, device, size),
                                "small_objects": small_total, "small_objects_missed": small_missed,
                                "small_recall": 1 - small_missed / small_total if small_total else None,
                                "fp_per_100_frames": 100 * fp / len(test),
                                "no_hardhat_fp_per_100_frames": 100 * critical_fp / len(test)}
        for filename in ("args.yaml", "results.csv"):
            shutil.copyfile(RUNS / run / filename, RESULTS / run / f"train-{filename}")
        if run == winner:
            lines["gallery"] = make_gallery(records, RESULTS / "errors")
            shutil.copyfile(path, RESULTS / "best.pt")
        dump(RESULTS / "metrics.json", lines)
        del model
        if device != "cpu":
            torch.cuda.empty_cache()
    if export:
        try:
            comparison = onnx_comparison(RUNS / winner / "weights/best.pt", test, SETTINGS[winner]["imgsz"])
        except Exception as error:
            print(f"ONNX comparison failed: {error}")
            dump(RESULTS / "onnx/status.json", {"error": str(error)})
        else:
            dump(RESULTS / "onnx/comparison.json", comparison)
    archive = shutil.make_archive(str(ROOT / "runs/lab03-results"), "zip", RESULTS)
    print(f"Результаты: {archive}")


def predict_one(weights, image, output, device, size):
    result = YOLO(str(weights)).predict(read_image(image), **predict_args(device, size))[0]
    records = [{"class_id": int(c), "score": float(s), "xyxy": b}
               for c, s, b in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.xyxy.tolist())]
    if not all(0 <= r["class_id"] < len(NAMES) and 0 <= r["score"] <= 1
               and len(r["xyxy"]) == 4 and np.isfinite(r["xyxy"]).all() for r in records):
        raise ValueError("Invalid prediction")
    save_image(output, result.plot())
    return records


if __name__ == "__main__":
    from pathlib import Path
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="0")
    parser.add_argument("--onnx", action="store_true")
    parser.add_argument("--predict", type=Path)
    parser.add_argument("--weights", type=Path, default=RESULTS / "best.pt")
    parser.add_argument("--output", type=Path, default=RESULTS / "single-prediction.jpg")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    if args.predict:
        print(json.dumps(predict_one(args.weights, args.predict, args.output, args.device, args.imgsz), indent=2))
    else:
        evaluate(args.device, args.onnx)
