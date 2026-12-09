"""E0, контрольный запуск или E1/E2 на CUDA."""
import argparse
import json
import random
from urllib.request import urlretrieve

import torch
import yaml
from ultralytics import YOLO

from .ppe_data import ROOT, TARGET, digest, read_image, save_image, validate

RUNS = ROOT / "runs/ppe"
SETTINGS = yaml.safe_load((ROOT / "configs/experiments.yaml").read_text(encoding="utf-8"))
START_WEIGHTS = ROOT / "yolov8n.pt"
WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt"
WEIGHTS_SHA256 = "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"


def pretrained():
    if not START_WEIGHTS.is_file():
        temporary = START_WEIGHTS.with_suffix(".download")
        urlretrieve(WEIGHTS_URL, temporary)
        if digest(temporary) != WEIGHTS_SHA256:
            raise ValueError("Unexpected checkpoint checksum")
        temporary.replace(START_WEIGHTS)
    if digest(START_WEIGHTS) != WEIGHTS_SHA256:
        raise ValueError("Unexpected checkpoint checksum")
    return YOLO(str(START_WEIGHTS))


def dataset_path():
    config = yaml.safe_load((ROOT / "configs/ppe.yaml").read_text(encoding="utf-8"))
    config["path"] = TARGET.as_posix()
    RUNS.mkdir(parents=True, exist_ok=True)
    file = RUNS / "ppe-resolved.yaml"
    file.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return str(file)


def execute(stage, device):
    manifest = validate()
    path = dataset_path()
    if device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available. Enable GPU in the runtime settings.")
    if stage == "e0":
        model = pretrained()
        examples = random.Random(42).sample([e for e in manifest["images"] if e["split"] == "train"], 10)
        output = []
        for e in examples:
            name = e["name"]
            result = model.predict(read_image(TARGET / "images/train" / name), device=device,
                                   imgsz=SETTINGS["e1"]["imgsz"], conf=.25, verbose=False)[0]
            detections = [{"class": result.names[int(c)], "confidence": float(s), "xyxy": b}
                          for c, s, b in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(),
                                            result.boxes.xyxy.tolist())]
            output.append({"image": name, "predictions": detections})
            save_image(RUNS / "e0" / name, result.plot())
        (RUNS / "e0/predictions.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
        return
    config = {**SETTINGS["common"], **SETTINGS["e2" if stage == "pilot" else stage]}
    if stage == "pilot":
        config["epochs"] = 1
        config["plots"] = False
    pretrained().train(data=path, device=device, project=str(RUNS), name=stage,
                       exist_ok=True, **config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("e0", "pilot", "e1", "e2"))
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    execute(args.stage, args.device)
