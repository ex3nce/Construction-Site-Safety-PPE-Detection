import numpy as np
import pytest

from src.ppe_data import NAMES, TARGET, annotate, convert_box, validate
from src.ppe_errors import errors_for_frame, iou, overlay


def test_dataset_split_and_labels():
    manifest = validate()
    assert len(manifest["images"]) >= 100
    for s in ("train", "val", "test"):
        entries = [e for e in manifest["images"] if e["split"] == s]
        assert {box[0] for e in entries for box in e["labels"]} == set(range(len(NAMES)))


def test_clip_and_normalize():
    assert convert_box([-2, 0, 6, 3], 8, 6) == pytest.approx((.25, .25, .5, .5))
    assert convert_box([10, 0, 4, 3], 8, 6) is None


def test_visualizers_preserve_shape():
    image = np.zeros((60, 100, 3), dtype=np.uint8)
    assert annotate(image, [(0, .5, .5, .2, .4)]).shape == image.shape
    assert overlay(image, [(0, np.array([3, 5, 15, 20]), .02)], []).shape == image.shape


def test_detection_matches_only_once():
    box = np.array([0, 0, 10, 10])
    assert iou(box, np.array([5, 0, 15, 10])) == pytest.approx(1/3)
    pred = [(0, .9, box), (0, .8, box)]
    assert errors_for_frame([(0, box, .20)], pred, .50) == [("false-positive", 1, 0, 1.)]


def test_checkpoint_prediction_schema(tmp_path):
    weights = TARGET.parents[1] / "runs/submission/best.pt"
    if not weights.is_file():
        pytest.skip("Run training and evaluation to generate the checkpoint")
    from src.ppe_evaluate import predict_one
    example = next((TARGET / "images/test").glob("*.jpg"))
    out = tmp_path / "prediction.jpg"
    result = predict_one(weights, example, out, "cpu", 480)
    assert isinstance(result, list)
    assert out.is_file()
    for obj in result:
        assert set(obj) == {"class_id", "score", "xyxy"}
