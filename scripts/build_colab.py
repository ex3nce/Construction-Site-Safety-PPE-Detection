"""Собирает один блокнот с кодом и разбиением, без изображений и ключей."""
import base64
import io
import json
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
files = [
    "requirements-lab03.txt", "configs/ppe.yaml", "configs/experiments.yaml",
    "data/ppe-split.json", "src/ppe_data.py", "src/ppe_train.py", "src/ppe_errors.py",
    "src/ppe_evaluate.py", "tests/test_lab03.py",
]
archive = io.BytesIO()
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
    for path in files:
        z.write(root / path, path)
payload = base64.b64encode(archive.getvalue()).decode()

cells = []


def cell(kind, body):
    item = {"cell_type": kind, "metadata": {}, "source": body.strip().splitlines(keepends=True)}
    if kind == "code":
        item.update(execution_count=None, outputs=[])
    cells.append(item)


cell("markdown", """
# Лабораторная №3 — YOLOv8 и средства защиты

Выберите GPU в меню «Среда выполнения → Сменить среду выполнения» и запустите все ячейки.
Изображения скачиваются из открытого источника. Последняя ячейка скачивает архив результатов.
""")
cell("code", f"""
import base64
import io
import subprocess
import sys
import zipfile
from pathlib import Path

work = Path("/content/fishgrow-lab03")
work.mkdir(exist_ok=True)
payload = {payload!r}
with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload))) as archive:
    archive.extractall(work)
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=True)
if sys.version_info >= (3, 13):
    requirements = work / "requirements-lab03.txt"
    requirements.write_text(
        requirements.read_text(encoding="utf-8")
        .replace("numpy==1.26.4", "numpy==2.2.6")
        .replace("onnx==1.17.0", "onnx==1.18.0"),
        encoding="utf-8",
    )
subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements-lab03.txt"],
               cwd=work, check=True)

def run(*arguments):
    subprocess.run([sys.executable, *arguments], cwd=work, check=True)
""")
cell("markdown", "## Проверка данных и короткий запуск")
cell("code", """
run("-m", "src.ppe_data")
run("-m", "pytest", "-q")
run("-m", "src.ppe_train", "pilot")
""")
cell("markdown", "## E0, E1 и E2")
cell("code", """
for experiment in ("e0", "e1", "e2"):
    run("-m", "src.ppe_train", experiment)
""")
cell("markdown", "## Тест, галереи и экспорт")
cell("code", """
run("-m", "src.ppe_evaluate", "--onnx")
run("-m", "pytest", "-q")
from google.colab import files
files.download(str(work / "runs" / "lab03-results.zip"))
""")

output = root / "notebooks/lab03-colab.ipynb"
output.parent.mkdir(exist_ok=True)
output.write_text(json.dumps({
    "cells": cells,
    "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                 "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
    "nbformat": 4,
    "nbformat_minor": 4,
}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(output)
