"""Write notebooks/run_aws.ipynb and aws_bundle.zip (the files the notebook needs).

    python -m scripts.make_notebook
"""
import zipfile
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from scripts.get_data import SHA256
from src import prep

SETUP = """import os, subprocess, sys, zipfile
from pathlib import Path
if Path("aws_bundle.zip").exists():
    zipfile.ZipFile("aws_bundle.zip").extractall("capstone")
    os.chdir("capstone")
!{sys.executable} -m pip install -q --no-deps xgboost==3.0.5
print("Folder ready:", sorted(p.name for p in Path(".").iterdir()))"""

TIMER = """Path("work").mkdir(exist_ok=True)
subprocess.Popen(["nohup", sys.executable, "-m", "aws.watchdog", "--minutes", "{minutes}"],
                 stdout=open("work/watchdog.log", "a"), stderr=subprocess.STDOUT,
                 start_new_session=True)
!sleep 5; tail -n 1 work/watchdog.log"""

STEPS = [
    ("3. Check the kernel, packages, role, bucket and files",
     "!{sys.executable} -m aws.steps preflight --kernel conda_python3 "
     "--platform notebook-al2023-v1"),
    ("4. Upload the training and validation files", "upload"),
    ("5. Run one SageMaker training job", "train"),
    ("6. Save the trained model file", "fetch-model"),
    ("7. Choose the threshold on validation data and freeze", "freeze"),
    ("Copy the frozen package before deployment", "package"),
    ("8. Start the auto-delete timer (45 minutes)", TIMER.format(minutes=45)),
    ("8. Deploy endpoint A", "deploy-a"),
    ("9. One reading through the client",
     "!{sys.executable} -m src.client --endpoint it7207cap-ep-a "
     "--input examples/valid_reading.json"),
    ("9. Eight valid cases", "valid"),
    ("10. Four invalid cases", "invalid"),
    ("11. The whole test set, without labels", "test-set"),
    ("12. Compare the endpoint with the saved model", "consistency"),
    ("13. Request times", "timing"),
    ("14. Delete endpoint A", "delete-a"),
    ("15. New timer (30 minutes)", TIMER.format(minutes=30)),
    ("15. Recreate the deployment from the saved package", "recreate"),
    ("16. The same eight cases again", "predict-b"),
    ("17. Clean up", "cleanup"),
    ("18. Export", "export"),
]
BUNDLE = [
    "aws/__init__.py", "aws/steps.py", "aws/watchdog.py", "src/__init__.py", "src/prep.py",
    "src/validate.py", "src/threshold.py", "src/client.py", "src/evaluate.py",
    "examples/valid_reading.json", "examples/invalid_readings.json",
    "model/preprocessing.json", "model/schema.json", "data/train.csv", "data/validation.csv",
    "data/train_clean.csv", "data/validation_clean.csv", "data/test_inputs.csv",
    "data/test_labels.csv",
]


def main():
    cells = [
        new_markdown_cell("# AWS session\n\nEach cell runs one step of `aws/steps.py`. "
                          "Run the cells in order. The test files stay locked until the "
                          "freeze step has finished."),
        new_code_cell(SETUP),
    ]
    for title, command in STEPS:
        code = command if " " in command else f"!{{sys.executable}} -m aws.steps {command}"
        cells += [new_markdown_cell(f"### {title}"), new_code_cell(code)]
    for number, cell in enumerate(cells):
        cell["id"] = f"cell-{number:02d}"
    notebook = new_notebook(cells=cells, metadata={"kernelspec": {
        "name": "conda_python3", "display_name": "conda_python3", "language": "python"}})
    nbformat.validate(notebook)
    Path("notebooks").mkdir(exist_ok=True)
    nbformat.write(notebook, "notebooks/run_aws.ipynb")

    Path("work").mkdir(exist_ok=True)
    prep.write_json("work/bundle.json", {
        "dataset_sha256": SHA256, "files": {n: prep.sha256_file(n) for n in BUNDLE}})
    with zipfile.ZipFile("work/aws_bundle.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name in BUNDLE:
            archive.write(name, name)
        archive.write("work/bundle.json", "bundle.json")
    print("notebooks/run_aws.ipynb and work/aws_bundle.zip written")


if __name__ == "__main__":
    main()
