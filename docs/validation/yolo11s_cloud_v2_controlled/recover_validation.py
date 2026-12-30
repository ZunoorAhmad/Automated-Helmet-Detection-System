"""Recover the completed comparison and regenerate its validation outputs without training."""

from csv import DictReader
from hashlib import file_digest
from io import StringIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import urlretrieve
from zipfile import ZIP_DEFLATED, ZipFile

from baseline_storage import publish_private_version, sha256_file

WORK = Path(__file__).resolve().parent
HANDLE = "zunoorahmad19/helmet-yolo11s-v2-controlled-recovery-20261227"
TOOLS = Path("/kaggle/input/datasets/zunoorahmad19/helmet-cloud-tools-v2/helmet-cloud-tools-v2-remediated")
DATA = Path("/kaggle/input/datasets/zunoorahmad19/helmet-detection-cloud-v2")
ARCHIVE = "controlled-epoch-059-recovery.zip.bin"
ARCHIVE_SHA = "cfd608899f3d45935f304a2a970c5b7f31482979c4308d037654b8aa4f5312ce"
BEST_SHA = "bb41f6a09e6ee246a6030ce488f99a31ed2b828275434aec35555ad4ade1a154"
MANIFEST_SHA = "b1b46f6fb49e5840aada571779d61be94c4ffa03c5379a7115a4cfa9f719cc99"


def main():
    from importlib.metadata import PackageNotFoundError, version

    import requests
    import torch
    from kagglehub.clients import build_kaggle_client
    from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest

    assert torch.cuda.is_available() and torch.cuda.get_device_name(0) == "Tesla T4"
    assert torch.__version__ == "2.11.0+cu130" and torch.version.cuda == "13.0"
    assert sha256_file(DATA / "manifest.json") == MANIFEST_SHA
    assert sha256_file(TOOLS / "evaluate.py") == "6c4e2dc2bc4674ecf2bd3352128a6ef6f098db8d1d1a926a53b07254c1ce541d"
    assert sha256_file(TOOLS / "train.py") == "45a276a5b261b4829ef18385454eb7d5fddc1f4a1b5c7e3d42c79a44ccf69292"
    try:
        installed = version("ultralytics")
    except PackageNotFoundError:
        installed = None
    if installed != "8.4.250":
        wheel = WORK / "ultralytics-8.4.250-py3-none-any.whl"
        urlretrieve("https://files.pythonhosted.org/packages/b0/06/5e1f3a4a72b9a8c2fc3f97dd6acd7f4b2ebf5e6eab09a499235c3d38628d/" + wheel.name, wheel)
        assert sha256_file(wheel) == "ad49b91d0cc861a654556a3357ccf2ccbf108b1a49046f00ced7edc39065b6f2"
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-index", str(wheel)], check=True)
    os.environ.update(YOLO_CONFIG_DIR=str(WORK / "settings"), WANDB_MODE="disabled", MPLBACKEND="Agg")
    from ultralytics.nn.tasks import torch_safe_load
    from ultralytics import settings
    from ultralytics.utils.torch_utils import strip_optimizer

    for key in ("clearml", "comet", "dvc", "mlflow", "raytune", "tensorboard", "wandb", "sync"):
        if key in settings:
            settings[key] = False
    snapshot = WORK / "snapshot.zip"
    with build_kaggle_client() as client:
        q = ApiDownloadDatasetRequest()
        q.owner_slug, q.dataset_slug = HANDLE.split("/")
        q.dataset_version_number, q.file_name, q.raw = 15, ARCHIVE, True
        response = client.datasets.dataset_api_client.download_dataset(q)
        if not isinstance(response, requests.Response):
            response = requests.get(response.url, stream=True, timeout=(15, 110))
        if "application/json" in response.headers.get("Content-Type", ""):
            with response:
                response = requests.get(response.json()["url"], stream=True, timeout=(15, 110))
        with response, snapshot.open("xb") as out:
            response.raise_for_status()
            shutil.copyfileobj(response.raw, out)
    assert sha256_file(snapshot) == ARCHIVE_SHA
    recovered, exported = WORK / "recovered", WORK / "experiment"
    required = {"experiment.json", "manifest.json", "cloud_config.yaml", "training/args.yaml",
                "training/results.csv", "training/weights/best.pt", "training/weights/last.pt"}
    with ZipFile(snapshot) as z:
        index = json.loads(z.read("recovery.json"))
        assert index["completed_epochs"] == 59 and z.testzip() is None
        assert set(index["files"]) == required and set(z.namelist()) == required | {"recovery.json"}
        for name, digest in index["files"].items():
            with z.open(name) as stream:
                assert file_digest(stream, "sha256").hexdigest() == digest
        assert [int(row["epoch"]) for row in DictReader(StringIO(z.read("training/results.csv").decode()))] == list(range(1, 60))
        z.extractall(recovered)
    assert sha256_file(recovered / "manifest.json") == MANIFEST_SHA
    original_best = recovered / "training/weights/best.pt"
    original_last = recovered / "training/weights/last.pt"
    assert sha256_file(original_best) == BEST_SHA
    best_state, _ = torch_safe_load(original_best)
    latest_state, _ = torch_safe_load(original_last)
    assert best_state["epoch"] == 38 and latest_state["epoch"] == 58
    assert latest_state["optimizer"]["state"] and latest_state["scaler"]["scale"] == 64
    steps = {int(v["step"].item()) for v in latest_state["optimizer"]["state"].values()}
    assert steps == {413}
    run = exported / "training"
    weights = run / "weights"
    weights.mkdir(parents=True)
    for name in ("manifest.json", "cloud_config.yaml", "training/args.yaml", "training/results.csv"):
        shutil.copyfile(recovered / name, exported / name)
    assert strip_optimizer(original_last, weights / "last.pt")
    assert strip_optimizer(original_best, weights / "best.pt", updates={"train_results": latest_state["train_results"]})
    for source, target in ((best_state, weights / "best.pt"), (latest_state, weights / "last.pt")):
        stripped, _ = torch_safe_load(target)
        before, after = source["ema"].state_dict(), stripped["model"].state_dict()
        assert before.keys() == after.keys() and all(torch.equal(before[k], after[k]) for k in before)
    meta = json.loads((recovered / "experiment.json").read_bytes())
    meta.update(status="completed", effective_batch=54, effective_amp=True, deterministic=True,
                epochs_completed=59, early_stopped=True, artifact_sha256={name: sha256_file(exported / name)
                for name in required if name.startswith("training/")})
    meta["artifact_sha256"] = {name.removeprefix("training/"): digest for name, digest in meta["artifact_sha256"].items()}
    meta["export_provenance"] = {
        "source_recovery_version": 15, "source_recovery_sha256": ARCHIVE_SHA,
        "checkpoint_export": "Optimizer-stripped copies recreated from verified epoch-59 recovery; EMA tensors checked for exact equality.",
        "original_validation_checkpoint_sha256": "a929d6d0cd6ef0e75a331737705347ce6b624df3d0d8424c8237a13a0c6a04a3",
        "best_epoch": 39, "last_epoch": 59, "optimizer_step_count": 413,
    }
    (exported / "experiment.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    val = WORK / "validation"
    subprocess.run([sys.executable, str(TOOLS / "evaluate.py"), "--dataset", str(DATA), "--experiment", str(exported),
                    "--output", str(val), "--split", "val", "--device", "0", "--batch", "4"], check=True, cwd=WORK)
    from ultralytics.utils.plotting import plot_results

    plot_results(file=run / "results.csv")
    metrics = json.loads((val / "metrics.json").read_bytes())
    assert metrics["checkpoint_sha256"] == sha256_file(weights / "best.pt") and metrics["split"] == "val"
    bundle = WORK / "restored-validation-export.zip"
    with ZipFile(bundle, "x", compression=ZIP_DEFLATED, compresslevel=3) as z:
        for folder in (exported, val):
            for file in sorted(folder.rglob("*")):
                if file.is_file():
                    z.write(file, file.relative_to(WORK))
    v, hashes = publish_private_version(HANDLE, {
        bundle.name + ".bin": bundle, "regenerated-validation-metrics.json": val / "metrics.json",
        "restored-experiment.json": exported / "experiment.json",
    }, "Recovered YOLO11s checkpoints and regenerated validation-only outputs from epoch 59 snapshot")
    print("CONTROLLED_RESTORED", json.dumps({"version": v, "files": hashes, "metrics": metrics}, default=str), flush=True)


if __name__ == "__main__":
    main()
