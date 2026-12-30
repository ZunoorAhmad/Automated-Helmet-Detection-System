"""Run the isolated Kaggle checkpoint test, never the FYP experiment."""

from argparse import Namespace
from csv import DictReader
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import urlretrieve
from zipfile import ZipFile

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
OFFICIAL_PIN = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
TOOLS_PIN = "45a276a5b261b4829ef18385454eb7d5fddc1f4a1b5c7e3d42c79a44ccf69292"
VERSION = "8.4.250"
WHEEL = "ultralytics-8.4.250-py3-none-any.whl"
WHEEL_URL = "https://files.pythonhosted.org/packages/b0/06/5e1f3a4a72b9a8c2fc3f97dd6acd7f4b2ebf5e6eab09a499235c3d38628d/" + WHEEL
WHEEL_PIN = "ad49b91d0cc861a654556a3357ccf2ccbf108b1a49046f00ced7edc39065b6f2"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def get_runtime(base):
    import torch
    from importlib.metadata import PackageNotFoundError, version

    assert torch.cuda.is_available(), "NVIDIA CUDA required for the synthetic run"
    try:
        installed = version("ultralytics")
    except PackageNotFoundError:
        installed = None
    if installed != VERSION:
        wheel = base / WHEEL
        urlretrieve(WHEEL_URL, wheel)
        assert digest(wheel) == WHEEL_PIN
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", str(wheel)],
            check=True,
        )
    os.environ.update(
        YOLO_CONFIG_DIR=str(base / "ultralytics_settings"),
        WANDB_MODE="disabled",
        MPLBACKEND="Agg",
    )
    import ultralytics

    assert ultralytics.__version__ == VERSION
    for name in ("clearml", "comet", "dvc", "mlflow", "raytune", "tensorboard", "wandb", "sync"):
        if name in ultralytics.settings:
            ultralytics.settings[name] = False
    free, total = torch.cuda.mem_get_info(0)
    return {
        "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
        "torch": torch.__version__, "ultralytics": VERSION,
        "gpu_free_bytes": free, "gpu_total_bytes": total,
    }


def generate_dataset(root, classes):
    import yaml
    from PIL import Image, ImageDraw

    rows = []
    splits = {"train": 4, "val": 2, "test": 2}
    for split_index, (split, count) in enumerate(splits.items()):
        for folder in ("images", "labels"):
            (root / folder / split).mkdir(parents=True)
        for index in range(count):
            class_id = index % 2
            left, top = 14 + 5 * index, 18 + 8 * split_index
            right, bottom = left + 40, top + 40
            scene = Image.new("RGB", (128, 128), (22 + index * 5, 33 + split_index * 31, 50))
            draw = ImageDraw.Draw(scene)
            if class_id == 0:
                draw.rectangle((left, top, right - 1, bottom - 1), fill=(220, 160, 32))
            else:
                draw.ellipse((left, top, right - 1, bottom - 1), fill=(134, 220, 194))
            stem = f"synthetic_{split}_{index}"
            image = root / "images" / split / (stem + ".png")
            label = root / "labels" / split / (stem + ".txt")
            scene.save(image)
            coords = ((left + right) / 256, (top + bottom) / 256, 40 / 128, 40 / 128)
            label.write_text(f"{class_id} " + " ".join(map(str, coords)) + "\n", encoding="utf-8")
            rows.append({
                "split": split, "group": stem, "source_image": image.name, "source_label": label.name,
                "image_sha256": digest(image), "label_sha256": digest(label),
                "pixel_sha256": sha256(scene.tobytes()).hexdigest(),
            })
    meta = {split: f"images/{split}" for split in splits}
    (root / "dataset.yaml").write_text(yaml.safe_dump({**meta, "names": classes}), encoding="utf-8")
    (root / "manifest.json").write_text(json.dumps({"synthetic_only": True, "samples": rows}), encoding="utf-8")


def read_epochs(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return [int(row["epoch"]) for row in DictReader(stream)]


def open_snapshot(path, output):
    expected = {
        "training/weights/best.pt", "training/weights/last.pt", "training/args.yaml",
        "training/results.csv", "experiment.json", "manifest.json", "cloud_config.yaml", "recovery.json",
    }
    with ZipFile(path) as archive:
        assert len(archive.namelist()) == len(expected) and set(archive.namelist()) == expected
        assert archive.testzip() is None
        archive.extractall(output)


def assert_optimizer(restored, saved):
    import torch

    assert set(restored) == set(saved) and len(saved) > 0
    for param, state in saved.items():
        assert set(restored[param]) == set(state)
        for key, value in state.items():
            actual = restored[param][key]
            if isinstance(value, torch.Tensor):
                assert torch.equal(actual.cpu(), value.to(dtype=actual.dtype).cpu()), (param, key)
            else:
                assert actual == value, (param, key)


class PlannedInterruption(RuntimeError):
    pass


def run(mode, expected_sha=None):
    assert mode in ("initial", "resume")
    assert not any(INPUT.rglob("helmet-detection-cloud-v2")), "Remove all real dataset attachments"
    base = WORK / f"synthetic-{mode}"
    base.mkdir(exist_ok=False)
    runtime = get_runtime(base)
    import torch
    import yaml
    from ultralytics import YOLO
    from ultralytics.utils.callbacks import default_callbacks

    mounts = sorted(p.parent for p in INPUT.rglob("train.py") if p.parent.name == "helmet-cloud-tools-v2-remediated")
    assert len(mounts) == 1 and digest(mounts[0] / "train.py") == TOOLS_PIN, mounts
    sys.path.insert(0, str(mounts[0]))
    import train

    assert Path(train.__file__).resolve() == (mounts[0] / "train.py").resolve()
    assert train.PRETRAINED_SHA256["yolo11n"] == OFFICIAL_PIN
    dataset, config_path, output = base / "data", base / "config.yaml", base / "experiment"
    generate_dataset(dataset, train.CLASSES)
    manifest_sha = digest(dataset / "manifest.json")
    assert manifest_sha != "b1b46f6fb49e5840aada571779d61be94c4ffa03c5379a7115a4cfa9f719cc99"
    config = yaml.safe_load((mounts[0] / "config.yaml").read_text())
    config["train"].update(
        imgsz=128, epochs=3, patience=3, batch=2, workers=0, amp=False, nbs=2,
        warmup_epochs=0.0, mosaic=0.0, close_mosaic=0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
        degrees=0.0, translate=0.0, scale=0.0, fliplr=0.0,
    )
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    args = Namespace(
        dataset=dataset, config=config_path, output=output, model="yolo11n",
        manifest_sha256=manifest_sha, pretrained=None, resume_from=None,
        recovery_export_dir=None, preflight=False,
    )
    proof = {"phase": mode, "runtime": runtime, "synthetic_manifest_sha256": manifest_sha}
    print("SYNTHETIC_RUNTIME", json.dumps(runtime), flush=True)
    if mode == "initial":
        args.pretrained = base / "yolo11n.pt"
        urlretrieve(f"{train.RELEASE}/yolo11n.pt", args.pretrained)
        train.verify_pretrained(args.pretrained, args.model)
        publish = train.save_recovery

        def save_then_interrupt(trainer, run_path, export_dir):
            publish(trainer, run_path, export_dir)
            assert trainer.epoch == 0
            published = WORK / "synthetic-epoch-1-recovery.zip"
            shutil.copyfile(run_path / "recovery.zip", published)
            assert digest(run_path / "recovery.zip") == digest(published)
            extracted = base / "verified"
            open_snapshot(published, extracted)
            _, completed = train.validate_recovery(extracted, args.model, manifest_sha, config_path, config)
            state = YOLO(str(extracted / "training" / "weights" / "last.pt")).ckpt
            assert completed == 1 and state["epoch"] == 0 and state["updates"] > 0
            proof.update(
                completed_epochs=completed, optimizer_params=len(state["optimizer"]["state"]),
                ema_updates=state["updates"], filename=published.name, sha256=digest(published),
                last_pt_sha256=digest(extracted / "training" / "weights" / "last.pt"),
                scheduler_last_epoch=trainer.scheduler.last_epoch,
                scheduler_base_lrs=trainer.scheduler.base_lrs,
                saved_lrs=[g["lr"] for g in state["optimizer"]["param_groups"]],
                next_epoch_lrs=[lr * trainer.lf(1) for lr in trainer.scheduler.base_lrs],
            )
            raise PlannedInterruption("Stopped the training loop after validating the epoch 1 snapshot")

        train.save_recovery = save_then_interrupt
        try:
            train.train(args)
        except PlannedInterruption as exc:
            proof["interruption"] = str(exc)
        else:
            raise AssertionError("The first training loop was not interrupted")
        finally:
            train.save_recovery = publish
    else:
        import math

        assert expected_sha and len(expected_sha) == 64
        artifacts = list(INPUT.rglob("synthetic-epoch-1-recovery.zip"))
        assert len(artifacts) == 1 and digest(artifacts[0]) == expected_sha, artifacts
        original = json.loads(artifacts[0].with_name("synthetic-initial-proof.json").read_text())
        assert original["sha256"] == expected_sha and original["synthetic_manifest_sha256"] == manifest_sha
        args.resume_from = base / "restored"
        open_snapshot(artifacts[0], args.resume_from)
        _, completed = train.validate_recovery(args.resume_from, args.model, manifest_sha, config_path, config)
        assert completed == 1
        old_last = args.resume_from / "training" / "weights" / "last.pt"
        assert digest(old_last) == original["last_pt_sha256"]
        state = YOLO(str(old_last)).ckpt
        assert state["epoch"] == 0 and "scheduler" not in state

        def inspect_train_start(trainer):
            assert trainer.resume and trainer.start_epoch == 1
            assert Path(trainer.args.data) == output / "dataset_train.yaml"
            assert "test" not in yaml.safe_load(Path(trainer.args.data).read_text())
            saved_weights = state["ema"].state_dict()
            for name, tensor in trainer.ema.ema.state_dict().items():
                assert torch.equal(tensor.detach().cpu(), saved_weights[name].to(tensor.dtype).cpu()), name
            for name, param in trainer.model.named_parameters():
                assert torch.equal(param.detach().cpu(), saved_weights[name].to(param.dtype).cpu()), name
            assert trainer.ema.updates == state["updates"]
            restored = trainer.optimizer.state_dict()
            assert_optimizer(restored["state"], state["optimizer"]["state"])
            assert [g["lr"] for g in restored["param_groups"]] == original["saved_lrs"]
            assert trainer.scheduler.last_epoch == trainer.start_epoch - 1
            assert trainer.scheduler.base_lrs == original["scheduler_base_lrs"]
            assert read_epochs(trainer.csv) == [1]
            proof.update(
                optimizer_params=len(restored["state"]), ema_weights_restored=True,
                model_weights_restored=True, ema_updates=trainer.ema.updates,
                scheduler_reconstructed_at=trainer.scheduler.last_epoch,
                restored_lrs=[g["lr"] for g in restored["param_groups"]],
                history_at_resume=[1], mounted_archive=str(artifacts[0]), sha256=expected_sha,
            )

        def inspect_next_batch(trainer):
            if trainer.epoch != 1 or "next_epoch_lrs" in proof:
                return
            lrs = [g["lr"] for g in trainer.optimizer.param_groups]
            assert trainer.scheduler.last_epoch == 1 and len(lrs) == len(original["next_epoch_lrs"])
            assert all(math.isclose(got, expected, rel_tol=1e-12) for got, expected in zip(lrs, original["next_epoch_lrs"]))
            proof["next_epoch_lrs"] = lrs

        default_callbacks["on_train_start"].append(inspect_train_start)
        default_callbacks["on_train_batch_start"].append(inspect_next_batch)
        try:
            train.train(args)
        finally:
            default_callbacks["on_train_start"].remove(inspect_train_start)
            default_callbacks["on_train_batch_start"].remove(inspect_next_batch)
        assert "next_epoch_lrs" in proof
        description = json.loads((output / "experiment.json").read_text())
        assert description["status"] == "completed" and description["epochs_completed"] == 3
        assert description["next_epoch_at_resume"] == 2
        run_dir = output / description["run_directory"]
        assert read_epochs(run_dir / "results.csv") == [1, 2, 3]
        for name, checksum in description["artifact_sha256"].items():
            assert digest(run_dir / name) == checksum
        proof.update(completed_epochs=3, completed_history=[1, 2, 3], new_epochs=[2, 3],
                     results_sha256=digest(run_dir / "results.csv"))
    proof_path = WORK / f"synthetic-{mode}-proof.json"
    proof_path.write_text(json.dumps(proof, indent=2), encoding="utf-8")
    print("SYNTHETIC_PROOF", json.dumps(proof), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
