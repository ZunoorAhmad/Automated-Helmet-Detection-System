from argparse import Namespace
from hashlib import sha256
import json
from importlib.metadata import version
from pathlib import Path
from shutil import unpack_archive
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import pytest
import yaml

from cloud_training import evaluate, prepare_dataset, train

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "cloud_training/config.yaml"


def test_box_audit_counts_invalid_and_outside(tmp_path):
    label = tmp_path / "example.txt"
    label.write_text("0 .5 .5 .2 .2\n1 .96 .5 .2 .2\n1 nan .3 .2 .2\n2 .4 .4 .2 .2\n")
    boxes, errors = prepare_dataset.read_boxes(label)
    assert len(boxes) == 2
    assert errors == [("out_of_bounds_boxes", 2), ("invalid_boxes", 3), ("invalid_boxes", 4)]


def test_near_duplicate_candidates_and_transitive_groups():
    rng = np.random.default_rng(4)
    image = cv2.resize(rng.integers(0, 255, (16, 24), dtype=np.uint8), (160, 120))
    resized = cv2.resize(image, (320, 240))
    other = rng.integers(0, 255, image.shape, dtype=np.uint8)

    def sample(name, split, sha, gray):
        return prepare_dataset.Sample(split, Path(name + ".png"), Path(name + ".txt"),
                                      [(0, .5, .5, .1, .1), (1, .5, .5, .1, .1)], sha,
                                      (prepare_dataset.fingerprint(gray), prepare_dataset.fingerprint(gray[:, ::-1])))

    a = sample("a", "train", "1", image)
    b = sample("b", "val", "2", resized)
    c = sample("c", "test", "2", resized)
    d = sample("d", "val", "3", other)
    pairs = prepare_dataset.near_pairs([a, b])
    assert len(pairs) == 1 and pairs[0]["cross_original_split"]
    groups = prepare_dataset.make_groups([a, b, c, d], pairs)
    assert {s.key for s in groups[0]} == {a.key, b.key, c.key}


def test_split_is_deterministic_and_has_both_classes():
    groups = [
        [prepare_dataset.Sample("train", Path(f"{i}.png"), Path(f"{i}.txt"),
                                [(0, .5, .5, .1, .1), (1, .5, .5, .1, .1)], str(i), ())]
        for i in range(32)
    ]
    first = prepare_dataset.group_split(groups, 42)
    assert first == prepare_dataset.group_split(groups, 42)
    assert set(first[0].values()) == {"train", "val", "test"}
    assert all(min(counts) > 0 for counts in first[1])


@pytest.fixture
def dataset(tmp_path):
    dataset = tmp_path / "dataset"
    rows = []
    for index, split in enumerate(train.SPLITS):
        name = f"example-{index}"
        row = {"split": split, "group": name, "pixel_sha256": name}
        for kind, suffix, content in [("image", ".png", bytes([index])), ("label", ".txt", b"0 .5 .5 .2 .2")]:
            path = dataset / (kind + "s") / split / (name + suffix)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            row[f"source_{kind}"] = str(path.relative_to(dataset))
            row[f"{kind}_sha256"] = sha256(content).hexdigest()
        rows.append(row)
    (dataset / "dataset.yaml").write_text(yaml.safe_dump({
        **{s: f"images/{s}" for s in train.SPLITS}, "names": train.CLASSES,
    }))
    train.dump(dataset / "manifest.json", {"samples": rows})
    return dataset


def test_training_preflight_validates_both_models_and_tampering(dataset, tmp_path):
    output = tmp_path / "no-training"
    for model in ("yolo11n", "yolo11s"):
        train.train(Namespace(dataset=dataset, config=CONFIG, model=model, output=output, preflight=True))
    assert not output.exists()
    (dataset / "labels/test/example-2.txt").write_text("changed")
    with pytest.raises(ValueError, match="does not match manifest"):
        train.load_inputs(dataset, CONFIG, "yolo11n")


def test_training_orchestration_and_export_paths_with_mock_cuda(dataset, tmp_path, monkeypatch):
    import torch
    import ultralytics

    checkpoint = tmp_path / "yolo11n.pt"
    checkpoint.write_bytes(b"mock pretrained weights")
    monkeypatch.setitem(train.PRETRAINED_SHA256, "yolo11n", sha256(checkpoint.read_bytes()).hexdigest())
    calls = []
    settings = yaml.safe_load(CONFIG.read_bytes())["train"]
    export = tmp_path / "persistent-simulation"
    export.mkdir()

    def state(epoch):
        return {"epoch": epoch, "optimizer": {"state": {0: {"step": 1}}, "param_groups": [{}]},
                "scaler": {}, "ema": object(), "stopper": {"best_fitness": .2, "best_epoch": 1},
                "version": ultralytics.__version__,
                "train_args": {**settings, "batch": 4, "split": "val", "device": "0"}}

    def trainer(run, epoch):
        return SimpleNamespace(save_dir=run, batch_size=4, epoch=epoch, epochs=100, amp=False,
                               args=SimpleNamespace(deterministic=True),
                               stopper=SimpleNamespace(best_epoch=1, patience=20))

    class Model:
        def __init__(self, weights):
            assert Path(weights) == checkpoint
            self.ckpt_path = checkpoint
            self.task = "detect"
            self.model = SimpleNamespace(yaml={"yaml_file": "yolo11n.yaml", "scale": "n"})

        def add_callback(self, event, callback):
            assert event == "on_model_save"
            self.checkpoint_callback = callback

        def train(self, **options):
            calls.append(options)
            assert "test" not in yaml.safe_load(Path(options["data"]).read_text())
            if len(calls) == 1:
                raise RuntimeError("AutoBatch: no usable batch size found while profiling")
            run = Path(options["project"]) / options["name"]
            (run / "weights").mkdir(parents=True)
            for path in train.RUN_FILES:
                (run / path).write_bytes(b"fixture")
            (run / "results.csv").write_text("epoch,time\n1,1.0\n")
            self.trainer = trainer(run, 0)
            self.checkpoint_callback(self.trainer)
            self.trainer.epoch = 20

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda _: SimpleNamespace(name="Mock GPU", total_memory=8 << 30, major=8, minor=0))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(ultralytics, "YOLO", Model)
    output = tmp_path / "new-run"
    train.train(Namespace(dataset=dataset, config=CONFIG, model="yolo11n", output=output,
                          pretrained=checkpoint, preflight=False, recovery_export_dir=export))
    assert [call["batch"] for call in calls] == [-1, 4]
    metadata = json.loads((output / "experiment.json").read_text())
    assert metadata["effective_batch"] == 4 and metadata["run_directory"] == "training_fallback"
    assert metadata["pretrained_sha256"] == sha256(checkpoint.read_bytes()).hexdigest()
    assert metadata["status"] == "completed" and metadata["early_stopped"]
    assert metadata["epochs_completed"] == 21 and metadata["effective_amp"] is False and metadata["deterministic"]
    assert (export / "new-run-recovery.zip").read_bytes() == (output / "recovery.zip").read_bytes()
    assert (output / metadata["run_directory"] / "weights/best.pt").exists()
    from zipfile import ZipFile
    with ZipFile(output / "recovery.zip") as snapshot:
        assert snapshot.testzip() is None
        assert {"training_fallback/weights/last.pt", "experiment.json", "manifest.json"} <= set(snapshot.namelist())
    saved = tmp_path / "saved-snapshot"
    unpack_archive(output / "recovery.zip", saved)
    resumed = tmp_path / "recovered-run"

    class ResumedModel(Model):
        def __init__(self, weights):
            assert Path(weights) in (resumed / "training_fallback/weights/last.pt", saved / "training_fallback/weights/last.pt")
            self.ckpt = state(0)
            self.task = "detect"
            self.names = train.CLASSES
            self.model = SimpleNamespace(yaml={"yaml_file": "yolo11n.yaml", "scale": "n"})

        def train(self, **options):
            calls.append(options)
            assert options["resume"] is True
            assert "test" not in yaml.safe_load(Path(options["data"]).read_text())
            run = Path(options["save_dir"])
            assert options == train.recovery_train_args(resumed, "training_fallback", resumed / "dataset_train.yaml")
            (run / "results.csv").write_text("epoch,time\n1,1.0\n2,2.0\n")
            self.trainer = trainer(run, 1)
            self.checkpoint_callback(self.trainer)
            self.trainer.epoch = 99

    monkeypatch.setattr(ultralytics, "YOLO", ResumedModel)
    preflight = Namespace(dataset=dataset, config=CONFIG, model="yolo11n", output=resumed,
                          pretrained=None, preflight=True, resume_from=saved)
    train.train(preflight)
    assert not resumed.exists()
    for path in ("training_fallback/weights/last.pt", "experiment.json", "manifest.json", "cloud_config.yaml"):
        file = saved / path
        original = file.read_bytes()
        file.write_bytes(b"tampered")
        with pytest.raises(ValueError, match="checksum|snapshot"):
            train.train(preflight)
        file.write_bytes(original)
    file = saved / "training_fallback/weights/last.pt"
    original = file.read_bytes()
    file.unlink()
    with pytest.raises(ValueError, match="snapshot"):
        train.train(preflight)
    file.write_bytes(original)
    train.train(Namespace(dataset=dataset, config=CONFIG, model="yolo11n", output=resumed,
                          pretrained=None, preflight=False, resume_from=saved))
    recovered = json.loads((resumed / "experiment.json").read_text())
    assert recovered["resumed_from_epoch"] == 1 and recovered["next_epoch_at_resume"] == 2
    assert recovered["epochs_completed"] == 100 and not recovered["early_stopped"]


def test_official_checkpoint_gate_rejects_renamed_demo(tmp_path):
    fake = tmp_path / "yolo11n.pt"
    fake.write_bytes(b"renamed detector")
    with pytest.raises(ValueError, match="official yolo11n"):
        train.verify_pretrained(fake, "yolo11n")


def test_real_ultralytics_loads_recovery_fixture_in_fresh_process(dataset, tmp_path):
    import os
    import subprocess
    import sys

    import torch
    from ultralytics import YOLO, __version__

    weights = ROOT / "models/yolo11n.pt"
    if not weights.exists():
        pytest.skip("Local official weights required for the no-training serialization test")
    train.verify_pretrained(weights, "yolo11n")
    model = YOLO(str(weights), task="detect").model
    model.names = train.CLASSES
    settings = yaml.safe_load(CONFIG.read_bytes())["train"]
    snapshot = tmp_path / "run"
    run = snapshot / "training"
    (run / "weights").mkdir(parents=True)
    digest = train.file_sha256(dataset / "manifest.json")
    (snapshot / "manifest.json").write_bytes((dataset / "manifest.json").read_bytes())
    (snapshot / "cloud_config.yaml").write_bytes(CONFIG.read_bytes())
    train.dump(snapshot / "experiment.json", {
        "status": "running", "run_directory": "training", "architecture": "yolo11n",
        "pretrained": "yolo11n.pt", "pretrained_sha256": train.PRETRAINED_SHA256["yolo11n"],
        "split_manifest_sha256": digest, "requested_training": settings, "device_used": 0,
        "ultralytics": __version__,
    })
    (run / "args.yaml").write_text("batch: 4\n")
    (run / "results.csv").write_text("epoch,time\n1,1.0\n")
    params = {"params": [0], "lr": .001, "betas": (.9, .999), "eps": 1e-8, "weight_decay": .0005}
    state = {"epoch": 0, "optimizer": {"state": {0: {"step": torch.tensor(1.)}}, "param_groups": [params]},
             "ema": model, "scaler": {}, "stopper": {"best_fitness": .2, "best_epoch": 1}, "version": __version__,
             "train_args": {**settings, "batch": 4, "split": "val", "device": "0"}}
    torch.save(state, run / "weights/last.pt")
    (run / "weights/best.pt").write_bytes((run / "weights/last.pt").read_bytes())
    train.save_recovery(SimpleNamespace(save_dir=run, epoch=0), snapshot)
    unpacked = tmp_path / "downloaded"
    unpack_archive(snapshot / "recovery.zip", unpacked)
    script = (
        "import sys,yaml; from pathlib import Path; from cloud_training.train import validate_recovery; "
        "p,c=map(Path,sys.argv[1:3]); "
        "_,epoch=validate_recovery(p,'yolo11n',sys.argv[3],c,yaml.safe_load(c.read_bytes())); "
        "assert epoch + 1 == 2; print('Next epoch:',epoch + 1)"
    )
    result = subprocess.run([sys.executable, "-c", script, str(unpacked), str(CONFIG), digest],
                            cwd=ROOT, env={**os.environ, "YOLO_AUTOINSTALL": "false"},
                            capture_output=True, text=True, check=True, timeout=35)
    assert "Next epoch: 2" in result.stdout
    state["optimizer"] = None
    torch.save(state, run / "weights/last.pt")
    train.save_recovery(SimpleNamespace(save_dir=run, epoch=0), snapshot)
    unpack_archive(snapshot / "recovery.zip", unpacked)
    with pytest.raises(ValueError, match="optimizer"):
        train.validate_recovery(unpacked, "yolo11n", digest, CONFIG, yaml.safe_load(CONFIG.read_bytes()))


def test_gpu_notebook_preflight_supports_both_models_and_resume(tmp_path, monkeypatch):
    import sys

    notebook = json.loads((ROOT / "cloud_training/Kaggle_Training.ipynb").read_bytes())
    source = "".join(next(c for c in notebook["cells"] if c["id"] == "gpu-preflight")["source"])
    # Synthetic labels exercise the notebook's count gate. File integrity is covered separately.
    for split in train.SPLITS:
        (tmp_path / "images" / split).mkdir(parents=True)
        (tmp_path / "labels" / split).mkdir(parents=True)
    (tmp_path / "labels/train/objects.txt").write_text("\n".join(
        ["0 .5 .5 .2 .2"] * 663 + ["1 .5 .5 .2 .2"] * 328))
    config = yaml.safe_load(CONFIG.read_bytes())
    calls = []
    monkeypatch.setitem(sys.modules, "train", train)
    monkeypatch.setattr(train, "verify_pretrained", lambda path, model: calls.append((path.name, model)))
    requirements = tmp_path / "requirements.txt"
    requirements.write_text(f"ultralytics=={version('ultralytics')}")
    resume = tmp_path / "snapshot"
    resume.mkdir()
    train.dump(resume / "experiment.json", {"run_directory": "training"})
    for model, snapshot in (("yolo11n", None), ("yolo11s", None), ("yolo11n", resume)):
        scope = {
            "HAS_CUDA": True, "DATASET": tmp_path, "SCRIPTS": tmp_path, "MODEL": model,
            "PRETRAINED": None if snapshot else tmp_path / f"{model}.pt", "RESUME_FROM": snapshot,
            "WORK": tmp_path, "train_args": ["--model", model],
            "load_inputs": lambda *_: (config, {s: f"images/{s}" for s in train.SPLITS},
                                       {"train": 373, "val": 76, "test": 75}),
            "subprocess": SimpleNamespace(run=lambda cmd, **kwargs: calls.append(cmd)),
            "run": lambda *args: calls.append(args), "sys": sys,
        }
        exec(source, scope)
        assert scope["GPU_PREFLIGHT_OK"]
    assert ("yolo11n.pt", "yolo11n") in calls and ("yolo11s.pt", "yolo11s") in calls
    assert ("train.py", "--model", "yolo11n", "--preflight") in calls
    assert Path(calls[-1][-1]).name == "last.pt"


def test_notebook_mount_search_and_frozen_manifest(tmp_path, dataset, monkeypatch):
    mount = tmp_path / "input"
    tools = mount / "datasets" / "owner" / "tools"
    tools.mkdir(parents=True)
    for name in ("train.py", "evaluate.py", "config.yaml", "requirements.txt"):
        (tools / name).write_bytes((ROOT / "cloud_training" / name).read_bytes())
    dataset.rename(mount / "data")
    (mount / "data/audit.json").touch()
    notebook = json.loads((ROOT / "cloud_training/Kaggle_Training.ipynb").read_text(encoding="utf-8"))
    cell = "".join(notebook["cells"][1]["source"])
    cell = cell.replace("Path('/kaggle/input')", f"Path({str(mount)!r})").replace(
        "Path('/kaggle/working')", f"Path({str(tmp_path / 'working')!r})")
    original_hash = "b1b46f6fb49e5840aada571779d61be94c4ffa03c5379a7115a4cfa9f719cc99"
    fixture_hash = sha256((mount / "data/manifest.json").read_bytes()).hexdigest()
    cell = cell.replace(original_hash, fixture_hash)
    calls = []
    monkeypatch.setattr("subprocess.run", lambda cmd, **kwargs: calls.append(cmd))
    monkeypatch.setitem(__import__("sys").modules, "train", train)
    monkeypatch.setattr("sys.path", __import__("sys").path.copy())
    namespace = {}
    exec(cell, namespace)
    assert namespace["DATASET"] == mount / "data"
    assert namespace["SCRIPTS"] == tools
    assert calls[0][-1] == "--preflight"
    assert calls[0][calls[0].index("--manifest-sha256") + 1] == namespace["MANIFEST_SHA256"]
    with pytest.raises(ValueError, match="approved manifest"):
        train.train(Namespace(dataset=mount / "data", config=CONFIG, model="yolo11s", preflight=True,
                              output=tmp_path / "no-run", manifest_sha256=original_hash))


def test_notebook_preflight_stops_without_cuda():
    notebook = json.loads((ROOT / "cloud_training/Kaggle_Training.ipynb").read_text(encoding="utf-8"))
    cell = next(c for c in notebook["cells"] if c["id"] == "gpu-preflight")
    import sys
    from unittest.mock import patch

    with patch.dict(sys.modules, {"train": train}), pytest.raises(RuntimeError, match="No CUDA device"):
        exec("".join(cell["source"]), {"HAS_CUDA": False})


def test_recovery_probe_requires_a_saved_copy_and_matching_checksum(tmp_path):
    import shutil

    notebook = json.loads((ROOT / "cloud_training/Kaggle_Training.ipynb").read_text(encoding="utf-8"))
    cell = next(c for c in notebook["cells"] if c["id"] == "recovery-probe")
    source = "".join(cell["source"])
    scope = {"WORK": tmp_path / "session1", "MANIFEST_SHA256": "frozen", "sha256": sha256, "Path": Path,
             "RECOVERY_EXPORT_DIR": None}
    scope["WORK"].mkdir()
    exec(source, scope)
    first_probe = scope["probe_path"]
    saved = shutil.copyfile(first_probe, tmp_path / "saved.zip")
    expected = sha256(first_probe.read_bytes()).hexdigest()
    first_probe.unlink()
    readback = source.replace("RECOVERY_READBACK = None", f"RECOVERY_READBACK = {str(saved)!r}").replace(
        "EXPECTED_PROBE_SHA256 = None", f"EXPECTED_PROBE_SHA256 = {expected!r}")
    scope["WORK"] = tmp_path / "session2"
    exec(readback, scope)
    with pytest.raises(AssertionError, match="outside this session"):
        exec(readback, {**scope, "WORK": tmp_path})
    Path(saved).write_bytes(b"corrupted")
    with pytest.raises(AssertionError):
        exec(readback, scope)


def test_evaluation_requires_final_test_flag_and_matching_manifest(dataset, tmp_path):
    experiment = tmp_path / "experiment"
    experiment.mkdir()
    metadata = {
        "architecture": "yolo11n", "run_directory": "training", "status": "running",
        "split_manifest_sha256": sha256((dataset / "manifest.json").read_bytes()).hexdigest(),
        "requested_training": yaml.safe_load(CONFIG.read_bytes())["train"],
        "pretrained_sha256": train.PRETRAINED_SHA256["yolo11n"],
    }
    train.dump(experiment / "experiment.json", metadata)
    (experiment / "cloud_config.yaml").write_bytes(CONFIG.read_bytes())
    weights = experiment / "training/weights/best.pt"
    weights.parent.mkdir(parents=True)
    for name in train.RUN_FILES:
        (experiment / "training" / name).write_bytes(b"fixture")
    args = Namespace(dataset=dataset, experiment=experiment, output=tmp_path / "evaluation",
                     split="test", final_test=False, batch=4, preflight=True)
    with pytest.raises(ValueError, match="Freeze and select"):
        evaluate.evaluate(args)
    args.final_test = True
    with pytest.raises(ValueError, match="completed experiment"):
        evaluate.evaluate(args)
    metadata.update(status="completed", epochs_completed=100, early_stopped=False,
                    artifact_sha256={n: train.file_sha256(experiment / "training" / n) for n in train.RUN_FILES})
    train.dump(experiment / "experiment.json", metadata)
    with pytest.raises(ValueError, match="record path"):
        evaluate.evaluate(args)
    args.selection = tmp_path / "selection.json"
    args.validation_metrics = tmp_path / "metrics.json"
    args.selected_checkpoint = tmp_path / "unselected.pt"
    args.device = "0"
    train.dump(args.validation_metrics, {"architecture": "yolo11n", "manifest_sha256": metadata["split_manifest_sha256"],
                                         "checkpoint_sha256": train.file_sha256(weights), "split": "val",
                                         "image_size": 640, "batch": 4, "device": "0", "ultralytics": "fixture",
                                         "torch": "fixture",
                                         "overall": {"precision": .3, "recall": .3, "mAP50": .3, "mAP50-95": .2}})
    with pytest.raises(ValueError, match="Explicitly select"):
        evaluate.evaluate(args)
    args.selected_checkpoint = weights
    args.split, args.final_test, args.freeze_selection, args.preflight = "val", False, True, False
    evaluate.evaluate(args)
    record = args.selection.read_bytes()
    with pytest.raises(FileExistsError):
        evaluate.evaluate(args)
    args.split, args.final_test, args.freeze_selection, args.preflight = "test", True, False, True
    evaluate.evaluate(args)
    assert not args.output.exists()
    for key, value in (("architecture", "yolo11s"), ("manifest_sha256", "other"), ("checkpoint", "other.pt")):
        train.dump(args.selection, {**json.loads(record), key: value})
        with pytest.raises(ValueError, match="selection record differs"):
            evaluate.evaluate(args)
    args.selection.write_bytes(record)
    weights.write_bytes(b"replacement")
    with pytest.raises(ValueError, match="artifact checksum"):
        evaluate.evaluate(args)
    weights.write_bytes(b"fixture")
    with (dataset / "manifest.json").open("a") as manifest:
        manifest.write(" ")
    with pytest.raises(ValueError, match="differs from the one used"):
        evaluate.evaluate(args)


def test_evaluation_metrics_follow_class_indices():
    metrics = SimpleNamespace(
        box=SimpleNamespace(ap_class_index=[1, 0], p=[.8, .7], r=[.6, .5], ap50=[.9, .8], ap=[.4, .3],
                            mp=.75, mr=.55, map50=.85, map=.35),
        speed={"inference": 12.5},
    )
    summary = evaluate.metric_summary(metrics)
    assert summary["per_class"]["Without Helmet"]["precision"] == .8
    assert summary["per_class"]["With Helmet"]["mAP50-95"] == .3
    assert summary["overall"]["mAP50"] == .85
    assert summary["speed_ms_per_image"]["inference"] == 12.5


def test_notebook_has_valid_code_and_training_defaults_off():
    notebook = json.loads((ROOT / "cloud_training/Kaggle_Training.ipynb").read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    for cell in cells:
        compile("".join(cell["source"]), cell["id"], "exec")
    assert {"RUN_TRAINING = False\n", "RUN_FINAL_TEST = False\n"} <= set(cells[0]["source"])


def test_notebook_final_export_keeps_both_checkpoints_and_provenance(tmp_path):
    import shutil
    from zipfile import ZipFile

    notebook = json.loads((ROOT / "cloud_training/Kaggle_Training.ipynb").read_text(encoding="utf-8"))
    cell = next(cell for cell in notebook["cells"] if cell["id"] == "export")
    experiment = tmp_path / "yolo11n_v1"
    weights = experiment / "training_fallback/weights"
    weights.mkdir(parents=True)
    (weights / "best.pt").touch()
    (weights / "last.pt").touch()
    train.dump(experiment / "experiment.json", {"run_directory": "training_fallback", "epochs_completed": 2, "status": "completed"})
    exec("".join(cell["source"]), {
        "RUN_FINAL_TEST": False, "EXPORT": True, "WORK": tmp_path, "EXPERIMENT": experiment,
        "RUN_NAME": experiment.name, "shutil": shutil, "FREEZE_SELECTION": False, "SELECTION": tmp_path / "selection.json",
    })
    with ZipFile(tmp_path / "yolo11n_v1_export.zip") as archive:
        assert archive.testzip() is None
        assert {f"yolo11n_v1/training_fallback/weights/{name}.pt" for name in ("best", "last")} <= set(archive.namelist())
        assert "yolo11n_v1/experiment.json" in archive.namelist()
