from pathlib import Path
from hashlib import sha256
import pytest
from src import helmet_detection as inference
from src.model_config import MODELS,DEFAULT_MODEL,spec_for


def test_yolov8s_default_is_verified(monkeypatch):
    monkeypatch.delenv("HELMET_MODEL",raising=False);monkeypatch.delenv("HELMET_WEIGHTS",raising=False)
    assert DEFAULT_MODEL=="yolov8s"
    assert inference.resolve_checkpoint()==MODELS["yolov8s"]["path"]
    assert sha256(inference.resolve_checkpoint().read_bytes()).hexdigest()==MODELS["yolov8s"]["sha256"]


@pytest.mark.parametrize("name",list(MODELS))
def test_rollback_resolution_and_real_checkpoint_class_mapping(name,monkeypatch):
    monkeypatch.delenv("HELMET_WEIGHTS",raising=False);monkeypatch.setenv("HELMET_MODEL",name)
    checkpoint=inference.resolve_checkpoint();assert checkpoint==MODELS[name]["path"]
    detector=inference.HelmetDetector(checkpoint)
    assert detector.checkpoint==checkpoint
    assert detector.model.names=={0:"With Helmet",1:"Without Helmet"}
    assert spec_for(checkpoint)[0]==name


def test_invalid_model_id_and_explicit_path_precedence(monkeypatch,tmp_path):
    monkeypatch.delenv("HELMET_WEIGHTS",raising=False);monkeypatch.setenv("HELMET_MODEL","unknown")
    with pytest.raises(ValueError,match="Unknown HELMET_MODEL"):inference.resolve_checkpoint()
    assert inference.resolve_checkpoint(tmp_path/"custom.pt")==tmp_path/"custom.pt"
    monkeypatch.setenv("HELMET_WEIGHTS",str(tmp_path/"other.pt"))
    assert inference.resolve_checkpoint()==tmp_path/"other.pt"


def test_rollback_hash_guard_before_model_load(monkeypatch,tmp_path):
    forged=tmp_path/"rollback.pt";forged.write_bytes(b"not a checkpoint")
    monkeypatch.setitem(MODELS["yolov8n"],"path",forged)
    with pytest.raises(ValueError,match="SHA-256 mismatch"):inference.HelmetDetector(forged)
