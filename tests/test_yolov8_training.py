from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
import json
from unittest.mock import Mock
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest
import yaml

from yolov8_training import common,train,compare

@pytest.fixture
def dataset(tmp_path,monkeypatch):
    root=tmp_path/"data";rows=[]
    for i,split in enumerate(("train","val","test")):
        for kind in ("images","labels"):(root/kind/split).mkdir(parents=True)
        im=root/"images"/split/f"scene{i}.png";label=root/"labels"/split/f"scene{i}.txt"
        Image.new("RGB",(20,10),(i*50,10,30)).save(im);label.write_text(f"{i%2} 0.5 0.5 0.4 0.4\n")
        rows.append({"split":split,"group":split,"pixel_sha256":f"unique{i}","source_image":f"images/old/scene{i}.png","source_label":f"labels/old/scene{i}.txt","image_sha256":common.digest(im),"label_sha256":common.digest(label)})
    common.dump(root/"manifest.json",{"samples":rows})
    (root/"dataset.yaml").write_text(yaml.safe_dump({"names":common.CLASSES,**{s:f"images/{s}" for s in ("train","val","test")}}))
    monkeypatch.setattr(common,"MANIFEST_SHA",common.digest(root/"manifest.json"))
    monkeypatch.setattr(common,"EXPECTED",{"train":(1,1,0),"val":(1,0,1),"test":(1,1,0)})
    return root


def test_dataset_verifies_pairs_and_counts(dataset):
    result=common.verify_dataset(dataset)
    assert result["files_verified"]==6 and result["counts"]["val"]["without_helmet"]==1


def test_manifest_tamper_fails(dataset):
    with (dataset/"manifest.json").open("a") as f:f.write(" ")
    with pytest.raises(ValueError,match="manifest checksum"):common.verify_dataset(dataset)


def test_image_checksum_tamper_fails(dataset):
    (dataset/"images/train/scene0.png").write_bytes(b"bad")
    with pytest.raises(ValueError,match="checksum"):common.verify_dataset(dataset)


def test_invalid_boxes_rejected_after_valid_hash_update(dataset,monkeypatch):
    label=dataset/"labels/train/scene0.txt";label.write_text("0 0.5 0.5 2 0.4")
    meta=json.loads((dataset/"manifest.json").read_text());meta["samples"][0]["label_sha256"]=common.digest(label)
    common.dump(dataset/"manifest.json",meta);monkeypatch.setattr(common,"MANIFEST_SHA",common.digest(dataset/"manifest.json"))
    with pytest.raises(ValueError,match="normalized box"):common.verify_dataset(dataset)


def test_related_group_cannot_cross_splits(dataset,monkeypatch):
    meta=json.loads((dataset/"manifest.json").read_text());meta["samples"][1]["group"]="train"
    common.dump(dataset/"manifest.json",meta);monkeypatch.setattr(common,"MANIFEST_SHA",common.digest(dataset/"manifest.json"))
    with pytest.raises(ValueError,match="crosses splits"):common.verify_dataset(dataset)


def test_staging_never_copies_test_or_writes_source(dataset,tmp_path):
    out=tmp_path/"run";out.mkdir();before={p.relative_to(dataset).as_posix():common.digest(p) for p in dataset.rglob("*") if p.is_file()}
    path=common.stage_selection_data(dataset,out);data=yaml.safe_load(path.read_text());assert "test" not in data
    assert Path(data["path"])!=dataset
    assert not (out/"selection_dataset/images/test").exists()
    (out/"selection_dataset/labels/train.cache").write_text("simulated framework cache")
    assert before=={p.relative_to(dataset).as_posix():common.digest(p) for p in dataset.rglob("*") if p.is_file()}


def test_validation_stage_copies_only_validation(dataset,tmp_path):
    out=tmp_path/"val";out.mkdir();data=yaml.safe_load(common.stage_selection_data(dataset,out,True).read_text())
    assert data["val"]=="images/val" and "test" not in data
    assert not (out/"selection_dataset/images/train").exists()


def test_output_collision_and_protected_path_rejected(dataset,tmp_path):
    common.fresh_directory(tmp_path/"new",dataset)
    with pytest.raises(FileExistsError):common.fresh_directory(tmp_path/"new",dataset)
    with pytest.raises(ValueError):common.fresh_directory(dataset/"new",dataset)
    with pytest.raises(ValueError):common.fresh_directory(common.ROOT/"models",dataset)


def test_wrong_initialization_checksum_rejected(tmp_path):
    path=tmp_path/"yolov8n.pt";path.write_bytes(b"YOLO11 or any wrong weights")
    with pytest.raises(ValueError,match="checksum"):common.load_official("yolov8n",path)


def test_config_equivalence():
    a,_=common.config_for("yolov8n");b,_=common.config_for("yolov8s")
    assert a["train"]==b["train"] and a["train"]["imgsz"]==640
    assert a["train"]["epochs"]==50 and a["train"]["optimizer"]=="AdamW"


def test_no_gpu_training_gate_does_not_call_train(dataset,tmp_path,monkeypatch):
    model=Mock();weights=tmp_path/"weights";weights.write_bytes(b"fixture")
    monkeypatch.setattr(train,"load_official",lambda *a:(model,weights))
    monkeypatch.setattr(train,"environment",lambda:{"cuda_available":False,"ultralytics":"8.4.250"})
    args=Namespace(model="yolov8n",batch=None,batch_reason=None,dataset=dataset,pretrained=None,report=None,train=True,output=tmp_path/"run")
    with pytest.raises(RuntimeError,match="CUDA"):train.execute(args)
    model.train.assert_not_called();assert not args.output.exists()


def test_preflight_never_trains_even_with_mock_gpu(dataset,tmp_path,monkeypatch):
    model=Mock();weights=tmp_path/"weights";weights.write_bytes(b"fixture")
    monkeypatch.setattr(train,"load_official",lambda *a:(model,weights))
    monkeypatch.setattr(train,"environment",lambda:{"cuda_available":True,"ultralytics":"8.4.250"})
    result=train.execute(Namespace(model="yolov8n",batch=None,batch_reason=None,dataset=dataset,pretrained=None,report=None,train=False,output=None))
    assert result["training_started"] is False;model.train.assert_not_called()


def test_mock_training_routes_only_staged_train_val_and_exports(dataset,tmp_path,monkeypatch):
    model=Mock();model.trainer=SimpleNamespace(batch_size=8,amp=False,stopper=SimpleNamespace(best_epoch=1))
    def fake_train(**options):
        data=yaml.safe_load(Path(options["data"]).read_text());assert "test" not in data
        assert Path(data["path"])!=dataset and options["resume"] is False
        run=Path(options["project"])/options["name"];(run/"weights").mkdir(parents=True)
        for name in ("best.pt","last.pt"):(run/"weights"/name).write_bytes(b"mock, not trained weights")
        (run/"args.yaml").write_text(yaml.safe_dump(options));(run/"results.csv").write_text("epoch,loss\n1,1.0\n")
        model.add_callback.call_args.args[1](SimpleNamespace(epoch=4))
    model.train.side_effect=fake_train;weights=tmp_path/"weights";weights.write_bytes(b"fixture")
    monkeypatch.setattr(train,"load_official",lambda *a:(model,weights))
    monkeypatch.setattr(train,"environment",lambda:{"cuda_available":True,"ultralytics":"8.4.250"})
    out=tmp_path/"run";result=train.execute(Namespace(model="yolov8n",batch=None,batch_reason=None,dataset=dataset,pretrained=None,report=None,train=True,output=out))
    assert result["status"]=="completed";model.train.assert_called_once()
    with ZipFile(out/"recovery/epoch_005.zip") as recovery:
        assert recovery.testzip() is None
        assert "training/weights/last.pt" in recovery.namelist()
    with ZipFile(out/"experiment_export.zip") as z:
        assert z.testzip() is None
        assert "training/weights/best.pt" in z.namelist()
        assert not any(n.startswith("selection_dataset/") for n in z.namelist())


def test_metric_f1_and_per_class_mapping():
    box=SimpleNamespace(ap_class_index=np.array([0,1]),class_result=lambda i:[(.8,.4,.7,.5),(.6,.6,.65,.4)][i],mp=.7,mr=.5,map50=.675,map=.45)
    result=compare.class_metrics(SimpleNamespace(box=box))
    assert result["per_class"]["With Helmet"]["F1"]==pytest.approx(2*.8*.4/1.2)
    assert result["macro_F1"]==pytest.approx((2*.8*.4/1.2+.6)/2)


def test_protocol_mismatch_refused():
    a={"training":{"epochs":50,"batch":8},"environment":{"torch":"same","ultralytics":"same"}}
    b={"training":{"epochs":40,"batch":8},"environment":a["environment"]}
    with pytest.raises(ValueError,match="protocols differ"):compare.comparable(a,b)


def test_notebook_defaults_compile_and_training_gate(tmp_path):
    notebook=json.loads((common.HERE/"Kaggle_YOLOv8.ipynb").read_text())
    cells={c.get("id"):"".join(c["source"]) for c in notebook["cells"] if c["cell_type"]=="code"}
    for name,source in cells.items():compile(source,name,"exec")
    namespace={};exec(cells["controls"],namespace)
    assert not namespace["RUN_TRAINING"] and not namespace["RUN_COMPARISON"] and not namespace["EXPORT"]
    mock=Mock();namespace["subprocess"]=mock;exec(cells["training"],namespace);mock.run.assert_not_called()
    namespace["RUN_TRAINING"]=True;namespace["PREFLIGHT_READY"]=False
    with pytest.raises(RuntimeError,match="GPU gate"):exec(cells["training"],namespace)


def test_notebook_discovers_nested_mounts_and_rejects_ambiguity(dataset,tmp_path,monkeypatch):
    import shutil
    notebook=json.loads((common.HERE/"Kaggle_YOLOv8.ipynb").read_text())
    cells={c.get("id"):"".join(c["source"]) for c in notebook["cells"] if c["cell_type"]=="code"}
    mounted=tmp_path/"input/nested/dataset";mounted.parent.mkdir(parents=True);shutil.copytree(dataset,mounted)
    tools=tmp_path/"input/another/different_mount/yolov8_training"
    for name in ["train.py","common.py","compare.py","configs/yolov8n.yaml","configs/yolov8s.yaml","pretrained/yolov8n.pt","pretrained/yolov8s.pt"]:
        path=tools/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text("discovery fixture only")
    namespace={};exec(cells["controls"],namespace)
    namespace.update(INPUT=tmp_path/"input",WORK=tmp_path/"working",MANIFEST_SHA=common.MANIFEST_SHA)
    import sys
    old_path=list(sys.path)
    try:exec(cells["discovery"],namespace)
    finally:sys.path[:]=old_path
    assert namespace["DATASET"]==mounted.resolve() and namespace["TOOLS"]==tools.resolve()
    shutil.copytree(mounted,tmp_path/"input/duplicate")
    with pytest.raises(RuntimeError,match="Expected one frozen"):namespace["discover_dataset"](tmp_path/"input")


def test_outputs_cannot_nest_in_existing_experiment(dataset,tmp_path):
    old=tmp_path/"old_run";old.mkdir();(old/"experiment.json").write_text("{}")
    with pytest.raises(ValueError,match="existing experiment"):common.fresh_directory(old/"new",dataset)


def test_notebook_runs_both_models_in_order_without_real_training(tmp_path):
    notebook=json.loads((common.HERE/"Kaggle_YOLOv8.ipynb").read_text())
    cells={c.get("id"):"".join(c["source"]) for c in notebook["cells"] if c["cell_type"]=="code"}
    namespace={};exec(cells["controls"],namespace)
    runner=Mock()
    namespace.update(RUN_TRAINING=True,PREFLIGHT_READY=True,WORK=tmp_path,DATASET=tmp_path/"input",STAGED_TOOLS=common.HERE,subprocess=SimpleNamespace(run=runner))
    exec(cells["training"],namespace)
    assert runner.call_count==2
    assert [call.args[0][call.args[0].index("--model")+1] for call in runner.call_args_list]==["yolov8n","yolov8s"]
    assert namespace["NANO_RUN"]!=namespace["SMALL_RUN"]
    assert all(call.kwargs["check"] for call in runner.call_args_list)
    assert "COMPARISON" in cells["export"] and "YOLOv8_COMPLETE_" in cells["export"]
