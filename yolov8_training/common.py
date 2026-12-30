"""Read-only frozen dataset checks and independent YOLOv8 provenance guards."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import time
from zipfile import ZipFile, ZIP_DEFLATED

from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
MANIFEST_SHA = "b1b46f6fb49e5840aada571779d61be94c4ffa03c5379a7115a4cfa9f719cc99"
CLASSES = {0:"With Helmet",1:"Without Helmet"}
EXPECTED = {"train":(373,479,236),"val":(76,91,48),"test":(75,93,44)}
WEIGHTS = {"yolov8n":"f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36",
           "yolov8s":"1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a"}

def digest(path):
    h=sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def dump(path,data):
    Path(path).write_text(json.dumps(data,indent=2,default=str)+"\n",encoding="utf-8")

def verify_dataset(root):
    root=Path(root).resolve()
    if digest(root/"manifest.json")!=MANIFEST_SHA:raise ValueError("Frozen manifest checksum mismatch")
    meta=yaml.safe_load((root/"dataset.yaml").read_text())
    if meta.get("names")!=CLASSES or any(meta.get(s)!=f"images/{s}" for s in EXPECTED):
        raise ValueError("Dataset YAML class mapping or split paths changed")
    rows=json.loads((root/"manifest.json").read_text())["samples"]
    groups={};pixels=set();totals={}
    for row in rows:
        split=row["split"]
        if split is None:continue
        if split not in EXPECTED:raise ValueError("Unknown split")
        group=row["group"]
        if not group or groups.setdefault(group,split)!=split:raise ValueError("Related group crosses splits")
        if row["pixel_sha256"] in pixels:raise ValueError("Duplicate image pixels")
        pixels.add(row["pixel_sha256"])
    for split,expected in EXPECTED.items():
        selected=[r for r in rows if r["split"]==split];names={"images":set(),"labels":set()};counts=Counter()
        for row in selected:
            for kind in ("image","label"):
                name=Path(row[f"source_{kind}"]).name
                if name in names[kind+"s"]:raise ValueError("Repeated filename")
                names[kind+"s"].add(name)
                path=root/(kind+"s")/split/name
                if path.is_symlink() or digest(path)!=row[f"{kind}_sha256"]:raise ValueError(f"File checksum mismatch: {path}")
            image=root/"images"/split/Path(row["source_image"]).name
            label=root/"labels"/split/Path(row["source_label"]).name
            if image.stem!=label.stem:raise ValueError("Image/label stem mismatch")
            with Image.open(image) as im:
                if im.width<1 or im.height<1:raise ValueError("Invalid image dimensions")
                im.verify()
            for line in label.read_text().splitlines():
                fields=line.split()
                if len(fields)!=5 or fields[0] not in ("0","1"):raise ValueError(f"Invalid YOLO class/row: {label}")
                x,y,w,h=map(float,fields[1:])
                if not all(math.isfinite(v) for v in (x,y,w,h)) or min(w,h)<=0 or min(x-w/2,y-h/2)<-1e-6 or max(x+w/2,y+h/2)>1+1e-6:
                    raise ValueError(f"Invalid normalized box: {label}")
                counts[int(fields[0])]+=1
        for kind in names:
            actual={p.name for p in (root/kind/split).iterdir() if p.is_file()}
            if actual!=names[kind]:raise ValueError(f"Unexpected or missing files in {kind}/{split}")
        actual=(len(selected),counts[0],counts[1])
        if actual!=expected:raise ValueError(f"Split counts differ: {split}: {actual}")
        totals[split]={"images":actual[0],"with_helmet":actual[1],"without_helmet":actual[2]}
    return {"manifest_sha256":MANIFEST_SHA,"counts":totals,"files_verified":sum(x[0] for x in EXPECTED.values())*2,
            "held_out_access":"integrity checks only; no held-out inference, training or model selection"}

def selection_yaml(root,path):
    # Explicit train/validation paths only; never copy the original test-bearing YAML.
    root=Path(root).resolve()
    data={"path":str(root),"train":"images/train","val":"images/val","names":CLASSES}
    Path(path).write_text(yaml.safe_dump(data,sort_keys=False),encoding="utf-8")
    return Path(path)

def stage_selection_data(source, output, validation_only=False):
    # Ultralytics writes label caches even when image cache=False. Work only on copies.
    import shutil
    source=Path(source).resolve();output=Path(output).resolve()
    target=output/"selection_dataset"
    target.mkdir(exist_ok=False)
    for split in (["val"] if validation_only else ["train","val"]):
        for kind in ["images","labels"]:
            dest=target/kind/split;dest.mkdir(parents=True)
            for path in sorted((source/kind/split).iterdir()):
                if path.is_file():
                    copied=dest/path.name;shutil.copy2(path,copied)
                    if digest(copied)!=digest(path):raise ValueError("Staged copy checksum mismatch")
    data={"path":str(target),"train":"images/val" if validation_only else "images/train","val":"images/val","names":CLASSES}
    path=output/"selection_data.yaml"
    path.write_text(yaml.safe_dump(data,sort_keys=False),encoding="utf-8")
    dump(output/"selection_file_hashes.json",{p.relative_to(target).as_posix():digest(p) for p in target.rglob("*") if p.is_file()})
    return path

def config_for(name):
    if name not in WEIGHTS:raise ValueError("Only yolov8n or yolov8s is supported")
    path=HERE/"configs"/f"{name}.yaml";config=yaml.safe_load(path.read_text())
    if config["architecture"]!=name or config["pretrained_sha256"]!=WEIGHTS[name]:raise ValueError("Model provenance config mismatch")
    forbidden={"data","device","project","name","exist_ok","resume","model","pretrained","split","save_dir"}
    if forbidden & config["train"].keys():raise ValueError("Launcher controls paths/model/device/split")
    if config["train"]["imgsz"]!=640 or config["train"]["epochs"]>50 or config["train"]["seed"]!=42 or not all(config["train"].get(k) for k in ("val","save","plots")):
        raise ValueError("Unexpected training protocol")
    return config,path

def verify_architecture(model,name,trained=False):
    description=model.model.yaml
    layers=description.get("backbone",[]) + description.get("head",[])
    blocks=[layer[2] for layer in layers]
    expected_width={"yolov8n":.25,"yolov8s":.5}[name]
    if (model.task!="detect" or description.get("depth_multiple")!=.33 or description.get("width_multiple")!=expected_width
            or blocks.count("C2f")!=8 or blocks[-1:]!=["Detect"] or len(layers)!=23):
        raise ValueError("Checkpoint is not the requested YOLOv8 detection architecture")
    if trained and model.names!=CLASSES:raise ValueError("Trained checkpoint class mapping mismatch")

def load_official(name,path=None):
    from ultralytics import YOLO
    path=Path(path or HERE/"pretrained"/f"{name}.pt").resolve()
    if digest(path)!=WEIGHTS[name]:raise ValueError("Official YOLOv8 initialization checksum mismatch; YOLO11/demo weights forbidden")
    model=YOLO(str(path));verify_architecture(model,name)
    return model,path

def environment():
    import torch,ultralytics
    available=torch.cuda.is_available()
    return {"python":platform.python_version(),"torch":torch.__version__,"cuda_build":torch.version.cuda,
            "ultralytics":ultralytics.__version__,"cuda_available":available,
            "gpus":[{"index":i,"name":torch.cuda.get_device_name(i),"total_memory_bytes":torch.cuda.get_device_properties(i).total_memory,
                     "free_memory_bytes":torch.cuda.mem_get_info(i)[0]} for i in range(torch.cuda.device_count())] if available else []}

def fresh_directory(output,dataset):
    output=Path(output).resolve();dataset=Path(dataset).resolve()
    forbidden=[dataset,ROOT/"data",ROOT/"docs",ROOT/"src",ROOT/"backend",ROOT/"frontend",HERE]
    if output in (ROOT,ROOT/"models",ROOT/"models/experiments") or any(output==p or p in output.parents for p in forbidden):
        raise ValueError("Experiment output must be new and outside protected inputs/source")
    if any((parent/"experiment.json").is_file() for parent in output.parents):
        raise ValueError("Do not nest an experiment inside an existing experiment")
    output.mkdir(parents=True,exist_ok=False)
    return output

def inventory(output):
    output=Path(output)
    return {p.relative_to(output).as_posix():digest(p) for p in output.rglob("*") if p.is_file() and p.suffix not in (".zip",) and p.name not in ("SHA256SUMS.json",) and not {"recovery","selection_dataset"}.intersection(p.relative_to(output).parts)}

def export_zip(output,name="experiment_export.zip"):
    output=Path(output);target=output/name
    if target.exists():raise FileExistsError(target)
    dump(output/"SHA256SUMS.json",inventory(output))
    with ZipFile(target,"x",ZIP_DEFLATED) as z:
        for p in sorted(output.rglob("*")):
            if p.is_file() and p!=target and p.suffix!=".zip" and not {"recovery","selection_dataset"}.intersection(p.relative_to(output).parts):z.write(p,p.relative_to(output))
    target.with_suffix(".zip.sha256").write_text(digest(target)+"  "+target.name+"\n")
    return target
