"""Explicitly authorized, one-protocol held-out comparison. Never trains or deploys."""
from argparse import ArgumentParser
from datetime import datetime,timezone
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile
from collections import Counter
import io,json,math,os,shutil,statistics,sys,time
os.environ["YOLO_AUTOINSTALL"]="false"
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from yolov8_training.common import CLASSES,MANIFEST_SHA,WEIGHTS,digest,dump,verify_architecture,environment
from yolov8_training.compare import class_metrics
import yaml

ROOT=Path(__file__).resolve().parents[1]
ZIP_SHA="d0947e7645e79fbbcc1cc9dbd1d52784b6cb84fd9add96c88a5c3031d997dfdb"
BASELINE=ROOT/"models/experiments/yolo11n_cloud_v2_baseline_20261221_r01/best.pt"
BASE_SHA="3ceac7e394aff070acbdfecd2108851dd5f7aca1747acd6ecd52f75d34d3e242"
BEST={"yolov8n":"d3f4b718daaa9623b48ca71abc47b355e2bc06bc2ab9a376391fd0cb652e66d6",
      "yolov8s":"735946354b3b1d5baca79d80a2ddf91e71e6470e4a64f0fbf555e1fd07fdc1cd"}
OPTIONS={"imgsz":640,"conf":.001,"iou":.7,"max_det":300,"batch":1,"device":"cpu","half":False,"augment":False}

def required(path):
    if not Path(path).is_file():raise FileNotFoundError(f"MISSING REQUIRED ARTIFACT: {path}")

def recover(bundle,output):
    required(bundle)
    if digest(bundle)!=ZIP_SHA:raise ValueError("Completed ZIP SHA-256 mismatch")
    found={};comparison=None
    with ZipFile(bundle) as outer:
        if outer.testzip():raise ValueError("Outer ZIP CRC failed")
        for member in outer.namelist():
            if not member.endswith(".zip"):continue
            if member+".sha256" not in outer.namelist():raise FileNotFoundError(f"MISSING: {bundle}!{member}.sha256")
            payload=outer.read(member)
            if sha256(payload).hexdigest()!=outer.read(member+".sha256").decode().split()[0]:raise ValueError("Nested ZIP SHA mismatch")
            with ZipFile(io.BytesIO(payload)) as inner:
                if inner.testzip():raise ValueError("Nested ZIP CRC failed")
                if "SHA256SUMS.json" not in inner.namelist():raise FileNotFoundError(f"MISSING: {member}!SHA256SUMS.json")
                hashes=json.loads(inner.read("SHA256SUMS.json"))
                for name,expected in hashes.items():
                    if name not in inner.namelist():raise FileNotFoundError(f"MISSING: {member}!{name}")
                    if sha256(inner.read(name)).hexdigest()!=expected:raise ValueError(f"Nested payload mismatch: {member}!{name}")
                if "experiment.json" in inner.namelist():
                    for name in ["experiment.json","requested_config.json","frozen_manifest.json","console.log","training/args.yaml","training/results.csv","training/weights/best.pt","training/weights/last.pt"]:
                        if name not in inner.namelist():raise FileNotFoundError(f"MISSING: {member}!{name}")
                    meta=json.loads(inner.read("experiment.json"));arch=meta.get("architecture")
                    if arch not in BEST or meta.get("status")!="completed" or meta.get("manifest_sha256")!=MANIFEST_SHA or meta.get("pretrained_sha256")!=WEIGHTS[arch]:raise ValueError("Experiment provenance mismatch")
                    if sha256(inner.read("training/weights/best.pt")).hexdigest()!=BEST[arch]:raise ValueError("Best checkpoint mismatch")
                    destination=output/"recovered"/arch
                    found[arch]={"metadata":meta,"checkpoint":str(destination/"training/weights/best.pt")}
                elif "comparison.json" in inner.namelist():
                    destination=output/"recovered/validation_comparison";comparison=json.loads(inner.read("comparison.json"))
                else:raise ValueError("Unknown nested archive")
                destination.mkdir(parents=True,exist_ok=False)
                for name in inner.namelist():
                    if not (destination/name).resolve().is_relative_to(destination.resolve()):raise ValueError("Unsafe archive path")
                inner.extractall(destination)
    if set(found)!=set(BEST):raise FileNotFoundError("MISSING ARCHIVED MODEL: "+str(set(BEST)-set(found)))
    if comparison is None:raise FileNotFoundError("MISSING ARCHIVED VALIDATION comparison.json")
    return found,comparison

def validate_labels(text,path):
    rows=[]
    for line in text.splitlines():
        f=line.split()
        if len(f)!=5 or f[0] not in ("0","1"):raise ValueError(f"Invalid label: {path}")
        cls=int(f[0]);x,y,w,h=map(float,f[1:])
        if not all(math.isfinite(v) for v in (x,y,w,h)) or min(w,h)<=0 or min(x-w/2,y-h/2)<-1e-6 or max(x+w/2,y+h/2)>1+1e-6:raise ValueError(f"Invalid box: {path}")
        rows.append((cls,[x-w/2,y-h/2,x+w/2,y+h/2]))
    return rows

def stage_test(source,output):
    from PIL import Image
    if digest(source/"manifest.json")!=MANIFEST_SHA:raise ValueError("Frozen manifest mismatch")
    meta=yaml.safe_load((source/"dataset.yaml").read_text())
    if meta.get("names")!=CLASSES or meta.get("test")!="images/test":raise ValueError("Test YAML/mapping mismatch")
    records=[r for r in json.loads((source/"manifest.json").read_text())["samples"] if r["split"]=="test"]
    if len(records)!=75:raise ValueError("Expected 75 held-out images")
    groups={}
    for row in json.loads((source/"manifest.json").read_text())["samples"]:
        if row["split"] is not None and groups.setdefault(row["group"],row["split"])!=row["split"]:raise ValueError("Related group crosses splits")
    counts=Counter();names={"images":set(),"labels":set()};target=output/"inputs"
    for split in ("train","val","test"):
        for kind in names:(target/kind/split).mkdir(parents=True,exist_ok=False)
    for row in records:
        for kind in ("image","label"):
            name=Path(row[f"source_{kind}"]).name;path=source/(kind+"s")/"test"/name;required(path)
            if name in names[kind+"s"]:raise ValueError("Duplicate test basename")
            names[kind+"s"].add(name)
            if digest(path)!=row[kind+"_sha256"]:raise ValueError(f"Test checksum mismatch: {path}")
            shutil.copy2(path,target/(kind+"s")/"test"/name)
        image=target/"images/test"/Path(row["source_image"]).name;label=target/"labels/test"/Path(row["source_label"]).name
        if image.stem!=label.stem:raise ValueError("Test image-label mismatch")
        with Image.open(image) as im:im.verify()
        for cls,_ in validate_labels(label.read_text(),label):counts[cls]+=1
    for kind in names:
        if {p.name for p in (source/kind/"test").iterdir() if p.is_file()}!=names[kind]:raise ValueError("Unexpected test directory contents")
    if counts!={0:93,1:44}:raise ValueError("Test object counts differ")
    # Empty train/val directories satisfy required YAML keys, but cannot supply training data.
    data={"path":str(target.resolve()),"train":"images/train","val":"images/val","test":"images/test","names":CLASSES}
    path=output/"held_out_data.yaml";path.write_text(yaml.safe_dump(data,sort_keys=False))
    dump(output/"test_inputs.json",{"images":75,"objects":137,"classes":dict(counts),"source_manifest_sha256":MANIFEST_SHA,"records":records})
    return path,target

def overlap(a,b):
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=lambda r:max(0,r[2]-r[0])*max(0,r[3]-r[1])
    return intersection/max(1e-15,area(a)+area(b)-intersection)

def fixed_point(target,predictions):
    # Frozen before inference: confidence .25, class-independent greedy IoU .50 matching.
    matrix=[[0,0,0] for _ in range(3)]
    for label in sorted((target/"labels/test").glob("*.txt")):
        truth=validate_labels(label.read_text(),label);pred=[];path=predictions/(label.stem+".txt")
        if path.exists():
            for line in path.read_text().splitlines():
                cls,x,y,w,h,score=map(float,line.split())
                if score>=.25:pred.append((int(cls),[x-w/2,y-h/2,x+w/2,y+h/2]))
        pairs=sorted([(overlap(p[1],t[1]),pi,ti) for pi,p in enumerate(pred) for ti,t in enumerate(truth) if overlap(p[1],t[1])>=.5],reverse=True)
        used_p=set();used_t=set()
        for _,pi,ti in pairs:
            if pi not in used_p and ti not in used_t:
                matrix[pred[pi][0]][truth[ti][0]]+=1;used_p.add(pi);used_t.add(ti)
        for pi,p in enumerate(pred):
            if pi not in used_p:matrix[p[0]][2]+=1
        for ti,t in enumerate(truth):
            if ti not in used_t:matrix[2][t[0]]+=1
    per={}
    for cls,name in CLASSES.items():
        tp=matrix[cls][cls];fp=sum(matrix[cls])-tp;fn=sum(row[cls] for row in matrix)-tp
        p=tp/(tp+fp) if tp+fp else 0.;r=tp/(tp+fn) if tp+fn else 0.
        per[name]={"TP":tp,"FP":fp,"FN":fn,"precision":p,"recall":r,"F1":2*p*r/(p+r) if p+r else 0.}
    return {"confidence":.25,"matching_iou":.5,"class_independent_matching":True,"matrix":matrix,"per_class":per,
            "macro_precision":statistics.mean(x["precision"] for x in per.values()),"macro_recall":statistics.mean(x["recall"] for x in per.values())}

def timing(models,images):
    from PIL import Image
    timings={name:[] for name in models};names=list(models)
    for name in names:
        for image in images[:5]:models[name].predict(image,imgsz=640,conf=.25,iou=.7,max_det=300,device="cpu",half=False,verbose=False)
    for i,path in enumerate(images[:30]):
        with Image.open(path) as im:frame=im.convert("RGB")
        order=names[i%3:]+names[:i%3]
        for name in order:
            start=time.perf_counter();models[name].predict(frame,imgsz=640,conf=.25,iou=.7,max_det=300,device="cpu",half=False,verbose=False)
            timings[name].append((time.perf_counter()-start)*1000)
    return {name:{"samples":len(t),"warmup":5,"mean_ms":statistics.mean(t),"median_ms":statistics.median(t),"p95_ms":sorted(t)[math.ceil(.95*len(t))-1],"pipeline_FPS":1000/statistics.mean(t),"scope":"CPU batch1 preprocessing+predict+postprocess, decode excluded; not browser FPS"} for name,t in timings.items()}

def run(args):
    if not args.authorize_held_out:raise ValueError("Explicit --authorize-held-out required")
    required(BASELINE);required(args.dataset/"manifest.json");required(args.dataset/"dataset.yaml")
    if digest(BASELINE)!=BASE_SHA:raise ValueError("Frozen production checkpoint mismatch")
    if args.output.exists():raise FileExistsError(args.output)
    args.output.mkdir(parents=True,exist_ok=False);out=args.output.resolve()
    protected={}
    for base in [args.dataset,ROOT/"docs/validation/final_model",ROOT/"src",ROOT/"backend",ROOT/"frontend/src"]:
        for p in base.rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts:protected[str(p.resolve())]=digest(p)
    protected[str(BASELINE.resolve())]=BASE_SHA;protected[str(args.bundle.resolve())]=ZIP_SHA
    dump(out/"protected_before.json",protected)
    recovered,validation=recover(args.bundle,out)
    from ultralytics import YOLO
    checkpoints={name:Path(item["checkpoint"]) for name,item in recovered.items()};checkpoints["yolo11n"]=BASELINE
    models={}
    for name,path in checkpoints.items():
        model=YOLO(str(path))
        if model.task!="detect" or model.names!=CLASSES:raise ValueError(f"Wrong task/class names: {name}")
        if name in BEST:verify_architecture(model,name,trained=True)
        models[name]=model
    env=environment()
    if env["ultralytics"]!="8.4.250":raise ValueError("Unexpected runtime version")
    protocol={"frozen_before_inference_utc":datetime.now(timezone.utc).isoformat(),"authorized_models":{name:{"checkpoint":str(path),"sha256":digest(path)} for name,path in checkpoints.items()},
              "evaluation_split":"test","expected_images":75,"expected_objects":137,"classes":CLASSES,"manifest_sha256":MANIFEST_SHA,"archive_sha256":ZIP_SHA,"validation_options":OPTIONS,
              "fixed_operating_point":{"confidence":.25,"matching_iou":.5,"class_independent_matching":True},"ranking_primary":"mAP50-95; report class safety tradeoffs and speed separately",
              "benchmark":{"warmup":5,"samples":30,"image_selection":"first30 test filenames sorted","order":"rotating three-model interleave","confidence":.25,"nms_iou":.7},
              "environment":env,"training":False,"threshold_tuning":False,"source_sha256":digest(Path(__file__)),
              "statistical_limit":"Authorized three-model test comparison may guide selection. It is not an independent final estimate after such selection; historical YOLO11 test use already occurred."}
    with (out/"PROTOCOL.json").open("x") as f:json.dump(protocol,f,indent=2)
    protocol_sha=digest(out/"PROTOCOL.json");(out/"PROTOCOL.sha256").write_text(protocol_sha+"\n")
    data,target=stage_test(args.dataset,out)
    results={"protocol_sha256":protocol_sha,"status":"running","models":{},"environment":env,"test_images":75,"test_objects":137,"original_official_reports_unchanged":True}
    for name,model in models.items():
        metrics=model.val(data=str(data),split="test",plots=True,save_json=False,save_txt=True,save_conf=True,
                          project=str(out/"evaluations"),name=name,exist_ok=False,workers=0,**OPTIONS)
        item=class_metrics(metrics);item.update(checkpoint_sha256=digest(checkpoints[name]),confusion_matrix=metrics.confusion_matrix.matrix.tolist(),validator_speed_ms=metrics.speed,
              fixed_point=fixed_point(target,Path(metrics.save_dir)/"labels"))
        results["models"][name]=item;dump(out/"comparison.json",results)
    measured=timing(models,sorted((target/"images/test").glob("*.png")))
    for name,item in measured.items():results["models"][name]["timing"]=item
    for path,h in protected.items():
        if digest(path)!=h:raise ValueError(f"Protected input changed: {path}")
    if digest(out/"PROTOCOL.json")!=protocol_sha:raise ValueError("Frozen protocol changed")
    results.update(status="completed",completed_at_utc=datetime.now(timezone.utc).isoformat(),protection_checks={"files":len(protected),"changed":[]})
    dump(out/"comparison.json",results)
    print(json.dumps(results,indent=2));return results

def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--authorize-held-out",action="store_true")
    parser.add_argument("--bundle",type=Path,default=ROOT/"submission/YOLOv8_COMPLETE_20261229T213751Z_6846b928.zip")
    parser.add_argument("--dataset",type=Path,default=ROOT/"data/processed/helmet_detection_cloud_v2")
    parser.add_argument("--output",type=Path,required=True)
    run(parser.parse_args())
if __name__=="__main__":main()
