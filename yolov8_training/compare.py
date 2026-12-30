"""Compare completed YOLOv8n/s runs on validation only, never held-out test."""
from argparse import ArgumentParser
from pathlib import Path
import json
import os
os.environ["YOLO_AUTOINSTALL"]="false"
import statistics
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from yolov8_training.common import (ROOT,CLASSES,WEIGHTS,MANIFEST_SHA,verify_dataset,verify_architecture,
                                   digest,dump,stage_selection_data,fresh_directory,environment,export_zip)

def completed(run,architecture):
    run=Path(run).resolve();metadata=json.loads((run/"experiment.json").read_text())
    if metadata.get("status")!="completed" or metadata.get("architecture")!=architecture or metadata.get("manifest_sha256")!=MANIFEST_SHA or metadata.get("pretrained_sha256")!=WEIGHTS[architecture] or metadata.get("test_evaluation") is not False:
        raise ValueError("Requires a completed provenance-verified YOLOv8 run")
    checkpoint=run/"training/weights/best.pt"
    if digest(checkpoint)!=metadata["artifacts"].get("training/weights/best.pt"):raise ValueError("Best checkpoint checksum mismatch")
    return metadata,checkpoint

def comparable(a,b):
    first={k:v for k,v in a["training"].items() if k!="batch"}
    second={k:v for k,v in b["training"].items() if k!="batch"}
    if first!=second:raise ValueError("Training protocols differ beyond permitted batch adjustment")
    if a["training"]["batch"]!=b["training"]["batch"] and not (a.get("batch_override_reason") or b.get("batch_override_reason")):
        raise ValueError("Different batches require documented GPU-memory reason")
    for key in ("ultralytics","torch"):
        if a["environment"][key]!=b["environment"][key]:raise ValueError("Training software differs; comparison is not controlled")

def class_metrics(metrics):
    per_class={}
    for index,cls in enumerate(metrics.box.ap_class_index):
        p,r,ap50,ap=map(float,metrics.box.class_result(index))
        per_class[CLASSES[int(cls)]]={"precision":p,"recall":r,"AP50":ap50,"AP50-95":ap,"F1":2*p*r/(p+r) if p+r else 0.}
    if set(per_class)!=set(CLASSES.values()):raise ValueError("Missing class validation metrics")
    return {"precision":float(metrics.box.mp),"recall":float(metrics.box.mr),"mAP50":float(metrics.box.map50),"mAP50-95":float(metrics.box.map),
            "macro_F1":statistics.mean(v["F1"] for v in per_class.values()),"per_class":per_class}

def benchmark(model,images,device,repeats=30):
    import torch
    from PIL import Image
    def predict(i):
        with Image.open(images[i%len(images)]) as image:
            rgb=image.convert("RGB")
        if device!="cpu":torch.cuda.synchronize(int(device))
        start=time.perf_counter()
        model.predict(rgb,imgsz=640,conf=.25,iou=.45,device=device,verbose=False)
        if device!="cpu":torch.cuda.synchronize(int(device))
        return (time.perf_counter()-start)*1000
    for i in range(5):predict(i)
    times=[predict(i) for i in range(repeats)]
    return {"samples":repeats,"warmup":5,"median_ms":statistics.median(times),"p95_ms":sorted(times)[int(.95*(len(times)-1))],
            "mean_ms":statistics.mean(times),"model_pipeline_FPS":1000/statistics.mean(times),"scope":"batch1 prediction incl preprocessing/postprocessing; image decode excluded; not browser FPS"}

def evaluate(args):
    from ultralytics import YOLO
    n,np=completed(args.nano,"yolov8n");s,sp=completed(args.small,"yolov8s");comparable(n,s)
    verification=verify_dataset(args.dataset);env=environment()
    if args.device!="cpu" and not env["cuda_available"]:raise RuntimeError("Requested CUDA is unavailable")
    out=fresh_directory(args.output,args.dataset);data=stage_selection_data(args.dataset,out,validation_only=True)
    results={"dataset":verification,"environment":env,"split":"val","test_evaluation":False,
             "validation_options":{"imgsz":640,"conf":.001,"iou":.7,"batch":1,"max_det":300},"models":{}}
    images=sorted((out/"selection_dataset/images/val").glob("*.png"))
    for name,checkpoint,meta in [("yolov8n",np,n),("yolov8s",sp,s)]:
        start=time.perf_counter();model=YOLO(str(checkpoint));load_ms=(time.perf_counter()-start)*1000
        verify_architecture(model,name,trained=True)
        metrics=model.val(data=str(data),split="val",imgsz=640,conf=.001,iou=.7,batch=1,max_det=300,
                          device=args.device,plots=True,save_json=True,save_txt=True,save_conf=True,
                          project=str(out),name=name,exist_ok=False)
        matrix=metrics.confusion_matrix.matrix.tolist()
        item=class_metrics(metrics);item.update(checkpoint_sha256=digest(checkpoint),model_load_ms=load_ms,
                 confusion_matrix=matrix,confusion_matrix_axes="rows predicted, columns true, final index background",
                 validator_speed_ms=metrics.speed,latency=benchmark(model,images,args.device),
                 training=meta["training"],batch_adjustment_reason=meta.get("batch_override_reason"))
        results["models"][name]=item;dump(out/"comparison.json",results)
    lines=["# YOLOv8 validation comparison", "", "Validation only. F1 uses the validator's common best-mean-F1 operating point; macro-F1 is the mean of per-class F1, not F1 of macro P/R.","",
           "| Model | Precision | Recall | mAP50 | mAP50-95 | Macro F1 | Median ms | Pipeline FPS |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,item in results["models"].items():
        values=[item[k] for k in ("precision","recall","mAP50","mAP50-95","macro_F1")]
        lines.append("| "+name+" | "+" | ".join(f"{v:.6f}" for v in values)+f" | {item['latency']['median_ms']:.2f} | {item['latency']['model_pipeline_FPS']:.2f} |")
        lines.extend(["",f"## {name} per class",json.dumps(item["per_class"],indent=2),""])
    (out/"COMPARISON.md").write_text("\n".join(lines),encoding="utf-8");export_zip(out)
    return results

def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--nano",type=Path,required=True);parser.add_argument("--small",type=Path,required=True)
    parser.add_argument("--dataset",type=Path,default=ROOT/"data/processed/helmet_detection_cloud_v2")
    parser.add_argument("--output",type=Path,required=True);parser.add_argument("--device",choices=["cpu","0"],default="cpu")
    evaluate(parser.parse_args())
if __name__=="__main__":main()
