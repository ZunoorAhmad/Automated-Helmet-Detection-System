"""Independent YOLOv8 launcher. Default is verification only; --train is explicit."""
from argparse import ArgumentParser
from datetime import datetime,timezone
from pathlib import Path
import csv
import os
os.environ["YOLO_AUTOINSTALL"]="false"
import shutil
import logging
import sys

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from yolov8_training.common import (ROOT,HERE,WEIGHTS,config_for,verify_dataset,load_official,environment,
                                   digest,dump,stage_selection_data,fresh_directory,inventory,export_zip)

def execute(args):
    config,config_path=config_for(args.model)
    if args.batch is not None:
        if args.batch<1 or not args.batch_reason:raise ValueError("Batch override requires positive size and memory-based --batch-reason")
        config["train"]["batch"]=args.batch
    dataset=args.dataset.resolve();report=verify_dataset(dataset)
    model,weights=load_official(args.model,args.pretrained)
    env=environment()
    if env["ultralytics"]!="8.4.250":raise ValueError("Runtime version differs; obtain approval before dependency installation")
    blockers=[] if env["cuda_available"] else ["No NVIDIA CUDA GPU allocated; CPU training forbidden"]
    preflight={"architecture":args.model,"dataset":report,"environment":env,"pretrained":str(weights),
               "pretrained_sha256":digest(weights),"training":config["train"],"training_started":False,
               "ready_for_gpu_training":not blockers,"blockers":blockers}
    if args.report:
        report_path=args.report.resolve()
        if dataset==report_path or dataset in report_path.parents or ROOT/"data" in report_path.parents:
            raise ValueError("Verification report must be outside frozen dataset directories")
        if args.report.exists():raise FileExistsError("Do not overwrite a previous verification report")
        args.report.parent.mkdir(parents=True,exist_ok=True);dump(args.report,preflight)
    print(__import__("json").dumps(preflight,indent=2),flush=True)
    if not args.train:return preflight
    if blockers:raise RuntimeError("; ".join(blockers))
    if args.output is None:raise ValueError("Training requires a unique --output directory")
    output=fresh_directory(args.output,dataset)
    stage_selection_data(dataset,output)
    shutil.copy2(dataset/"manifest.json",output/"frozen_manifest.json")
    dump(output/"requested_config.json",config)
    source={p.relative_to(ROOT).as_posix():digest(p) for p in HERE.rglob("*") if p.is_file() and p.suffix in (".py",".yaml",".ipynb")}
    metadata={"status":"running","architecture":args.model,"started_at_utc":datetime.now(timezone.utc).isoformat(),
              "manifest_sha256":report["manifest_sha256"],"pretrained_sha256":digest(weights),
              "pretrained_source":f"https://github.com/ultralytics/assets/releases/download/v8.3.0/{args.model}.pt",
              "environment":env,"training":config["train"],"device":0,"batch_override_reason":args.batch_reason,
              "config_source_sha256":digest(config_path),"code_sha256":source,"test_evaluation":False}
    dump(output/"experiment.json",metadata)
    def snapshot(trainer):
        if (trainer.epoch+1)%5==0:
            # Optimizer-bearing epoch-time checkpoints, not just stripped end-of-run weights.
            dump(output/"progress.json",{"completed_epoch":trainer.epoch+1,"status":"epoch_snapshot","test_evaluation":False})
            recovery=output/"recovery";recovery.mkdir(exist_ok=True)
            export_zip(output,f"recovery/epoch_{trainer.epoch+1:03d}.zip")
    model.add_callback("on_model_save",snapshot)
    from ultralytics.utils import LOGGER
    log_handler=logging.FileHandler(output/"console.log",encoding="utf-8")
    LOGGER.addHandler(log_handler)
    try:
        model.train(data=str(output/"selection_data.yaml"),project=str(output),name="training",exist_ok=False,
                    device=0,resume=False,**config["train"])
        required=[output/"training"/f for f in ("weights/best.pt","weights/last.pt","args.yaml","results.csv")]
        if not all(p.is_file() for p in required):raise RuntimeError("Missing required training artifacts")
        with (output/"training/results.csv").open() as f:rows=list(csv.DictReader(f))
        if not rows:raise RuntimeError("Training produced no epoch metrics")
        metadata.update(status="completed",epochs_completed=len(rows),
                        actual_batch=getattr(model.trainer,"batch_size",None),
                        amp_actual=bool(getattr(model.trainer,"amp",False)),
                        best_epoch=getattr(getattr(model.trainer,"stopper",None),"best_epoch",None))
    except BaseException as exc:
        metadata.update(status="failed_or_interrupted",error=repr(exc));raise
    finally:
        LOGGER.removeHandler(log_handler);log_handler.close()
        metadata["finished_at_utc"]=datetime.now(timezone.utc).isoformat()
        metadata["artifacts"]={k:v for k,v in inventory(output).items() if k!="experiment.json"}
        dump(output/"experiment.json",metadata)
        export_zip(output)
    return metadata

def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=list(WEIGHTS),required=True)
    parser.add_argument("--dataset",type=Path,default=ROOT/"data/processed/helmet_detection_cloud_v2")
    parser.add_argument("--pretrained",type=Path)
    parser.add_argument("--preflight",action="store_true",help="Verification only (also the default)")
    parser.add_argument("--train",action="store_true",help="Explicit GPU-only training authorization switch")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--report",type=Path)
    parser.add_argument("--batch",type=int)
    parser.add_argument("--batch-reason")
    args=parser.parse_args()
    if args.train and args.preflight:parser.error("Choose preflight or training, not both")
    execute(args)
if __name__=="__main__":main()
