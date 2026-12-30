"""Verified application model registry; historical checkpoints remain immutable."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DEFAULT_MODEL="yolov8s"
MODELS={
 "yolov8s":{"architecture":"Ultralytics YOLOv8s","path":ROOT/"models/experiments/yolov8s_cloud_v2_20261229T213751Z_6846b928/training/weights/best.pt",
  "sha256":"735946354b3b1d5baca79d80a2ddf91e71e6470e4a64f0fbf555e1fd07fdc1cd",
  "training":{"epochs":40,"best_epoch":30,"device":"Tesla T4 GPU 0","image_size":640,"batch":8,"seed":42},
  "evaluation":{"split":"held-out comparison","images":75,"precision":.7171001075476344,"recall":.8218475073313782,"ap50":.7828803198276932,"ap50_95":.447006888611456}},
 "yolov8n":{"architecture":"Ultralytics YOLOv8n","path":ROOT/"models/experiments/yolov8n_cloud_v2_20261229T213751Z_6846b928/training/weights/best.pt",
  "sha256":"d3f4b718daaa9623b48ca71abc47b355e2bc06bc2ab9a376391fd0cb652e66d6",
  "training":{"epochs":35,"best_epoch":25,"device":"Tesla T4 GPU 0","image_size":640,"batch":8,"seed":42},
  "evaluation":{"split":"held-out comparison","images":75,"precision":.7500683764125218,"recall":.8424412473457485,"ap50":.7665086616102449,"ap50_95":.43129559109028304}},
 "yolo11n":{"architecture":"Ultralytics YOLO11n","path":ROOT/"models/experiments/yolo11n_cloud_v2_baseline_20261221_r01/best.pt",
  "sha256":"3ceac7e394aff070acbdfecd2108851dd5f7aca1747acd6ecd52f75d34d3e242",
  "training":{"epochs":87,"best_epoch":67,"device":"Tesla T4 GPU 0","image_size":640,"batch":54,"seed":42},
  "evaluation":{"split":"held-out comparison","images":75,"precision":.7830420493713579,"recall":.7537806989633525,"ap50":.7414480413522826,"ap50_95":.43232624543164927}}
}

def spec_for(path):
    path=Path(path).resolve()
    return next(((name,spec) for name,spec in MODELS.items() if spec["path"].resolve()==path),(None,None))
