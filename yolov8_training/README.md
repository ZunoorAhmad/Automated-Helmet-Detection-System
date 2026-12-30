# Independent YOLOv8 experiment tools

Read ../docs/validation/yolov8/YOLOV8_TRAINING_PLAN.md and UNIVERSITY_COMPLIANCE.md. Production application remains unchanged. No training has been performed. Official YOLOv8n/s initialization lives under pretrained with pinned release provenance; these are not helmet-trained models.

Safe checks from project root:

```powershell
.\.venv-demo\Scripts\python.exe -m yolov8_training.train --model yolov8n --preflight
.\.venv-demo\Scripts\python.exe -m yolov8_training.train --model yolov8s --preflight
```

No pip/install command runs automatically. Existing local Ultralytics8.4.250 supports both. Kaggle may require an approved dependency change; never silently replace its CUDA PyTorch. Use Kaggle_YOLOv8.ipynb with extracted private dataset/tools inputs; mount paths are discovered. All execution switches default False. Run training only after authorization and successful actual GPU preflight. No CPU fallback. Unique experiment outputs and staged data copies preserve originals. Comparison evaluates validation only; no held-out test evaluator is exposed.

Package contents:common.py,train.py,compare.py,configs/yolov8n.yaml,configs/yolov8s.yaml,requirements.txt,Kaggle_YOLOv8.ipynb,pretrained/provenance.json and the two pinned .pt files. Include __init__.py. Do not include __pycache__ or the existing application/model/data trees in the tools upload. Frozen Cloud v2 is attached separately. No existing YOLO11 initialization or checkpoint may substitute for these weights.

The future training runner saves model/checkpoint/CSV/plots/logs/provenance and every5epoch snapshots. Read the plan's persistence caveats; /kaggle/working is not independently verified persistent storage. The final experiment ZIP excludes staged input datasets; retain the original frozen dataset separately.
