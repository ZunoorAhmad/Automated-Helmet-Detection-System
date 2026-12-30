# YOLOv8 validation comparison

Validation only. F1 uses the validator's common best-mean-F1 operating point; macro-F1 is the mean of per-class F1, not F1 of macro P/R.

| Model | Precision | Recall | mAP50 | mAP50-95 | Macro F1 | Median ms | Pipeline FPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| yolov8n | 0.701445 | 0.721726 | 0.750139 | 0.443533 | 0.708713 | 11.11 | 73.43 |

## yolov8n per class
{
  "With Helmet": {
    "precision": 0.7809867359077659,
    "recall": 0.7142857142857143,
    "AP50": 0.7989653266418649,
    "AP50-95": 0.49426453986436797,
    "F1": 0.7461485275587932
  },
  "Without Helmet": {
    "precision": 0.6219038731132537,
    "recall": 0.7291666666666666,
    "AP50": 0.7013117504886344,
    "AP50-95": 0.3928006781187948,
    "F1": 0.6712774215607544
  }
}

| yolov8s | 0.715449 | 0.760860 | 0.759747 | 0.450768 | 0.737455 | 12.96 | 66.69 |

## yolov8s per class
{
  "With Helmet": {
    "precision": 0.762930785136714,
    "recall": 0.8133875028712868,
    "AP50": 0.8226453119611506,
    "AP50-95": 0.5185251912128915,
    "F1": 0.7873516039329645
  },
  "Without Helmet": {
    "precision": 0.6679674183790406,
    "recall": 0.7083333333333334,
    "AP50": 0.696848881227722,
    "AP50-95": 0.3830112796291764,
    "F1": 0.6875584241740892
  }
}
