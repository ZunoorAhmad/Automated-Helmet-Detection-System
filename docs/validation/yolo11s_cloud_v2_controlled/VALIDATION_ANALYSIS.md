# YOLO11s controlled comparison

**Completed on 27 December 2026.** YOLO11s early-stopped after 59 epochs, with its best checkpoint at epoch 39. The YOLO11n baseline finished at epoch 87 and peaked at epoch 67. Both used the frozen Cloud v2 split. The held-out test set was excluded from training and evaluation. The model-selection record, deployed checkpoint, and baseline artifacts were preserved.

[Training notebook](https://www.kaggle.com/code/zunoorahmad19/helmet-yolo11s-cloud-v2-controlled-20261227/edit) · [Experiment metadata](../../../models/experiments/yolo11s_cloud_v2_controlled_20261227_r01/experiment.json) · [Baseline analysis](../yolo11n_cloud_v2_baseline/VALIDATION_ANALYSIS.md)

## Validation results

Separate validation used the 76-image validation split, with 91 With Helmet and 48 Without Helmet labels. Precision and recall below are the operating points reported by Ultralytics for each model. The fixed-confidence comparison is reported separately.

| Class | Model | Precision | Recall | AP50 | AP50–95 |
| --- | --- | ---: | ---: | ---: | ---: |
| All classes | YOLO11n | 75.09% | 71.46% | 78.79% | 45.78% |
| All classes | YOLO11s | 77.23% | 69.05% | 72.86% | 42.97% |
| With Helmet | YOLO11n | 76.63% | 72.08% | 80.72% | 49.04% |
| With Helmet | YOLO11s | 82.35% | 71.43% | 77.79% | 48.57% |
| Without Helmet | YOLO11n | 73.55% | 70.83% | 76.86% | 42.52% |
| Without Helmet | YOLO11s | 72.12% | 66.67% | 67.94% | 37.38% |

| YOLO11s minus YOLO11n | Precision | Recall | AP50 | AP50–95 |
| --- | ---: | ---: | ---: | ---: |
| All classes | +2.14 pp | −2.41 pp | −5.93 pp | −2.80 pp |
| With Helmet | +5.72 pp | −0.65 pp | −2.94 pp | −0.47 pp |
| Without Helmet | −1.43 pp | −4.17 pp | −8.93 pp | −5.14 pp |

Without Helmet had the weaker precision and recall in YOLO11s. The YOLO11s peak mean F1 was 73.2% at confidence 0.522, versus 73.5% at 0.584 for the baseline. A second T4 validation reproduced the original precision, recall, and AP values for every row.

[Original completion summary](../../../models/experiments/yolo11s_cloud_v2_controlled_20261227_r01/original-completion-summary.json) · [Restored validation metrics](../../../models/experiments/yolo11s_cloud_v2_controlled_20261227_r01/validation-metrics.json) · [PR curve](../../../models/experiments/yolo11s_cloud_v2_controlled_20261227_r01/validation-plots/BoxPR_curve.svg) · [F1 curve](../../../models/experiments/yolo11s_cloud_v2_controlled_20261227_r01/validation-plots/BoxF1_curve.svg) · [Confusion matrix](../../../models/experiments/yolo11s_cloud_v2_controlled_20261227_r01/validation-plots/confusion_matrix.svg) · [Normalized confusion matrix](../../../models/experiments/yolo11s_cloud_v2_controlled_20261227_r01/validation-plots/confusion_matrix_normalized.svg)

### Losses

| YOLO11s epoch | Train box | Train classification | Train DFL | Validation box | Validation classification | Validation DFL | In-training mAP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 39, best | 0.98915 | 0.60909 | 1.10539 | 1.37087 | 1.06099 | 1.33894 | 43.75% |
| 59, last | 0.78469 | 0.48164 | 0.99994 | 1.43229 | 1.12219 | 1.43779 | 43.11% |

All three training losses fell from epoch 39 to epoch 59 while the corresponding validation losses rose. That divergence is consistent with diminished generalization over the final 20 epochs. The in-training metrics and separate validation measured the checkpoint under different validation execution conditions.

[Epoch metrics](../../../models/experiments/yolo11s_cloud_v2_controlled_20261227_r01/results.csv) · [Training curves](../../../models/experiments/yolo11s_cloud_v2_controlled_20261227_r01/training-plots/results.svg)

### Fixed-confidence image audit

Both checkpoints were audited locally in FP32 at 640 px, confidence 0.584, NMS IoU 0.70, and same-class matching IoU 0.50. Predictions down to confidence 0.05 were retained for diagnostics. A small object has a scaled box square-root area under 32 px. A crowded image has at least four labels. The crowded subset covers six images.

| Measure | YOLO11n | YOLO11s |
| --- | ---: | ---: |
| Correct matches | 96/139 (69.06%) | 93/139 (66.91%) |
| With Helmet matches | 64/91 (70.33%) | 63/91 (69.23%) |
| Without Helmet matches | 32/48 (66.67%) | 30/48 (62.50%) |
| False positives against supplied labels | 31 | 26 |
| False negatives against supplied labels | 43 | 46 |
| Class swaps | 5 | 2 |
| Localization errors | 1 | 1 |
| Small-object matches | 7/18 (38.89%) | 8/18 (44.44%) |
| Crowded-scene matches | 22/37 (59.46%) | 28/37 (75.68%) |

The overall match rate fell 2.16 percentage points, With Helmet fell 1.10 points, and Without Helmet fell 4.17 points. The small-object match rate rose 5.56 points and the crowded-scene rate rose 16.22 points. False positives fell by five and false negatives rose by three.

| Validation image | Observed YOLO11s error or comparison |
| --- | --- |
| BikesHelmets180.png | An unmatched Without Helmet prediction scored 0.910 and overlapped the nearest annotation at IoU 0.153. The prediction appears near another visible head. The label scope is ambiguous. |
| BikesHelmets236.png | An unmatched With Helmet prediction scored 0.813 at IoU 0. The image suggests a potentially unannotated helmeted cyclist. |
| BikesHelmets10.png | The model missed a labeled bare-headed rider. |
| BikesHelmets220.png | A With Helmet prediction scored 0.662 and reached IoU 0.482, just below the 0.50 match threshold. |
| BikesHelmets662.png | A With Helmet prediction scored 0.753 at IoU 0.835 against a Without Helmet label on a person with head covering. |
| BikesHelmets411.png | Both models missed a distant helmet at night, with scaled box size 16.8 px by the audit measure. |
| BikesHelmets351.png | YOLO11s matched 7 of 9 labels, versus 5 for YOLO11n. |
| BikesHelmets303.png | YOLO11s matched 5 of 8 labels, versus 4 for YOLO11n. |

The published confusion matrices use Ultralytics validation thresholds. The fixed-confidence audit and visual examples show the error profile at the same threshold for both checkpoints. Possible annotation omissions are observations only.

[Per-image predictions and matches](validation_prediction_audit.json) · [Error cases](validation_error_cases.json) · [Validation contact sheet](validation_error_examples.png)

## Training conditions and resource use

The frozen manifest covers 373 training images with 715 objects, 76 validation images with 139 objects, and 75 held-out images with 137 objects. Both runs used 640 px, effective batch 54, Tesla T4 GPU 0, Ultralytics 8.4.250, PyTorch 2.11.0+cu130, AdamW, three warmup epochs, two workers, seed 42, deterministic mode, AMP, and the same augmentation settings. The baseline obtained batch 54 through AutoBatch. This run used fixed batch 54. The YOLO11s run initialized from the official pretrained `yolo11s.pt` with SHA-256 `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5`.

The learning rate was 0.001, with final factor 0.01 and linear decay. The configured weight decay was 0.0005 and the decayed parameter group used 0.000421875 with nominal batch 64. Both used warmup bias LR 0.1 and warmup momentum 0.8. Shared augmentations were HSV 0.01/0.35/0.25, rotation 8°, translation 0.08, scale 0.25, horizontal flip 0.5, vertical flip 0, mosaic 0.5, close-mosaic 10, and mixup 0.

The smoke test observed skipped optimizer updates at larger AMP loss scales. The full YOLO11s run started at loss scale 64 and completed 413 verified optimizer updates with zero skips. The baseline started with the default scale and recorded zero optimizer updates in its first epoch. This difference in early optimization and the separate Kaggle sessions limit attribution of the result to architecture alone.

| Resource or timing | YOLO11n | YOLO11s |
| --- | ---: | ---: |
| Inference on T4, validation batch 4 | 8.45 ms/image | 11.46 ms/image |
| Preprocessing + inference + postprocessing on T4 | 10.12 ms/image | 13.26 ms/image |
| Peak PyTorch-reserved GPU memory during training | 7.52 GiB | 12.70 GiB |
| Best checkpoint size | 5,511,002 bytes | 19,180,378 bytes |
| Elapsed time recorded in final CSV row | 608.225 s | 608.392 s |

The latency figures are from the original validation runs. YOLO11s inference took 35.7% longer in those measurements. YOLO11s added 3.01 ms/image for inference and 3.14 ms/image across the three timed stages, reserved 5.18 GiB more, and required 13,669,376 additional checkpoint bytes. The sessions shared the GPU model, validation batch, resolution, PyTorch and Ultralytics versions. The reported Linux kernels were 6.18.55 and 6.18.67. The later YOLO11s validation measured 15.60 ms/image on a separate T4 session. Training elapsed time includes recovery publication waits. The measured YOLO11s peak allocated memory was 11.92 GiB and the GPU had 14.56 GiB total.

[Full training arguments](../../../models/experiments/yolo11s_cloud_v2_controlled_20261227_r01/args.yaml) · [Smoke-test evidence](smoke_test_20261227/) · [Recorded training events](../../../models/experiments/yolo11s_cloud_v2_controlled_20261227_r01/training-progress.json)

## Recovery and artifact verification

The interactive Kaggle session closed before the original output could be downloaded. Private Kaggle dataset versions 3–15 preserve 13 snapshots with archive SHA-256 values and verification records. Version 3 was read and checked in a fresh session. Version 15 contains the final optimizer-bearing recovery archive, with best and last checkpoint states and all 59 epoch rows. A separate T4 session verified this archive, re-exported both optimizer-stripped checkpoints, and checked exact equality of each inference tensor against the corresponding recovery checkpoint. It regenerated training and validation plots and reproduced the original validation accuracy metrics. The verified restored archive is also available in private Kaggle dataset version 16.

The re-exported checkpoints have new file checksums because serialization metadata changed. The original stripped validation checkpoint hash was recorded as `a929d6d0cd6ef0e75a331737705347ce6b624df3d0d8424c8237a13a0c6a04a3`. The original full stdout/stderr log and original stripped checkpoint bytes were unavailable. Preserved records include the captured live events, all 59 epoch records, final completion metadata, and the fresh validation log. Recovery readback and checkpoint contents were verified. Resumed training from the final snapshot was outside this comparison.

| Artifact | SHA-256 |
| --- | --- |
| Frozen Cloud v2 manifest | `b1b46f6fb49e5840aada571779d61be94c4ffa03c5379a7115a4cfa9f719cc99` |
| YOLO11n reference best checkpoint | `3ceac7e394aff070acbdfecd2108851dd5f7aca1747acd6ecd52f75d34d3e242` |
| YOLO11s re-exported best checkpoint, epoch 39 | `da1a5410cf832548c1dcad3db8dfb3e98c228a4eb4494403da0f5c99b959dcdc` |
| YOLO11s re-exported last checkpoint, epoch 59 | `46b02132932a89c4c1266809547136ab0368bb97672ba5f56a6f091c1e27bc3e` |
| Epoch-1 recovery ZIP | `64bb200c2c974cf830a321608bd239c4c586dda251ffb07db20e843cdc0be104` |
| Epoch-59 recovery ZIP | `cfd608899f3d45935f304a2a970c5b7f31482979c4308d037654b8aa4f5312ce` |
| Restored validation export ZIP | `ec810b4451c21c008f5c20440f2131b7e0d0bcea22b290ba46786078dbca6cd8` |

[Local experiment artifacts](../../../models/experiments/yolo11s_cloud_v2_controlled_20261227_r01/) · [Captured live events](../../../models/experiments/yolo11s_cloud_v2_controlled_20261227_r01/captured-live-events.log) · [Validation execution log](../../../models/experiments/yolo11s_cloud_v2_controlled_20261227_r01/validation-execution.log) · [Fresh-session recovery check](https://www.kaggle.com/code/zunoorahmad19/helmet-yolo11s-controlled-recovery-check-20261227/output) · [Final recovery snapshot](https://www.kaggle.com/datasets/zunoorahmad19/helmet-yolo11s-v2-controlled-recovery-20261227/versions/15) · [Restored export](https://www.kaggle.com/datasets/zunoorahmad19/helmet-yolo11s-v2-controlled-recovery-20261227/versions/16)

## Assessment

YOLO11n achieved higher overall AP and Without Helmet recall, with lower inference latency and a smaller checkpoint. YOLO11s matched six additional labels across the six crowded validation images and produced five fewer false positives at the shared threshold. Those gains describe this validation subset. The comparison leaves formal model selection open and the held-out test unused.
