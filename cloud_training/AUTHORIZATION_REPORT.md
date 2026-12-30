# Conservative baseline | Authorization review

The reviewed evaluation split is `data/processed/helmet_detection_cloud_v2/`. It uses the original 535-image v1 proposal as its parent. All 373 training images remain assigned to training. Eleven evaluation images were excluded without editing any labels or moving any image to a different split.

## Pair decisions

Numbers below are suffixes of `BikesHelmets*.png`. The overlays use the original cleaned images and YOLO labels, whose bytes match the v1 manifest. A kept image represents its scene once in evaluation.

| Pair | Split | Keep | Exclude | Visual evidence |
| --- | --- | --- | --- | --- |
| 11 / 97 | Validation | — | Both | 97 misses several helmeted heads. 11 has more coverage but still misses visible helmeted heads behind the central rider. |
| 18 / 233 | Validation | 18 | 233 | 18 boxes driver and passenger. 233 omits the silver-helmeted passenger. |
| 369 / 471 | Validation | — | Both | Both label the driver and omit the visibly unhelmeted passenger. |
| 415 / 530 | Test | 415 | 530 | 415 boxes the three helmeted cyclists. Box 1 in 530 covers sky/foliage above them. |
| 558 / 8 | Test | 8 | 558 | 8 labels the helmeted driver and visible unhelmeted passenger. 558 omits the passenger. Distant people cannot be confirmed as riders. |
| 693 / 648 | Test | 648 | 693 | 648 labels both helmeted children. 693 omits the child with the silver helmet. |
| 100 / 209 | Test | 100 | 209 | Both box the same two helmeted riders. 100 is the higher-resolution version and has plausible boxes on both. |
| 344 / 514 | Test | — | Both | Both label the same three approaching cyclists. Coverage of the other visible and partially visible cyclists is unclear. |

[Overlays 1–4](review/annotation-overlays-1-4.png) · [Overlays 5–8](review/annotation-overlays-5-8.png) · [Machine-readable decisions](review/pair-decisions-v2.json)

## Frozen distribution

| Split | Images and label files | Objects | With Helmet (0) | Without Helmet (1) |
| --- | ---: | ---: | ---: | ---: |
| Train | 373 | 715 | 479 | 236 |
| Validation | 76 | 139 | 91 | 48 |
| Test | 75 | 137 | 93 | 44 |
| Total | 524 | 991 | 663 | 328 |

Frozen manifest: `data/processed/helmet_detection_cloud_v2/manifest.json`

SHA-256: `b1b46f6fb49e5840aada571779d61be94c4ffa03c5379a7115a4cfa9f719cc99`

The 226 original duplicate exclusions remain excluded. Every retained image and label matches the manifest. All labels were parsed successfully, both classes are represented in each split, and none of the 41 previously flagged related pairs crosses partitions. The review covered the eight flagged pairs. It cannot establish exhaustive labeling or exclude unknown related scenes elsewhere in the dataset.

## Configuration and cloud status

- Official pretrained YOLO11n, 640 px, maximum 100 epochs, patience 20, automatic batch sizing with a fallback of 4, and seed 42. The launcher verifies the official release SHA-256 before loading fresh weights. YOLO11s remains available with the same pinned manifest.
- Runtime GPU detection is in the preflight cell. The training YAML contains only train and validation. Final test scoring is separately gated and should happen after the model is frozen. The test partition contains scenes from the old demo run and is reserved for the fresh cloud experiment.
- Local notebook preflight passed for both configurations. Training remains disabled. Actual Kaggle input mounts and NVIDIA GPU availability are pending an authenticated Kaggle session.
- Checkpoint saving produces `best.pt`, `last.pt`, and an atomically updated `recovery.zip` after saves. Download the recovery ZIP to a local disk or another approved persistent location during the run. No new checkpoints or recovery ZIP exist until training writes them. Final export requires both checkpoints and completed-run metadata.

**NO-GO until cloud preflight passes.** Attach the private v2 dataset and tools in Kaggle, run preflight with training disabled, confirm the visible GPU, and confirm the recovery download destination. Training requires separate explicit authorization.
