# Bare-head false-positive investigation

## Finding

The inspected inference pipeline preserves class IDs correctly. No class swap or BGR/RGB inconsistency was found. Direct checkpoint inference and FastAPI returned identical class IDs, names, confidences and boxes for the same image bytes.

The reported **With Helmet 82%** incident could not be reproduced. Its screenshot or original camera JPEG was not attached, and the connected browser initially contained only a blank tab. Two new browser captures returned no predictions. The final capture, obtained after the user confirmed readiness, is almost completely dark with no visible head. It cannot establish the correctness of the original classification.

**Root-cause assessment** The software pipeline is correct on the inspected paths and replayed inputs. A bare head receiving class 0 directly from this checkpoint would be a model generalization error. That is the leading explanation for the reported incident, supported by existing validation errors, but the exact 82% case remains unconfirmed. The evidence does not establish which training example caused it.

## Model identity and mapping

The checkpoint was loaded directly through Ultralytics YOLO. Its task is detect and its names are exactly 0 = With Helmet and 1 = Without Helmet.

Checkpoint SHA-256 was verified as `3ceac7e394aff070acbdfecd2108851dd5f7aca1747acd6ecd52f75d34d3e242`.

| Inspected layer | Evidence and behavior |
| --- | --- |
| Archived training configuration | The baseline export's dataset_train.yaml maps 0 to With Helmet and 1 to Without Helmet. Training registers images/train and images/val. |
| Frozen dataset YAML | data/processed/helmet_detection_cloud_v2/dataset.yaml has the same mapping. |
| Checkpoint output | result.boxes.cls contains the original numeric class ID. model.names supplies its name. |
| src/dataset/prototype_preprocessing.py | CLASS_NAMES defines the same mapping. |
| src/helmet_detection.py | HelmetDetector checks checkpoint names against CLASS_NAMES. predict converts the model class value to int and preserves its confidence and original-pixel coordinates. |
| backend/detection.py | The response name is CLASS_NAMES[item.class_id]. Class counts test IDs 0 and 1 directly. The annotated image uses the shared annotate function. |
| frontend/src/ui.jsx | Results prints the received class_name. class_id selects display color only. Confidence is rounded to an integer percentage. |
| frontend/src/LivePage.jsx | The webcam displays the backend annotated_image. React does not relabel the boxes. |
| scripts/run_helmet_demo.py and src/webcam.py | Both image and camera modes call the same detector and annotation function. Counts use the same integer IDs. |

An 82% label is rounded model confidence. It does not certify correctness or measure that person's probability of wearing a helmet.

## Identical-frame replay

The saved JPEG was extracted directly from the actual browser multipart request. It was decoded and passed to the selected model, the shared service and the live FastAPI frame endpoint. The original browser response was also preserved.

Frame dimensions are 640x480. JPEG SHA-256 is `749a0170c199a650e6986aa6bc57efde408787c7be27df6176632ab569171cd6`.

| Path | Raw detections |
| --- | --- |
| Original browser request response | [] |
| Direct YOLO checkpoint call | [] |
| Shared HelmetDetector | [] |
| FastAPI replay of the same JPEG | [] |

There are no class IDs, confidences or boxes to report for this dark frame. The recorded 82% prediction must not be substituted into these observations.

A positive control used validation image BikesHelmets303.png, preserving confidence 0.25, NMS IoU 0.45, image size 640 and CPU execution. Direct inference and FastAPI returned exactly the same six detections.

| Class ID | Name | Confidence | Bounding box xmin, ymin, xmax, ymax |
| --- | --- | ---: | --- |
| 0 | With Helmet | 0.852433 | 66.745, 100.117, 87.309, 123.706 |
| 0 | With Helmet | 0.846447 | 195.698, 101.023, 219.256, 125.935 |
| 0 | With Helmet | 0.737535 | 283.693, 106.046, 303.052, 126.111 |
| 0 | With Helmet | 0.711807 | 261.136, 109.605, 276.245, 126.376 |
| 1 | Without Helmet | 0.532709 | 231.078, 109.783, 249.136, 126.748 |
| 0 | With Helmet | 0.529653 | 109.239, 102.351, 132.275, 123.743 |

Full precision values and equality checks are saved in the comparison JSON. The positive control verifies transport and mapping across both classes.

[Comparison and raw predictions](false_positive_evidence/comparison.json) · [Exact captured JPEG](false_positive_evidence/webcam_frame.jpg) · [Browser response](false_positive_evidence/browser_api_response.json) · [Capture provenance](false_positive_evidence/capture.json) · [Browser screenshot](false_positive_evidence/browser_capture.png)

## Preprocessing

The browser draws the video into a canvas, preserves aspect ratio and encodes JPEG at the selected quality. The default width is 640 and quality is 75%. JPEG encoding can change pixels, so the replay used the actual encoded request bytes.

FastAPI validates the MIME format and limits, applies EXIF orientation and converts through Pillow to RGB. The direct comparison used the same JPEG through Pillow. Ultralytics' PIL loader converts RGB to its internal BGR image representation. Its predictor restores RGB channel order while constructing the normalized tensor and divides pixel values by 255. Letterboxing preserves aspect ratio. This is the expected internal conversion sequence.

OpenCV's desktop camera returns BGR. src/webcam.py explicitly converts it to RGB before creating a Pillow image. That image enters the same detector. Output boxes are already mapped back to original input pixels. Annotation and display resizing occur after inference.

The application uses confidence 0.25 and NMS IoU 0.45. These existing values were retained. No threshold search was performed.

## Training and validation evidence

A reproducible visual sample of 48 training head crops was inspected, comprising the first 24 sufficiently large annotated boxes of each class in sorted filenames. This is a limited sample, with some repeated image filenames for separate objects. It is not a complete label audit.

The With Helmet examples include bicycle and motorcycle helmets. Without Helmet examples include visible bare heads and hair in BikesHelmets110, 119, 198, 200, 201, 232, 256, 275, 289, 306, 322, 335, 340 and 341. Other negative examples include cloth head coverings or turbans in BikesHelmets140, 190, 314 and 357. This sample supports the intended class semantics. It also illustrates varied coverings and mostly outdoor rider imagery. A shift to indoor laptop webcam appearances is a plausible generalization issue, but the dark captured frame prevents an appearance comparison for this incident.

The existing frozen validation audit already records erroneous helmet-status predictions. BikesHelmets513 shows a person wearing a headscarf, labeled Without Helmet, predicted With Helmet at confidence 0.620 and IoU 0.798. BikesHelmets303 includes a Without Helmet label predicted With Helmet at confidence 0.603 and IoU 0.678 under the recorded validation audit. BikesHelmets662 includes a helmet resting on a motorcycle predicted With Helmet at 0.869. BikesHelmets424 has an ambiguous With Helmet label covering a cloth-wrapped head. These findings support model and annotation limitations independent of frontend rendering.

[Training crop sheet](false_positive_evidence/training_head_examples.jpg) · [Training crop filenames](false_positive_evidence/training_head_examples.json) · [Existing validation error analysis](../yolo11n_cloud_v2_baseline/VALIDATION_ANALYSIS.md)

## Corrective action and remaining evidence

1. Obtain the original unannotated camera JPEG and corresponding API response, or repeat capture with a visibly illuminated bare head and open camera shutter. The screenshot alone can show the symptom, while the exact request bytes enable a conclusive replay.
2. If direct inference returns With Helmet for the visible bare head, record it as a model generalization false positive. Preserve the sample, settings and raw output as a future development case.
3. For a separately authorized future experiment, collect representative bare-head webcam examples across hairstyles, head coverings, lighting and poses. Review person-wearing labels and unworn-helmet cases. Use new development data and a new independent evaluation design.
4. Keep this incident separate from the frozen held-out test and its published metrics. Raising confidence to suppress this example would not diagnose or correct its cause.

No software correction is supported by the current mapping and replay evidence. Affected inspected code paths are listed above. This investigation created documentation and diagnostic evidence only. The selected checkpoint, demo checkpoint, frozen dataset, model-selection record and existing evaluation artifacts were preserved.

The exact original incident remains the single reproduction blocker. The evidence available supports a correct pipeline and a likely model error, with annotation quality and deployment appearance as possible contributing factors.
