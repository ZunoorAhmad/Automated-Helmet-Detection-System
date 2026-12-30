# Webcam adaptation data collection

30 December 2026. Collection only; no training authorized. Preserve production weights, original data and evaluation records.

## Launch and controls

From the project root in PowerShell, using the existing .venv-demo environment:

```powershell
.\.venv-demo\Scripts\python.exe scripts\capture_webcam_adaptation.py --check-camera
.\.venv-demo\Scripts\python.exe scripts\capture_webcam_adaptation.py --notes 'Indoor diffuse light, camera A, scene group living_room_A'
```

Stop Camera in the browser/desktop and close other camera apps first. This standalone utility reuses `src.webcam.open_default_camera`; it does not run detection or alter the application. Install no extra dependencies: OpenCV is already in requirements-detection.txt. Use the standard GUI OpenCV distribution, not headless OpenCV.

Focus the OpenCV preview window. SPACE or C saves one unlabeled lossless PNG. Release the key; wait at least 1.5 seconds before another capture. Change pose or distance between captures. Q, ESC, or closing the preview exits and releases the camera. Optional `--session my_unique_session` names a session; existing sessions cannot be overwritten. Default IDs contain UTC time plus a random suffix. `--notes` describes conditions, never a label.

Frames are saved at the actual camera-delivered resolution, without resize, crop, flip, overlay or brightness changes. Preview-window scaling does not change saved pixels. This does not request the sensor's maximum resolution: record the negotiated dimensions (640x480 on the verified camera). Lossless PNG preserves decoded BGR pixels; no JPEG recompression is applied. Sensor/video-driver processing precedes the utility and cannot be undone.

The camera-only check read the physical webcam at640x480 and released it. It saved no images. Manual-key saving/metadata and cleanup passed automated tests with mocked camera/key events; a human capture-key session has not yet been performed. Raw inputs remain empty until you collect them.

## Workspace

```text
data/webcam_adaptation/
  raw_captures/<session>/
    session.json          user notes and session start
    manifest.jsonl        append-only capture records
    <timestamp_uuid>.png  original delivered pixels
  reviewed_images/        reviewed copies, original names retained
  annotations/            human YOLO .txt labels
  splits/train/images/    later approved copies only
  splits/train/labels/
  splits/val/images/
  splits/val/labels/
  manifests/dataset_manifest.json
  collection_notes/README.md
```

No test split is created. The reviewed manifest currently has no samples or sessions and training_ready=false; raw events are separately recorded in each session manifest. After review, explicitly register sessions and selected images in the reviewed manifest. Do not treat empty directories as an approved dataset.

Per-capture records contain session ID, UTC capture time, relative image path, width/height, decoded-pixel SHA-256, PNG SHA-256 and annotation_status=unreviewed, labels=null. Capture time is application read/save time, not an exact sensor exposure timestamp. Exact-pixel duplicate checking includes earlier session manifests, and rapid/repeated-key saves are suppressed. Camera noise can make nearly identical frames hash differently: manual/perceptual duplicate review is still required. Run one collector process at a time. Do not rename/edit raw images or raw manifests; record exclusions in the reviewed manifest.

## What to collect

Use consenting participants and record pseudonymous person/scene groups. Capture diverse heads/hair, hats/hoods, skin appearances, distances, camera heights, front/side angles and realistic indoor lighting. Include fully worn helmets, visor up/down, uncovered heads, helmets held beside uncovered heads, entering/leaving, motion blur and genuinely empty backgrounds. Avoid collecting hundreds of almost identical adjacent frames. Keep a complete head visible in some clean examples; also retain a reviewed set of realistic difficult examples. Record lighting/glare, camera, background, movement and ambiguity in collection_notes.

A held helmet does not establish that its holder wears a helmet. Image-level scenario notes are not object labels. Include both classes in both splits across independent sessions. Collect difficult negatives without turning all empty images into bare-head positives.

Proposed minimum readiness floor, not an accuracy guarantee: at least200 reviewed webcam training images from5 capture sessions and80 reviewed webcam validation images from3 other sessions; both classes represented across multiple sessions, plus held-helmet and empty-scene examples. Aim for at least50 reviewed head objects per class in validation where practical. If this is not achievable before the viva, report insufficient adaptation evidence rather than claim readiness. These numbers are planning targets, not actual collected counts.

## Manual annotation

Use a YOLO-capable annotation tool you already have; none is assumed installed and none was installed here. Do not use model predictions as ground truth. Inspect each image and manually draw the head/helmet region consistently with the project's head-focused class ontology:

- 0 = With Helmet: visible helmet worn on the annotated head.
- 1 = Without Helmet: annotated visible head without a worn helmet.

There is no third training class for Uncertain; it is only a live display state. Do not label an unconnected held helmet as evidence that the person's head is With Helmet. Review standalone helmets/other ambiguous objects against the intended ontology; exclude ambiguous images pending a documented decision rather than silently create a new object category. Some older source annotations are inconsistent; do not copy their mistakes or edit the frozen source.

YOLO detection label file: same stem as the image, one object per line:
`class_id x_center y_center width height`, normalized by original image width/height. IDs must be0/1; widths/heights positive; corners must lie within the image. Annotate every eligible visible head, including multiple people. An empty label file is allowed only after human confirmation of a true negative image. Missing files mean incomplete annotation, not an automatic negative. Exclude heavily occluded/unclear helmet status or mark review_status=ambiguous and exclude from both splits until resolved. Record reviewer and decision date; do not invent boxes or labels.

## Split and freeze before training

Assign entire related session groups to one split before examining experimental model results. Sessions sharing the same continuous scene/take, near-duplicate frames or closely related people/background setups must remain grouped; restarting the collector does not make independent validation. Prefer validation sessions with different people/backgrounds/time and camera conditions. Never put frames from the same continuous take in train and val.

For each reviewed-manifest sample record raw path and hash, reviewed path/hash, label path/hash, session_id, related_scene_group, split, review status/reviewer/date, scenario tags and per-class object counts. Tags such as bare_head/helmet_worn/helmet_held/empty support evaluation stratification, not automatic labeling. Verify image-label pairs, dimensions, normalized corners, IDs, all head annotations, exact/perceptual duplicates and related-group disjointness. Freeze the reviewed manifest/checksums after review. Keep rejected/ambiguous records with reasons, but exclude their files from train/val. No split-building/annotation automation is implemented in this preparation task.
