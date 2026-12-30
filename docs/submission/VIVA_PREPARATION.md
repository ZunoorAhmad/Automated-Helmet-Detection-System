# Viva preparation

Use these answers with the actual application and saved evidence. Do not memorize unsupported accuracy claims. References: [submission guide](FINAL_SUBMISSION_GUIDE.md), [demonstration runbook](DEMONSTRATION_RUNBOOK.md), [physical test checklist](DEMO_TEST_PLAN.md). All percentages below distinguish validation from the common held-out comparison. New physical scenario checks are NOT RUN.

## Project fundamentals

**1. What problem does this project solve?**
It automatically localizes visible heads and predicts With Helmet or Without Helmet, reducing the need to inspect every image or camera frame manually. It demonstrates visual assistance, not a certified safety-enforcement system.

**2. Why is helmet detection important?**
Helmet wearing is relevant to road and workplace safety. Automated observation can help highlight possible non-wearing cases for review. I do not claim this software prevents accidents or verifies helmet quality, fastening or legal compliance.

**3. What are the inputs and outputs?**
Inputs are uploaded JPEG/PNG/WebP images or individual laptop-camera frames. Outputs are head bounding boxes, one of two class IDs/names, raw confidence scores, counts and an annotated view. The browser has image, live, History and Model info pages; the desktop supports image and camera modes. There is no video-file processing feature.

**4. Why use deep learning rather than fixed image rules?**
Helmet appearance varies with shape, viewpoint, lighting and background. A detector learns visual features from labeled examples instead of relying on a fixed color/shape rule. That flexibility still depends on representative data and can fail outside the training distribution.

## Dataset and preprocessing

**5. Where did the dataset come from?**
The project records Kaggle Bike Helmets Detection, https://www.kaggle.com/datasets/brendan45774/bike-helmets-detection, with MakeML attribution. The original archive has 764 images and 1,451 objects. The final experiments use the separately reviewed cloud v2 subset, not every raw file. I can show the frozen manifest and preparation reports; I do not invent a download receipt or redistribution license.

**6. What are the classes?**
Class 0 is With Helmet; class 1 is Without Helmet, in both data and model/application mapping. The target is a visible head's wearing status, not merely the presence of a loose helmet. Optional Uncertain is a live display state, not a third trained class.

**7. What is YOLO annotation format?**
Each image has a corresponding text label file. Each object is a row `class_id x_center y_center width height`; geometry is normalized to image dimensions. For example, width=(xmax-xmin)/image_width. Conversion preserves class order and checks bounds. Pixel values normalized by /255 are a separate operation.

**8. How was Pascal VOC converted and cleaned?**
VOC XML provides class names and xmin/ymin/xmax/ymax in image coordinates. Existing modules validate image/XML pairs, convert to normalized center/size, and write labels. Previous forensic review verified 17 corrupt coordinate sets needed /1000 in a derived copy; three genuinely empty annotations were excluded. The immutable original archive remains intact. Cleaning produced 761 images; cloud v2 is a smaller separate reviewed baseline.

**9. Why split training, validation and test data?**
Training updates weights. Validation chooses the best epoch and supports model comparison. A held-out set should estimate generalization without influencing training or tuning. Cloud v2 has 373 train, 76 validation and 75 test images, 524 total. The later authorized multi-model test comparison informed the final choice, so a further independent set is needed for a truly unbiased post-selection estimate.

**10. What was done about duplicate leakage?**
The older processed split had duplicate-content leakage. Cloud v2 is a separately frozen conservative subset with reviewed duplicate/related-scene groups assigned together and ambiguous variants excluded. I do not claim the older dataset was fixed or that no undiscovered semantic near-duplicate exists. Related captures from one webcam session must not be randomly scattered across future splits.

**11. What is data augmentation?**
It creates varied training views while keeping labels geometrically consistent. The prototype demonstrates horizontal flip, rotation, brightness and scaling. Actual cloud training uses a separately recorded online recipe, including 5-degree rotation, scale 0.20, horizontal-flip probability 0.5 and modest HSV/mosaic. Validation/test are not expanded with training augmentations.

**12. How can class imbalance affect results?**
Cloud v2 has 663 With Helmet and 328 Without Helmet objects. A model can favor the more frequent or easier class, and an overall score can hide weaker non-wearing performance. I therefore report both classes' precision, recall and AP, not only overall mAP. These counts are objects, not unique people.

**13. Why resize and preserve aspect ratio?**
The model uses size 640. Letterboxing scales without stretching the image and pads the remaining area; boxes undergo the same scale/offset. Stretching can alter appearance and incorrect box transforms can harm localization. Browser capture width 640 and model image size are distinct settings.

**14. What exactly is normalization?**
The prototype converts pixels to float32 and divides by 255.0, mapping 8-bit values into [0,1] for computation. Saved PNGs remain ordinary 8-bit images. Ultralytics also performs its inference preprocessing internally; I do not manually normalize twice. YOLO label coordinates normalized by image dimensions are a different concept.

## Deep learning and training

**15. What is object detection?**
It estimates both where an object is and what class it belongs to. Unlike whole-image classification, it can output several boxes for different heads in the same frame. Overlap, occlusion and very small heads make detection harder.

**16. What is YOLO?**
You Only Look Once is a family of single-stage detectors. One detection network extracts features and predicts boxes/classes, enabling practical frame-by-frame inference. Single-stage does not mean every hardware platform achieves 30FPS.

**17. What is a pretrained model?**
It is a network with weights already learned from another dataset. Generic official `yolov8n.pt` and `yolov8s.pt` supplied starting features; they were not yet the project's trained helmet detectors. The resulting experiment best.pt files are our task-specific checkpoints.

**18. What is transfer learning?**
It adapts pretrained features to a new labeled task instead of learning everything from random initialization. Here each official generic model was trained on the same two-class cloud v2 split. The runs did not initialize from the previous helmet demo checkpoint.

**19. What is YOLOv8's architecture?**
The backbone extracts visual features, the neck combines features at different spatial scales, and an anchor-free decoupled detection head predicts boxes and classes. Ultralytics supplies the implementation. My contribution is data preparation, controlled experiments, evaluation and application integration, not inventing a new detector architecture.

**20. What differs between YOLOv8n and YOLOv8s?**
The nano variant is smaller and cheaper to run; small has more capacity and computation. More capacity may improve some AP metrics but is not guaranteed to improve every class or every scene. In this project s is slower on CPU and has lower Without Helmet recall than n in the common test comparison.

**21. Why compare two model sizes?**
To measure the accuracy/speed tradeoff under the same data split and training recipe. The comparison helps justify the chosen model with evidence instead of assuming the largest model wins. We also preserve the older YOLO11n baseline without altering its historical results.

**22. What are epochs, batch size and learning rate?**
An epoch is one pass through the training data. Batch size is how many samples contribute to an optimizer step. Learning rate controls the step size. Both YOLOv8 runs used maximum 50 epochs, batch 8, AdamW initial LR 0.001, final LR factor 0.01 and weight decay 0.0005.

**23. What is early stopping and what actually ran?**
It ends training when validation fitness does not improve for the patience period, reducing unnecessary computation and possible overfitting. Patience was 10. YOLOv8n completed 35 epochs with best checkpoint at 25; YOLOv8s completed 40 with best at 30. I do not claim both completed 50 epochs.

**24. What hardware and reproducibility settings were used?**
Actual Kaggle training used Tesla T4 GPU 0 sequentially, not distributed training on both available T4s. Image size 640, seed 42, deterministic requested, workers 2 and AMP were recorded. Experiment JSON, args, console logs, CSV, checkpoints and source/manifest hashes preserve provenance. Software/hardware differences can still prevent exact bitwise reproduction.

**25. What is AMP?**
Automatic mixed precision uses appropriate lower-precision GPU operations to reduce memory/computation while managing numerical scaling. It was enabled in cloud training. The local demonstration uses CPU PyTorch; I do not claim it uses CUDA or matches GPU speed.

**26. Does the final notebook actually train both models?**
The final notebook includes a guarded new-training path, currently disabled, and genuine saved experiment evidence. Its seven local demonstration cells were executed to produce real preprocessing/model/result-reading outputs; the disabled new-training branch was not executed locally. The original executed Kaggle notebook contains the genuine training output for both models. I can show both without pretending a saved-results display retrained them.

## Evaluation

**27. What are precision and recall?**
Precision=TP/(TP+FP): among predictions of a class, how many are correct. Recall=TP/(TP+FN): among labeled objects of a class, how many are found correctly. Detection matching also requires an adequate box overlap. Low precision causes false alerts; low Without Helmet recall misses unprotected heads.

**28. What is F1 score?**
F1=2PR/(P+R), balancing a class's precision and recall. The reports' macro F1 is the mean of class F1 scores, not F1 recomputed from macro-averaged precision/recall. Common-test macro F1 is 78.80% for n and 76.38% for s.

**29. What are IoU, mAP50 and mAP50-95?**
IoU is intersection area divided by union area of predicted and labeled boxes. AP summarizes a class's precision-recall curve; mAP averages over classes. mAP50 uses a 0.5 matching IoU. mAP50-95 averages thresholds 0.50 through 0.95 in steps of 0.05, penalizing poor localization more strongly. It is not a classification accuracy percentage.

**30. What is a confusion matrix?**
It records predicted versus true classes and detection background errors. Our matrices use predicted rows and true columns, background last. Correct class matches lie on the diagonal; off-diagonal class cells are confusions, background column unmatched predictions, background row missed objects. Background/background is not a useful object-detection true-negative total. Raw and normalized versions answer different questions.

**31. What are confidence threshold and NMS IoU?**
Confidence threshold removes low-score candidates. NMS suppresses overlapping duplicate predictions using IoU. The application remains confidence 0.25 / NMS IoU 0.45. The recorded AP evaluator used candidate confidence 0.001 / NMS IoU 0.7 to build curves. Those evaluator P/R summaries and matrix counts are not the same as application metrics at 0.25. I did not tune thresholds on test results.

**32. Why can validation and test performance differ?**
The images, object sizes, class mix and difficulty differ, especially with only 76 and 75 images. Validation also influences early stopping/model development. Sampling variation and domain shift are expected. A slightly higher test AP is not proof of perfect generalization, nor can these small comparisons establish statistical significance without further analysis.

**33. Which model performed better?**
YOLOv8s led overall validation AP50/AP50-95: 75.97%/45.08%, versus n 75.01%/44.35%. In the common held-out comparison s had 78.29%/44.70%, n 76.65%/43.13%, YOLO11n 74.14%/43.23%. The current AP-based choice is s. However n had higher Without Helmet recall, 84.09% versus s 77.27%, and faster CPU inference. I would not say s wins every metric or live scene.

**34. What are the selected model's class-wise test results?**
With Helmet: precision 83.49%, recall 87.10%, AP50 86.82%, AP50-95 50.80%. Without Helmet: precision 59.93%, recall 77.27%, AP50 69.75%, AP50-95 38.60%. Overall precision 71.71%, recall 82.18%. These are the recorded common 75-image comparison, not staged webcam results. The weaker non-wearing class remains a significant limitation.

**35. What are false positives and false negatives here?**
A bare head predicted With Helmet is a dangerous class confusion: it contributes a wrong With Helmet detection and failure to correctly find a Without Helmet head. An unmatched With Helmet box is another FP. A missed worn-helmet head is a FN for With Helmet. The fixed-confidence test audit includes six Without Helmet objects predicted With Helmet, so the problem is real rather than hidden.

**36. Does the test set remain independent?**
It was excluded from training, validation early stopping and hyperparameter fitting. However the authorized three-model held-out comparison informed the final model choice, so the reported score is not independent of that later selection. Further independent data is needed for an unbiased post-selection claim. I preserved all old results and did not retrain or tune thresholds from this comparison.

## Application implementation

**37. How does webcam detection work?**
The browser requests camera permission and draws the latest frame to a canvas, preserves aspect ratio, encodes JPEG85 at width640 and posts to `/api/detect/frame`. The shared CPU detector returns raw detections and an annotated result; the browser renders it before scheduling the next request. One request at a time prevents an inference backlog. Stop closes tracks and cancels outstanding requests.

**38. What does OpenCV do?**
The desktop uses it to open/read/release the camera and to convert BGR pixels to RGB for the shared inference service. The browser gets its camera through getUserMedia rather than OpenCV. Camera acquisition is not itself a helmet classifier; the learned detector makes the predictions.

**39. How do React and FastAPI communicate?**
React makes HTTP requests through the configured Vite proxy to FastAPI on localhost8001. The API accepts multipart images and returns JSON including original dimensions, xyxy boxes, class IDs/names, confidence, counts, annotated JPEG and processing milliseconds. Health/model endpoints expose status and actual model metadata. Network/error/empty states are handled by the UI.

**40. Why use a shared inference service?**
It keeps class mapping, preprocessing, filtering, rendering and checkpoint loading consistent across image and camera use. FastAPI retains one model per running app process; the desktop retains its own detector across modes. It avoids loading weights for every frame and reduces duplicated prediction code. Separate processes still have separate instances.

**41. How are bounding boxes drawn?**
The model results are mapped to original-image pixel coordinates. Shared annotation draws boxes/class/confidence; browser display preserves aspect ratio. Optional live stabilization can redraw tracked state, but raw class/confidence remains available. Geometry tests verify valid coordinates; correct geometry alone does not mean the class is correct.

**42. How is latency and FPS measured?**
Backend timing measures processing within the service; HTTP timing additionally includes request/response work. Browser capture-to-response excludes sensor age and final screen presentation. FPS counts completed processing updates, not camera hardware's nominal frame rate. These scopes must be reported separately; reciprocal inference latency is not automatically browser FPS.

**43. What actual speed did the demonstration achieve?**
On the recorded CPU laptop, browser physical-camera sessions measured 5.24 and 5.33FPS, desktop 8.11FPS. Browser HTTP medians were 120.60/125.10ms; desktop predict median 101.89ms. A different common-test benchmark gave s median118.19ms vs n50.93ms. These are short measured observations, not guarantees or 30FPS claims.

**44. What happens to cameras, errors and history?**
Stop/navigation stops browser tracks; desktop stop/close releases OpenCV capture. One camera consumer should run at a time. Invalid/unsupported/oversized images and busy/inference errors receive explicit responses; lock429 avoids a request queue. History is tab memory, not a database. Mock failure tests pass, but final-model manual permission and physical unplug scenarios are not yet verified.

## Critical questions and honest limitations

**45. Why YOLOv8 instead of YOLO11?**
A later formal university requirement decision directed YOLOv8 implementation and comparison. We retained YOLO11n and its historical evidence and trained v8n/v8s as separate controlled experiments. S led common overall AP, while YOLO11n still had higher precision. I would not claim all YOLOv8 models are inherently better than all YOLO11 models.

**46. Why is live detection slower than offline inference?**
Camera acquisition, JPEG encoding, HTTP transfer, image decode and screen work add overhead and compete for CPU. Our serial latest-frame scheduling also includes an interval. Local hardware is CPU-only and s costs more than n. A GPU benchmark that excludes decode/display cannot be quoted as laptop webcam FPS.

**47. Why can a bare head be falsely classified With Helmet?**
A learned model can mistake hair/head/background appearance for helmet features, especially with a small imbalanced dataset and indoor webcam domain shift. A high confidence is still only a model score. Direct/image/frame parity and mapping checks supported software consistency, not generalization. I would inspect the exact frame and annotations before assigning a root cause for a new example; I would not force a class or hide it with smoothing.

**48. What does temporal stabilization solve?**
It can reduce flicker by associating overlapping objects across frames and checking short class histories. Class conflicts can display Uncertain. It cannot correct a consistently wrong model and can delay transitions. Our default is off; raw scores remain visible. Uncertain is not counted as a confirmed class or a correct answer by default.

**49. What happens with multiple people?**
The detector can produce separate boxes for multiple heads; the real multi-object image/frame APIs were verified. Optional tracking matches class-independently and should not merge unrelated people. Occlusion/crowding can still cause misses or associations. New-model physical multi-person and entering/leaving accuracy have not been staged, so I must record actual outcomes on the checklist rather than claim success.

**50. Can it tell whether a helmet is properly worn, rather than held?**
It predicts appearance of head wearing status with two classes. It cannot certify straps, fit or protective standards. A loose or held helmet must not be used as proof a person wears one, and reliable standalone-helmet rejection is not established. This is a required physical check still pending; no hardcoded rules were added to make the demo appear correct.

**51. What limitations remain and what would you improve?**
Bare-head false positives, missed helmets in dim light, small/crowded heads, held-helmet confusion, CPU speed and a small dataset remain issues. I would collect and manually review varied webcam sessions, add hard negatives with correct head annotations, split by person/session/scene, compare any adaptation as a separate reproducible experiment, and reserve new independent evaluation data. I would keep current production weights/results immutable.

**52. What is genuinely verified, and what still needs the student?**
Saved integration evidence records121 Python and10 browser/tracking tests plus a successful build, actual camera acquisition/render/release, both class mappings and image/frame parity. The dim head was missed. Worn/bare/held/multiple-person/entry-exit lighting accuracy and physical disconnect/manual permission need staged human testing, all left NOT RUN in the new checklist. Formal template-based report/presentation and current source/checkpoint submission assembly also need confirmation. The evidence folder alone is not the complete official application bundle.

## A short demonstration explanation

"This is a two-class head detector with a React/FastAPI browser interface and Tkinter desktop runner sharing Ultralytics YOLOv8s inference. We used a reviewed frozen524-image dataset and compared nano and small under the same recipe. Small leads overall AP, while nano is faster and has stronger non-wearing recall. The laptop uses CPU, so observed live rates are modest. Confidence is not correctness; I will show and record any miss or wrong label. The saved notebook separates real preprocessing demonstrations from original Kaggle training evidence. I have not changed weights or evaluation results for this demonstration."
