# Prototype Preprocessing Report

## Input Dataset

- Input cleaned YOLO dataset: `D:\Projects\Zunoor-FYP-Helmet-Detection-System\data\processed\helmet_detection`
- Raw source: `archive.zip` kept immutable.
- Original Pascal VOC annotations were converted to YOLO by the existing preparation pipeline.
- Previous cleaning repaired 17 verified `/1000` coordinate-corruption boxes.
- Previous cleaning excluded `BikesHelmets35`, `BikesHelmets459`, and `BikesHelmets735`.

## Dataset Statistics Before Preprocessing

- Images: `761`
- Objects: `1451`
- Train/val/test images: `532 / 152 / 77`

## Resize Methodology

- Target dimensions: `640x640`
- Letterbox resizing preserves aspect ratio by scaling the image to fit inside the target square and padding the remaining area.
- Bounding boxes are transformed using the same scale and padding, then written as normalized YOLO coordinates.
- Source aspect ratio is not distorted.

## Pixel Normalization

- Image files remain standard 8-bit RGB PNG images.
- A reusable `normalize_pixels(image)` operation converts pixels to `float32` using `pixel_value / 255.0` for later training or inference.
- Pixel normalization is different from YOLO label-coordinate normalization. Labels are normalized geometry values; image normalization converts RGB intensity values.
- YOLO training pipelines can also normalize pixel values internally.

## Augmentation

- Augmentation is applied only to the training split.
- Validation and test images are resized/letterboxed only and remain unaugmented for fair evaluation.
- Methods: horizontal flip, small rotation, brightness adjustment, and scaling/zoom.
- Parameters: horizontal flip probability 0.5; rotation range -10 to +10 degrees; brightness range 0.8x to 1.2x; scaling range 0.8x to 1.2x.
- Augmented variants per training image: `1`
- Random seed: `42`

## Dataset Statistics After Preprocessing

- Images: `1293`
- Objects: `2459`
- Train/val/test images: `1064 / 152 / 77`
- Augmented training images created: `532`
- Boxes discarded because of augmentation clipping/zero-area: `0`
- With Helmet objects: `1626`
- Without Helmet objects: `833`

## Output Directory

- `D:\Projects\Zunoor-FYP-Helmet-Detection-System\data\processed\helmet_detection_prototype`

## Known Limitation

Duplicate image-content leakage remains unresolved for this prototype dataset and will be addressed before final model evaluation.
