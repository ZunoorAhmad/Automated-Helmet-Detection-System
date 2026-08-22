# Dataset Preparation Report

## Source Dataset

- Source archive: `archive.zip`
- Source format: Pascal VOC XML annotations with PNG images
- Raw archive policy: immutable source data; not modified by this pipeline
- Original image count: `764`
- Original annotation count: `764`
- Original object count: `1451`

## Class Mapping

- `0 = With Helmet`
- `1 = Without Helmet`

## Cleaning Rules

1. Keep already valid Pascal VOC boxes unchanged.
2. Repair only the 17 verified systematic corrupt boxes by dividing `xmin`, `ymin`, `xmax`, and `ymax` by 1000.
3. Validate every repaired box after repair.
4. Exclude `BikesHelmets35`, `BikesHelmets459`, and `BikesHelmets735` because visual inspection showed they are not reliable negative/background samples.
5. Fail the pipeline on any unexpected invalid class, missing pair, invalid box, or conversion error.

## Results

- Repaired boxes: `17`
- Excluded empty annotations: `3`
- Excluded stems: `BikesHelmets35, BikesHelmets459, BikesHelmets735`
- Resulting image count: `761`
- Resulting object count: `1451`
- Random seed: `42`

## Original Class Distribution

- `With Helmet`: `962`
- `Without Helmet`: `489`

## Split Counts

- `train`: `532` images
- `val`: `152` images
- `test`: `77` images

## Class Distribution Per Split

### train
- `With Helmet`: `664`
- `Without Helmet`: `344`

### val
- `With Helmet`: `216`
- `Without Helmet`: `85`

### test
- `With Helmet`: `82`
- `Without Helmet`: `60`

## Validation

- Missing image/annotation pairs: `0`
- Invalid boxes after repair: `0`
- Conversion errors: `0`

17 boxes were corrected using the verified `/1000` coordinate repair rule.

3 empty annotation/image pairs were excluded because visual inspection showed they were not reliable negative samples.
