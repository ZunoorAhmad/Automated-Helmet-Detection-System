# Duplicate Annotation Forensic Analysis

## Scope

This analysis investigates why exact duplicate image-content groups have different YOLO labels. It does not modify dataset images, labels, splits, or the raw archive.

## Methodology

- Image grouping: SHA-256 over exact processed PNG bytes.
- Class-aware matching threshold: IoU >= `0.5`.
- Semantic identity threshold: class-aware IoU >= `0.95` and max coordinate delta <= `2.0` px.
- Class conflict detection: class-agnostic IoU >= 0.5 with different class IDs.
- Boxes were reconstructed from normalized YOLO labels into pixel-space coordinates using each image dimension.

## Summary

- Total duplicate groups analyzed: `90`
- Affected image files: `224`
- Genuine class-conflict groups: `4`
- Subset/superset groups: `0`
- Coordinate-difference groups: `90`
- Different-object-selection groups: `31`

## Classification Counts

| Category | Groups | Affected Files |
|---|---:|---:|
| IDENTICAL_SEMANTIC_ANNOTATION | 0 | 0 |
| SUBSET_SUPERSET | 0 | 0 |
| SAME_OBJECT_DIFFERENT_BOX | 59 | 143 |
| CLASS_CONFLICT | 0 | 0 |
| DIFFERENT_OBJECT_SELECTION | 0 | 0 |
| MIXED | 31 | 81 |

## Interpretation

Duplicate groups show a mixture of annotation-difference patterns. See the JSON report for pair-level details.

### Conflict Nature

- Some groups are genuinely contradictory: `4` groups contain strong spatial overlap between boxes with different classes.
- `31` groups have unmatched boxes that indicate different object selection or incomplete labeling.
- `90` groups contain matched same-class objects with materially different box coordinates.

Conclusion: the 90 groups are not merely harmless formatting differences. The problem is a mixture of contradictory labels, partial/incomplete annotations, materially different boxes, and different object selections.

## Top Problematic Groups

| Rank | Hash | Copies | Classification | Cross Split | Object Count Range | Flags | Files |
|---:|---|---:|---|---|---:|---|---|
| 1 | `912cccc745ffebffaa1ba7f9034162d690f4fefe2f35ce504004efcf36e30a21` | 3 | MIXED | True | 7 | has_class_conflict, has_coordinate_differences, has_different_object_selection | `BikesHelmets614.png` (train, obj=4, cls={'1': 4})<br>`BikesHelmets399.png` (val, obj=6, cls={'1': 4, '0': 2})<br>`BikesHelmets297.png` (test, obj=11, cls={'1': 8, '0': 3}) |
| 2 | `90d2b6c62adf608334bc83e986b4341e42504539c93140185ad84e41a868d55d` | 4 | MIXED | True | 0 | has_class_conflict, has_coordinate_differences, has_different_object_selection | `BikesHelmets130.png` (train, obj=1, cls={'1': 1})<br>`BikesHelmets260.png` (train, obj=1, cls={'1': 1})<br>`BikesHelmets556.png` (train, obj=1, cls={'1': 1})<br>`BikesHelmets45.png` (test, obj=1, cls={'0': 1}) |
| 3 | `9e314a6c7a1e56b89daa554cbf35c6c01cdad6e365e9f82a427a6c3eea850be9` | 3 | MIXED | True | 0 | has_class_conflict, has_coordinate_differences, has_different_object_selection | `BikesHelmets230.png` (train, obj=1, cls={'0': 1})<br>`BikesHelmets359.png` (train, obj=1, cls={'1': 1})<br>`BikesHelmets216.png` (val, obj=1, cls={'1': 1}) |
| 4 | `d499be76c9e96423e6418544f0c9482cb8c56e90a2dd09d6890baea6f368eb15` | 3 | MIXED | True | 0 | has_class_conflict, has_coordinate_differences, has_different_object_selection | `BikesHelmets667.png` (train, obj=1, cls={'0': 1})<br>`BikesHelmets742.png` (train, obj=1, cls={'0': 1})<br>`BikesHelmets182.png` (val, obj=1, cls={'1': 1}) |
| 5 | `2f3df0b472952c7fac543e24c6b07f5e92821bfb9719106af64fb31fc0655228` | 3 | MIXED | True | 3 | has_coordinate_differences, has_different_object_selection | `BikesHelmets574.png` (train, obj=5, cls={'0': 5})<br>`BikesHelmets164.png` (val, obj=7, cls={'0': 7})<br>`BikesHelmets454.png` (val, obj=4, cls={'0': 4}) |
| 6 | `9b0382911cdaffee199997c29336a067870cd1ad6177e8ebb84127dd88eda1bb` | 3 | MIXED | True | 3 | has_coordinate_differences, has_different_object_selection | `BikesHelmets697.png` (train, obj=4, cls={'0': 4})<br>`BikesHelmets203.png` (val, obj=3, cls={'0': 3})<br>`BikesHelmets64.png` (val, obj=6, cls={'0': 6}) |
| 7 | `e3a4d51ee9eaeb09d3359e6026341393978598f0f9136ce16f216b411da912bb` | 3 | MIXED | True | 3 | has_coordinate_differences, has_different_object_selection | `BikesHelmets299.png` (train, obj=4, cls={'0': 4})<br>`BikesHelmets750.png` (train, obj=1, cls={'0': 1})<br>`BikesHelmets571.png` (val, obj=4, cls={'0': 4}) |
| 8 | `12c7e03f43c47b2dfffeb353b53cef9375a2039d6a0e32a3b31bbc7cf346204d` | 2 | MIXED | True | 3 | has_coordinate_differences, has_different_object_selection | `BikesHelmets740.png` (train, obj=7, cls={'0': 2, '1': 5})<br>`BikesHelmets171.png` (test, obj=4, cls={'1': 2, '0': 2}) |
| 9 | `3ef21d400e168ee25bacfa80bb37ad9a49b3a141589b8c9e512585b6d0d0292f` | 3 | MIXED | True | 2 | has_coordinate_differences, has_different_object_selection | `BikesHelmets561.png` (train, obj=1, cls={'1': 1})<br>`BikesHelmets66.png` (train, obj=3, cls={'1': 3})<br>`BikesHelmets504.png` (val, obj=1, cls={'1': 1}) |
| 10 | `203c235cdc5f213d0e7a1343ff7399d599d281dce88d5cd9ab00d25f5b171be9` | 2 | MIXED | True | 2 | has_coordinate_differences, has_different_object_selection | `BikesHelmets710.png` (train, obj=3, cls={'1': 3})<br>`BikesHelmets325.png` (val, obj=5, cls={'1': 5}) |
| 11 | `25a0f8282c082d302e5fe535d8a256cf237c51cde1bbff82fb853a06a2dd8f42` | 2 | MIXED | True | 2 | has_coordinate_differences, has_different_object_selection | `BikesHelmets277.png` (train, obj=3, cls={'0': 3})<br>`BikesHelmets6.png` (val, obj=5, cls={'0': 5}) |
| 12 | `37d0c82a800afd61d3c642f34aaa05bd5e3df02e643beabdb428fdfb5502054a` | 2 | MIXED | True | 2 | has_coordinate_differences, has_different_object_selection | `BikesHelmets572.png` (train, obj=5, cls={'1': 5})<br>`BikesHelmets725.png` (test, obj=3, cls={'1': 3}) |
| 13 | `38fa24e3ac8c69bc4c82d1470a8834c133f37f6732b88fe7cd37f84f6296e2a6` | 5 | MIXED | True | 1 | has_coordinate_differences, has_different_object_selection | `BikesHelmets26.png` (train, obj=2, cls={'0': 2})<br>`BikesHelmets727.png` (train, obj=1, cls={'0': 1})<br>`BikesHelmets475.png` (val, obj=1, cls={'0': 1})<br>`BikesHelmets498.png` (val, obj=1, cls={'0': 1})<br>`BikesHelmets691.png` (test, obj=1, cls={'0': 1}) |
| 14 | `93cf90e9acf9d02c1a216110bebebcef776bf4fdfcf50dde12cf270e6fac1cd8` | 3 | MIXED | True | 1 | has_coordinate_differences, has_different_object_selection | `BikesHelmets302.png` (train, obj=1, cls={'0': 1})<br>`BikesHelmets397.png` (train, obj=2, cls={'0': 1, '1': 1})<br>`BikesHelmets49.png` (test, obj=2, cls={'0': 1, '1': 1}) |
| 15 | `b31cbbed7c2eaf8425464febbc9493c68beeb6cd7411b8544d27a0f9f0575269` | 3 | MIXED | True | 1 | has_coordinate_differences, has_different_object_selection | `BikesHelmets149.png` (train, obj=2, cls={'0': 2})<br>`BikesHelmets704.png` (train, obj=1, cls={'0': 1})<br>`BikesHelmets250.png` (val, obj=2, cls={'0': 2}) |
| 16 | `bafe3374d2f8de582b6521ac34fe3115d0cd7a545f92c76ba4dccc178c44ede3` | 3 | MIXED | True | 1 | has_coordinate_differences, has_different_object_selection | `BikesHelmets272.png` (train, obj=1, cls={'0': 1})<br>`BikesHelmets696.png` (train, obj=2, cls={'0': 2})<br>`BikesHelmets342.png` (val, obj=1, cls={'0': 1}) |
| 17 | `e2a5234fae44652bfe1c89f31e8a1a79f94b09a642c70fdcf75c33352ea3963a` | 3 | MIXED | True | 1 | has_coordinate_differences, has_different_object_selection | `BikesHelmets16.png` (train, obj=4, cls={'0': 4})<br>`BikesHelmets332.png` (train, obj=3, cls={'0': 3})<br>`BikesHelmets763.png` (test, obj=3, cls={'0': 3}) |
| 18 | `7d0b1c4cf42c249382255b7e1aac4474fa162dedcf983703b4150d4d13034f7d` | 2 | MIXED | True | 1 | has_coordinate_differences, has_different_object_selection | `BikesHelmets567.png` (train, obj=2, cls={'0': 2})<br>`BikesHelmets273.png` (val, obj=3, cls={'0': 3}) |
| 19 | `891191947e3457b04ead08ff362930f236a06890fa58f5e0beabe15ff554b542` | 2 | MIXED | True | 1 | has_coordinate_differences, has_different_object_selection | `BikesHelmets394.png` (train, obj=4, cls={'1': 4})<br>`BikesHelmets47.png` (val, obj=3, cls={'1': 3}) |
| 20 | `985a03938fcda332588889a1abdd7f8912d130442155fe43847b5f3e5be7874a` | 2 | MIXED | True | 1 | has_coordinate_differences, has_different_object_selection | `BikesHelmets22.png` (val, obj=2, cls={'0': 2})<br>`BikesHelmets125.png` (test, obj=1, cls={'0': 1}) |

## Visual Audit

- Contact sheet: `D:\Projects\Zunoor-FYP-Helmet-Detection-System\docs\dataset\duplicate_annotation_conflict_visual_audit.png`
- Green boxes show annotation copy A; red boxes show annotation copy B for the selected most problematic pair in each group.

## Recommended Handling Policy

Recommended policy: **hybrid manual-review policy before implementation**.

1. Keep exact duplicate image-content groups atomic during any future train/val/test split so leakage cannot occur.
2. Do not blindly keep one canonical annotation yet, because all 90 duplicate groups have non-identical labels and many contain real conflicts or partial annotations.
3. Manually review duplicate groups with class conflicts first, then groups with large object-count differences and different object selections.
4. Merge complementary annotations only where visual evidence supports that boxes refer to real distinct targets and class labels are correct.
5. Exclude only groups that remain irreconcilable after review.
6. Once policy is approved, implement deterministic processing rules and document them in the FYP report.

## Policy Comparison

| Policy | Data Retention | Annotation Quality | Leakage Prevention | False Label Risk | Reproducibility | FYP Suitability | Complexity |
|---|---|---|---|---|---|---|---|
| Keep all copies, force group into one split | High | Leaves conflicts unresolved | Good | Medium/high | High | Acceptable short-term | Low/moderate |
| Keep one canonical annotation | Medium | Depends on arbitrary choice unless reviewed | Excellent | High if chosen blindly | High if deterministic | Weak without review | Moderate |
| Merge complementary annotations | High | Potentially best | Excellent if split by group | Medium unless visual review is strict | Medium/high | Good with documentation | High |
| Manually review/resolve conflicts | Medium/high | Best evidence quality | Excellent if followed by group split | Lowest | High if decisions recorded | Best scientifically | High |
| Exclude irreconcilable groups only | Medium | Stronger final labels | Excellent | Low | High | Good | Moderate |
| Hybrid | Balanced | Strong | Excellent | Low/medium | High | Best fit | Moderate/high |
