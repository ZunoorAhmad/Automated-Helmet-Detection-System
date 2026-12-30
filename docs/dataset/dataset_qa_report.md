# Dataset QA Report

- QA verdict: **FAIL**
- Scope: processed YOLO dataset quality assurance before model training
- No dataset files were repaired, deleted, resplit, or retrained during this QA pass.

## Dataset Totals

- Images: `761`
- Objects: `1451`
- With Helmet objects: `962` (66.30%)
- Without Helmet objects: `489` (33.70%)

## Split Statistics

| Split | Images | Images With Helmet | Images Without Helmet | Images With Both | Zero Object Images | With Helmet Objects | Without Helmet Objects | Total Objects | Avg Obj/Image | Min | Max | With % | Without % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 532 | 378 | 188 | 34 | 0 | 664 | 344 | 1008 | 1.89 | 1 | 10 | 65.87% | 34.13% |
| val | 152 | 118 | 46 | 12 | 0 | 216 | 85 | 301 | 1.98 | 1 | 7 | 71.76% | 28.24% |
| test | 77 | 55 | 30 | 8 | 0 | 82 | 60 | 142 | 1.84 | 1 | 11 | 57.75% | 42.25% |

## Dataset YAML

```yaml
path: D:\Projects\Zunoor-FYP-Helmet-Detection-System\data\processed\helmet_detection
train: images/train
val: images/val
test: images/test
names:
  0: With Helmet
  1: Without Helmet
```

YAML checks:
- Passed. Paths and class mapping are correct. `nc` is not present; class count is inferable from the two-entry `names` mapping.

## Label Validation

- Malformed/invalid label findings: `0`
- Passed. Every label line has 5 values, class ID 0 or 1, finite normalized coordinates, positive width/height, and reconstructs inside the image.

## Image / Label Consistency

- Consistency findings: `0`
- Passed. Every image has a matching label, every label has a matching image, and no filename/label appears in multiple splits.

## Exact Duplicate Image Hashes

- `within_train`: `61` duplicate hash group(s)
  - `0fbc8072689d8fbbc527ef792a18f0366bc5b369140195dd371797c4467bdec6`: `['BikesHelmets102.png', 'BikesHelmets287.png']`
  - `22eb097e0bdc2105b71fea621ac5dc2607964114028bde7db7178572ac099273`: `['BikesHelmets111.png', 'BikesHelmets666.png']`
  - `3b49688591ea6486ed406d2831b804894b6d48e551304991bc9ab888ec10ed30`: `['BikesHelmets112.png', 'BikesHelmets402.png']`
  - `51564cb942efa8558cd64c580f528397012cda310fd4eb75247a475cf9d1f671`: `['BikesHelmets114.png', 'BikesHelmets124.png', 'BikesHelmets131.png']`
  - `c9e6a6018e65d346f69e70033ceaef947095dc7629e495d675add3a076cab4e0`: `['BikesHelmets118.png', 'BikesHelmets534.png']`
  - `f7e5cfcf277d7750d04360ce9eeb7bcda7a30b967d90b6d70818cb08cad71192`: `['BikesHelmets12.png', 'BikesHelmets699.png']`
  - `f1b073034252f43cfadcd7cf28ea71c08e5633e9750317ebc5d8874497f1a871`: `['BikesHelmets121.png', 'BikesHelmets467.png']`
  - `90d2b6c62adf608334bc83e986b4341e42504539c93140185ad84e41a868d55d`: `['BikesHelmets130.png', 'BikesHelmets260.png', 'BikesHelmets556.png']`
  - `a9ba1fe8b0f770bef0d9c111d380c7e059b23341ba7752ba802b4478f7c2e61b`: `['BikesHelmets135.png', 'BikesHelmets189.png', 'BikesHelmets295.png']`
  - `b31cbbed7c2eaf8425464febbc9493c68beeb6cd7411b8544d27a0f9f0575269`: `['BikesHelmets149.png', 'BikesHelmets704.png']`
- `within_val`: `7` duplicate hash group(s)
  - `2f3df0b472952c7fac543e24c6b07f5e92821bfb9719106af64fb31fc0655228`: `['BikesHelmets164.png', 'BikesHelmets454.png']`
  - `9b0382911cdaffee199997c29336a067870cd1ad6177e8ebb84127dd88eda1bb`: `['BikesHelmets203.png', 'BikesHelmets64.png']`
  - `deea3a8f231cbf918ed818d579b500649740a5034f0a1e3a66316ad1f38ddfa0`: `['BikesHelmets213.png', 'BikesHelmets599.png']`
  - `8e925238ed3ecf75afd691c1c1d812e45cda2e3b059d52618f8d6fd3e58a499f`: `['BikesHelmets262.png', 'BikesHelmets317.png']`
  - `6ed8d52d57e7d99710f2f6204dc919ef24f2d15ead28992bd4b8caab4655d9c9`: `['BikesHelmets425.png', 'BikesHelmets552.png']`
  - `38fa24e3ac8c69bc4c82d1470a8834c133f37f6732b88fe7cd37f84f6296e2a6`: `['BikesHelmets475.png', 'BikesHelmets498.png']`
  - `7f106e24ab9d48229bc19c9dce2823b62d7f2ce4a3f441ad9afcbf956f18e39c`: `['BikesHelmets539.png', 'BikesHelmets695.png']`
- `within_test`: `5` duplicate hash group(s)
  - `8ccaa461cc7b22ad639c60d68547471532d9368fbad0f13579f138c9d4fff221`: `['BikesHelmets120.png', 'BikesHelmets352.png']`
  - `5364e21786dd3a90852cde55a2bd7cbe59e4c62de2ee95ffe3819cc6829172ef`: `['BikesHelmets170.png', 'BikesHelmets212.png']`
  - `0f75215f162803dff6a4d94098bc5e17626fbce0d53fa939234a15ac2ab9295e`: `['BikesHelmets300.png', 'BikesHelmets568.png']`
  - `8c751e5a3098d8d8a02f88ae5bace73135dc540feaafd1da67a9d4cfc34d7fe6`: `['BikesHelmets416.png', 'BikesHelmets610.png']`
  - `969885545e322ae69a3949ce93c501dcf4e995d40ee9a4c1f1342effba51ca7f`: `['BikesHelmets487.png', 'BikesHelmets604.png']`
- `across_train_val`: `26` duplicate hash group(s)
  - `203c235cdc5f213d0e7a1343ff7399d599d281dce88d5cd9ab00d25f5b171be9`: `{'train': ['BikesHelmets710.png'], 'val': ['BikesHelmets325.png']}`
  - `25a0f8282c082d302e5fe535d8a256cf237c51cde1bbff82fb853a06a2dd8f42`: `{'train': ['BikesHelmets277.png'], 'val': ['BikesHelmets6.png']}`
  - `2f3df0b472952c7fac543e24c6b07f5e92821bfb9719106af64fb31fc0655228`: `{'train': ['BikesHelmets574.png'], 'val': ['BikesHelmets164.png', 'BikesHelmets454.png']}`
  - `38fa24e3ac8c69bc4c82d1470a8834c133f37f6732b88fe7cd37f84f6296e2a6`: `{'train': ['BikesHelmets26.png', 'BikesHelmets727.png'], 'val': ['BikesHelmets475.png', 'BikesHelmets498.png']}`
  - `3ef21d400e168ee25bacfa80bb37ad9a49b3a141589b8c9e512585b6d0d0292f`: `{'train': ['BikesHelmets561.png', 'BikesHelmets66.png'], 'val': ['BikesHelmets504.png']}`
  - `513c65857bc6ccbdbaf0dff984acf008fc65d02bec4ce4ea92ef62354bb416e6`: `{'train': ['BikesHelmets17.png', 'BikesHelmets701.png'], 'val': ['BikesHelmets495.png']}`
  - `6851f35f0344740de5f9b598de90fad7b1719c1a60f1d7eaee88db67ef0ef7c3`: `{'train': ['BikesHelmets5.png', 'BikesHelmets588.png', 'BikesHelmets736.png'], 'val': ['BikesHelmets305.png']}`
  - `7d0b1c4cf42c249382255b7e1aac4474fa162dedcf983703b4150d4d13034f7d`: `{'train': ['BikesHelmets567.png'], 'val': ['BikesHelmets273.png']}`
  - `7da8cc007ed3af54aee336ecfaa77770dcd79ac033b1263b47061ed92a14a3d2`: `{'train': ['BikesHelmets389.png'], 'val': ['BikesHelmets608.png']}`
  - `7f106e24ab9d48229bc19c9dce2823b62d7f2ce4a3f441ad9afcbf956f18e39c`: `{'train': ['BikesHelmets237.png'], 'val': ['BikesHelmets539.png', 'BikesHelmets695.png']}`
- `across_train_test`: `17` duplicate hash group(s)
  - `0c044b957cf0b1c74c0fa2191d56f68b4a0abf13a1fa258b9f6cf6d088123e11`: `{'train': ['BikesHelmets38.png', 'BikesHelmets525.png'], 'test': ['BikesHelmets138.png']}`
  - `12c7e03f43c47b2dfffeb353b53cef9375a2039d6a0e32a3b31bbc7cf346204d`: `{'train': ['BikesHelmets740.png'], 'test': ['BikesHelmets171.png']}`
  - `37d0c82a800afd61d3c642f34aaa05bd5e3df02e643beabdb428fdfb5502054a`: `{'train': ['BikesHelmets572.png'], 'test': ['BikesHelmets725.png']}`
  - `38fa24e3ac8c69bc4c82d1470a8834c133f37f6732b88fe7cd37f84f6296e2a6`: `{'train': ['BikesHelmets26.png', 'BikesHelmets727.png'], 'test': ['BikesHelmets691.png']}`
  - `5041573c7ede3dc3d84561a0333ce51008ae013976976595a23c76703027d6bb`: `{'train': ['BikesHelmets208.png', 'BikesHelmets99.png'], 'test': ['BikesHelmets308.png']}`
  - `5392bbc022e108358b3601bb130e74e9397dac4bef9962bb3e2cf88d88aa26c0`: `{'train': ['BikesHelmets753.png'], 'test': ['BikesHelmets88.png']}`
  - `5902b61fe3b01965709ff67ce7cab98084d1ec3950b4f3349285854f65a57c96`: `{'train': ['BikesHelmets521.png', 'BikesHelmets765.png'], 'test': ['BikesHelmets191.png']}`
  - `5caa60939ea3d192349fa1271bd021c42d7865f36ad059b778972b0c237fa81b`: `{'train': ['BikesHelmets156.png'], 'test': ['BikesHelmets248.png']}`
  - `677c51028b710bf84a85d7f00eaf95f0fed206071613717c234b9139825d302b`: `{'train': ['BikesHelmets328.png', 'BikesHelmets358.png', 'BikesHelmets496.png', 'BikesHelmets743.png'], 'test': ['BikesHelmets448.png']}`
  - `6851f35f0344740de5f9b598de90fad7b1719c1a60f1d7eaee88db67ef0ef7c3`: `{'train': ['BikesHelmets5.png', 'BikesHelmets588.png', 'BikesHelmets736.png'], 'test': ['BikesHelmets681.png']}`
- `across_val_test`: `7` duplicate hash group(s)
  - `1a482c97bcb69fa8f80a702e771b3ba3b2f292c8ea4d6f27d0352a94aa6819f3`: `{'val': ['BikesHelmets410.png'], 'test': ['BikesHelmets14.png']}`
  - `38fa24e3ac8c69bc4c82d1470a8834c133f37f6732b88fe7cd37f84f6296e2a6`: `{'val': ['BikesHelmets475.png', 'BikesHelmets498.png'], 'test': ['BikesHelmets691.png']}`
  - `5364e21786dd3a90852cde55a2bd7cbe59e4c62de2ee95ffe3819cc6829172ef`: `{'val': ['BikesHelmets694.png'], 'test': ['BikesHelmets170.png', 'BikesHelmets212.png']}`
  - `6851f35f0344740de5f9b598de90fad7b1719c1a60f1d7eaee88db67ef0ef7c3`: `{'val': ['BikesHelmets305.png'], 'test': ['BikesHelmets681.png']}`
  - `912cccc745ffebffaa1ba7f9034162d690f4fefe2f35ce504004efcf36e30a21`: `{'val': ['BikesHelmets399.png'], 'test': ['BikesHelmets297.png']}`
  - `985a03938fcda332588889a1abdd7f8912d130442155fe43847b5f3e5be7874a`: `{'val': ['BikesHelmets22.png'], 'test': ['BikesHelmets125.png']}`
  - `c164585ca123d96554669a01b0a2cb58388ff72664c1a466157991cc33c3d9d6`: `{'val': ['BikesHelmets669.png'], 'test': ['BikesHelmets435.png']}`

## Bounding Box Statistics

- Minimum box width: `8.00` px
- Maximum box width: `189.00` px
- Average box width: `41.74` px
- Minimum box height: `8.00` px
- Maximum box height: `214.00` px
- Average box height: `46.25` px
- Minimum normalized area: `0.0664%`
- Maximum normalized area: `29.3273%`
- Very small boxes flagged (`width < 10px` or `height < 10px`): `5`
- Unusually large boxes flagged (`area > 20%` or dimension > 75% of image): `2`

### Very Small Box Sample

| Split | Image | Class | W px | H px | Area % |
|---|---|---|---:|---:|---:|
| train | `BikesHelmets137.png` | Without Helmet | 9.00 | 10.00 | 0.09 |
| train | `BikesHelmets137.png` | Without Helmet | 9.00 | 11.00 | 0.10 |
| train | `BikesHelmets338.png` | Without Helmet | 8.00 | 10.00 | 0.07 |
| train | `BikesHelmets572.png` | Without Helmet | 21.00 | 8.00 | 0.16 |
| train | `BikesHelmets708.png` | Without Helmet | 9.00 | 12.00 | 0.09 |

### Unusually Large Box Sample

| Split | Image | Class | W px | H px | Area % |
|---|---|---|---:|---:|---:|
| train | `BikesHelmets649.png` | With Helmet | 165.00 | 214.00 | 29.33 |
| val | `BikesHelmets243.png` | With Helmet | 162.00 | 184.00 | 22.58 |

## Repaired Box Verification

- Expected repaired objects: `17`
- Matched repaired objects: `17`
| Stem | Source Object | Expected Class | Split | Status |
|---|---:|---|---|---|
| `BikesHelmets103` | 1 | Without Helmet | test | matched |
| `BikesHelmets140` | 1 | Without Helmet | train | matched |
| `BikesHelmets205` | 1 | With Helmet | train | matched |
| `BikesHelmets279` | 1 | With Helmet | train | matched |
| `BikesHelmets326` | 1 | With Helmet | val | matched |
| `BikesHelmets343` | 1 | With Helmet | train | matched |
| `BikesHelmets441` | 1 | Without Helmet | train | matched |
| `BikesHelmets444` | 1 | Without Helmet | train | matched |
| `BikesHelmets530` | 1 | With Helmet | train | matched |
| `BikesHelmets616` | 3 | With Helmet | train | matched |
| `BikesHelmets671` | 2 | Without Helmet | val | matched |
| `BikesHelmets706` | 2 | Without Helmet | train | matched |
| `BikesHelmets75` | 1 | With Helmet | test | matched |
| `BikesHelmets75` | 2 | With Helmet | test | matched |
| `BikesHelmets75` | 3 | With Helmet | test | matched |
| `BikesHelmets764` | 1 | With Helmet | train | matched |
| `BikesHelmets80` | 1 | Without Helmet | train | matched |

## Excluded Sample Verification

- Excluded stems present in processed dataset: `0`
- Passed. `BikesHelmets35`, `BikesHelmets459`, and `BikesHelmets735` are absent from all processed splits.

## Visualization Review

- Visualization path: `D:\Projects\Zunoor-FYP-Helmet-Detection-System\data\processed\helmet_detection\visualizations\train_samples_12.png`
- Exists: `True`
- Size: `1560x1680`
- Programmatic review: `existing contact sheet present; visual manual check required for semantic box placement`
- Manual inspection in this QA pass found the sheet nonblank with boxes drawn on expected helmet/head regions, both classes present, and no systematic scaling/shift failure visible.

## Final Verdict

**FAIL**

The dataset fails final QA because exact duplicate image content appears across train/validation/test splits, creating evaluation leakage risk. Label syntax, bounds, filename consistency, repaired-box verification, excluded-sample verification, and visualization review passed. Very small and unusually large boxes are additional review flags.
