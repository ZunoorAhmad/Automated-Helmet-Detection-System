# Duplicate Leakage Analysis

## Problem Description

Final dataset QA found exact duplicate image content inside individual splits and across train/validation/test splits. Cross-split exact duplicates create evaluation leakage because the model can see the same image content during training and evaluation.

This report is analysis only. No dataset images, labels, splits, source annotations, or `archive.zip` were modified.

## Methodology

- Dataset inspected: `data/processed/helmet_detection/`
- Image hash method: SHA-256 over exact PNG file bytes.
- Label comparison: parsed YOLO label files as sorted tuples of `(class_id, x_center, y_center, width, height)` using normalized numeric values.
- Duplicate group definition: one or more processed image files with the same SHA-256 image-content hash.
- Annotation consistency classification: duplicate groups are `IDENTICAL_IMAGE_IDENTICAL_LABELS` when all label tuples match exactly, otherwise `IDENTICAL_IMAGE_DIFFERENT_LABELS`.

## Summary

- Total processed image files: `761`
- Total unique image-content groups: `627`
- Groups containing exactly one image: `537`
- Duplicate groups: `90`
- Redundant image-copy count beyond one canonical copy per hash: `134`
- Cross-split duplicate groups: `44`
- Within-split-only duplicate groups: `46`
- Identical-image identical-label groups: `0`
- Identical-image different-label groups: `90`

## Unique Image Count Distribution

| Copies Per Hash Group | Group Count | Image File References |
|---:|---:|---:|
| 1 | 537 | 537 |
| 2 | 55 | 110 |
| 3 | 29 | 87 |
| 4 | 3 | 12 |
| 5 | 3 | 15 |

## Within-Split vs Cross-Split Duplicate Categories

| Category | Duplicate Groups | File References |
|---|---:|---:|
| only within train | 41 | 92 |
| only within val | 2 | 4 |
| only within test | 3 | 6 |
| train + val | 23 | 60 |
| train + test | 14 | 40 |
| val + test | 4 | 9 |
| all three splits | 3 | 13 |

## Annotation Consistency

| Classification | Group Count |
|---|---:|
| IDENTICAL_IMAGE_IDENTICAL_LABELS | 0 |
| IDENTICAL_IMAGE_DIFFERENT_LABELS | 90 |

### Different-Label Duplicate Groups

#### 1. `0c044b957cf0b1c74c0fa2191d56f68b4a0abf13a1fa258b9f6cf6d088123e11`

- Copies: `3`
- Category: `train + test`
- Files: BikesHelmets38.png (train), BikesHelmets525.png (train), BikesHelmets138.png (test)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets38.png` (train) | `0 0.771250 0.205776 0.092500 0.144404`<br>`1 0.216250 0.250903 0.097500 0.155235` |
| 2 | `BikesHelmets525.png` (train) | `0 0.771250 0.203971 0.082500 0.133574`<br>`1 0.220000 0.252708 0.080000 0.137184` |
| 3 | `BikesHelmets138.png` (test) | `0 0.773750 0.196751 0.107500 0.162455`<br>`1 0.221250 0.250903 0.097500 0.162455` |

#### 2. `0c834d7d7adbcfce7bfe982cb99fedd06d8853f640d533bc24c3f6a37daf4138`

- Copies: `2`
- Category: `only within train`
- Files: BikesHelmets270.png (train), BikesHelmets400.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets270.png` (train) | `0 0.531250 0.202842 0.202500 0.276486` |
| 2 | `BikesHelmets400.png` (train) | `0 0.526250 0.200258 0.192500 0.271318` |

#### 3. `0f75215f162803dff6a4d94098bc5e17626fbce0d53fa939234a15ac2ab9295e`

- Copies: `2`
- Category: `only within test`
- Files: BikesHelmets300.png (test), BikesHelmets568.png (test)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets300.png` (test) | `0 0.521250 0.176806 0.112500 0.201521` |
| 2 | `BikesHelmets568.png` (test) | `0 0.517500 0.173004 0.135000 0.224335` |

#### 4. `0fbc8072689d8fbbc527ef792a18f0366bc5b369140195dd371797c4467bdec6`

- Copies: `2`
- Category: `only within train`
- Files: BikesHelmets102.png (train), BikesHelmets287.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets102.png` (train) | `0 0.683805 0.132500 0.138817 0.150000` |
| 2 | `BikesHelmets287.png` (train) | `0 0.678663 0.130000 0.123393 0.140000` |

#### 5. `1005dacc2abf45f3d341ba666ee8762ff31b561ef1357cf4ac8b9533a16e1a68`

- Copies: `2`
- Category: `only within train`
- Files: BikesHelmets375.png (train), BikesHelmets422.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets375.png` (train) | `0 0.640000 0.135514 0.045000 0.074766`<br>`1 0.085000 0.240654 0.065000 0.126168`<br>`1 0.850000 0.261682 0.065000 0.130841` |
| 2 | `BikesHelmets422.png` (train) | `0 0.691250 0.151869 0.047500 0.079439`<br>`1 0.087500 0.257009 0.060000 0.121495`<br>`1 0.331250 0.280374 0.057500 0.130841`<br>`1 0.608750 0.357477 0.072500 0.154206`<br>`1 0.915000 0.278037 0.070000 0.107477` |

#### 6. `12c7e03f43c47b2dfffeb353b53cef9375a2039d6a0e32a3b31bbc7cf346204d`

- Copies: `2`
- Category: `train + test`
- Files: BikesHelmets740.png (train), BikesHelmets171.png (test)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets740.png` (train) | `0 0.200000 0.204433 0.055000 0.123153`<br>`0 0.797500 0.187192 0.050000 0.108374`<br>`1 0.075000 0.211823 0.065000 0.128079`<br>`1 0.297500 0.224138 0.060000 0.123153`<br>`1 0.533750 0.216749 0.057500 0.118227`<br>`1 0.617500 0.174877 0.040000 0.113300`<br>`1 0.890000 0.169951 0.055000 0.123153` |
| 2 | `BikesHelmets171.png` (test) | `0 0.251250 0.206897 0.052500 0.118227`<br>`0 0.797500 0.187192 0.050000 0.108374`<br>`1 0.532500 0.211823 0.050000 0.128079`<br>`1 0.891250 0.177340 0.057500 0.118227` |

#### 7. `196f229998658e4f75a33e69f5fb90282c96db7c8706e2ada2b93085eeb15901`

- Copies: `2`
- Category: `only within train`
- Files: BikesHelmets371.png (train), BikesHelmets528.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets371.png` (train) | `0 0.906250 0.479339 0.062500 0.107438`<br>`1 0.155000 0.138430 0.085000 0.152893`<br>`1 0.436250 0.237603 0.062500 0.119835`<br>`1 0.617500 0.318182 0.060000 0.123967` |
| 2 | `BikesHelmets528.png` (train) | `0 0.901250 0.473140 0.062500 0.111570`<br>`1 0.158750 0.136364 0.087500 0.157025`<br>`1 0.438750 0.239669 0.077500 0.132231`<br>`1 0.618750 0.320248 0.062500 0.128099` |

#### 8. `1a482c97bcb69fa8f80a702e771b3ba3b2f292c8ea4d6f27d0352a94aa6819f3`

- Copies: `2`
- Category: `val + test`
- Files: BikesHelmets410.png (val), BikesHelmets14.png (test)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets410.png` (val) | `0 0.487500 0.461883 0.150000 0.340807` |
| 2 | `BikesHelmets14.png` (test) | `0 0.490000 0.457399 0.155000 0.322870` |

#### 9. `203c235cdc5f213d0e7a1343ff7399d599d281dce88d5cd9ab00d25f5b171be9`

- Copies: `2`
- Category: `train + val`
- Files: BikesHelmets710.png (train), BikesHelmets325.png (val)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets710.png` (train) | `1 0.427500 0.341085 0.065000 0.069767`<br>`1 0.502500 0.344961 0.055000 0.077519`<br>`1 0.707500 0.445736 0.060000 0.085271` |
| 2 | `BikesHelmets325.png` (val) | `1 0.083750 0.346899 0.057500 0.096899`<br>`1 0.328750 0.323643 0.037500 0.073643`<br>`1 0.423750 0.335271 0.062500 0.089147`<br>`1 0.503750 0.346899 0.057500 0.096899`<br>`1 0.703750 0.441860 0.042500 0.093023` |

#### 10. `22eb097e0bdc2105b71fea621ac5dc2607964114028bde7db7178572ac099273`

- Copies: `2`
- Category: `only within train`
- Files: BikesHelmets111.png (train), BikesHelmets666.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets111.png` (train) | `1 0.413750 0.237828 0.087500 0.153558` |
| 2 | `BikesHelmets666.png` (train) | `1 0.416250 0.247191 0.087500 0.119850` |

#### 11. `25a0f8282c082d302e5fe535d8a256cf237c51cde1bbff82fb853a06a2dd8f42`

- Copies: `2`
- Category: `train + val`
- Files: BikesHelmets277.png (train), BikesHelmets6.png (val)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets277.png` (train) | `0 0.397500 0.164444 0.090000 0.186667`<br>`0 0.671250 0.153333 0.062500 0.146667`<br>`0 0.833750 0.140000 0.092500 0.173333` |
| 2 | `BikesHelmets6.png` (val) | `0 0.395000 0.157778 0.085000 0.164444`<br>`0 0.458750 0.100000 0.062500 0.128889`<br>`0 0.613750 0.153333 0.052500 0.137778`<br>`0 0.668750 0.155556 0.062500 0.151111`<br>`0 0.836250 0.142222 0.107500 0.177778` |

#### 12. `28df81698547b6d41ae7765f7a3d9285b4b3b19d26d8b3840a64bc24c4b7dc9e`

- Copies: `3`
- Category: `only within train`
- Files: BikesHelmets211.png (train), BikesHelmets265.png (train), BikesHelmets625.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets211.png` (train) | `0 0.467500 0.185393 0.140000 0.228464` |
| 2 | `BikesHelmets265.png` (train) | `0 0.463750 0.177903 0.147500 0.250936` |
| 3 | `BikesHelmets625.png` (train) | `0 0.468750 0.176030 0.137500 0.209738` |

#### 13. `2b64dbb572347ad5a5dc8b4d8af162d67f87cc0ed4b24d0befa7ebce95e1223c`

- Copies: `2`
- Category: `only within train`
- Files: BikesHelmets176.png (train), BikesHelmets298.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets176.png` (train) | `1 0.326250 0.211679 0.082500 0.145985`<br>`1 0.658750 0.277372 0.047500 0.065693` |
| 2 | `BikesHelmets298.png` (train) | `1 0.330000 0.213504 0.085000 0.127737`<br>`1 0.661250 0.281022 0.037500 0.065693` |

#### 14. `2e6a1bc77d1ceea2c5fc44312ab993ba9b3a747b9e34125afc674e7c32e5a278`

- Copies: `2`
- Category: `only within train`
- Files: BikesHelmets278.png (train), BikesHelmets503.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets278.png` (train) | `0 0.548750 0.155431 0.117500 0.191011` |
| 2 | `BikesHelmets503.png` (train) | `0 0.545000 0.153558 0.140000 0.202247` |

#### 15. `2f3df0b472952c7fac543e24c6b07f5e92821bfb9719106af64fb31fc0655228`

- Copies: `3`
- Category: `train + val`
- Files: BikesHelmets574.png (train), BikesHelmets164.png (val), BikesHelmets454.png (val)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets574.png` (train) | `0 0.222500 0.208955 0.050000 0.097015`<br>`0 0.350000 0.199627 0.070000 0.108209`<br>`0 0.538750 0.180970 0.077500 0.130597`<br>`0 0.642500 0.194030 0.065000 0.141791`<br>`0 0.771250 0.158582 0.107500 0.190299` |
| 2 | `BikesHelmets164.png` (val) | `0 0.045000 0.246269 0.045000 0.089552`<br>`0 0.135000 0.222015 0.050000 0.093284`<br>`0 0.225000 0.207090 0.045000 0.085821`<br>`0 0.347500 0.201493 0.055000 0.104478`<br>`0 0.537500 0.186567 0.070000 0.126866`<br>`0 0.638750 0.201493 0.072500 0.164179`<br>`0 0.775000 0.160448 0.105000 0.179104` |
| 3 | `BikesHelmets454.png` (val) | `0 0.347500 0.199627 0.050000 0.093284`<br>`0 0.538750 0.182836 0.077500 0.119403`<br>`0 0.640000 0.194030 0.065000 0.149254`<br>`0 0.772500 0.152985 0.090000 0.186567` |

#### 16. `37d0c82a800afd61d3c642f34aaa05bd5e3df02e643beabdb428fdfb5502054a`

- Copies: `2`
- Category: `train + test`
- Files: BikesHelmets572.png (train), BikesHelmets725.png (test)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets572.png` (train) | `1 0.053750 0.332046 0.047500 0.084942`<br>`1 0.261250 0.293436 0.052500 0.030888`<br>`1 0.528750 0.111969 0.082500 0.146718`<br>`1 0.771250 0.306950 0.052500 0.081081`<br>`1 0.920000 0.355212 0.035000 0.077220` |
| 2 | `BikesHelmets725.png` (test) | `1 0.266250 0.326255 0.062500 0.104247`<br>`1 0.531250 0.115830 0.102500 0.154440`<br>`1 0.773750 0.310811 0.077500 0.104247` |

#### 17. `38fa24e3ac8c69bc4c82d1470a8834c133f37f6732b88fe7cd37f84f6296e2a6`

- Copies: `5`
- Category: `all three splits`
- Files: BikesHelmets26.png (train), BikesHelmets727.png (train), BikesHelmets475.png (val), BikesHelmets498.png (val), BikesHelmets691.png (test)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets26.png` (train) | `0 0.484167 0.443750 0.225000 0.347500`<br>`0 0.619167 0.592500 0.191667 0.300000` |
| 2 | `BikesHelmets727.png` (train) | `0 0.489167 0.451250 0.221667 0.372500` |
| 3 | `BikesHelmets475.png` (val) | `0 0.480833 0.441250 0.195000 0.362500` |
| 4 | `BikesHelmets498.png` (val) | `0 0.485833 0.440000 0.225000 0.370000` |
| 5 | `BikesHelmets691.png` (test) | `0 0.477500 0.450000 0.245000 0.350000` |

#### 18. `3b49688591ea6486ed406d2831b804894b6d48e551304991bc9ab888ec10ed30`

- Copies: `2`
- Category: `only within train`
- Files: BikesHelmets112.png (train), BikesHelmets402.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets112.png` (train) | `1 0.338750 0.236842 0.142500 0.289474`<br>`1 0.660000 0.239035 0.165000 0.311404` |
| 2 | `BikesHelmets402.png` (train) | `1 0.338750 0.230263 0.132500 0.276316`<br>`1 0.656250 0.223684 0.147500 0.307018` |

#### 19. `3ef21d400e168ee25bacfa80bb37ad9a49b3a141589b8c9e512585b6d0d0292f`

- Copies: `3`
- Category: `train + val`
- Files: BikesHelmets561.png (train), BikesHelmets66.png (train), BikesHelmets504.png (val)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets561.png` (train) | `1 0.535000 0.161667 0.085000 0.143333` |
| 2 | `BikesHelmets66.png` (train) | `1 0.531250 0.160000 0.082500 0.146667`<br>`1 0.583750 0.145000 0.057500 0.143333`<br>`1 0.637500 0.158333 0.095000 0.143333` |
| 3 | `BikesHelmets504.png` (val) | `1 0.525000 0.160000 0.075000 0.140000` |

#### 20. `434f67cc92f8683ddd5577ce49006d254446ad266c7ad6b86d7e36ed11bb84bf`

- Copies: `2`
- Category: `only within train`
- Files: BikesHelmets40.png (train), BikesHelmets81.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets40.png` (train) | `0 0.375556 0.212500 0.137778 0.100000`<br>`0 0.662222 0.190000 0.151111 0.100000` |
| 2 | `BikesHelmets81.png` (train) | `0 0.371111 0.210000 0.155556 0.110000`<br>`0 0.666667 0.195000 0.195556 0.115000` |

#### 21. `4a80a644cc17d78320cfbdc932d72e5aaf6ed30511b369547ac9be824999fcba`

- Copies: `3`
- Category: `only within train`
- Files: BikesHelmets288.png (train), BikesHelmets458.png (train), BikesHelmets590.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets288.png` (train) | `0 0.750000 0.107287 0.115000 0.190283` |
| 2 | `BikesHelmets458.png` (train) | `0 0.757500 0.103239 0.125000 0.190283` |
| 3 | `BikesHelmets590.png` (train) | `0 0.752500 0.105263 0.120000 0.194332` |

#### 22. `4d3113ecb6ca393dd696f2e3dfb22604ce8d3bf8aaabd2021b4c78879f4732cc`

- Copies: `3`
- Category: `only within train`
- Files: BikesHelmets29.png (train), BikesHelmets713.png (train), BikesHelmets732.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets29.png` (train) | `0 0.341346 0.139437 0.132692 0.245070` |
| 2 | `BikesHelmets713.png` (train) | `0 0.338462 0.145070 0.123077 0.245070` |
| 3 | `BikesHelmets732.png` (train) | `0 0.337500 0.138028 0.117308 0.242254` |

#### 23. `4fd9628e7eed4c100ab5f471fc1105c8e92f13199e05079ef98b477bb472865f`

- Copies: `2`
- Category: `only within train`
- Files: BikesHelmets207.png (train), BikesHelmets674.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets207.png` (train) | `0 0.471250 0.199695 0.117500 0.155488`<br>`0 0.653750 0.208841 0.122500 0.149390` |
| 2 | `BikesHelmets674.png` (train) | `0 0.467500 0.202744 0.115000 0.149390`<br>`0 0.652500 0.210366 0.120000 0.146341` |

#### 24. `5041573c7ede3dc3d84561a0333ce51008ae013976976595a23c76703027d6bb`

- Copies: `3`
- Category: `train + test`
- Files: BikesHelmets208.png (train), BikesHelmets99.png (train), BikesHelmets308.png (test)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets208.png` (train) | `0 0.707500 0.302041 0.075000 0.130612`<br>`0 0.847500 0.346939 0.085000 0.130612`<br>`1 0.190000 0.291837 0.070000 0.126531`<br>`1 0.443750 0.271429 0.067500 0.126531` |
| 2 | `BikesHelmets99.png` (train) | `0 0.703750 0.295918 0.067500 0.110204`<br>`0 0.847500 0.346939 0.070000 0.138776`<br>`1 0.191250 0.291837 0.067500 0.118367`<br>`1 0.442500 0.275510 0.080000 0.126531` |
| 3 | `BikesHelmets308.png` (test) | `0 0.706250 0.302041 0.067500 0.097959`<br>`0 0.847500 0.346939 0.070000 0.122449`<br>`1 0.192500 0.295918 0.075000 0.118367`<br>`1 0.442500 0.271429 0.060000 0.126531` |

#### 25. `513c65857bc6ccbdbaf0dff984acf008fc65d02bec4ce4ea92ef62354bb416e6`

- Copies: `3`
- Category: `train + val`
- Files: BikesHelmets17.png (train), BikesHelmets701.png (train), BikesHelmets495.png (val)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets17.png` (train) | `0 0.496250 0.291111 0.052500 0.120000`<br>`0 0.742500 0.271111 0.085000 0.186667` |
| 2 | `BikesHelmets701.png` (train) | `0 0.497500 0.288889 0.065000 0.133333`<br>`0 0.738750 0.266667 0.087500 0.151111` |
| 3 | `BikesHelmets495.png` (val) | `0 0.498750 0.288889 0.067500 0.142222`<br>`0 0.737500 0.264444 0.070000 0.146667` |

#### 26. `514b0939f4d55e7c382fded4cb72294107f9f160a223bfaf0216c7eb6e9cf76d`

- Copies: `3`
- Category: `only within train`
- Files: BikesHelmets187.png (train), BikesHelmets427.png (train), BikesHelmets658.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets187.png` (train) | `0 0.657051 0.116071 0.117521 0.182143` |
| 2 | `BikesHelmets427.png` (train) | `0 0.662393 0.114286 0.123932 0.185714` |
| 3 | `BikesHelmets658.png` (train) | `0 0.657051 0.121429 0.130342 0.185714` |

#### 27. `51564cb942efa8558cd64c580f528397012cda310fd4eb75247a475cf9d1f671`

- Copies: `3`
- Category: `only within train`
- Files: BikesHelmets114.png (train), BikesHelmets124.png (train), BikesHelmets131.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets114.png` (train) | `0 0.265000 0.235000 0.070000 0.110000`<br>`0 0.460000 0.268333 0.060000 0.090000`<br>`0 0.718750 0.260000 0.052500 0.080000`<br>`0 0.895000 0.270000 0.070000 0.120000` |
| 2 | `BikesHelmets124.png` (train) | `0 0.187500 0.261667 0.070000 0.116667`<br>`0 0.372500 0.273333 0.055000 0.080000`<br>`0 0.895000 0.270000 0.065000 0.106667` |
| 3 | `BikesHelmets131.png` (train) | `0 0.186250 0.255000 0.072500 0.110000`<br>`0 0.263750 0.238333 0.067500 0.103333`<br>`0 0.368750 0.273333 0.062500 0.080000`<br>`0 0.457500 0.271667 0.045000 0.076667`<br>`0 0.670000 0.281667 0.040000 0.063333`<br>`0 0.720000 0.258333 0.045000 0.076667`<br>`0 0.893750 0.276667 0.072500 0.106667` |

#### 28. `5364e21786dd3a90852cde55a2bd7cbe59e4c62de2ee95ffe3819cc6829172ef`

- Copies: `3`
- Category: `val + test`
- Files: BikesHelmets694.png (val), BikesHelmets170.png (test), BikesHelmets212.png (test)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets694.png` (val) | `1 0.357500 0.103383 0.115000 0.184211` |
| 2 | `BikesHelmets170.png` (test) | `1 0.361250 0.105263 0.112500 0.165414` |
| 3 | `BikesHelmets212.png` (test) | `1 0.358750 0.101504 0.117500 0.165414` |

#### 29. `5392bbc022e108358b3601bb130e74e9397dac4bef9962bb3e2cf88d88aa26c0`

- Copies: `2`
- Category: `train + test`
- Files: BikesHelmets753.png (train), BikesHelmets88.png (test)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets753.png` (train) | `0 0.603750 0.123596 0.107500 0.172285`<br>`0 0.748750 0.101124 0.112500 0.172285` |
| 2 | `BikesHelmets88.png` (test) | `0 0.601250 0.140449 0.112500 0.198502`<br>`0 0.746250 0.102996 0.117500 0.168539` |

#### 30. `5902b61fe3b01965709ff67ce7cab98084d1ec3950b4f3349285854f65a57c96`

- Copies: `3`
- Category: `train + test`
- Files: BikesHelmets521.png (train), BikesHelmets765.png (train), BikesHelmets191.png (test)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets521.png` (train) | `0 0.555000 0.166667 0.155000 0.262222` |
| 2 | `BikesHelmets765.png` (train) | `0 0.572500 0.173333 0.180000 0.231111` |
| 3 | `BikesHelmets191.png` (test) | `0 0.570000 0.182222 0.160000 0.266667` |

#### 31. `5caa60939ea3d192349fa1271bd021c42d7865f36ad059b778972b0c237fa81b`

- Copies: `2`
- Category: `train + test`
- Files: BikesHelmets156.png (train), BikesHelmets248.png (test)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets156.png` (train) | `1 0.467500 0.122807 0.105000 0.192982` |
| 2 | `BikesHelmets248.png` (test) | `1 0.466250 0.129386 0.087500 0.179825` |

#### 32. `677c51028b710bf84a85d7f00eaf95f0fed206071613717c234b9139825d302b`

- Copies: `5`
- Category: `train + test`
- Files: BikesHelmets328.png (train), BikesHelmets358.png (train), BikesHelmets496.png (train), BikesHelmets743.png (train), BikesHelmets448.png (test)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets328.png` (train) | `1 0.553750 0.146667 0.112500 0.166667` |
| 2 | `BikesHelmets358.png` (train) | `1 0.557500 0.158333 0.120000 0.176667` |
| 3 | `BikesHelmets496.png` (train) | `1 0.562500 0.156667 0.120000 0.200000` |
| 4 | `BikesHelmets743.png` (train) | `1 0.555000 0.148333 0.115000 0.176667` |
| 5 | `BikesHelmets448.png` (test) | `1 0.556250 0.153333 0.117500 0.193333` |

#### 33. `6851f35f0344740de5f9b598de90fad7b1719c1a60f1d7eaee88db67ef0ef7c3`

- Copies: `5`
- Category: `all three splits`
- Files: BikesHelmets5.png (train), BikesHelmets588.png (train), BikesHelmets736.png (train), BikesHelmets305.png (val), BikesHelmets681.png (test)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets5.png` (train) | `1 0.372500 0.108000 0.145000 0.200000` |
| 2 | `BikesHelmets588.png` (train) | `1 0.367500 0.106000 0.120000 0.196000` |
| 3 | `BikesHelmets736.png` (train) | `1 0.371250 0.106000 0.137500 0.204000` |
| 4 | `BikesHelmets305.png` (val) | `1 0.375000 0.116000 0.140000 0.216000` |
| 5 | `BikesHelmets681.png` (test) | `1 0.365000 0.110000 0.115000 0.212000` |

#### 34. `6a426f3e2429f4c4c6995ea769d79fd3ff07e47372b6c9216fa22829533b767c`

- Copies: `3`
- Category: `only within train`
- Files: BikesHelmets636.png (train), BikesHelmets65.png (train), BikesHelmets703.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets636.png` (train) | `0 0.322500 0.206667 0.075000 0.137778`<br>`0 0.372500 0.102222 0.070000 0.142222`<br>`0 0.507500 0.348889 0.105000 0.155556` |
| 2 | `BikesHelmets65.png` (train) | `0 0.326250 0.211111 0.072500 0.137778`<br>`0 0.375000 0.095556 0.065000 0.111111`<br>`0 0.508750 0.353333 0.107500 0.182222` |
| 3 | `BikesHelmets703.png` (train) | `0 0.331250 0.213333 0.082500 0.133333`<br>`0 0.378750 0.088889 0.072500 0.115556`<br>`0 0.508750 0.346667 0.107500 0.168889` |

#### 35. `6ed8d52d57e7d99710f2f6204dc919ef24f2d15ead28992bd4b8caab4655d9c9`

- Copies: `2`
- Category: `only within val`
- Files: BikesHelmets425.png (val), BikesHelmets552.png (val)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets425.png` (val) | `0 0.415000 0.419476 0.270000 0.434457` |
| 2 | `BikesHelmets552.png` (val) | `0 0.410000 0.421348 0.255000 0.393258`<br>`0 0.626250 0.413858 0.152500 0.333333` |

#### 36. `71fd2ed5612e43b6b63a08e4aac6e570565397d8ba53106bc4120f88614e2f49`

- Copies: `3`
- Category: `only within train`
- Files: BikesHelmets58.png (train), BikesHelmets581.png (train), BikesHelmets717.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets58.png` (train) | `0 0.482500 0.272165 0.108333 0.127835` |
| 2 | `BikesHelmets581.png` (train) | `0 0.488333 0.268041 0.096667 0.119588`<br>`1 0.631667 0.239175 0.073333 0.090722` |
| 3 | `BikesHelmets717.png` (train) | `0 0.488333 0.276289 0.096667 0.127835` |

#### 37. `7246c9473b44a8bae77e7d7ececfbae22c27b356667823b762696ce1f693f8fc`

- Copies: `2`
- Category: `only within train`
- Files: BikesHelmets393.png (train), BikesHelmets430.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets393.png` (train) | `1 0.250000 0.279553 0.080000 0.099042`<br>`1 0.651250 0.230032 0.097500 0.121406` |
| 2 | `BikesHelmets430.png` (train) | `1 0.237500 0.282748 0.065000 0.079872`<br>`1 0.657500 0.234824 0.100000 0.118211` |

#### 38. `790757991aa2e0a95d48dc364e2d7ce2f5ce2c2ca4ba7a316415f4f7699cb995`

- Copies: `2`
- Category: `only within train`
- Files: BikesHelmets429.png (train), BikesHelmets546.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets429.png` (train) | `1 0.392500 0.142322 0.070000 0.134831` |
| 2 | `BikesHelmets546.png` (train) | `1 0.393750 0.144195 0.072500 0.131086` |

#### 39. `7d0b1c4cf42c249382255b7e1aac4474fa162dedcf983703b4150d4d13034f7d`

- Copies: `2`
- Category: `train + val`
- Files: BikesHelmets567.png (train), BikesHelmets273.png (val)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets567.png` (train) | `0 0.180162 0.119114 0.121457 0.171745`<br>`0 0.531377 0.076177 0.062753 0.091413` |
| 2 | `BikesHelmets273.png` (val) | `0 0.184211 0.119114 0.129555 0.171745`<br>`0 0.533401 0.076177 0.058704 0.085873`<br>`0 0.808704 0.055402 0.103239 0.110803` |

#### 40. `7da8cc007ed3af54aee336ecfaa77770dcd79ac033b1263b47061ed92a14a3d2`

- Copies: `2`
- Category: `train + val`
- Files: BikesHelmets389.png (train), BikesHelmets608.png (val)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets389.png` (train) | `0 0.501250 0.217489 0.187500 0.390135` |
| 2 | `BikesHelmets608.png` (val) | `0 0.500000 0.199552 0.175000 0.381166` |

#### 41. `7f106e24ab9d48229bc19c9dce2823b62d7f2ce4a3f441ad9afcbf956f18e39c`

- Copies: `3`
- Category: `train + val`
- Files: BikesHelmets237.png (train), BikesHelmets539.png (val), BikesHelmets695.png (val)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets237.png` (train) | `0 0.481250 0.164794 0.137500 0.202247` |
| 2 | `BikesHelmets539.png` (val) | `0 0.482500 0.168539 0.125000 0.194757` |
| 3 | `BikesHelmets695.png` (val) | `0 0.483750 0.174157 0.127500 0.191011` |

#### 42. `81388c80c14231003f07c3ca52c30f1f9e4cc93f3e1f91e119b2276020ee6ea8`

- Copies: `2`
- Category: `train + val`
- Files: BikesHelmets644.png (train), BikesHelmets611.png (val)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets644.png` (train) | `0 0.636250 0.392276 0.097500 0.182927`<br>`0 0.685000 0.166667 0.095000 0.211382`<br>`1 0.351250 0.087398 0.087500 0.142276` |
| 2 | `BikesHelmets611.png` (val) | `0 0.636250 0.398374 0.092500 0.154472`<br>`0 0.680000 0.162602 0.075000 0.154472`<br>`1 0.345000 0.101626 0.075000 0.162602` |

#### 43. `8579e723d8be10a7843b368fa91a1446d5a63c830ae25d4d38d5d6062938397a`

- Copies: `3`
- Category: `only within train`
- Files: BikesHelmets20.png (train), BikesHelmets258.png (train), BikesHelmets470.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets20.png` (train) | `0 0.425000 0.386250 0.230000 0.192500`<br>`0 0.708333 0.567500 0.390000 0.330000` |
| 2 | `BikesHelmets258.png` (train) | `0 0.420000 0.387500 0.206667 0.170000` |
| 3 | `BikesHelmets470.png` (train) | `0 0.420000 0.386250 0.213333 0.167500` |

#### 44. `891191947e3457b04ead08ff362930f236a06890fa58f5e0beabe15ff554b542`

- Copies: `2`
- Category: `train + val`
- Files: BikesHelmets394.png (train), BikesHelmets47.png (val)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets394.png` (train) | `1 0.205000 0.407197 0.105000 0.170455`<br>`1 0.471250 0.416667 0.082500 0.136364`<br>`1 0.668750 0.399621 0.082500 0.132576`<br>`1 0.905000 0.393939 0.075000 0.121212` |
| 2 | `BikesHelmets47.png` (val) | `1 0.203750 0.401515 0.097500 0.159091`<br>`1 0.472500 0.412879 0.085000 0.128788`<br>`1 0.670000 0.401515 0.080000 0.136364` |

#### 45. `8a67a58adf45142c55144f4e9f183bb1f321ee6acfb989e4a03ed94c8825ca0f`

- Copies: `2`
- Category: `only within train`
- Files: BikesHelmets199.png (train), BikesHelmets413.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets199.png` (train) | `0 0.706250 0.106667 0.147500 0.204444` |
| 2 | `BikesHelmets413.png` (train) | `0 0.700000 0.100000 0.135000 0.191111` |

#### 46. `8c751e5a3098d8d8a02f88ae5bace73135dc540feaafd1da67a9d4cfc34d7fe6`

- Copies: `2`
- Category: `only within test`
- Files: BikesHelmets416.png (test), BikesHelmets610.png (test)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets416.png` (test) | `0 0.445902 0.108750 0.222951 0.192500`<br>`0 0.740984 0.180000 0.183607 0.190000` |
| 2 | `BikesHelmets610.png` (test) | `0 0.445902 0.121250 0.242623 0.232500`<br>`0 0.744262 0.188750 0.190164 0.207500` |

#### 47. `8ccaa461cc7b22ad639c60d68547471532d9368fbad0f13579f138c9d4fff221`

- Copies: `4`
- Category: `train + test`
- Files: BikesHelmets167.png (train), BikesHelmets761.png (train), BikesHelmets120.png (test), BikesHelmets352.png (test)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets167.png` (train) | `0 0.470990 0.093656 0.102389 0.187311` |
| 2 | `BikesHelmets761.png` (train) | `0 0.473549 0.096677 0.107509 0.187311` |
| 3 | `BikesHelmets120.png` (test) | `0 0.474403 0.098187 0.102389 0.190332` |
| 4 | `BikesHelmets352.png` (test) | `0 0.470990 0.101208 0.105802 0.190332` |

#### 48. `8e925238ed3ecf75afd691c1c1d812e45cda2e3b059d52618f8d6fd3e58a499f`

- Copies: `4`
- Category: `train + val`
- Files: BikesHelmets267.png (train), BikesHelmets327.png (train), BikesHelmets262.png (val), BikesHelmets317.png (val)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets267.png` (train) | `0 0.502712 0.340108 0.090416 0.159892` |
| 2 | `BikesHelmets327.png` (train) | `0 0.504521 0.338753 0.097649 0.157182` |
| 3 | `BikesHelmets262.png` (val) | `0 0.503617 0.341463 0.092224 0.157182` |
| 4 | `BikesHelmets317.png` (val) | `0 0.503617 0.334688 0.092224 0.154472` |

#### 49. `9054d95a3d4c56b4b2ea7cd08368ff8317f730f40c009065ab677631a39fe136`

- Copies: `2`
- Category: `only within train`
- Files: BikesHelmets175.png (train), BikesHelmets266.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets175.png` (train) | `1 0.521250 0.291815 0.072500 0.099644`<br>`1 0.897500 0.179715 0.065000 0.074733` |
| 2 | `BikesHelmets266.png` (train) | `1 0.517500 0.282918 0.070000 0.110320`<br>`1 0.578750 0.259786 0.062500 0.120996`<br>`1 0.896250 0.192171 0.062500 0.099644` |

#### 50. `90d2b6c62adf608334bc83e986b4341e42504539c93140185ad84e41a868d55d`

- Copies: `4`
- Category: `train + test`
- Files: BikesHelmets130.png (train), BikesHelmets260.png (train), BikesHelmets556.png (train), BikesHelmets45.png (test)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets130.png` (train) | `1 0.541250 0.189850 0.152500 0.199248` |
| 2 | `BikesHelmets260.png` (train) | `1 0.531250 0.180451 0.127500 0.187970` |
| 3 | `BikesHelmets556.png` (train) | `1 0.532500 0.184211 0.130000 0.195489` |
| 4 | `BikesHelmets45.png` (test) | `0 0.535000 0.180451 0.135000 0.210526` |

#### 51. `912cccc745ffebffaa1ba7f9034162d690f4fefe2f35ce504004efcf36e30a21`

- Copies: `3`
- Category: `all three splits`
- Files: BikesHelmets614.png (train), BikesHelmets399.png (val), BikesHelmets297.png (test)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets614.png` (train) | `1 0.216250 0.404494 0.042500 0.067416`<br>`1 0.373750 0.344569 0.032500 0.044944`<br>`1 0.482500 0.438202 0.050000 0.089888`<br>`1 0.705000 0.398876 0.050000 0.078652` |
| 2 | `BikesHelmets399.png` (val) | `0 0.215000 0.402622 0.035000 0.063670`<br>`0 0.552500 0.400749 0.035000 0.067416`<br>`1 0.295000 0.367041 0.040000 0.067416`<br>`1 0.385000 0.440075 0.040000 0.078652`<br>`1 0.481250 0.441948 0.052500 0.104869`<br>`1 0.706250 0.398876 0.052500 0.086142` |
| 3 | `BikesHelmets297.png` (test) | `0 0.218750 0.406367 0.047500 0.078652`<br>`0 0.551250 0.398876 0.037500 0.071161`<br>`0 0.603750 0.380150 0.042500 0.063670`<br>`1 0.140000 0.453184 0.045000 0.082397`<br>`1 0.296250 0.368914 0.042500 0.071161`<br>`1 0.373750 0.348315 0.032500 0.052434`<br>`1 0.382500 0.436330 0.045000 0.086142`<br>`1 0.477500 0.353933 0.035000 0.056180`<br>`1 0.486250 0.441948 0.062500 0.097378`<br>`1 0.706250 0.402622 0.057500 0.086142`<br>`1 0.810000 0.337079 0.035000 0.052434` |

#### 52. `93578ac768fff609e3237ec42464ba0395086bcd7b71e2d184f3bcec54900df1`

- Copies: `2`
- Category: `only within train`
- Files: BikesHelmets367.png (train), BikesHelmets481.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets367.png` (train) | `0 0.570312 0.297118 0.182292 0.248337` |
| 2 | `BikesHelmets481.png` (train) | `0 0.572917 0.300443 0.177083 0.259424`<br>`0 0.758681 0.323725 0.170139 0.217295` |

#### 53. `93cf90e9acf9d02c1a216110bebebcef776bf4fdfcf50dde12cf270e6fac1cd8`

- Copies: `3`
- Category: `train + test`
- Files: BikesHelmets302.png (train), BikesHelmets397.png (train), BikesHelmets49.png (test)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets302.png` (train) | `0 0.488750 0.206000 0.117500 0.172000` |
| 2 | `BikesHelmets397.png` (train) | `0 0.491250 0.200000 0.122500 0.192000`<br>`1 0.677500 0.152000 0.075000 0.144000` |
| 3 | `BikesHelmets49.png` (test) | `0 0.487500 0.194000 0.105000 0.196000`<br>`1 0.681250 0.146000 0.077500 0.140000` |

#### 54. `947210d85dfe5cb962fee03ab3dd5c9e9db27ef74800c982cd962a3f1c916dba`

- Copies: `2`
- Category: `only within train`
- Files: BikesHelmets205.png (train), BikesHelmets348.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets205.png` (train) | `0 0.263500 0.043000 0.085000 0.074000`<br>`0 0.381657 0.109467 0.128205 0.183432` |
| 2 | `BikesHelmets348.png` (train) | `0 0.374753 0.091716 0.098619 0.153846` |

#### 55. `969885545e322ae69a3949ce93c501dcf4e995d40ee9a4c1f1342effba51ca7f`

- Copies: `2`
- Category: `only within test`
- Files: BikesHelmets487.png (test), BikesHelmets604.png (test)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets487.png` (test) | `1 0.462500 0.277154 0.065000 0.097378`<br>`1 0.511250 0.220974 0.052500 0.074906`<br>`1 0.567500 0.280899 0.080000 0.142322` |
| 2 | `BikesHelmets604.png` (test) | `1 0.465000 0.267790 0.060000 0.093633`<br>`1 0.516250 0.224719 0.042500 0.074906`<br>`1 0.566250 0.282772 0.072500 0.123596`<br>`1 0.612500 0.383895 0.050000 0.101124` |

#### 56. `985a03938fcda332588889a1abdd7f8912d130442155fe43847b5f3e5be7874a`

- Copies: `2`
- Category: `val + test`
- Files: BikesHelmets22.png (val), BikesHelmets125.png (test)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets22.png` (val) | `0 0.395000 0.093960 0.130000 0.167785`<br>`0 0.537500 0.140940 0.145000 0.208054` |
| 2 | `BikesHelmets125.png` (test) | `0 0.540000 0.137584 0.135000 0.221477` |

#### 57. `9b0382911cdaffee199997c29336a067870cd1ad6177e8ebb84127dd88eda1bb`

- Copies: `3`
- Category: `train + val`
- Files: BikesHelmets697.png (train), BikesHelmets203.png (val), BikesHelmets64.png (val)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets697.png` (train) | `0 0.395000 0.387640 0.055000 0.086142`<br>`0 0.570000 0.329588 0.080000 0.119850`<br>`0 0.672500 0.264045 0.120000 0.168539`<br>`0 0.888750 0.230337 0.147500 0.191011` |
| 2 | `BikesHelmets203.png` (val) | `0 0.393750 0.387640 0.052500 0.078652`<br>`0 0.675000 0.262172 0.105000 0.164794`<br>`0 0.885000 0.230337 0.130000 0.213483` |
| 3 | `BikesHelmets64.png` (val) | `0 0.397500 0.389513 0.040000 0.074906`<br>`0 0.462500 0.352060 0.045000 0.082397`<br>`0 0.516250 0.338951 0.047500 0.101124`<br>`0 0.573750 0.327715 0.072500 0.116105`<br>`0 0.672500 0.262172 0.095000 0.164794`<br>`0 0.886250 0.234082 0.132500 0.220974` |

#### 58. `9e314a6c7a1e56b89daa554cbf35c6c01cdad6e365e9f82a427a6c3eea850be9`

- Copies: `3`
- Category: `train + val`
- Files: BikesHelmets230.png (train), BikesHelmets359.png (train), BikesHelmets216.png (val)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets230.png` (train) | `0 0.492500 0.105140 0.090000 0.191589` |
| 2 | `BikesHelmets359.png` (train) | `1 0.493750 0.107477 0.082500 0.186916` |
| 3 | `BikesHelmets216.png` (val) | `1 0.495000 0.105140 0.085000 0.191589` |

#### 59. `a081dd8105c7e911066dfa40b88deff2f6f3d4ff17c15b6e167b99a100f61bbc`

- Copies: `2`
- Category: `train + val`
- Files: BikesHelmets139.png (train), BikesHelmets294.png (val)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets139.png` (train) | `0 0.630000 0.227500 0.105000 0.215000` |
| 2 | `BikesHelmets294.png` (val) | `0 0.628750 0.222500 0.117500 0.225000` |

#### 60. `a242faf5bc93d9171fe3fa003cb0f758a856194f264fa650dcc3c245875d7512`

- Copies: `2`
- Category: `train + val`
- Files: BikesHelmets728.png (train), BikesHelmets321.png (val)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets728.png` (train) | `0 0.257500 0.316479 0.165000 0.258427`<br>`0 0.556250 0.573034 0.167500 0.277154`<br>`0 0.767500 0.134831 0.170000 0.232210` |
| 2 | `BikesHelmets321.png` (val) | `0 0.258750 0.322097 0.157500 0.247191`<br>`0 0.557500 0.589888 0.145000 0.235955`<br>`0 0.773750 0.132959 0.162500 0.228464` |

#### 61. `a7d3fa01352241e719658a53f4f59d4bdbcc7f5714b19260aeecacdd9a1f6690`

- Copies: `2`
- Category: `only within train`
- Files: BikesHelmets453.png (train), BikesHelmets575.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets453.png` (train) | `0 0.675347 0.096250 0.204861 0.157500` |
| 2 | `BikesHelmets575.png` (train) | `0 0.678819 0.097500 0.190972 0.160000` |

#### 62. `a8eb38833c252ae5cac7742d397c16646b39c6221302dd30b0ad1b6bd058bdc8`

- Copies: `2`
- Category: `only within train`
- Files: BikesHelmets284.png (train), BikesHelmets414.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets284.png` (train) | `0 0.575833 0.174487 0.101667 0.184751` |
| 2 | `BikesHelmets414.png` (train) | `0 0.576667 0.184751 0.106667 0.193548` |

#### 63. `a9ba1fe8b0f770bef0d9c111d380c7e059b23341ba7752ba802b4478f7c2e61b`

- Copies: `3`
- Category: `only within train`
- Files: BikesHelmets135.png (train), BikesHelmets189.png (train), BikesHelmets295.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets135.png` (train) | `0 0.505747 0.123750 0.268199 0.212500` |
| 2 | `BikesHelmets189.png` (train) | `0 0.503831 0.123750 0.233716 0.192500` |
| 3 | `BikesHelmets295.png` (train) | `0 0.500000 0.128750 0.249042 0.197500` |

#### 64. `abfc8efee3b7a8dc1183dde0ea5198f1ed2a38eefd1661a27429a16ccfb162fd`

- Copies: `3`
- Category: `only within train`
- Files: BikesHelmets229.png (train), BikesHelmets268.png (train), BikesHelmets455.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets229.png` (train) | `0 0.402500 0.164794 0.100000 0.172285` |
| 2 | `BikesHelmets268.png` (train) | `0 0.401250 0.159176 0.117500 0.183521` |
| 3 | `BikesHelmets455.png` (train) | `0 0.401250 0.162921 0.112500 0.161049` |

#### 65. `acd44d6783ccdff8b967e93a000afe6562cfee63d2f6b9a1c17867d4791e4d6a`

- Copies: `2`
- Category: `only within train`
- Files: BikesHelmets464.png (train), BikesHelmets544.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets464.png` (train) | `0 0.458750 0.104790 0.142500 0.179641` |
| 2 | `BikesHelmets544.png` (train) | `0 0.460000 0.109281 0.140000 0.164671` |

#### 66. `af28eb54bc91df8d2172fab53c9890f4f654c65b4338700df78f02f646eff189`

- Copies: `2`
- Category: `train + test`
- Files: BikesHelmets385.png (train), BikesHelmets440.png (test)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets385.png` (train) | `1 0.147500 0.222433 0.090000 0.155894`<br>`1 0.426250 0.256654 0.077500 0.155894`<br>`1 0.600000 0.269962 0.065000 0.129278`<br>`1 0.775000 0.268061 0.055000 0.102662` |
| 2 | `BikesHelmets440.png` (test) | `1 0.147500 0.216730 0.075000 0.144487`<br>`1 0.432500 0.258555 0.060000 0.129278`<br>`1 0.603750 0.264259 0.062500 0.102662`<br>`1 0.775000 0.269962 0.055000 0.098859` |

#### 67. `af320e83f09aa4fe7e9c2c0cbaa0539ef70302d79af678eefec6439d51570db8`

- Copies: `2`
- Category: `only within train`
- Files: BikesHelmets689.png (train), BikesHelmets708.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets689.png` (train) | `1 0.242500 0.375000 0.050000 0.090000`<br>`1 0.581250 0.403333 0.032500 0.046667` |
| 2 | `BikesHelmets708.png` (train) | `1 0.170000 0.368333 0.050000 0.063333`<br>`1 0.243750 0.368333 0.052500 0.083333`<br>`1 0.457500 0.403333 0.035000 0.053333`<br>`1 0.583750 0.401667 0.032500 0.056667`<br>`1 0.656250 0.420000 0.022500 0.040000` |

#### 68. `b31cbbed7c2eaf8425464febbc9493c68beeb6cd7411b8544d27a0f9f0575269`

- Copies: `3`
- Category: `train + val`
- Files: BikesHelmets149.png (train), BikesHelmets704.png (train), BikesHelmets250.png (val)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets149.png` (train) | `0 0.317500 0.265000 0.050000 0.076667`<br>`0 0.557500 0.240000 0.095000 0.173333` |
| 2 | `BikesHelmets704.png` (train) | `0 0.560000 0.243333 0.100000 0.166667` |
| 3 | `BikesHelmets250.png` (val) | `0 0.320000 0.266667 0.045000 0.066667`<br>`0 0.561250 0.230000 0.082500 0.140000` |

#### 69. `bafe3374d2f8de582b6521ac34fe3115d0cd7a545f92c76ba4dccc178c44ede3`

- Copies: `3`
- Category: `train + val`
- Files: BikesHelmets272.png (train), BikesHelmets696.png (train), BikesHelmets342.png (val)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets272.png` (train) | `0 0.453750 0.152459 0.132500 0.180328` |
| 2 | `BikesHelmets696.png` (train) | `0 0.321250 0.126230 0.122500 0.173770`<br>`0 0.450000 0.145902 0.125000 0.180328` |
| 3 | `BikesHelmets342.png` (val) | `0 0.450000 0.144262 0.120000 0.183607` |

#### 70. `c164585ca123d96554669a01b0a2cb58388ff72664c1a466157991cc33c3d9d6`

- Copies: `2`
- Category: `val + test`
- Files: BikesHelmets669.png (val), BikesHelmets435.png (test)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets669.png` (val) | `0 0.263750 0.184444 0.202500 0.342222` |
| 2 | `BikesHelmets435.png` (test) | `0 0.271250 0.193333 0.192500 0.368889` |

#### 71. `c1a3daa66f98576b050cc99afdb21c060f4728fff88c089945632c0d2b1cdf00`

- Copies: `3`
- Category: `train + val`
- Files: BikesHelmets252.png (train), BikesHelmets333.png (train), BikesHelmets104.png (val)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets252.png` (train) | `0 0.317500 0.275281 0.125000 0.205993`<br>`0 0.543750 0.325843 0.107500 0.194757` |
| 2 | `BikesHelmets333.png` (train) | `0 0.320000 0.277154 0.110000 0.202247`<br>`0 0.545000 0.323970 0.120000 0.191011` |
| 3 | `BikesHelmets104.png` (val) | `0 0.316250 0.271536 0.127500 0.220974`<br>`0 0.541250 0.323970 0.102500 0.191011` |

#### 72. `c8e7cae0589431a7c2a70dfc3fcae1378c59f2ed0d8530f25c8529b480da3d77`

- Copies: `2`
- Category: `train + val`
- Files: BikesHelmets195.png (train), BikesHelmets59.png (val)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets195.png` (train) | `0 0.473750 0.217228 0.087500 0.164794`<br>`0 0.707500 0.191011 0.085000 0.157303`<br>`0 0.922500 0.093633 0.105000 0.172285` |
| 2 | `BikesHelmets59.png` (val) | `0 0.477500 0.215356 0.100000 0.183521`<br>`0 0.712500 0.189139 0.105000 0.168539`<br>`0 0.921250 0.093633 0.112500 0.179775` |

#### 73. `c9e6a6018e65d346f69e70033ceaef947095dc7629e495d675add3a076cab4e0`

- Copies: `2`
- Category: `only within train`
- Files: BikesHelmets118.png (train), BikesHelmets534.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets118.png` (train) | `0 0.601250 0.321326 0.082500 0.100865` |
| 2 | `BikesHelmets534.png` (train) | `0 0.603750 0.322767 0.097500 0.092219` |

#### 74. `d499be76c9e96423e6418544f0c9482cb8c56e90a2dd09d6890baea6f368eb15`

- Copies: `3`
- Category: `train + val`
- Files: BikesHelmets667.png (train), BikesHelmets742.png (train), BikesHelmets182.png (val)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets667.png` (train) | `0 0.555000 0.180000 0.150000 0.324444` |
| 2 | `BikesHelmets742.png` (train) | `0 0.550000 0.180000 0.145000 0.342222` |
| 3 | `BikesHelmets182.png` (val) | `1 0.553750 0.173333 0.142500 0.320000` |

#### 75. `db91da65cccb4e71befe2ffc35e76af8aa422284825cc9b667ad28668e39af58`

- Copies: `2`
- Category: `only within train`
- Files: BikesHelmets502.png (train), BikesHelmets718.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets502.png` (train) | `0 0.650000 0.096330 0.060000 0.137615`<br>`1 0.507500 0.096330 0.080000 0.174312` |
| 2 | `BikesHelmets718.png` (train) | `0 0.651250 0.089450 0.062500 0.142202`<br>`1 0.510000 0.100917 0.090000 0.174312` |

#### 76. `dbca75b4439ff57d02ebb1dce0c3b873dbf5fe671e08e1f734906de229abcf37`

- Copies: `2`
- Category: `only within train`
- Files: BikesHelmets368.png (train), BikesHelmets407.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets368.png` (train) | `0 0.551282 0.128571 0.111111 0.207143` |
| 2 | `BikesHelmets407.png` (train) | `0 0.556624 0.135714 0.117521 0.185714` |

#### 77. `deea3a8f231cbf918ed818d579b500649740a5034f0a1e3a66316ad1f38ddfa0`

- Copies: `2`
- Category: `only within val`
- Files: BikesHelmets213.png (val), BikesHelmets599.png (val)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets213.png` (val) | `0 0.411250 0.215947 0.097500 0.152824`<br>`0 0.751250 0.252492 0.112500 0.152824` |
| 2 | `BikesHelmets599.png` (val) | `0 0.413750 0.217608 0.082500 0.136213`<br>`0 0.745000 0.250831 0.080000 0.136213` |

#### 78. `e2a5234fae44652bfe1c89f31e8a1a79f94b09a642c70fdcf75c33352ea3963a`

- Copies: `3`
- Category: `train + test`
- Files: BikesHelmets16.png (train), BikesHelmets332.png (train), BikesHelmets763.png (test)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets16.png` (train) | `0 0.177500 0.258427 0.125000 0.232210`<br>`0 0.268750 0.161049 0.077500 0.157303`<br>`0 0.433750 0.235955 0.112500 0.232210`<br>`0 0.733750 0.155431 0.167500 0.295880` |
| 2 | `BikesHelmets332.png` (train) | `0 0.177500 0.267790 0.115000 0.220974`<br>`0 0.432500 0.241573 0.110000 0.250936`<br>`0 0.737500 0.155431 0.155000 0.303371` |
| 3 | `BikesHelmets763.png` (test) | `0 0.170000 0.262172 0.105000 0.217228`<br>`0 0.432500 0.243446 0.120000 0.239700`<br>`0 0.738750 0.155431 0.167500 0.303371` |

#### 79. `e3a4d51ee9eaeb09d3359e6026341393978598f0f9136ce16f216b411da912bb`

- Copies: `3`
- Category: `train + val`
- Files: BikesHelmets299.png (train), BikesHelmets750.png (train), BikesHelmets571.png (val)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets299.png` (train) | `0 0.306250 0.324051 0.057500 0.086076`<br>`0 0.406250 0.277215 0.027500 0.043038`<br>`0 0.456250 0.432911 0.137500 0.162025`<br>`0 0.600000 0.303797 0.045000 0.060759` |
| 2 | `BikesHelmets750.png` (train) | `0 0.453750 0.432911 0.137500 0.156962` |
| 3 | `BikesHelmets571.png` (val) | `0 0.308750 0.321519 0.072500 0.081013`<br>`0 0.402500 0.274684 0.040000 0.053165`<br>`0 0.457500 0.431646 0.145000 0.139241`<br>`0 0.598750 0.303797 0.062500 0.065823` |

#### 80. `e40fcddb7d3eec11de416e7aa781992a25ae081f82631db031fb184ec68592ba`

- Copies: `2`
- Category: `train + test`
- Files: BikesHelmets716.png (train), BikesHelmets524.png (test)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets716.png` (train) | `1 0.497500 0.102222 0.115000 0.195556` |
| 2 | `BikesHelmets524.png` (test) | `1 0.495000 0.104444 0.110000 0.191111` |

#### 81. `eb03be7162c8dd07247a983ecaab4369c7eced771dbf2a8f87f70f1cbab102f5`

- Copies: `2`
- Category: `only within train`
- Files: BikesHelmets336.png (train), BikesHelmets760.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets336.png` (train) | `0 0.167004 0.202899 0.087045 0.139130`<br>`0 0.471660 0.153623 0.097166 0.150725`<br>`0 0.791498 0.133333 0.056680 0.098551`<br>`0 0.907895 0.128986 0.119433 0.200000` |
| 2 | `BikesHelmets760.png` (train) | `0 0.173077 0.210145 0.103239 0.136232`<br>`0 0.473684 0.159420 0.121457 0.179710`<br>`0 0.910931 0.136232 0.125506 0.214493` |

#### 82. `ec358c2a0ab59e4d636c3a30e213c6f3dd1122105bed279a4db1f1ac34eb527e`

- Copies: `3`
- Category: `train + val`
- Files: BikesHelmets538.png (train), BikesHelmets698.png (train), BikesHelmets390.png (val)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets538.png` (train) | `0 0.475515 0.457500 0.126289 0.115000` |
| 2 | `BikesHelmets698.png` (train) | `0 0.480670 0.457500 0.121134 0.110000` |
| 3 | `BikesHelmets390.png` (val) | `0 0.480670 0.456250 0.146907 0.122500` |

#### 83. `ec68d75b1e217d18563319a5e1d15986872b1e5d99c1c1001327f67015b17f2d`

- Copies: `2`
- Category: `only within train`
- Files: BikesHelmets310.png (train), BikesHelmets350.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets310.png` (train) | `0 0.546250 0.149813 0.132500 0.277154` |
| 2 | `BikesHelmets350.png` (train) | `0 0.546250 0.147940 0.152500 0.280899` |

#### 84. `edebcff65eace255f4154e3932b20cd733f2ac14be61c50e60202dd3455c5f3c`

- Copies: `2`
- Category: `only within train`
- Files: BikesHelmets276.png (train), BikesHelmets89.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets276.png` (train) | `0 0.462500 0.440000 0.150000 0.257778` |
| 2 | `BikesHelmets89.png` (train) | `0 0.461250 0.448889 0.152500 0.266667` |

#### 85. `f1b073034252f43cfadcd7cf28ea71c08e5633e9750317ebc5d8874497f1a871`

- Copies: `2`
- Category: `only within train`
- Files: BikesHelmets121.png (train), BikesHelmets467.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets121.png` (train) | `0 0.533750 0.151361 0.137500 0.214286` |
| 2 | `BikesHelmets467.png` (train) | `0 0.538750 0.151361 0.127500 0.227891` |

#### 86. `f300822635a3c1dc0fdd8e513b59470982ec5528825045dc3915c1054c839f52`

- Copies: `2`
- Category: `train + val`
- Files: BikesHelmets231.png (train), BikesHelmets398.png (val)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets231.png` (train) | `0 0.447500 0.129787 0.135000 0.208511`<br>`1 0.623750 0.138298 0.117500 0.174468` |
| 2 | `BikesHelmets398.png` (val) | `0 0.447500 0.129787 0.140000 0.174468`<br>`1 0.628750 0.146809 0.077500 0.148936` |

#### 87. `f4ba59463acf2f18e3685d177a210380f6a7765dac1e01f64c1a17c0ce5b09dd`

- Copies: `2`
- Category: `only within train`
- Files: BikesHelmets578.png (train), BikesHelmets9.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets578.png` (train) | `1 0.305000 0.307692 0.065000 0.128205`<br>`1 0.412500 0.153846 0.085000 0.153846` |
| 2 | `BikesHelmets9.png` (train) | `1 0.306250 0.316239 0.062500 0.119658`<br>`1 0.411250 0.141026 0.072500 0.136752` |

#### 88. `f5402023e47dbd660cde097af7fdeff3cb4d0f4510004c4d9c46225651755dd1`

- Copies: `2`
- Category: `only within train`
- Files: BikesHelmets290.png (train), BikesHelmets373.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets290.png` (train) | `0 0.527500 0.232342 0.095000 0.197026` |
| 2 | `BikesHelmets373.png` (train) | `0 0.535000 0.230483 0.100000 0.208178` |

#### 89. `f7e5cfcf277d7750d04360ce9eeb7bcda7a30b967d90b6d70818cb08cad71192`

- Copies: `2`
- Category: `only within train`
- Files: BikesHelmets12.png (train), BikesHelmets699.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets12.png` (train) | `0 0.495833 0.225000 0.083333 0.127778` |
| 2 | `BikesHelmets699.png` (train) | `0 0.496875 0.229167 0.072917 0.119444` |

#### 90. `fb8edeffa7ae672f260e8da1a185af758da823a80db8c0b1890e7267d00c3f35`

- Copies: `2`
- Category: `only within train`
- Files: BikesHelmets569.png (train), BikesHelmets603.png (train)

| Label Signature | Files | Labels |
|---|---|---|
| 1 | `BikesHelmets569.png` (train) | `1 0.396250 0.243446 0.152500 0.284644` |
| 2 | `BikesHelmets603.png` (train) | `1 0.401250 0.230337 0.147500 0.250936` |


## Class Composition of Duplicate Groups

| Composition | Duplicate Groups | File References | With Helmet Object Refs | Without Helmet Object Refs |
|---|---:|---:|---:|---:|
| With Helmet only | 56 | 139 | 239 | 0 |
| Without Helmet only | 20 | 48 | 0 | 94 |
| both classes | 14 | 37 | 40 | 59 |
| empty/unknown | 0 | 0 | 0 | 0 |

## Class Balance Impact Estimate

This estimates the effect of global exact deduplication by keeping one deterministic canonical copy per image hash. Because some duplicate groups have different labels, this is only an impact estimate, not an implementation decision.

| Dataset View | Images / Groups | With Helmet Objects | Without Helmet Objects | With % | Without % |
|---|---:|---:|---:|---:|---:|
| Current processed files | 761 | 962 | 489 | 66.30% | 33.70% |
| Unique image-content groups, canonical labels | 627 | 794 | 397 | 66.67% | 33.33% |

Canonical unique-group class composition:

- With Helmet only: `411` groups
- Without Helmet only: `177` groups
- both classes: `39` groups
- empty/unknown: `0` groups

## All Global Duplicate Groups

| # | Hash | Copies | Category | Label Consistency | Composition | Files | Dimensions | File Sizes |
|---:|---|---:|---|---|---|---|---|---|
| 1 | `0c044b957cf0b1c74c0fa2191d56f68b4a0abf13a1fa258b9f6cf6d088123e11` | 3 | train + test | IDENTICAL_IMAGE_DIFFERENT_LABELS | both classes | `BikesHelmets38.png` (train)<br>`BikesHelmets525.png` (train)<br>`BikesHelmets138.png` (test) | BikesHelmets38.png: 400x277<br>BikesHelmets525.png: 400x277<br>BikesHelmets138.png: 400x277 | BikesHelmets38.png: 616225 bytes<br>BikesHelmets525.png: 616225 bytes<br>BikesHelmets138.png: 616225 bytes |
| 2 | `0c834d7d7adbcfce7bfe982cb99fedd06d8853f640d533bc24c3f6a37daf4138` | 2 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets270.png` (train)<br>`BikesHelmets400.png` (train) | BikesHelmets270.png: 400x387<br>BikesHelmets400.png: 400x387 | BikesHelmets270.png: 748334 bytes<br>BikesHelmets400.png: 748334 bytes |
| 3 | `0f75215f162803dff6a4d94098bc5e17626fbce0d53fa939234a15ac2ab9295e` | 2 | only within test | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets300.png` (test)<br>`BikesHelmets568.png` (test) | BikesHelmets300.png: 400x263<br>BikesHelmets568.png: 400x263 | BikesHelmets300.png: 576832 bytes<br>BikesHelmets568.png: 576832 bytes |
| 4 | `0fbc8072689d8fbbc527ef792a18f0366bc5b369140195dd371797c4467bdec6` | 2 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets102.png` (train)<br>`BikesHelmets287.png` (train) | BikesHelmets102.png: 389x400<br>BikesHelmets287.png: 389x400 | BikesHelmets102.png: 803233 bytes<br>BikesHelmets287.png: 803233 bytes |
| 5 | `1005dacc2abf45f3d341ba666ee8762ff31b561ef1357cf4ac8b9533a16e1a68` | 2 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | both classes | `BikesHelmets375.png` (train)<br>`BikesHelmets422.png` (train) | BikesHelmets375.png: 400x214<br>BikesHelmets422.png: 400x214 | BikesHelmets375.png: 499416 bytes<br>BikesHelmets422.png: 499416 bytes |
| 6 | `12c7e03f43c47b2dfffeb353b53cef9375a2039d6a0e32a3b31bbc7cf346204d` | 2 | train + test | IDENTICAL_IMAGE_DIFFERENT_LABELS | both classes | `BikesHelmets740.png` (train)<br>`BikesHelmets171.png` (test) | BikesHelmets740.png: 400x203<br>BikesHelmets171.png: 400x203 | BikesHelmets740.png: 495276 bytes<br>BikesHelmets171.png: 495276 bytes |
| 7 | `196f229998658e4f75a33e69f5fb90282c96db7c8706e2ada2b93085eeb15901` | 2 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | both classes | `BikesHelmets371.png` (train)<br>`BikesHelmets528.png` (train) | BikesHelmets371.png: 400x242<br>BikesHelmets528.png: 400x242 | BikesHelmets371.png: 576556 bytes<br>BikesHelmets528.png: 576556 bytes |
| 8 | `1a482c97bcb69fa8f80a702e771b3ba3b2f292c8ea4d6f27d0352a94aa6819f3` | 2 | val + test | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets410.png` (val)<br>`BikesHelmets14.png` (test) | BikesHelmets410.png: 400x223<br>BikesHelmets14.png: 400x223 | BikesHelmets410.png: 497695 bytes<br>BikesHelmets14.png: 497695 bytes |
| 9 | `203c235cdc5f213d0e7a1343ff7399d599d281dce88d5cd9ab00d25f5b171be9` | 2 | train + val | IDENTICAL_IMAGE_DIFFERENT_LABELS | Without Helmet only | `BikesHelmets710.png` (train)<br>`BikesHelmets325.png` (val) | BikesHelmets710.png: 400x258<br>BikesHelmets325.png: 400x258 | BikesHelmets710.png: 580203 bytes<br>BikesHelmets325.png: 580203 bytes |
| 10 | `22eb097e0bdc2105b71fea621ac5dc2607964114028bde7db7178572ac099273` | 2 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | Without Helmet only | `BikesHelmets111.png` (train)<br>`BikesHelmets666.png` (train) | BikesHelmets111.png: 400x267<br>BikesHelmets666.png: 400x267 | BikesHelmets111.png: 614527 bytes<br>BikesHelmets666.png: 614527 bytes |
| 11 | `25a0f8282c082d302e5fe535d8a256cf237c51cde1bbff82fb853a06a2dd8f42` | 2 | train + val | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets277.png` (train)<br>`BikesHelmets6.png` (val) | BikesHelmets277.png: 400x225<br>BikesHelmets6.png: 400x225 | BikesHelmets277.png: 556335 bytes<br>BikesHelmets6.png: 556335 bytes |
| 12 | `28df81698547b6d41ae7765f7a3d9285b4b3b19d26d8b3840a64bc24c4b7dc9e` | 3 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets211.png` (train)<br>`BikesHelmets265.png` (train)<br>`BikesHelmets625.png` (train) | BikesHelmets211.png: 400x267<br>BikesHelmets265.png: 400x267<br>BikesHelmets625.png: 400x267 | BikesHelmets211.png: 496845 bytes<br>BikesHelmets265.png: 496845 bytes<br>BikesHelmets625.png: 496845 bytes |
| 13 | `2b64dbb572347ad5a5dc8b4d8af162d67f87cc0ed4b24d0befa7ebce95e1223c` | 2 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | Without Helmet only | `BikesHelmets176.png` (train)<br>`BikesHelmets298.png` (train) | BikesHelmets176.png: 400x274<br>BikesHelmets298.png: 400x274 | BikesHelmets176.png: 632449 bytes<br>BikesHelmets298.png: 632449 bytes |
| 14 | `2e6a1bc77d1ceea2c5fc44312ab993ba9b3a747b9e34125afc674e7c32e5a278` | 2 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets278.png` (train)<br>`BikesHelmets503.png` (train) | BikesHelmets278.png: 400x267<br>BikesHelmets503.png: 400x267 | BikesHelmets278.png: 570717 bytes<br>BikesHelmets503.png: 570717 bytes |
| 15 | `2f3df0b472952c7fac543e24c6b07f5e92821bfb9719106af64fb31fc0655228` | 3 | train + val | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets574.png` (train)<br>`BikesHelmets164.png` (val)<br>`BikesHelmets454.png` (val) | BikesHelmets574.png: 400x268<br>BikesHelmets164.png: 400x268<br>BikesHelmets454.png: 400x268 | BikesHelmets574.png: 609573 bytes<br>BikesHelmets164.png: 609573 bytes<br>BikesHelmets454.png: 609573 bytes |
| 16 | `37d0c82a800afd61d3c642f34aaa05bd5e3df02e643beabdb428fdfb5502054a` | 2 | train + test | IDENTICAL_IMAGE_DIFFERENT_LABELS | Without Helmet only | `BikesHelmets572.png` (train)<br>`BikesHelmets725.png` (test) | BikesHelmets572.png: 400x259<br>BikesHelmets725.png: 400x259 | BikesHelmets572.png: 588980 bytes<br>BikesHelmets725.png: 588980 bytes |
| 17 | `38fa24e3ac8c69bc4c82d1470a8834c133f37f6732b88fe7cd37f84f6296e2a6` | 5 | all three splits | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets26.png` (train)<br>`BikesHelmets727.png` (train)<br>`BikesHelmets475.png` (val)<br>`BikesHelmets498.png` (val)<br>`BikesHelmets691.png` (test) | BikesHelmets26.png: 600x400<br>BikesHelmets727.png: 600x400<br>BikesHelmets475.png: 600x400<br>BikesHelmets498.png: 600x400<br>BikesHelmets691.png: 600x400 | BikesHelmets26.png: 282932 bytes<br>BikesHelmets727.png: 282932 bytes<br>BikesHelmets475.png: 282932 bytes<br>BikesHelmets498.png: 282932 bytes<br>BikesHelmets691.png: 282932 bytes |
| 18 | `3b49688591ea6486ed406d2831b804894b6d48e551304991bc9ab888ec10ed30` | 2 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | Without Helmet only | `BikesHelmets112.png` (train)<br>`BikesHelmets402.png` (train) | BikesHelmets112.png: 400x228<br>BikesHelmets402.png: 400x228 | BikesHelmets112.png: 459760 bytes<br>BikesHelmets402.png: 459760 bytes |
| 19 | `3ef21d400e168ee25bacfa80bb37ad9a49b3a141589b8c9e512585b6d0d0292f` | 3 | train + val | IDENTICAL_IMAGE_DIFFERENT_LABELS | Without Helmet only | `BikesHelmets561.png` (train)<br>`BikesHelmets66.png` (train)<br>`BikesHelmets504.png` (val) | BikesHelmets561.png: 400x300<br>BikesHelmets66.png: 400x300<br>BikesHelmets504.png: 400x300 | BikesHelmets561.png: 694685 bytes<br>BikesHelmets66.png: 694685 bytes<br>BikesHelmets504.png: 694685 bytes |
| 20 | `434f67cc92f8683ddd5577ce49006d254446ad266c7ad6b86d7e36ed11bb84bf` | 2 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets40.png` (train)<br>`BikesHelmets81.png` (train) | BikesHelmets40.png: 225x400<br>BikesHelmets81.png: 225x400 | BikesHelmets40.png: 554921 bytes<br>BikesHelmets81.png: 554921 bytes |
| 21 | `4a80a644cc17d78320cfbdc932d72e5aaf6ed30511b369547ac9be824999fcba` | 3 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets288.png` (train)<br>`BikesHelmets458.png` (train)<br>`BikesHelmets590.png` (train) | BikesHelmets288.png: 400x247<br>BikesHelmets458.png: 400x247<br>BikesHelmets590.png: 400x247 | BikesHelmets288.png: 561351 bytes<br>BikesHelmets458.png: 561351 bytes<br>BikesHelmets590.png: 561351 bytes |
| 22 | `4d3113ecb6ca393dd696f2e3dfb22604ce8d3bf8aaabd2021b4c78879f4732cc` | 3 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets29.png` (train)<br>`BikesHelmets713.png` (train)<br>`BikesHelmets732.png` (train) | BikesHelmets29.png: 520x355<br>BikesHelmets713.png: 520x355<br>BikesHelmets732.png: 520x355 | BikesHelmets29.png: 242595 bytes<br>BikesHelmets713.png: 242595 bytes<br>BikesHelmets732.png: 242595 bytes |
| 23 | `4fd9628e7eed4c100ab5f471fc1105c8e92f13199e05079ef98b477bb472865f` | 2 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets207.png` (train)<br>`BikesHelmets674.png` (train) | BikesHelmets207.png: 400x328<br>BikesHelmets674.png: 400x328 | BikesHelmets207.png: 754667 bytes<br>BikesHelmets674.png: 754667 bytes |
| 24 | `5041573c7ede3dc3d84561a0333ce51008ae013976976595a23c76703027d6bb` | 3 | train + test | IDENTICAL_IMAGE_DIFFERENT_LABELS | both classes | `BikesHelmets208.png` (train)<br>`BikesHelmets99.png` (train)<br>`BikesHelmets308.png` (test) | BikesHelmets208.png: 400x245<br>BikesHelmets99.png: 400x245<br>BikesHelmets308.png: 400x245 | BikesHelmets208.png: 604786 bytes<br>BikesHelmets99.png: 604786 bytes<br>BikesHelmets308.png: 604786 bytes |
| 25 | `513c65857bc6ccbdbaf0dff984acf008fc65d02bec4ce4ea92ef62354bb416e6` | 3 | train + val | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets17.png` (train)<br>`BikesHelmets701.png` (train)<br>`BikesHelmets495.png` (val) | BikesHelmets17.png: 400x225<br>BikesHelmets701.png: 400x225<br>BikesHelmets495.png: 400x225 | BikesHelmets17.png: 502883 bytes<br>BikesHelmets701.png: 502883 bytes<br>BikesHelmets495.png: 502883 bytes |
| 26 | `514b0939f4d55e7c382fded4cb72294107f9f160a223bfaf0216c7eb6e9cf76d` | 3 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets187.png` (train)<br>`BikesHelmets427.png` (train)<br>`BikesHelmets658.png` (train) | BikesHelmets187.png: 468x280<br>BikesHelmets427.png: 468x280<br>BikesHelmets658.png: 468x280 | BikesHelmets187.png: 167106 bytes<br>BikesHelmets427.png: 167106 bytes<br>BikesHelmets658.png: 167106 bytes |
| 27 | `51564cb942efa8558cd64c580f528397012cda310fd4eb75247a475cf9d1f671` | 3 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets114.png` (train)<br>`BikesHelmets124.png` (train)<br>`BikesHelmets131.png` (train) | BikesHelmets114.png: 400x300<br>BikesHelmets124.png: 400x300<br>BikesHelmets131.png: 400x300 | BikesHelmets114.png: 651321 bytes<br>BikesHelmets124.png: 651321 bytes<br>BikesHelmets131.png: 651321 bytes |
| 28 | `5364e21786dd3a90852cde55a2bd7cbe59e4c62de2ee95ffe3819cc6829172ef` | 3 | val + test | IDENTICAL_IMAGE_DIFFERENT_LABELS | Without Helmet only | `BikesHelmets694.png` (val)<br>`BikesHelmets170.png` (test)<br>`BikesHelmets212.png` (test) | BikesHelmets694.png: 400x266<br>BikesHelmets170.png: 400x266<br>BikesHelmets212.png: 400x266 | BikesHelmets694.png: 662253 bytes<br>BikesHelmets170.png: 662253 bytes<br>BikesHelmets212.png: 662253 bytes |
| 29 | `5392bbc022e108358b3601bb130e74e9397dac4bef9962bb3e2cf88d88aa26c0` | 2 | train + test | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets753.png` (train)<br>`BikesHelmets88.png` (test) | BikesHelmets753.png: 400x267<br>BikesHelmets88.png: 400x267 | BikesHelmets753.png: 648880 bytes<br>BikesHelmets88.png: 648880 bytes |
| 30 | `5902b61fe3b01965709ff67ce7cab98084d1ec3950b4f3349285854f65a57c96` | 3 | train + test | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets521.png` (train)<br>`BikesHelmets765.png` (train)<br>`BikesHelmets191.png` (test) | BikesHelmets521.png: 400x225<br>BikesHelmets765.png: 400x225<br>BikesHelmets191.png: 400x225 | BikesHelmets521.png: 531405 bytes<br>BikesHelmets765.png: 531405 bytes<br>BikesHelmets191.png: 531405 bytes |
| 31 | `5caa60939ea3d192349fa1271bd021c42d7865f36ad059b778972b0c237fa81b` | 2 | train + test | IDENTICAL_IMAGE_DIFFERENT_LABELS | Without Helmet only | `BikesHelmets156.png` (train)<br>`BikesHelmets248.png` (test) | BikesHelmets156.png: 400x228<br>BikesHelmets248.png: 400x228 | BikesHelmets156.png: 497157 bytes<br>BikesHelmets248.png: 497157 bytes |
| 32 | `677c51028b710bf84a85d7f00eaf95f0fed206071613717c234b9139825d302b` | 5 | train + test | IDENTICAL_IMAGE_DIFFERENT_LABELS | Without Helmet only | `BikesHelmets328.png` (train)<br>`BikesHelmets358.png` (train)<br>`BikesHelmets496.png` (train)<br>`BikesHelmets743.png` (train)<br>`BikesHelmets448.png` (test) | BikesHelmets328.png: 400x300<br>BikesHelmets358.png: 400x300<br>BikesHelmets496.png: 400x300<br>BikesHelmets743.png: 400x300<br>BikesHelmets448.png: 400x300 | BikesHelmets328.png: 704905 bytes<br>BikesHelmets358.png: 704905 bytes<br>BikesHelmets496.png: 704905 bytes<br>BikesHelmets743.png: 704905 bytes<br>BikesHelmets448.png: 704905 bytes |
| 33 | `6851f35f0344740de5f9b598de90fad7b1719c1a60f1d7eaee88db67ef0ef7c3` | 5 | all three splits | IDENTICAL_IMAGE_DIFFERENT_LABELS | Without Helmet only | `BikesHelmets5.png` (train)<br>`BikesHelmets588.png` (train)<br>`BikesHelmets736.png` (train)<br>`BikesHelmets305.png` (val)<br>`BikesHelmets681.png` (test) | BikesHelmets5.png: 400x250<br>BikesHelmets588.png: 400x250<br>BikesHelmets736.png: 400x250<br>BikesHelmets305.png: 400x250<br>BikesHelmets681.png: 400x250 | BikesHelmets5.png: 597875 bytes<br>BikesHelmets588.png: 597875 bytes<br>BikesHelmets736.png: 597875 bytes<br>BikesHelmets305.png: 597875 bytes<br>BikesHelmets681.png: 597875 bytes |
| 34 | `6a426f3e2429f4c4c6995ea769d79fd3ff07e47372b6c9216fa22829533b767c` | 3 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets636.png` (train)<br>`BikesHelmets65.png` (train)<br>`BikesHelmets703.png` (train) | BikesHelmets636.png: 400x225<br>BikesHelmets65.png: 400x225<br>BikesHelmets703.png: 400x225 | BikesHelmets636.png: 524067 bytes<br>BikesHelmets65.png: 524067 bytes<br>BikesHelmets703.png: 524067 bytes |
| 35 | `6ed8d52d57e7d99710f2f6204dc919ef24f2d15ead28992bd4b8caab4655d9c9` | 2 | only within val | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets425.png` (val)<br>`BikesHelmets552.png` (val) | BikesHelmets425.png: 400x267<br>BikesHelmets552.png: 400x267 | BikesHelmets425.png: 658364 bytes<br>BikesHelmets552.png: 658364 bytes |
| 36 | `71fd2ed5612e43b6b63a08e4aac6e570565397d8ba53106bc4120f88614e2f49` | 3 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | both classes | `BikesHelmets58.png` (train)<br>`BikesHelmets581.png` (train)<br>`BikesHelmets717.png` (train) | BikesHelmets58.png: 600x485<br>BikesHelmets581.png: 600x485<br>BikesHelmets717.png: 600x485 | BikesHelmets58.png: 510456 bytes<br>BikesHelmets581.png: 510456 bytes<br>BikesHelmets717.png: 510456 bytes |
| 37 | `7246c9473b44a8bae77e7d7ececfbae22c27b356667823b762696ce1f693f8fc` | 2 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | Without Helmet only | `BikesHelmets393.png` (train)<br>`BikesHelmets430.png` (train) | BikesHelmets393.png: 400x313<br>BikesHelmets430.png: 400x313 | BikesHelmets393.png: 727113 bytes<br>BikesHelmets430.png: 727113 bytes |
| 38 | `790757991aa2e0a95d48dc364e2d7ce2f5ce2c2ca4ba7a316415f4f7699cb995` | 2 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | Without Helmet only | `BikesHelmets429.png` (train)<br>`BikesHelmets546.png` (train) | BikesHelmets429.png: 400x267<br>BikesHelmets546.png: 400x267 | BikesHelmets429.png: 607514 bytes<br>BikesHelmets546.png: 607514 bytes |
| 39 | `7d0b1c4cf42c249382255b7e1aac4474fa162dedcf983703b4150d4d13034f7d` | 2 | train + val | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets567.png` (train)<br>`BikesHelmets273.png` (val) | BikesHelmets567.png: 494x361<br>BikesHelmets273.png: 494x361 | BikesHelmets567.png: 339998 bytes<br>BikesHelmets273.png: 339998 bytes |
| 40 | `7da8cc007ed3af54aee336ecfaa77770dcd79ac033b1263b47061ed92a14a3d2` | 2 | train + val | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets389.png` (train)<br>`BikesHelmets608.png` (val) | BikesHelmets389.png: 400x223<br>BikesHelmets608.png: 400x223 | BikesHelmets389.png: 505067 bytes<br>BikesHelmets608.png: 505067 bytes |
| 41 | `7f106e24ab9d48229bc19c9dce2823b62d7f2ce4a3f441ad9afcbf956f18e39c` | 3 | train + val | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets237.png` (train)<br>`BikesHelmets539.png` (val)<br>`BikesHelmets695.png` (val) | BikesHelmets237.png: 400x267<br>BikesHelmets539.png: 400x267<br>BikesHelmets695.png: 400x267 | BikesHelmets237.png: 631979 bytes<br>BikesHelmets539.png: 631979 bytes<br>BikesHelmets695.png: 631979 bytes |
| 42 | `81388c80c14231003f07c3ca52c30f1f9e4cc93f3e1f91e119b2276020ee6ea8` | 2 | train + val | IDENTICAL_IMAGE_DIFFERENT_LABELS | both classes | `BikesHelmets644.png` (train)<br>`BikesHelmets611.png` (val) | BikesHelmets644.png: 400x246<br>BikesHelmets611.png: 400x246 | BikesHelmets644.png: 604967 bytes<br>BikesHelmets611.png: 604967 bytes |
| 43 | `8579e723d8be10a7843b368fa91a1446d5a63c830ae25d4d38d5d6062938397a` | 3 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets20.png` (train)<br>`BikesHelmets258.png` (train)<br>`BikesHelmets470.png` (train) | BikesHelmets20.png: 300x400<br>BikesHelmets258.png: 300x400<br>BikesHelmets470.png: 300x400 | BikesHelmets20.png: 733069 bytes<br>BikesHelmets258.png: 733069 bytes<br>BikesHelmets470.png: 733069 bytes |
| 44 | `891191947e3457b04ead08ff362930f236a06890fa58f5e0beabe15ff554b542` | 2 | train + val | IDENTICAL_IMAGE_DIFFERENT_LABELS | Without Helmet only | `BikesHelmets394.png` (train)<br>`BikesHelmets47.png` (val) | BikesHelmets394.png: 400x264<br>BikesHelmets47.png: 400x264 | BikesHelmets394.png: 610173 bytes<br>BikesHelmets47.png: 610173 bytes |
| 45 | `8a67a58adf45142c55144f4e9f183bb1f321ee6acfb989e4a03ed94c8825ca0f` | 2 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets199.png` (train)<br>`BikesHelmets413.png` (train) | BikesHelmets199.png: 400x225<br>BikesHelmets413.png: 400x225 | BikesHelmets199.png: 498149 bytes<br>BikesHelmets413.png: 498149 bytes |
| 46 | `8c751e5a3098d8d8a02f88ae5bace73135dc540feaafd1da67a9d4cfc34d7fe6` | 2 | only within test | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets416.png` (test)<br>`BikesHelmets610.png` (test) | BikesHelmets416.png: 305x400<br>BikesHelmets610.png: 305x400 | BikesHelmets416.png: 662577 bytes<br>BikesHelmets610.png: 662577 bytes |
| 47 | `8ccaa461cc7b22ad639c60d68547471532d9368fbad0f13579f138c9d4fff221` | 4 | train + test | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets167.png` (train)<br>`BikesHelmets761.png` (train)<br>`BikesHelmets120.png` (test)<br>`BikesHelmets352.png` (test) | BikesHelmets167.png: 586x331<br>BikesHelmets761.png: 586x331<br>BikesHelmets120.png: 586x331<br>BikesHelmets352.png: 586x331 | BikesHelmets167.png: 311749 bytes<br>BikesHelmets761.png: 311749 bytes<br>BikesHelmets120.png: 311749 bytes<br>BikesHelmets352.png: 311749 bytes |
| 48 | `8e925238ed3ecf75afd691c1c1d812e45cda2e3b059d52618f8d6fd3e58a499f` | 4 | train + val | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets267.png` (train)<br>`BikesHelmets327.png` (train)<br>`BikesHelmets262.png` (val)<br>`BikesHelmets317.png` (val) | BikesHelmets267.png: 553x369<br>BikesHelmets327.png: 553x369<br>BikesHelmets262.png: 553x369<br>BikesHelmets317.png: 553x369 | BikesHelmets267.png: 287796 bytes<br>BikesHelmets327.png: 287796 bytes<br>BikesHelmets262.png: 287796 bytes<br>BikesHelmets317.png: 287796 bytes |
| 49 | `9054d95a3d4c56b4b2ea7cd08368ff8317f730f40c009065ab677631a39fe136` | 2 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | Without Helmet only | `BikesHelmets175.png` (train)<br>`BikesHelmets266.png` (train) | BikesHelmets175.png: 400x281<br>BikesHelmets266.png: 400x281 | BikesHelmets175.png: 675415 bytes<br>BikesHelmets266.png: 675415 bytes |
| 50 | `90d2b6c62adf608334bc83e986b4341e42504539c93140185ad84e41a868d55d` | 4 | train + test | IDENTICAL_IMAGE_DIFFERENT_LABELS | both classes | `BikesHelmets130.png` (train)<br>`BikesHelmets260.png` (train)<br>`BikesHelmets556.png` (train)<br>`BikesHelmets45.png` (test) | BikesHelmets130.png: 400x266<br>BikesHelmets260.png: 400x266<br>BikesHelmets556.png: 400x266<br>BikesHelmets45.png: 400x266 | BikesHelmets130.png: 581629 bytes<br>BikesHelmets260.png: 581629 bytes<br>BikesHelmets556.png: 581629 bytes<br>BikesHelmets45.png: 581629 bytes |
| 51 | `912cccc745ffebffaa1ba7f9034162d690f4fefe2f35ce504004efcf36e30a21` | 3 | all three splits | IDENTICAL_IMAGE_DIFFERENT_LABELS | both classes | `BikesHelmets614.png` (train)<br>`BikesHelmets399.png` (val)<br>`BikesHelmets297.png` (test) | BikesHelmets614.png: 400x267<br>BikesHelmets399.png: 400x267<br>BikesHelmets297.png: 400x267 | BikesHelmets614.png: 680029 bytes<br>BikesHelmets399.png: 680029 bytes<br>BikesHelmets297.png: 680029 bytes |
| 52 | `93578ac768fff609e3237ec42464ba0395086bcd7b71e2d184f3bcec54900df1` | 2 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets367.png` (train)<br>`BikesHelmets481.png` (train) | BikesHelmets367.png: 576x451<br>BikesHelmets481.png: 576x451 | BikesHelmets367.png: 455046 bytes<br>BikesHelmets481.png: 455046 bytes |
| 53 | `93cf90e9acf9d02c1a216110bebebcef776bf4fdfcf50dde12cf270e6fac1cd8` | 3 | train + test | IDENTICAL_IMAGE_DIFFERENT_LABELS | both classes | `BikesHelmets302.png` (train)<br>`BikesHelmets397.png` (train)<br>`BikesHelmets49.png` (test) | BikesHelmets302.png: 400x250<br>BikesHelmets397.png: 400x250<br>BikesHelmets49.png: 400x250 | BikesHelmets302.png: 574033 bytes<br>BikesHelmets397.png: 574033 bytes<br>BikesHelmets49.png: 574033 bytes |
| 54 | `947210d85dfe5cb962fee03ab3dd5c9e9db27ef74800c982cd962a3f1c916dba` | 2 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets205.png` (train)<br>`BikesHelmets348.png` (train) | BikesHelmets205.png: 507x338<br>BikesHelmets348.png: 507x338 | BikesHelmets205.png: 300442 bytes<br>BikesHelmets348.png: 300442 bytes |
| 55 | `969885545e322ae69a3949ce93c501dcf4e995d40ee9a4c1f1342effba51ca7f` | 2 | only within test | IDENTICAL_IMAGE_DIFFERENT_LABELS | Without Helmet only | `BikesHelmets487.png` (test)<br>`BikesHelmets604.png` (test) | BikesHelmets487.png: 400x267<br>BikesHelmets604.png: 400x267 | BikesHelmets487.png: 620378 bytes<br>BikesHelmets604.png: 620378 bytes |
| 56 | `985a03938fcda332588889a1abdd7f8912d130442155fe43847b5f3e5be7874a` | 2 | val + test | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets22.png` (val)<br>`BikesHelmets125.png` (test) | BikesHelmets22.png: 400x298<br>BikesHelmets125.png: 400x298 | BikesHelmets22.png: 743794 bytes<br>BikesHelmets125.png: 743794 bytes |
| 57 | `9b0382911cdaffee199997c29336a067870cd1ad6177e8ebb84127dd88eda1bb` | 3 | train + val | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets697.png` (train)<br>`BikesHelmets203.png` (val)<br>`BikesHelmets64.png` (val) | BikesHelmets697.png: 400x267<br>BikesHelmets203.png: 400x267<br>BikesHelmets64.png: 400x267 | BikesHelmets697.png: 521565 bytes<br>BikesHelmets203.png: 521565 bytes<br>BikesHelmets64.png: 521565 bytes |
| 58 | `9e314a6c7a1e56b89daa554cbf35c6c01cdad6e365e9f82a427a6c3eea850be9` | 3 | train + val | IDENTICAL_IMAGE_DIFFERENT_LABELS | both classes | `BikesHelmets230.png` (train)<br>`BikesHelmets359.png` (train)<br>`BikesHelmets216.png` (val) | BikesHelmets230.png: 400x214<br>BikesHelmets359.png: 400x214<br>BikesHelmets216.png: 400x214 | BikesHelmets230.png: 489800 bytes<br>BikesHelmets359.png: 489800 bytes<br>BikesHelmets216.png: 489800 bytes |
| 59 | `a081dd8105c7e911066dfa40b88deff2f6f3d4ff17c15b6e167b99a100f61bbc` | 2 | train + val | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets139.png` (train)<br>`BikesHelmets294.png` (val) | BikesHelmets139.png: 400x200<br>BikesHelmets294.png: 400x200 | BikesHelmets139.png: 361945 bytes<br>BikesHelmets294.png: 361945 bytes |
| 60 | `a242faf5bc93d9171fe3fa003cb0f758a856194f264fa650dcc3c245875d7512` | 2 | train + val | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets728.png` (train)<br>`BikesHelmets321.png` (val) | BikesHelmets728.png: 400x267<br>BikesHelmets321.png: 400x267 | BikesHelmets728.png: 618372 bytes<br>BikesHelmets321.png: 618372 bytes |
| 61 | `a7d3fa01352241e719658a53f4f59d4bdbcc7f5714b19260aeecacdd9a1f6690` | 2 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets453.png` (train)<br>`BikesHelmets575.png` (train) | BikesHelmets453.png: 288x400<br>BikesHelmets575.png: 288x400 | BikesHelmets453.png: 660825 bytes<br>BikesHelmets575.png: 660825 bytes |
| 62 | `a8eb38833c252ae5cac7742d397c16646b39c6221302dd30b0ad1b6bd058bdc8` | 2 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets284.png` (train)<br>`BikesHelmets414.png` (train) | BikesHelmets284.png: 600x341<br>BikesHelmets414.png: 600x341 | BikesHelmets284.png: 327813 bytes<br>BikesHelmets414.png: 327813 bytes |
| 63 | `a9ba1fe8b0f770bef0d9c111d380c7e059b23341ba7752ba802b4478f7c2e61b` | 3 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets135.png` (train)<br>`BikesHelmets189.png` (train)<br>`BikesHelmets295.png` (train) | BikesHelmets135.png: 261x400<br>BikesHelmets189.png: 261x400<br>BikesHelmets295.png: 261x400 | BikesHelmets135.png: 624446 bytes<br>BikesHelmets189.png: 624446 bytes<br>BikesHelmets295.png: 624446 bytes |
| 64 | `abfc8efee3b7a8dc1183dde0ea5198f1ed2a38eefd1661a27429a16ccfb162fd` | 3 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets229.png` (train)<br>`BikesHelmets268.png` (train)<br>`BikesHelmets455.png` (train) | BikesHelmets229.png: 400x267<br>BikesHelmets268.png: 400x267<br>BikesHelmets455.png: 400x267 | BikesHelmets229.png: 528827 bytes<br>BikesHelmets268.png: 528827 bytes<br>BikesHelmets455.png: 528827 bytes |
| 65 | `acd44d6783ccdff8b967e93a000afe6562cfee63d2f6b9a1c17867d4791e4d6a` | 2 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets464.png` (train)<br>`BikesHelmets544.png` (train) | BikesHelmets464.png: 400x334<br>BikesHelmets544.png: 400x334 | BikesHelmets464.png: 740129 bytes<br>BikesHelmets544.png: 740129 bytes |
| 66 | `af28eb54bc91df8d2172fab53c9890f4f654c65b4338700df78f02f646eff189` | 2 | train + test | IDENTICAL_IMAGE_DIFFERENT_LABELS | Without Helmet only | `BikesHelmets385.png` (train)<br>`BikesHelmets440.png` (test) | BikesHelmets385.png: 400x263<br>BikesHelmets440.png: 400x263 | BikesHelmets385.png: 640912 bytes<br>BikesHelmets440.png: 640912 bytes |
| 67 | `af320e83f09aa4fe7e9c2c0cbaa0539ef70302d79af678eefec6439d51570db8` | 2 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | Without Helmet only | `BikesHelmets689.png` (train)<br>`BikesHelmets708.png` (train) | BikesHelmets689.png: 400x300<br>BikesHelmets708.png: 400x300 | BikesHelmets689.png: 702752 bytes<br>BikesHelmets708.png: 702752 bytes |
| 68 | `b31cbbed7c2eaf8425464febbc9493c68beeb6cd7411b8544d27a0f9f0575269` | 3 | train + val | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets149.png` (train)<br>`BikesHelmets704.png` (train)<br>`BikesHelmets250.png` (val) | BikesHelmets149.png: 400x300<br>BikesHelmets704.png: 400x300<br>BikesHelmets250.png: 400x300 | BikesHelmets149.png: 707947 bytes<br>BikesHelmets704.png: 707947 bytes<br>BikesHelmets250.png: 707947 bytes |
| 69 | `bafe3374d2f8de582b6521ac34fe3115d0cd7a545f92c76ba4dccc178c44ede3` | 3 | train + val | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets272.png` (train)<br>`BikesHelmets696.png` (train)<br>`BikesHelmets342.png` (val) | BikesHelmets272.png: 400x305<br>BikesHelmets696.png: 400x305<br>BikesHelmets342.png: 400x305 | BikesHelmets272.png: 688883 bytes<br>BikesHelmets696.png: 688883 bytes<br>BikesHelmets342.png: 688883 bytes |
| 70 | `c164585ca123d96554669a01b0a2cb58388ff72664c1a466157991cc33c3d9d6` | 2 | val + test | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets669.png` (val)<br>`BikesHelmets435.png` (test) | BikesHelmets669.png: 400x225<br>BikesHelmets435.png: 400x225 | BikesHelmets669.png: 564354 bytes<br>BikesHelmets435.png: 564354 bytes |
| 71 | `c1a3daa66f98576b050cc99afdb21c060f4728fff88c089945632c0d2b1cdf00` | 3 | train + val | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets252.png` (train)<br>`BikesHelmets333.png` (train)<br>`BikesHelmets104.png` (val) | BikesHelmets252.png: 400x267<br>BikesHelmets333.png: 400x267<br>BikesHelmets104.png: 400x267 | BikesHelmets252.png: 524381 bytes<br>BikesHelmets333.png: 524381 bytes<br>BikesHelmets104.png: 524381 bytes |
| 72 | `c8e7cae0589431a7c2a70dfc3fcae1378c59f2ed0d8530f25c8529b480da3d77` | 2 | train + val | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets195.png` (train)<br>`BikesHelmets59.png` (val) | BikesHelmets195.png: 400x267<br>BikesHelmets59.png: 400x267 | BikesHelmets195.png: 601679 bytes<br>BikesHelmets59.png: 601679 bytes |
| 73 | `c9e6a6018e65d346f69e70033ceaef947095dc7629e495d675add3a076cab4e0` | 2 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets118.png` (train)<br>`BikesHelmets534.png` (train) | BikesHelmets118.png: 400x347<br>BikesHelmets534.png: 400x347 | BikesHelmets118.png: 851601 bytes<br>BikesHelmets534.png: 851601 bytes |
| 74 | `d499be76c9e96423e6418544f0c9482cb8c56e90a2dd09d6890baea6f368eb15` | 3 | train + val | IDENTICAL_IMAGE_DIFFERENT_LABELS | both classes | `BikesHelmets667.png` (train)<br>`BikesHelmets742.png` (train)<br>`BikesHelmets182.png` (val) | BikesHelmets667.png: 400x225<br>BikesHelmets742.png: 400x225<br>BikesHelmets182.png: 400x225 | BikesHelmets667.png: 468189 bytes<br>BikesHelmets742.png: 468189 bytes<br>BikesHelmets182.png: 468189 bytes |
| 75 | `db91da65cccb4e71befe2ffc35e76af8aa422284825cc9b667ad28668e39af58` | 2 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | both classes | `BikesHelmets502.png` (train)<br>`BikesHelmets718.png` (train) | BikesHelmets502.png: 400x218<br>BikesHelmets718.png: 400x218 | BikesHelmets502.png: 522707 bytes<br>BikesHelmets718.png: 522707 bytes |
| 76 | `dbca75b4439ff57d02ebb1dce0c3b873dbf5fe671e08e1f734906de229abcf37` | 2 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets368.png` (train)<br>`BikesHelmets407.png` (train) | BikesHelmets368.png: 468x280<br>BikesHelmets407.png: 468x280 | BikesHelmets368.png: 184171 bytes<br>BikesHelmets407.png: 184171 bytes |
| 77 | `deea3a8f231cbf918ed818d579b500649740a5034f0a1e3a66316ad1f38ddfa0` | 2 | only within val | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets213.png` (val)<br>`BikesHelmets599.png` (val) | BikesHelmets213.png: 400x301<br>BikesHelmets599.png: 400x301 | BikesHelmets213.png: 457123 bytes<br>BikesHelmets599.png: 457123 bytes |
| 78 | `e2a5234fae44652bfe1c89f31e8a1a79f94b09a642c70fdcf75c33352ea3963a` | 3 | train + test | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets16.png` (train)<br>`BikesHelmets332.png` (train)<br>`BikesHelmets763.png` (test) | BikesHelmets16.png: 400x267<br>BikesHelmets332.png: 400x267<br>BikesHelmets763.png: 400x267 | BikesHelmets16.png: 609707 bytes<br>BikesHelmets332.png: 609707 bytes<br>BikesHelmets763.png: 609707 bytes |
| 79 | `e3a4d51ee9eaeb09d3359e6026341393978598f0f9136ce16f216b411da912bb` | 3 | train + val | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets299.png` (train)<br>`BikesHelmets750.png` (train)<br>`BikesHelmets571.png` (val) | BikesHelmets299.png: 400x395<br>BikesHelmets750.png: 400x395<br>BikesHelmets571.png: 400x395 | BikesHelmets299.png: 914343 bytes<br>BikesHelmets750.png: 914343 bytes<br>BikesHelmets571.png: 914343 bytes |
| 80 | `e40fcddb7d3eec11de416e7aa781992a25ae081f82631db031fb184ec68592ba` | 2 | train + test | IDENTICAL_IMAGE_DIFFERENT_LABELS | Without Helmet only | `BikesHelmets716.png` (train)<br>`BikesHelmets524.png` (test) | BikesHelmets716.png: 400x225<br>BikesHelmets524.png: 400x225 | BikesHelmets716.png: 519861 bytes<br>BikesHelmets524.png: 519861 bytes |
| 81 | `eb03be7162c8dd07247a983ecaab4369c7eced771dbf2a8f87f70f1cbab102f5` | 2 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets336.png` (train)<br>`BikesHelmets760.png` (train) | BikesHelmets336.png: 494x345<br>BikesHelmets760.png: 494x345 | BikesHelmets336.png: 370930 bytes<br>BikesHelmets760.png: 370930 bytes |
| 82 | `ec358c2a0ab59e4d636c3a30e213c6f3dd1122105bed279a4db1f1ac34eb527e` | 3 | train + val | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets538.png` (train)<br>`BikesHelmets698.png` (train)<br>`BikesHelmets390.png` (val) | BikesHelmets538.png: 388x400<br>BikesHelmets698.png: 388x400<br>BikesHelmets390.png: 388x400 | BikesHelmets538.png: 869940 bytes<br>BikesHelmets698.png: 869940 bytes<br>BikesHelmets390.png: 869940 bytes |
| 83 | `ec68d75b1e217d18563319a5e1d15986872b1e5d99c1c1001327f67015b17f2d` | 2 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets310.png` (train)<br>`BikesHelmets350.png` (train) | BikesHelmets310.png: 400x267<br>BikesHelmets350.png: 400x267 | BikesHelmets310.png: 590670 bytes<br>BikesHelmets350.png: 590670 bytes |
| 84 | `edebcff65eace255f4154e3932b20cd733f2ac14be61c50e60202dd3455c5f3c` | 2 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets276.png` (train)<br>`BikesHelmets89.png` (train) | BikesHelmets276.png: 400x225<br>BikesHelmets89.png: 400x225 | BikesHelmets276.png: 533291 bytes<br>BikesHelmets89.png: 533291 bytes |
| 85 | `f1b073034252f43cfadcd7cf28ea71c08e5633e9750317ebc5d8874497f1a871` | 2 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets121.png` (train)<br>`BikesHelmets467.png` (train) | BikesHelmets121.png: 400x294<br>BikesHelmets467.png: 400x294 | BikesHelmets121.png: 685883 bytes<br>BikesHelmets467.png: 685883 bytes |
| 86 | `f300822635a3c1dc0fdd8e513b59470982ec5528825045dc3915c1054c839f52` | 2 | train + val | IDENTICAL_IMAGE_DIFFERENT_LABELS | both classes | `BikesHelmets231.png` (train)<br>`BikesHelmets398.png` (val) | BikesHelmets231.png: 400x235<br>BikesHelmets398.png: 400x235 | BikesHelmets231.png: 554825 bytes<br>BikesHelmets398.png: 554825 bytes |
| 87 | `f4ba59463acf2f18e3685d177a210380f6a7765dac1e01f64c1a17c0ce5b09dd` | 2 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | Without Helmet only | `BikesHelmets578.png` (train)<br>`BikesHelmets9.png` (train) | BikesHelmets578.png: 400x234<br>BikesHelmets9.png: 400x234 | BikesHelmets578.png: 524085 bytes<br>BikesHelmets9.png: 524085 bytes |
| 88 | `f5402023e47dbd660cde097af7fdeff3cb4d0f4510004c4d9c46225651755dd1` | 2 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets290.png` (train)<br>`BikesHelmets373.png` (train) | BikesHelmets290.png: 400x269<br>BikesHelmets373.png: 400x269 | BikesHelmets290.png: 627649 bytes<br>BikesHelmets373.png: 627649 bytes |
| 89 | `f7e5cfcf277d7750d04360ce9eeb7bcda7a30b967d90b6d70818cb08cad71192` | 2 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | With Helmet only | `BikesHelmets12.png` (train)<br>`BikesHelmets699.png` (train) | BikesHelmets12.png: 480x360<br>BikesHelmets699.png: 480x360 | BikesHelmets12.png: 204311 bytes<br>BikesHelmets699.png: 204311 bytes |
| 90 | `fb8edeffa7ae672f260e8da1a185af758da823a80db8c0b1890e7267d00c3f35` | 2 | only within train | IDENTICAL_IMAGE_DIFFERENT_LABELS | Without Helmet only | `BikesHelmets569.png` (train)<br>`BikesHelmets603.png` (train) | BikesHelmets569.png: 400x267<br>BikesHelmets603.png: 400x267 | BikesHelmets569.png: 613902 bytes<br>BikesHelmets603.png: 613902 bytes |

## Strategy Comparison

### Option A: Keep all duplicate files but assign every exact duplicate group entirely to one split

- Data loss: none by file count, but redundant copies remain.
- Leakage prevention: prevents cross-split exact-duplicate leakage if grouping is enforced before splitting.
- Class balance: preserves current object counts, though duplicates can overweight repeated scenes.
- Reproducibility: straightforward if split operates on image-hash groups with a fixed seed.
- Suitability for small FYP dataset: acceptable if preserving all annotations is important, especially where duplicate images have different labels.
- Pipeline complexity: moderate; the splitter must group by SHA-256 and assign groups atomically.

### Option B: Globally deduplicate exact image content, keep one canonical copy, then split unique images

- Data loss: removes `134` redundant file copies before splitting.
- Leakage prevention: strongest for exact duplicates because duplicates cannot cross splits if only one copy exists.
- Class balance: changes object counts and can discard alternate annotations if same image content has different labels.
- Reproducibility: strong if canonical filename and label selection rules are deterministic.
- Suitability for small FYP dataset: scientifically clean, but potentially too lossy if duplicate images carry non-identical labels that need manual reconciliation.
- Pipeline complexity: moderate; requires canonical selection and explicit conflict handling.

### Option C: Hybrid strategy

- Data loss: configurable. Identical-image identical-label duplicates can be collapsed, while different-label groups are held for manual annotation review or assigned atomically to one split.
- Leakage prevention: strong if every image-hash group is still split atomically.
- Class balance: better controlled than blind deduplication because annotation-conflict groups can be handled deliberately.
- Reproducibility: strong if the rules are documented and deterministic.
- Suitability for small FYP dataset: best fit because it avoids leakage, avoids unnecessary data loss, and does not silently discard conflicting annotations.
- Pipeline complexity: slightly higher, but still manageable and defensible for an FYP.

## Recommended Strategy

Use **Option C, the hybrid strategy**:

1. Split by global image SHA-256 groups so exact duplicate image content can never cross train/validation/test.
2. Collapse duplicate groups only when image content and YOLO labels are identical.
3. For exact duplicate images with different labels, do not silently choose one annotation. Quarantine them for manual review or keep all copies together in one split until annotation policy is decided.
4. Document the duplicate handling policy in the FYP and keep `archive.zip` immutable.

This is the most scientifically defensible path for a small FYP dataset: it removes evaluation leakage without throwing away potentially useful or conflicting annotation evidence silently.
