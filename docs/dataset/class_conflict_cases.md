# Class Conflict Cases

These four groups contain class-agnostic IoU matches with different class IDs. No dataset files were modified.

## 1. DUP-001 `912cccc745ffebffaa1ba7f9034162d690f4fefe2f35ce504004efcf36e30a21`

- Copies: `3`
- Classification: `MIXED`

| Filename | Split | Label | Objects | With Helmet | Without Helmet |
|---|---|---|---:|---:|---:|
| `BikesHelmets614.png` | train | `BikesHelmets614.txt` | 4 | 0 | 4 |
| `BikesHelmets399.png` | val | `BikesHelmets399.txt` | 6 | 2 | 4 |
| `BikesHelmets297.png` | test | `BikesHelmets297.txt` | 11 | 3 | 8 |

| Pair | Class A | Class B | IoU | A xyxy | B xyxy | Same Visual Target? |
|---|---|---|---:|---|---|---|
| `BikesHelmets614.png` (train) vs `BikesHelmets399.png` (val) | Without Helmet | With Helmet | 0.778 | [78.0, 99.0, 95.0, 117.0] | [79.0, 99.0, 93.0, 116.0] | yes |
| `BikesHelmets614.png` (train) vs `BikesHelmets297.png` (test) | Without Helmet | With Helmet | 0.767 | [78.0, 99.0, 95.0, 117.0] | [78.0, 98.0, 97.0, 119.0] | yes |

## 2. DUP-002 `90d2b6c62adf608334bc83e986b4341e42504539c93140185ad84e41a868d55d`

- Copies: `4`
- Classification: `MIXED`

| Filename | Split | Label | Objects | With Helmet | Without Helmet |
|---|---|---|---:|---:|---:|
| `BikesHelmets130.png` | train | `BikesHelmets130.txt` | 1 | 0 | 1 |
| `BikesHelmets260.png` | train | `BikesHelmets260.txt` | 1 | 0 | 1 |
| `BikesHelmets556.png` | train | `BikesHelmets556.txt` | 1 | 0 | 1 |
| `BikesHelmets45.png` | test | `BikesHelmets45.txt` | 1 | 1 | 0 |

| Pair | Class A | Class B | IoU | A xyxy | B xyxy | Same Visual Target? |
|---|---|---|---:|---|---|---|
| `BikesHelmets130.png` (train) vs `BikesHelmets45.png` (test) | Without Helmet | With Helmet | 0.814 | [186.0, 24.0, 247.0, 77.0] | [187.0, 20.0, 241.0, 76.0] | yes |
| `BikesHelmets260.png` (train) vs `BikesHelmets45.png` (test) | Without Helmet | With Helmet | 0.843 | [187.0, 23.0, 238.0, 73.0] | [187.0, 20.0, 241.0, 76.0] | yes |
| `BikesHelmets556.png` (train) vs `BikesHelmets45.png` (test) | Without Helmet | With Helmet | 0.894 | [187.0, 23.0, 239.0, 75.0] | [187.0, 20.0, 241.0, 76.0] | yes |

## 3. DUP-003 `9e314a6c7a1e56b89daa554cbf35c6c01cdad6e365e9f82a427a6c3eea850be9`

- Copies: `3`
- Classification: `MIXED`

| Filename | Split | Label | Objects | With Helmet | Without Helmet |
|---|---|---|---:|---:|---:|
| `BikesHelmets230.png` | train | `BikesHelmets230.txt` | 1 | 1 | 0 |
| `BikesHelmets359.png` | train | `BikesHelmets359.txt` | 1 | 0 | 1 |
| `BikesHelmets216.png` | val | `BikesHelmets216.txt` | 1 | 0 | 1 |

| Pair | Class A | Class B | IoU | A xyxy | B xyxy | Same Visual Target? |
|---|---|---|---:|---|---|---|
| `BikesHelmets230.png` (train) vs `BikesHelmets359.png` (train) | With Helmet | Without Helmet | 0.894 | [179.0, 2.0, 215.0, 43.0] | [181.0, 3.0, 214.0, 43.0] | yes |
| `BikesHelmets230.png` (train) vs `BikesHelmets216.png` (val) | With Helmet | Without Helmet | 0.944 | [179.0, 2.0, 215.0, 43.0] | [181.0, 2.0, 215.0, 43.0] | yes |

## 4. DUP-004 `d499be76c9e96423e6418544f0c9482cb8c56e90a2dd09d6890baea6f368eb15`

- Copies: `3`
- Classification: `MIXED`

| Filename | Split | Label | Objects | With Helmet | Without Helmet |
|---|---|---|---:|---:|---:|
| `BikesHelmets667.png` | train | `BikesHelmets667.txt` | 1 | 1 | 0 |
| `BikesHelmets742.png` | train | `BikesHelmets742.txt` | 1 | 1 | 0 |
| `BikesHelmets182.png` | val | `BikesHelmets182.txt` | 1 | 0 | 1 |

| Pair | Class A | Class B | IoU | A xyxy | B xyxy | Same Visual Target? |
|---|---|---|---:|---|---|---|
| `BikesHelmets667.png` (train) vs `BikesHelmets182.png` (val) | With Helmet | Without Helmet | 0.912 | [192.0, 4.0, 252.0, 77.0] | [193.0, 3.0, 250.0, 75.0] | yes |
| `BikesHelmets742.png` (train) vs `BikesHelmets182.png` (val) | With Helmet | Without Helmet | 0.888 | [191.0, 2.0, 249.0, 79.0] | [193.0, 3.0, 250.0, 75.0] | yes |
