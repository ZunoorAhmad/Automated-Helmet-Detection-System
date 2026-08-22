# Zunoor FYP - Automated Helmet Detection System

This repository contains the reproducible dataset preparation foundation for the Final Year Project:

**Automated Helmet Detection System Using Deep Learning**

The raw dataset archive is kept immutable at the project root as `archive.zip`. The preparation pipeline reads that archive, repairs only the verified `/1000` annotation corruption, excludes the three known unreliable empty annotations, and writes a cleaned YOLO-format dataset under `data/processed/helmet_detection/`.

## Dataset Preparation

```powershell
python scripts/prepare_dataset.py
```

The generated YOLO dataset uses:

```yaml
names:
  0: With Helmet
  1: Without Helmet
```

Images keep their original resolution during conversion. YOLO labels use normalized `class_id x_center y_center width height` format.

## Visualization

```powershell
python scripts/visualize_dataset.py --split train --samples 12
```

Visualization outputs are written to `data/processed/helmet_detection/visualizations/`.

## Development

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
.\.venv\Scripts\python -m pytest
```

Do not commit `archive.zip`, generated datasets, model weights, training runs, or temporary audit/extraction artifacts.
