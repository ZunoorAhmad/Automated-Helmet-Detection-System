"""Download the recorded run from its authenticated, private Jupyter session."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

import requests


def main():
    parser = ArgumentParser()
    parser.add_argument("operation")
    parser.add_argument("output", type=Path)
    parser.add_argument("--recovery", action="store_true")
    args = parser.parse_args()
    root = "controlled_yolo11s_20261227"
    name = "yolo11s_cloud_v2_controlled_20261227_r01"
    response = requests.post(
        "https://api.kaggle.com/v1/common.OperationsService/GetOperation",
        headers={"Authorization": "Bearer " + os.environ["KAGGLE_API_TOKEN"]},
        json={"name": args.operation}, timeout=20,
    )
    response.raise_for_status()
    credentials = response.json()["response"]
    base = credentials["jupyterUrl"]
    headers = {"Authorization": "token " + parse_qs(urlsplit(credentials["tokenizedJupyterUrl"]).query)["token"][0]}

    def get(path, api="files"):
        response = requests.get(f"{base}/{api}/{quote(f'{root}/{path}'.rstrip('/'))}",
                                headers=headers, timeout=(15, 120))
        if not response.ok:
            raise FileNotFoundError(f"HTTP {response.status_code} for {path}")
        return response

    def save(target, data):
        target.parent.mkdir(exist_ok=True, parents=True)
        if target.exists():
            if target.read_bytes() != data:
                raise FileExistsError(f"Local artifact already exists with different bytes: {target}")
        else:
            with target.open("xb") as out:
                out.write(data)
        return sha256(data).hexdigest()

    def fetch(item):
        remote, local, digest = item
        data = get(remote).content
        if digest and sha256(data).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch: {remote}")
        actual = save(args.output / local, data)
        print(local, len(data), actual, flush=True)

    if args.recovery:
        files = [("execution.log", "execution.log", None)]
        for path in ("evidence/training-progress.json", "evidence/recovery-versions.json", "evidence/interruption.json"):
            try:
                data = get(path).content
            except FileNotFoundError:
                continue
            save(args.output / path, data)
        fetch(files[0])
        return

    raw = get("controlled-summary.json").content
    summary = json.loads(raw)
    meta = summary["experiment"]
    assert meta["status"] == "completed" and summary["validation"]["split"] == "val"
    run = f"{name}/{meta['run_directory']}"
    files = [
        ("execution.log", "execution.log", None),
        (f"{name}/experiment.json", "experiment.json", None),
        (f"{name}/cloud_config.yaml", "cloud_config.yaml", None),
        (f"{name}/dataset_train.yaml", "dataset_train.yaml", None),
        (f"{name}/manifest.json", "manifest.json", meta["split_manifest_sha256"]),
        (f"{name}_val/metrics.json", "validation-metrics.json", None),
        (f"{name}_val/dataset.yaml", "validation-dataset.yaml", None),
        ("evidence/amp_setup.json", "amp_setup.json", None),
        ("evidence/training-progress.json", "training-progress.json", None),
        ("evidence/recovery-versions.json", "recovery-versions.json", None),
    ]
    for path, digest in meta["artifact_sha256"].items():
        files.append((f"{run}/{path}", Path(path).name, digest))
    for remote, local in ((run, "training-plots"), (f"{name}_val/plots", "validation-plots")):
        for item in get(remote, "api/contents").json()["content"]:
            if item["type"] == "file" and Path(item["name"]).suffix in {".jpg", ".png", ".svg"}:
                files.append((f"{remote}/{item['name']}", f"{local}/{item['name']}", None))
    with ThreadPoolExecutor(max_workers=5) as pool:
        for _ in pool.map(fetch, files):
            pass
    save(args.output / "controlled-summary.json", raw)


if __name__ == "__main__":
    main()
