"""Publish and verify private Kaggle recovery dataset versions."""

from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
import logging
import shutil
import time


def sha256_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_private_version(handle, filenames, *, newer_than=0):
    import requests
    from kagglehub.clients import build_kaggle_client
    from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest, ApiGetDatasetRequest

    owner, slug = handle.split("/")
    with build_kaggle_client() as client:
        api = client.datasets.dataset_api_client
        request = ApiGetDatasetRequest()
        request.owner_slug, request.dataset_slug = owner, slug
        latest = api.get_dataset(request)
        if not latest.is_private:
            raise ValueError("The recovery dataset must be private.")
        version = latest.current_version_number
        if version <= newer_than:
            raise FileNotFoundError("The new recovery dataset version is still processing.")
        for filename, expected in filenames.items():
            request = ApiDownloadDatasetRequest()
            request.owner_slug, request.dataset_slug = owner, slug
            request.dataset_version_number, request.file_name = version, filename
            request.raw = True
            response = api.download_dataset(request)
            if isinstance(response, requests.Response):
                if "application/json" in response.headers.get("Content-Type", "") and not filename.endswith(".json"):
                    with response:
                        response = requests.get(response.json()["url"], stream=True, timeout=(15, 90))
            else:
                response = requests.get(response.url, stream=True, timeout=(15, 90))
            with response:
                response.raise_for_status()
                actual = file_digest(response.raw, "sha256").hexdigest()
            if actual != expected:
                raise ValueError(f"Private recovery readback hash mismatch: {filename}")
    return version


def verify_with_retry(handle, filenames, *, newer_than=0):
    for attempt in range(8):
        try:
            return read_private_version(handle, filenames, newer_than=newer_than)
        except Exception as exc:
            if attempt == 7:
                raise RuntimeError(f"Persistent recovery readback failed ({type(exc).__name__}).") from None
            time.sleep(5)


def publish_private_version(handle, files, note):
    import kagglehub

    logging.getLogger("kagglehub").setLevel(logging.CRITICAL)
    previous = read_private_version(handle, {})
    hashes = {name: sha256_file(path) for name, path in files.items()}
    with TemporaryDirectory(prefix="helmet-recovery-") as temporary:
        for name, path in files.items():
            shutil.copyfile(path, Path(temporary) / name)
        try:
            kagglehub.dataset_upload(handle, temporary, version_notes=note)
        except Exception as exc:
            raise RuntimeError(f"Persistent recovery upload failed ({type(exc).__name__}).") from None
    version = verify_with_retry(handle, hashes, newer_than=previous)
    return version, hashes
