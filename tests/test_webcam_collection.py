from pathlib import Path
import json
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from src import webcam_collection as collection


def frame():
    return np.arange(9*13*3,dtype=np.uint8).reshape(9,13,3)


def test_lossless_unlabeled_capture_and_metadata(tmp_path):
    session=collection.CaptureSession(tmp_path,"session_a","indoor; no assumed labels")
    original=frame();record,_=session.capture_key(original,0)
    path=tmp_path/record["image"]
    assert np.array_equal(cv2.imread(str(path)),original)
    assert (record["width"],record["height"])==(13,9)
    assert record["annotation_status"]=="unreviewed" and record["labels"] is None
    assert record["captured_at_utc"] and record["session_id"]=="session_a"
    assert json.loads(session.manifest.read_text())==record


def test_key_repeat_cooldown_and_exact_duplicates_across_sessions(tmp_path):
    session=collection.CaptureSession(tmp_path,"one");a=frame()
    assert session.capture_key(a,0)[0]
    for now in [.1,.3,.5,.7,1,1.3,1.6]:
        assert session.capture_key(a+1,now)[0] is None
    assert session.capture_key(a+1,2.1)[0]
    assert session.capture_key(a+2,2.8)[0] is None
    other=collection.CaptureSession(tmp_path,"two")
    assert other.capture_key(a,0)[0] is None
    assert other.capture_key(a+1,2)[0] is None
    assert len(list(tmp_path.glob("raw_captures/*/*.png")))==2


@pytest.mark.parametrize("name",["../escape","bad/name"])
def test_invalid_session_path_rejected(tmp_path,name):
    with pytest.raises(ValueError):collection.CaptureSession(tmp_path,name)


def test_existing_session_never_overwritten(tmp_path):
    collection.CaptureSession(tmp_path,"same")
    with pytest.raises(FileExistsError):collection.CaptureSession(tmp_path,"same")


def test_real_camera_check_path_is_read_only_and_releases_mock_camera(tmp_path,monkeypatch):
    camera=Mock();camera.isOpened.return_value=True;camera.read.return_value=(True,frame())
    monkeypatch.setattr(collection,"open_default_camera",lambda:camera)
    collection.run(check_camera=True,root=tmp_path)
    camera.release.assert_called_once();assert list(tmp_path.iterdir())==[]


def test_unavailable_camera_released_and_no_session_created(tmp_path,monkeypatch):
    camera=Mock();camera.isOpened.return_value=False
    monkeypatch.setattr(collection,"open_default_camera",lambda:camera)
    with pytest.raises(RuntimeError,match="unavailable"):collection.run(check_camera=True,root=tmp_path)
    camera.release.assert_called_once();assert list(tmp_path.iterdir())==[]


def test_manual_key_capture_then_disconnect_preserves_capture_and_cleans_up(tmp_path,monkeypatch):
    camera=Mock();camera.isOpened.return_value=True;camera.read.side_effect=[(True,frame()),(False,None)]
    monkeypatch.setattr(collection,"open_default_camera",lambda:camera)
    for name in ["namedWindow","imshow"]:monkeypatch.setattr(collection.cv2,name,lambda *a:None)
    monkeypatch.setattr(collection.cv2,"getWindowProperty",lambda *a:1)
    monkeypatch.setattr(collection.cv2,"waitKey",lambda *a:32)
    cleanup=Mock();monkeypatch.setattr(collection.cv2,"destroyAllWindows",cleanup)
    with pytest.raises(RuntimeError,match="disconnected"):collection.run(root=tmp_path,session_id="capture")
    assert len(list(tmp_path.glob("raw_captures/*/*.png")))==1
    camera.release.assert_called_once();cleanup.assert_called_once()
