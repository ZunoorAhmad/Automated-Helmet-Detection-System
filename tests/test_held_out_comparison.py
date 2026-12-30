from argparse import Namespace
from pathlib import Path
import json
import pytest
from scripts import evaluate_held_out_comparison as evaluation


def test_explicit_authorization_required():
    with pytest.raises(ValueError,match="authorize-held-out"):
        evaluation.run(Namespace(authorize_held_out=False))


def test_zip_checksum_mismatch_stops_before_recovery(tmp_path):
    path=tmp_path/"wrong.zip";path.write_bytes(b"wrong")
    with pytest.raises(ValueError,match="SHA-256 mismatch"):evaluation.recover(path,tmp_path/"out")
    assert not (tmp_path/"out").exists()


def test_missing_artifact_exact_path(tmp_path):
    path=tmp_path/"missing.pt"
    with pytest.raises(FileNotFoundError,match="missing.pt"):evaluation.required(path)


@pytest.mark.parametrize("row",["2 .5 .5 .1 .1","0 .5 .5 2 .2","0 nan .5 .1 .1","0 .5 .5 0 .1"])
def test_invalid_yolo_labels_fail(row):
    with pytest.raises(ValueError):evaluation.validate_labels(row,"fixture.txt")


def test_fixed_point_reports_wrong_class_and_ignores_low_scores(tmp_path):
    target=tmp_path/"inputs";(target/"labels/test").mkdir(parents=True)
    (target/"labels/test/a.txt").write_text("1 .5 .5 .4 .4\n")
    predictions=tmp_path/"pred";predictions.mkdir()
    (predictions/"a.txt").write_text("0 .5 .5 .4 .4 .8\n1 .2 .2 .1 .1 .1\n")
    metrics=evaluation.fixed_point(target,predictions)
    assert metrics["matrix"]==[[0,1,0],[0,0,0],[0,0,0]]
    assert metrics["per_class"]["With Helmet"]["FP"]==1
    assert metrics["per_class"]["Without Helmet"]["FN"]==1


def test_missing_predictions_count_false_negative(tmp_path):
    target=tmp_path/"inputs";(target/"labels/test").mkdir(parents=True)
    (target/"labels/test/a.txt").write_text("0 .5 .5 .4 .4\n")
    metrics=evaluation.fixed_point(target,tmp_path/"absent")
    assert metrics["matrix"][2][0]==1
