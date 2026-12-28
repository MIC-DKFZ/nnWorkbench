"""Tests for the read-only dataset status used by the stage pages."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from nnworkbench.services.commands import (
    prediction_command,
    preprocessing_command,
    training_command,
)
from nnworkbench.services.label_mapping import annotation_to_label, label_to_annotation
from nnworkbench.services.workflow_status import (
    fold_info,
    ignore_label_id,
    models_overview,
    plans_overview,
    prediction_status,
    raw_overview,
    validation_cases,
)


def test_ignore_label_id() -> None:
    assert ignore_label_id({"labels": {"background": 0, "cell": 1, "ignore": 2}}) == 2
    assert ignore_label_id({"labels": {"background": 0, "cell": 1}}) is None
    assert ignore_label_id(None) is None


def test_raw_overview_matches_cases_channels_and_labels(tmp_path: Path) -> None:
    images = tmp_path / "imagesTr"; labels = tmp_path / "labelsTr"
    images.mkdir(); labels.mkdir()
    for name in ("a_0000.nii.gz", "a_0001.nii.gz", "b_0000.nii.gz"):
        (images / name).touch()
    (labels / "a.nii.gz").touch()

    overview = raw_overview(tmp_path, {"channel_names": {"0": "T2", "1": "ADC"}})

    assert [case.case_id for case in overview.cases] == ["a", "b"]
    assert overview.cases[0].channels_present and overview.cases[0].has_label
    assert not overview.cases[1].channels_present and not overview.cases[1].has_label
    assert overview.missing_labels == 1 and overview.names_valid


def test_label_mapping_round_trip_sparse_and_dense() -> None:
    np = pytest.importorskip("numpy")
    label = np.array([0, 1, 2, 3])  # 3 = ignore
    annotation = label_to_annotation(label, 3)
    assert annotation.tolist() == [1, 2, 3, 0]
    assert annotation_to_label(annotation, 3).tolist() == [0, 1, 2, 3]
    assert annotation_to_label(np.zeros(3), 3).tolist() == [3, 3, 3]  # new sparse label: all ignore
    assert label_to_annotation(np.array([0, 2]), None).tolist() == [0, 2]
    assert annotation_to_label(np.zeros(3), None).tolist() == [0, 0, 0]  # new dense label: background


def test_plans_overview_reads_configurations_and_outdated(tmp_path: Path) -> None:
    raw = tmp_path / "raw"; (raw / "labelsTr").mkdir(parents=True)
    pre = tmp_path / "pre"; pre.mkdir()
    (pre / "nnUNetPlans.json").write_text(json.dumps({
        "plans_name": "nnUNetPlans", "experiment_planner_used": "ExperimentPlanner",
        "configurations": {"2d": {"data_identifier": "nnUNetPlans_2d", "patch_size": [64, 64], "spacing": [1, 1],
                                  "batch_size": 12},
                           "3d_fullres": {"data_identifier": "nnUNetPlans_3d_fullres"}}}), encoding="utf-8")
    (pre / "nnUNetPlans_2d").mkdir()
    for name in ("a.b2nd", "a_seg.b2nd", "b.b2nd"):
        (pre / "nnUNetPlans_2d" / name).touch()
    old = time.time() - 100
    os.utime(pre / "nnUNetPlans_2d", (old, old))
    (raw / "labelsTr" / "a.nii.gz").touch()

    plans, = plans_overview(pre, raw)

    assert plans.name == "nnUNetPlans" and plans.planner == "ExperimentPlanner"
    assert [(config.name, config.preprocessed_cases) for config in plans.configurations] == [("2d", 2), ("3d_fullres", 0)]
    assert plans.outdated


@pytest.mark.parametrize("suffix", [".pth", ".safetensors"])  # .safetensors: nnU-Net 2.9 and newer
def test_fold_info_status_dice_and_models(tmp_path: Path, suffix: str) -> None:
    model = tmp_path / "nnUNetTrainer__nnUNetPlans__3d_fullres"
    done = model / "fold_0"; running = model / "fold_1"; stopped = model / "fold_2"
    for fold in (done, running, stopped):
        fold.mkdir(parents=True)
    (done / f"checkpoint_final{suffix}").touch(); (done / f"checkpoint_best{suffix}").touch()
    (done / "validation").mkdir()
    (done / "validation" / "summary.json").write_text(json.dumps({"foreground_mean": {"Dice": 0.8}}), encoding="utf-8")
    log = "2026-01-01 10:00:00: Epoch 41 \n2026-01-01 10:00:01: Pseudo dice [np.float32(0.5), np.float32(0.7)] \n"
    (running / "training_log_1.txt").write_text(log, encoding="utf-8")
    (stopped / "training_log_1.txt").write_text(log, encoding="utf-8")
    old = time.time() - 3600
    os.utime(stopped / "training_log_1.txt", (old, old))
    (running / "debug.json").write_text(json.dumps({"num_epochs": "1000"}), encoding="utf-8")

    assert fold_info(done).status == "done" and fold_info(done).dice == pytest.approx(0.8)
    info = fold_info(running)
    assert info.status == "training" and info.epoch == 41 and info.total_epochs == 1000
    assert info.pseudo_dice == pytest.approx(0.6)
    assert fold_info(stopped).status == "stopped"
    found, = models_overview(tmp_path)
    assert (found.trainer, found.plans, found.configuration) == ("nnUNetTrainer", "nnUNetPlans", "3d_fullres")
    assert [fold.name for fold in found.finished_folds] == ["0"] and found.mean_dice == pytest.approx(0.8)


def test_validation_cases_mean_and_weakest_class() -> None:
    summary = {"metric_per_case": [{"reference_file": "/gt/case_1.nii.gz", "prediction_file": "/p/case_1.nii.gz",
                                     "metrics": {"1": {"Dice": 0.9}, "2": {"Dice": 0.5}}}]}
    case, = validation_cases(summary, {1: "cell", 2: "nucleus"})
    assert case.case_id == "case_1" and case.mean_dice == pytest.approx(0.7)
    assert case.weakest == ("nucleus", 0.5)


def test_prediction_status(tmp_path: Path) -> None:
    source = tmp_path / "in"; target = tmp_path / "out"; source.mkdir(); target.mkdir()
    (source / "a_0000.nii.gz").touch(); (source / "b_0000.nii.gz").touch(); (target / "a.nii.gz").touch()
    assert prediction_status(source, target) == [("a", True, True), ("b", True, False)]


def test_extended_command_options() -> None:
    assert preprocessing_command(10, ["3d_fullres", "2d"], "nnUNetPlannerResEncL", processes=8) == (
        "nnUNetv2_plan_and_preprocess -d 10 -c 3d_fullres 2d -pl nnUNetPlannerResEncL -np 8 --verify_dataset_integrity")
    assert "--verify_dataset_integrity" not in preprocessing_command(10, "2d", "P", verify=False)
    assert training_command(10, "nnUNetPlans", "2d", "T", "3", continue_training=True).endswith("-p nnUNetPlans --c")
    assert prediction_command(10, "/i", "/o", "P", "2d", folds="0 1", disable_tta=True).endswith("-f 0 1 -npp 3 -nps 3 --disable_tta")
    assert prediction_command(10, "/i", "/o", "P", "2d", folds="0", continue_prediction=True).endswith(
        "-f 0 -npp 3 -nps 3 --continue_prediction")


def test_loading_a_dataset_state_stats_each_file_at_most_once(tmp_path: Path, monkeypatch) -> None:
    """Large datasets on network drives: folders are read with os.scandir (the type comes with the listing) and
    the label times are shared by the case rows and the outdated checks. Before: ~18 stat calls per case."""
    import os

    from nnworkbench.services.dataset_scanner import scan_datasets
    from nnworkbench.ui.dataset_state import load_state

    cases = 200
    raw, pre = tmp_path / "raw" / "Dataset001_Big", tmp_path / "pre" / "Dataset001_Big"
    (raw / "imagesTr").mkdir(parents=True), (raw / "labelsTr").mkdir()
    for index in range(cases):
        (raw / "imagesTr" / f"c_{index:04d}_0000.nii.gz").touch()
        (raw / "labelsTr" / f"c_{index:04d}.nii.gz").touch()
    (raw / "dataset.json").write_text(json.dumps({"channel_names": {"0": "x"}, "labels": {"background": 0, "a": 1},
                                                  "numTraining": cases, "file_ending": ".nii.gz"}), encoding="utf-8")
    (pre / "nnUNetPlans_3d_fullres").mkdir(parents=True)
    for index in range(cases):
        for ending in (".b2nd", "_seg.b2nd", ".pkl"):
            (pre / "nnUNetPlans_3d_fullres" / f"c_{index:04d}{ending}").touch()
    (pre / "nnUNetPlans.json").write_text(json.dumps({"plans_name": "nnUNetPlans", "configurations": {
        "3d_fullres": {"data_identifier": "nnUNetPlans_3d_fullres", "patch_size": [8], "spacing": [1]}}}),
        encoding="utf-8")
    record = scan_datasets(tmp_path / "raw", tmp_path / "pre", None)[0]
    stats = []
    real_stat = os.stat
    monkeypatch.setattr(os, "stat", lambda *args, **kwargs: stats.append(args[:1]) or real_stat(*args, **kwargs))
    state = load_state(record)
    assert len(state.raw.cases) == cases and state.plans[0].configurations[0].preprocessed_cases == cases
    assert state.raw.newest_label is not None and len(state.raw.label_times) == cases
    # one stat per label file for its time, plus a handful for folders and JSON files: not one per image or
    # preprocessed file (os.DirEntry.is_file is answered from the listing on local and most network file systems)
    assert len(stats) <= cases + 40, len(stats)
