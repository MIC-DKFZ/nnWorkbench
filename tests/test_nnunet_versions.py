"""The parts that use nnU-Net's Python API, against the installed nnU-Net (its API changed in 2.9)."""

import warnings
from pathlib import Path

import numpy as np
import pytest
from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDatasetBlosc2
from nnunetv2.utilities.label_handling.label_handling import LabelManager

from nnworkbench.nnunet_trainers.nnUNetTrainer_betterIgnoreSampling import (
    nnUNetDataLoaderBetterIgnoreSampling,
)
from nnworkbench.services.napari_inspector import _read_preprocessed_case

SHAPE = (40, 40, 40)
PATCH = (16, 16, 16)
ANNOTATED = (-1, 0, 1)  # nnU-Net's key for all voxels that are not ignore


@pytest.fixture
def session(tmp_path: Path) -> Path:
    """A preprocessed case as nnU-Net saves it: class 1 at one voxel, two annotated voxels, the rest ignore."""
    locations = {1: np.array([[0, 20, 20, 20]]), ANNOTATED: np.array([[0, 20, 20, 20], [0, 5, 30, 20]])}
    data = np.zeros((1, *SHAPE), np.float32); segmentation = np.full((1, *SHAPE), 2, np.int16)
    segmentation[0, 20, 20, 20] = 1; segmentation[0, 5, 30, 20] = 0
    nnUNetDatasetBlosc2.save_case(data, segmentation, {"class_locations": locations}, str(tmp_path / "case"))
    return tmp_path


def _loader(folder: Path, foreground: float) -> nnUNetDataLoaderBetterIgnoreSampling:
    return nnUNetDataLoaderBetterIgnoreSampling(
        nnUNetDatasetBlosc2(str(folder)), 2, PATCH, PATCH, LabelManager({"background": 0, "cell": 1, "ignore": 2}, None),
        oversample_foreground_percent=foreground)


def test_foreground_patches_are_centred_on_the_class(session: Path) -> None:
    batch = _loader(session, 1.0).generate_train_batch()
    assert (np.asarray(batch["target"])[:, 0, 8, 8, 8] == 1).all()


def test_regular_patches_find_the_annotated_voxels(session: Path) -> None:
    loader = _loader(session, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # "No annotated pixels in image!"
        loader.generate_train_batch()


def test_get_bbox_accepts_the_arguments_of_older_versions(session: Path) -> None:
    bbox = _loader(session, 1.0).get_bbox(SHAPE, True, {1: np.array([[0, 20, 20, 20]])})
    assert bbox == ([12, 12, 12], [28, 28, 28])


def test_preprocessed_case_opens_in_napari(session: Path) -> None:
    layers = _read_preprocessed_case(session, "case").layers
    assert [(layer.kind, layer.data.shape) for layer in layers] == [("image", SHAPE), ("labels", SHAPE)]
