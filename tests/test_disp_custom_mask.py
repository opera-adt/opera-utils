from pathlib import Path
from shutil import copyfile

import h5py
import numpy as np
import pytest
import rasterio as rio

from opera_utils.disp import DispProduct
from opera_utils.disp.rebase_reference import rebase


@pytest.fixture
def product(tmp_path, monkeypatch):
    # Avoid fetching the frame database for a synthetic product.
    monkeypatch.setattr(DispProduct, "epsg", 32610)
    path = tmp_path / (
        "OPERA_L3_DISP-S1_IW_F11116_VV_20160705T140755Z_"
        "20160729T140756Z_v1.0_20250318T222753Z.nc"
    )
    with h5py.File(path, "w") as hf:
        hf["x"] = [499815, 499845, 499875]
        hf["y"] = [4114485]
        hf["displacement"] = np.array([[1, 2, 3]], dtype="float32")
        hf["displacement"].attrs["units"] = "meters"
        hf["recommended_mask"] = [[1, 1, 0]]
        hf["timeseries_inversion_residuals"] = [[0.1, 0.5, 0.2]]
    return path


def _run(path, *others, **kwargs):
    rebase(
        path.parent,
        [str(p) for p in (path, *others)],
        apply_solid_earth_corrections=False,
        apply_ionospheric_corrections=False,
        make_overviews=False,
        **kwargs,
    )
    with rio.open(path.parent / "displacement_20160705_20160729.tif") as src:
        return src.read(1)


def test_mask_from_residuals(product):
    second = product.with_name(product.name.replace("20160729", "20160810"))
    copyfile(product, second)
    with h5py.File(second, "r+") as hf:
        hf["timeseries_inversion_residuals"][...] = [[0.5, 0.1, 0.1]]

    def residual_mask(path: Path):
        with h5py.File(path, "r") as hf:
            return hf["timeseries_inversion_residuals"][()] < 0.3

    first = _run(second, product, mask_dataset=residual_mask)
    np.testing.assert_equal(first, [[1, np.nan, 3]])
    with rio.open(product.parent / "displacement_20160705_20160810.tif") as src:
        np.testing.assert_equal(src.read(1), [[np.nan, 2, 3]])


def test_masked_pixels_are_excluded(product):
    mask = np.ma.array([[True, False, True]], mask=[[False, False, True]])
    result = _run(product, mask_dataset=lambda _: mask)
    np.testing.assert_equal(result, [[1, np.nan, np.nan]])


def test_recommended_mask(product):
    np.testing.assert_equal(_run(product), [[1, 2, np.nan]])


def test_no_mask(product):
    np.testing.assert_equal(_run(product, mask_dataset=None), [[1, 2, 3]])


@pytest.mark.parametrize("mask", [np.ones((1, 3)), np.ones(3, dtype=bool)])
def test_invalid_custom_mask(product, mask):
    with pytest.raises(ValueError, match=r"boolean.*shape"):
        _run(product, mask_dataset=lambda _: mask)
