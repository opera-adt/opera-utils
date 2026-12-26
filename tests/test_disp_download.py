"""Tests for HTTPS downloads of DISP-S1 subsets."""

import tempfile
from unittest.mock import Mock

import h5py
import numpy as np
import pytest
import requests
import xarray as xr

from opera_utils.disp._download import process_file


@pytest.fixture
def download_temp_dir(tmp_path, monkeypatch):
    """Isolate the temporary download from the requested output directory."""
    directory = tmp_path / "downloads"
    directory.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(directory))
    return directory


def test_https_subset(tmp_path, download_temp_dir):
    """The downloaded file can be reopened to read all groups on Windows."""
    source = tmp_path / "source.nc"
    data = np.arange(12, dtype=np.float32).reshape(3, 4)
    xr.Dataset({"displacement": (("y", "x"), data)}).to_netcdf(
        source, engine="h5netcdf"
    )
    xr.Dataset({"ionosphere": (("y", "x"), data + 1)}).to_netcdf(
        source, engine="h5netcdf", mode="a", group="corrections"
    )
    with h5py.File(source, "a") as hf:
        hf.create_group("metadata")
        hf.create_group("identification")

    session = Mock(spec=requests.Session)
    session.get.return_value.content = source.read_bytes()
    result = process_file(
        "https://example.com/product.nc", slice(1, 3), slice(0, 2), tmp_path, session
    )

    assert result == tmp_path / "product.nc"
    with h5py.File(result) as hf:
        np.testing.assert_array_equal(hf["displacement"][:], data[1:3, :2])
        np.testing.assert_array_equal(
            hf["corrections/ionosphere"][:], data[1:3, :2] + 1
        )
        assert "metadata" in hf
        assert "identification" in hf
    assert not list(download_temp_dir.iterdir())


def test_https_cleanup_on_subset_error(tmp_path, download_temp_dir):
    """Preserve the extraction error and remove the temporary download."""
    source = tmp_path / "source.nc"
    xr.Dataset({"value": ("time", [1])}).to_netcdf(source, engine="h5netcdf")
    session = Mock(spec=requests.Session)
    session.get.return_value.content = source.read_bytes()

    with pytest.raises(ValueError, match="Dimensions"):
        process_file("https://example.com/product.nc", None, None, tmp_path, session)
    assert not list(download_temp_dir.iterdir())
