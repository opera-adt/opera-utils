from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from opera_utils.disp import reformat_stack
from opera_utils.disp._enums import QualityDataset
from opera_utils.disp._reformat import (
    QUALITY_DATASETS,
    _write_rebased_stack,
    combine_quality_masks,
)

# UserWarning: Consolidated metadata is currently not part in the Zarr format 3 specification.
# zarr/api/asynchronous.py:203: UserWarning: Consolidated metadata is currently not
# part in the Zarr format 3 specification.

pytestmark = pytest.mark.filterwarnings(
    "ignore:.*Consolidated metadata is currently not part in the Zarr format 3"
    " specification.*:UserWarning",
)


INPUT_DISP_S1_DIR = Path(__file__).parent / "data" / "subsets-new-orleans-small"
SKIP_TESTS = len(list(INPUT_DISP_S1_DIR.glob("*.nc"))) == 0


class TestReformatStack:
    @pytest.fixture(scope="class")
    def ds_stack_zarr(self, tmp_path_factory):
        input_files = list(INPUT_DISP_S1_DIR.glob("*.nc"))
        output_name = tmp_path_factory.mktemp("test") / "test.zarr"

        reformat_stack(input_files=input_files, output_name=output_name)

        # Inspect results
        ds = xr.open_zarr(output_name, consolidated=False)
        return ds

    @pytest.mark.skipif(
        SKIP_TESTS, reason=f"No DISP-S1 input files found in {INPUT_DISP_S1_DIR}"
    )
    def test_reformat_stack_zarr(self, ds_stack_zarr):
        for ds_name in QUALITY_DATASETS:
            assert ds_name in ds_stack_zarr.data_vars

        assert ds_stack_zarr.displacement.units == "meters"
        assert "displacement_variance" not in ds_stack_zarr

    @pytest.fixture(scope="class")
    def ds_stack_netcdf(self, tmp_path_factory):
        input_files = list(INPUT_DISP_S1_DIR.glob("*.nc"))
        output_name = tmp_path_factory.mktemp("test") / "test.nc"

        reformat_stack(input_files=input_files, output_name=output_name)

        # Inspect results
        ds = xr.open_dataset(output_name, engine="h5netcdf")
        return ds

    @pytest.mark.skipif(
        SKIP_TESTS, reason=f"No DISP-S1 input files found in {INPUT_DISP_S1_DIR}"
    )
    def test_reformat_stack_netcdf(self, ds_stack_netcdf):
        for ds_name in QUALITY_DATASETS:
            assert ds_name in ds_stack_netcdf.data_vars

        assert ds_stack_netcdf.displacement.units == "meters"
        assert "displacement_variance" not in ds_stack_netcdf

    @pytest.mark.skipif(
        SKIP_TESTS, reason=f"No DISP-S1 input files found in {INPUT_DISP_S1_DIR}"
    )
    def test_compare_netcdf_zarr(self, ds_stack_netcdf, ds_stack_zarr):
        for ds_name in ds_stack_zarr.data_vars:
            if ds_stack_zarr[ds_name].ndim == 0:
                assert ds_stack_netcdf[ds_name].values == ds_stack_zarr[ds_name].values
            elif ds_name in ("time", "reference_time"):
                assert (
                    np.sum(
                        ds_stack_netcdf[ds_name].values - ds_stack_zarr[ds_name].values
                    )
                    == 0
                )
            else:
                rtol = 1e-5 if "displacement" in ds_name else 1e-2
                np.testing.assert_allclose(
                    ds_stack_netcdf[ds_name], ds_stack_zarr[ds_name], rtol=rtol
                )


@pytest.mark.parametrize("out_format", ["h5netcdf", "zarr"])
def test_displacement_variance(tmp_path, out_format):
    """Compute one variance per output epoch across spatial chunk boundaries."""
    times = np.array(["2020-01-01", "2020-01-02", "2020-01-03"], dtype="datetime64[ns]")
    dims = ("time", "y", "x")
    values = np.arange(12, dtype=np.float32).reshape(3, 2, 2) / 3
    mask = np.array([[[1, 1], [0, 1]], [[0, 1], [0, 0]], [[0, 0], [0, 0]]])
    ds = xr.Dataset(
        {
            "displacement": (dims, values, {"units": "meters"}),
            "recommended_mask": (dims, mask),
        },
        coords={"time": times, "x": [0, 1], "y": [0, 1], "spatial_ref": 0},
    )
    output = tmp_path / "result"
    _write_rebased_stack(
        ds,
        output,
        out_chunks=(1, 1, 1),
        reference_datetimes=[times[0]] * len(times),
        out_format=out_format,
        quality_datasets=[QualityDataset.RECOMMENDED_MASK],
        quality_thresholds=[0.5],
        process_chunk_size=(1, 1),
        shard_factors=(1, 1, 1),
        save_variance=True,
    )
    kwargs = {"consolidated": False} if out_format == "zarr" else {}
    with xr.open_dataset(output, engine=out_format, **kwargs) as result:
        variance = result.displacement_variance
        assert variance.dims == ("time",)
        assert variance.attrs["units"] == "m2"
        first = result.displacement.isel(time=0).values.astype(np.float64)
        assert np.isnan(first[1, 0])
        expected = np.nanvar(first)
        np.testing.assert_allclose(variance.values, [expected, 0.0, np.nan])


def test_combine_quality_masks_logical_or():
    """Test combine_quality_masks with default logical_or reduction."""
    # Create test quality datasets
    quality1 = xr.DataArray(
        [[0.3, 0.7], [0.2, 0.8]], dims=["y", "x"], coords={"y": [0, 1], "x": [0, 1]}
    )
    quality2 = xr.DataArray(
        [[0.6, 0.4], [0.9, 0.1]], dims=["y", "x"], coords={"y": [0, 1], "x": [0, 1]}
    )

    quality_datasets = [quality1, quality2]
    thresholds = [0.5, 0.5]

    result = combine_quality_masks(quality_datasets, thresholds)

    # Expected: True where any dataset > threshold
    # quality1 > 0.5: [[False, True], [False, True]]
    # quality2 > 0.5: [[True, False], [True, False]]
    # logical_or:     [[True, True], [True, True]]
    expected = xr.DataArray(
        [[True, True], [True, True]], dims=["y", "x"], coords={"y": [0, 1], "x": [0, 1]}
    )

    xr.testing.assert_equal(result, expected)


def test_combine_quality_masks_logical_and():
    """Test combine_quality_masks with logical_and reduction."""
    import numpy as np

    # Create test quality datasets
    quality1 = xr.DataArray(
        [[0.3, 0.7], [0.6, 0.8]], dims=["y", "x"], coords={"y": [0, 1], "x": [0, 1]}
    )
    quality2 = xr.DataArray(
        [[0.6, 0.4], [0.7, 0.9]], dims=["y", "x"], coords={"y": [0, 1], "x": [0, 1]}
    )

    quality_datasets = [quality1, quality2]
    thresholds = [0.5, 0.5]

    result = combine_quality_masks(
        quality_datasets, thresholds, reduction_func=np.logical_and
    )

    # Expected: True where all datasets > threshold
    # quality1 > 0.5: [[False, True], [True, True]]
    # quality2 > 0.5: [[True, False], [True, True]]
    # logical_and:    [[False, False], [True, True]]
    expected = xr.DataArray(
        [[False, False], [True, True]],
        dims=["y", "x"],
        coords={"y": [0, 1], "x": [0, 1]},
    )

    xr.testing.assert_equal(result, expected)


def test_combine_quality_masks_different_thresholds():
    """Test combine_quality_masks with different thresholds for each dataset."""
    # Create test quality datasets
    quality1 = xr.DataArray(
        [[0.2, 0.4], [0.6, 0.8]], dims=["y", "x"], coords={"y": [0, 1], "x": [0, 1]}
    )
    quality2 = xr.DataArray(
        [[0.5, 0.7], [0.3, 0.9]], dims=["y", "x"], coords={"y": [0, 1], "x": [0, 1]}
    )

    quality_datasets = [quality1, quality2]
    thresholds = [0.3, 0.6]  # Different thresholds

    result = combine_quality_masks(quality_datasets, thresholds)

    # Expected: True where any dataset > its threshold
    # quality1 > 0.3: [[False, True], [True, True]]
    # quality2 > 0.6: [[False, True], [False, True]]
    # logical_or:     [[False, True], [True, True]]
    expected = xr.DataArray(
        [[False, True], [True, True]],
        dims=["y", "x"],
        coords={"y": [0, 1], "x": [0, 1]},
    )

    xr.testing.assert_equal(result, expected)


def test_combine_quality_masks_single_dataset():
    """Test combine_quality_masks with a single quality dataset."""
    quality1 = xr.DataArray(
        [[0.3, 0.7], [0.2, 0.8]], dims=["y", "x"], coords={"y": [0, 1], "x": [0, 1]}
    )

    quality_datasets = [quality1]
    thresholds = [0.5]

    result = combine_quality_masks(quality_datasets, thresholds)

    # Expected: True where dataset > threshold
    expected = xr.DataArray(
        [[False, True], [False, True]],
        dims=["y", "x"],
        coords={"y": [0, 1], "x": [0, 1]},
    )

    xr.testing.assert_equal(result, expected)


def test_combine_quality_masks_three_datasets():
    """Test combine_quality_masks with three quality datasets."""
    quality1 = xr.DataArray(
        [[0.3, 0.7]], dims=["y", "x"], coords={"y": [0], "x": [0, 1]}
    )
    quality2 = xr.DataArray(
        [[0.4, 0.2]], dims=["y", "x"], coords={"y": [0], "x": [0, 1]}
    )
    quality3 = xr.DataArray(
        [[0.8, 0.1]], dims=["y", "x"], coords={"y": [0], "x": [0, 1]}
    )

    quality_datasets = [quality1, quality2, quality3]
    thresholds = [0.5, 0.5, 0.5]

    result = combine_quality_masks(quality_datasets, thresholds)

    # Expected: True where any dataset > threshold
    # quality1 > 0.5: [[False, True]]
    # quality2 > 0.5: [[False, False]]
    # quality3 > 0.5: [[True, False]]
    # logical_or:     [[True, True]]
    expected = xr.DataArray(
        [[True, True]], dims=["y", "x"], coords={"y": [0], "x": [0, 1]}
    )

    xr.testing.assert_equal(result, expected)


def test_combine_quality_masks_mismatched_lengths():
    """Test that combine_quality_masks raises error for mismatched lengths."""
    quality1 = xr.DataArray(
        [[0.3, 0.7]], dims=["y", "x"], coords={"y": [0], "x": [0, 1]}
    )
    quality2 = xr.DataArray(
        [[0.4, 0.2]], dims=["y", "x"], coords={"y": [0], "x": [0, 1]}
    )

    quality_datasets = [quality1, quality2]
    thresholds = [0.5]  # Wrong length

    with pytest.raises(ValueError, match="argument 2 is shorter than argument 1"):
        combine_quality_masks(quality_datasets, thresholds)


class TestGetNetcdfEncoding:
    """Tests for _get_netcdf_encoding."""

    def test_no_dict_aliasing(self):
        """Each variable must get its own encoding dict."""
        from opera_utils.disp._utils import _get_netcdf_encoding

        ds = xr.Dataset(
            {
                "var3d": (["time", "y", "x"], np.zeros((5, 100, 100))),
                "var2d": (["y", "x"], np.zeros((100, 100))),
            }
        )
        chunks = (5, 50, 50)
        encoding = _get_netcdf_encoding(ds, chunks)

        # Mutating one should not affect the other
        encoding["var3d"]["chunksizes"] = (1, 1, 1)
        assert encoding["var2d"]["chunksizes"] != (1, 1, 1)

    def test_2d_vs_3d_chunksizes(self):
        """2D vars get 2-tuple chunks, 3D vars get 3-tuple chunks."""
        from opera_utils.disp._utils import _get_netcdf_encoding

        ds = xr.Dataset(
            {
                "var3d": (["time", "y", "x"], np.zeros((5, 100, 100))),
                "var2d": (["y", "x"], np.zeros((100, 100))),
            }
        )
        chunks = (5, 50, 50)
        encoding = _get_netcdf_encoding(ds, chunks)

        assert len(encoding["var3d"]["chunksizes"]) == 3
        assert len(encoding["var2d"]["chunksizes"]) == 2

    def test_chunksizes_capped_to_shape(self):
        """Chunksizes must not exceed dimension sizes."""
        from opera_utils.disp._utils import _get_netcdf_encoding

        ds = xr.Dataset(
            {
                "small_3d": (["time", "y", "x"], np.zeros((2, 10, 15))),
                "small_2d": (["y", "x"], np.zeros((10, 15))),
            }
        )
        # Request chunks larger than the data
        chunks = (100, 100, 100)
        encoding = _get_netcdf_encoding(ds, chunks)

        # Chunksizes should be capped to actual shape
        assert encoding["small_3d"]["chunksizes"] == (2, 10, 15)
        assert encoding["small_2d"]["chunksizes"] == (10, 15)
