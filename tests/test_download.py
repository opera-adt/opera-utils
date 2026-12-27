from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock

import asf_search as asf
import pytest

from opera_utils import download
from opera_utils.download import L2Product, filter_results_by_date_and_version


# XXX remove this ones release for https://github.com/kevin1024/vcrpy/issues/888 is out
@pytest.fixture(autouse=True)
def patch_VCRHTTPResponse_version_string():
    from vcr.stubs import VCRHTTPResponse

    if not hasattr(VCRHTTPResponse, "version_string"):
        VCRHTTPResponse.version_string = None


@pytest.mark.parametrize(
    "download_func",
    [
        download.download_cslc_static_layers,
        download.download_rtc_static_layers,
        download.download_cslcs,
        download.download_rtcs,
    ],
)
def test_missing_burst_stops_download(download_func, monkeypatch, tmp_path):
    # Two products for one burst must not mask an absent second burst.
    result = SimpleNamespace(
        properties={
            "operaBurstID": "T147-314895-IW1",
            "fileName": "layer.h5",
            "url": "https://example.org/layer.h5",
            "additionalUrls": ["https://example.org/layer_local_incidence_angle.tif"],
            "startTime": "2024-06-01",
            "processingDate": "2024-06-02",
            "pgeVersion": "1.0",
        }
    )
    monkeypatch.setattr(asf, "search", Mock(return_value=[result, result]))
    monkeypatch.setattr(asf, "download_urls", Mock())
    session = Mock()
    monkeypatch.setattr(download, "_get_auth_session", session)
    output_dir = tmp_path / "output"

    with pytest.raises(ValueError, match="t147_314896_iw3"):
        download_func(["t147_314895_iw1", "T147-314896-IW3"], output_dir=output_dir)

    session.assert_not_called()
    assert not output_dir.exists()


def test_download_normalizes_burst_ids(monkeypatch, tmp_path):
    result = SimpleNamespace(
        properties={
            "operaBurstID": "T147-314895-IW1",
            "fileName": "layer.h5",
            "url": "https://example.org/layer.h5",
        }
    )
    monkeypatch.setattr(asf, "search", Mock(return_value=[result]))
    monkeypatch.setattr(download, "_get_auth_session", Mock())
    transfer = Mock()
    monkeypatch.setattr(asf, "download_urls", transfer)

    paths = download.download_cslc_static_layers(
        ["T147-314895-IW1", "t147_314895_iw1"], output_dir=tmp_path
    )

    assert paths == [tmp_path / "layer.h5"]
    transfer.assert_called_once()


@pytest.mark.filterwarnings(
    "ignore:Parsing dates involving a day of month without a year"
    " specified.*:DeprecationWarning"
)
@pytest.mark.vcr
def test_download_filter():
    burst_ids = ["t087_185683_iw2", "t087_185682_iw2"]
    start, end = datetime(2022, 10, 1), datetime(2023, 3, 29)
    product = L2Product.CSLC
    results = asf.search(
        operaBurstID=list(burst_ids),
        processingLevel=product.value,
        start=start,
        end=end,
    )
    assert len(results) == 60
    assert len(filter_results_by_date_and_version(results)) == 30
