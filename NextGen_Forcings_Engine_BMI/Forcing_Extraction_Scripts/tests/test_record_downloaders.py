"""
Offline tests for the downloaders of hourly records: NWM retrospective and NLDAS-2.
"""

import datetime as dt
import os

import pytest

from Forcing_Extraction_Scripts import forecast_download_base as fdb
from Forcing_Extraction_Scripts import probe_sources
from Forcing_Extraction_Scripts import sources as src
from Forcing_Extraction_Scripts.forecast_download_base import Region
from Forcing_Extraction_Scripts.sources import nldas

START = dt.datetime(2011, 3, 1, 1)


def make(cls, region, tmp_path, hours=2, **kw):
    """A downloader for the run starting at START, ``hours`` hours long."""
    return cls(out_dir=str(tmp_path), start_time=START + dt.timedelta(hours=1), lookback_hours=1, region=region,
               max_forecast_hour=hours - 1, max_download_attempts=1, download_attempt_interval=0, **kw)


def remote(downloader, root):
    return [(url, os.path.relpath(path, root)) for _, url, path in downloader.iter_remote_files()]


# ----------------------------------------------------------------------------- NWM

@pytest.mark.parametrize("region,url,name", [
    # region             url (under the bucket)                                 local name
    (Region.CONUS,       "CONUS/netcdf/FORCING/2011/201103010100.LDASIN_DOMAIN1", "201103010100.LDASIN_DOMAIN1"),
    (Region.ALASKA,      "Alaska/netcdf/FORCING/2011/2011030101.LDASIN_DOMAIN1",  "2011030101.LDASIN_DOMAIN1"),
    (Region.HAWAII,      "Hawaii/netcdf/FORCING/2011/2011030101.LDASIN_DOMAIN1",  "2011030101.LDASIN_DOMAIN1"),
    (Region.PUERTO_RICO, "PR/netcdf/FORCING/2011/2011030101.LDASIN_DOMAIN1",      "2011030101.LDASIN_DOMAIN1"),
])
def test_nwm_files_are_named_as_the_engine_reads_them(region, url, name, tmp_path):
    # find_nwm_neighbors: <dir>/YYYYMMDDHHMM (CONUS) or YYYYMMDDHH (other domains) + .LDASIN_DOMAIN1
    first, second = remote(make(src.NWMV3RetrospectiveDownloader, region, tmp_path), tmp_path)
    assert first == (f"https://noaa-nwm-retrospective-3-0-pds.s3.amazonaws.com/{url}", name)
    assert second[1] == name.replace("030101", "030102")


def test_hourly_records_span_the_run(tmp_path):
    downloader = make(src.NWMV3RetrospectiveDownloader, Region.HAWAII, tmp_path, hours=241)
    names = [name for _, name in remote(downloader, tmp_path)]
    assert (len(names), names[0], names[-1]) == (241, "2011030101.LDASIN_DOMAIN1", "2011031101.LDASIN_DOMAIN1")


# ----------------------------------------------------------------------------- NLDAS-2

def test_nldas2_urls(tmp_path):
    (url, name), _ = remote(make(src.NLDAS2Downloader, Region.CONUS, tmp_path), tmp_path)
    assert url == ("https://hydro1.gesdisc.eosdis.nasa.gov/data/NLDAS/NLDAS_FORA0125_H.2.0/2011/060/"
                   "NLDAS_FORA0125_H.A20110301.0100.020.nc")
    assert name == "NLDAS_FORA0125_H.A20110301.0100.020.nc"


def test_nldas2_sends_an_earthdata_token(tmp_path, monkeypatch):
    downloader = make(src.NLDAS2Downloader, Region.CONUS, tmp_path)
    assert "Authorization" not in downloader.request_headers()
    monkeypatch.setenv(nldas.TOKEN_VARIABLE, "abc")
    assert downloader.request_headers()["Authorization"] == "Bearer abc"


def test_nldas2_is_probed_only_with_an_earthdata_login(tmp_path, monkeypatch):
    monkeypatch.delenv(nldas.TOKEN_VARIABLE, raising=False)
    netrc = tmp_path / "netrc"
    monkeypatch.setenv("NETRC", str(netrc))
    netrc.write_text("machine example.com login a password b\n")
    reason = src.NLDAS2Downloader.probe_skip_reason()
    assert reason.startswith("GES DISC needs an Earthdata Login")
    assert probe_sources.probe_source((src.NLDAS2Downloader, Region.CONUS)).skipped == reason
    netrc.write_text(f"machine {nldas.LOGIN_HOST} login a password b\n")
    assert src.NLDAS2Downloader.probe_skip_reason() == ""
    netrc.unlink()
    monkeypatch.setenv(nldas.TOKEN_VARIABLE, "abc")
    assert src.NLDAS2Downloader.probe_skip_reason() == ""


def test_login_page_is_not_netcdf():
    assert fdb.content_signature_problem("x.020.nc", b"<!DOCTYPE HTML PUBLIC").startswith("not NetCDF")
    assert fdb.content_signature_problem("x.LDASIN_DOMAIN1", b"\x89HDF\r\n\x1a\n") == ""
