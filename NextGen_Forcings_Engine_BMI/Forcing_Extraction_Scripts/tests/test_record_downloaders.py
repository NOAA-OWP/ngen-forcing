"""
Offline tests for the downloaders of hourly records: NWM retrospective.
"""

import datetime as dt
import os

import pytest

from Forcing_Extraction_Scripts import forecast_download_base as fdb
from Forcing_Extraction_Scripts import sources as src
from Forcing_Extraction_Scripts.forecast_download_base import Region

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


def test_login_page_is_not_netcdf():
    assert fdb.content_signature_problem("x.020.nc", b"<!DOCTYPE HTML PUBLIC").startswith("not NetCDF")
    assert fdb.content_signature_problem("x.LDASIN_DOMAIN1", b"\x89HDF\r\n\x1a\n") == ""
