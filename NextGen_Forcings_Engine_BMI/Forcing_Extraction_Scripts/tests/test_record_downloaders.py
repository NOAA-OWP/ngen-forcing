"""
Offline tests for the downloaders of hourly records and reanalyses: NWM retrospective, NLDAS-2, AORC
and ERA5. Conversion tests need xarray, zarr and netCDF4, and are skipped without them.
"""

import datetime as dt
import os
from urllib.parse import urlparse

import pytest

from conftest import FakeResponse, FakeServer
from Forcing_Extraction_Scripts import check_server_behavior, probe_sources
from Forcing_Extraction_Scripts import forecast_download_base as fdb
from Forcing_Extraction_Scripts import sources as src
from Forcing_Extraction_Scripts.forecast_download_base import Region
from Forcing_Extraction_Scripts.sources import aorc, era5, nldas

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

NLDAS2 = (src.NLDAS2Downloader, Region.CONUS)
GESDISC = "hydro1.gesdisc.eosdis.nasa.gov"


def test_nldas2_urls(tmp_path):
    (url, name), _ = remote(make(src.NLDAS2Downloader, Region.CONUS, tmp_path), tmp_path)
    assert url == ("https://hydro1.gesdisc.eosdis.nasa.gov/data/NLDAS/NLDAS_FORA0125_H.2.0/2011/060/"
                   "NLDAS_FORA0125_H.A20110301.0100.020.nc")
    assert name == "NLDAS_FORA0125_H.A20110301.0100.020.nc"


def test_nldas2_sends_an_earthdata_token(tmp_path, monkeypatch):
    monkeypatch.delenv(nldas.TOKEN_VARIABLE, raising=False)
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


@pytest.fixture
def gesdisc(monkeypatch):
    """
    GES DISC as a probe's session sees it: HEAD answers anyone, GET only a request with the token.
    Returns the (method, host, Authorization header) of the requests made, to any host.
    """
    upstream, requested = FakeServer(), []

    def request(_, method, url, headers=None, timeout=None, **kwargs):
        host, authorization = urlparse(url).netloc, (headers or {}).get("Authorization")
        requested.append((method.upper(), host, authorization))
        if host == GESDISC:
            upstream.add(url, b"\x89HDF\r\n\x1a\n" + bytes(200))
        if method.upper() == "HEAD":
            return upstream.head(url, timeout=timeout)
        if host == GESDISC and authorization != "Bearer abc":
            return FakeResponse(url, 401, b"HTTP Basic: Access denied.")
        return upstream.get(url, timeout=timeout, headers=headers)

    monkeypatch.setattr(probe_sources.requests.Session, "request", request)
    monkeypatch.setenv(nldas.TOKEN_VARIABLE, "abc")
    return requested


def test_probe_sends_the_earthdata_token(gesdisc):
    result = probe_sources.probe_source(NLDAS2)
    assert result.ok, probe_sources.format_report([result])
    assert set(gesdisc) == {("HEAD", GESDISC, "Bearer abc"), ("GET", GESDISC, "Bearer abc")}


def test_probe_reports_a_refused_get(gesdisc, monkeypatch):
    monkeypatch.setenv(nldas.TOKEN_VARIABLE, "expired")
    result = probe_sources.probe_source(NLDAS2)
    assert {(p.ok, p.status, p.detail) for p in result.probes} == {(False, 401, "ranged GET returned 401")}


def test_server_check_sends_the_earthdata_token_to_its_host_only(gesdisc):
    with probe_sources.PoliteSession() as session:  # one session for every source, as in main()
        report = check_server_behavior.check_source(NLDAS2, session, 1 << 20, 1)
        check_server_behavior.check_source((src.HRRRDownloader, Region.CONUS), session, 1 << 20, 1)
    assert [c for f in report.files for c in f.failed] == []
    assert {(host, authorization) for _, host, authorization in gesdisc} == {
        (GESDISC, "Bearer abc"), ("noaa-hrrr-bdp-pds.s3.amazonaws.com", None)}


def test_chosen_cycle_does_not_show_the_token(monkeypatch):
    monkeypatch.setenv(nldas.TOKEN_VARIABLE, "abc")
    chosen = probe_sources.source_cycle(NLDAS2)
    assert chosen.headers["Authorization"] == "Bearer abc" and "Bearer" not in repr(chosen)


def test_login_page_is_not_netcdf():
    assert fdb.content_signature_problem("x.020.nc", b"<!DOCTYPE HTML PUBLIC").startswith("not NetCDF")
    assert fdb.content_signature_problem("x.LDASIN_DOMAIN1", b"\x89HDF\r\n\x1a\n") == ""


# ----------------------------------------------------------------------------- AORC

def test_aorc_files_are_named_as_the_engine_reads_them(tmp_path):
    # find_aorc_neighbors: AORC-OWP_YYYYMMDDHH, with a 'z' before 2020; NETCDF4 input is .nc4
    (url, name), _ = remote(make(src.AORCDownloader, Region.CONUS, tmp_path), tmp_path)
    assert (url, name) == ("https://noaa-nws-aorc-v1-1-1km.s3.amazonaws.com/2011.zarr#2011-03-01T01",
                           "AORC-OWP_2011030101z.nc4")
    later = src.AORCDownloader(out_dir=str(tmp_path), start_time=dt.datetime(2021, 1, 1, 1), lookback_hours=1,
                               region=Region.CONUS, max_forecast_hour=0)
    assert remote(later, tmp_path)[0][1] == "AORC-OWP_2021010100.nc4"


def test_aorc_without_its_libraries_says_what_is_missing(tmp_path, monkeypatch):
    def missing():
        raise fdb.DownloadError("AORC needs xarray, zarr, s3fs and netCDF4 (No module named 'xarray')")
    monkeypatch.setattr(aorc, "_modules", missing)
    with pytest.raises(fdb.DownloadError, match="AORC needs xarray"):
        make(src.AORCDownloader, Region.CONUS, tmp_path).run()


def test_aorc_conversion(tmp_path):
    xr = pytest.importorskip("xarray")
    np = pytest.importorskip("numpy")
    netCDF4 = pytest.importorskip("netCDF4")
    pytest.importorskip("zarr")
    pytest.importorskip("s3fs")
    times = [dt.datetime(2011, 1, 1) + dt.timedelta(hours=h) for h in range(1416, 1416 + 288)]  # Mar 1 - Mar 12
    lat, lon = np.arange(30.0, 30.5, 0.1), np.arange(-100.0, -99.3, 0.1)
    rng = np.random.default_rng(0)
    data = {v: (("time", "latitude", "longitude"), rng.integers(-300, 300, (len(times), len(lat), len(lon)), dtype="i2"))
            for v in aorc.VARIABLES}
    ds = xr.Dataset(data, coords={"time": times, "latitude": lat, "longitude": lon})
    for v in aorc.VARIABLES:
        ds[v].attrs.update(scale_factor=0.1, units="x")
        ds[v].encoding.update(chunks=(144, 2, 4), _FillValue=-32767)
    store = str(tmp_path / "2011.zarr")
    ds.to_zarr(store, consolidated=True)

    downloader = make(src.AORCDownloader, Region.CONUS, tmp_path / "out", hours=3, bbox=(-99.85, 30.05, -99.45, 30.35))
    downloader._stores[2011] = xr.open_zarr(store, consolidated=True, mask_and_scale=False)
    assert downloader.run()
    written = sorted(os.listdir(tmp_path / "out"))
    assert written == ["AORC-OWP_2011030101z.nc4", "AORC-OWP_2011030102z.nc4", "AORC-OWP_2011030103z.nc4"]
    decoded = xr.open_zarr(store, consolidated=True)
    with netCDF4.Dataset(tmp_path / "out" / written[1]) as nc:  # read as the engine reads it
        ref = decoded.sel(time=dt.datetime(2011, 3, 1, 2), latitude=slice(30.05, 30.35), longitude=slice(-99.85, -99.45))
        for v in aorc.VARIABLES:
            assert np.allclose(nc[v][0, :, :], ref[v].values)
        assert np.allclose(nc["latitude"][:], ref.latitude.values)
        assert netCDF4.num2date(nc["time"][0], nc["time"].units) == dt.datetime(2011, 3, 1, 2)


# ----------------------------------------------------------------------------- ERA5

def test_era5_is_one_file_for_the_run(tmp_path):
    ((url, name),) = remote(make(src.ERA5Downloader, Region.CONUS, tmp_path, hours=241), tmp_path)
    assert (url, name) == ("cds://reanalysis-era5-single-levels#2011-03-01T01/2011-03-11T01",
                           "ERA5_2011030101_2011031101.nc")


def test_era5_requests_a_month_at_a_time(tmp_path):
    downloader = make(src.ERA5Downloader, Region.ALASKA, tmp_path)
    requests = downloader._requests(dt.datetime(2011, 2, 27, 5), dt.datetime(2011, 3, 2, 4))
    assert [(r["year"], r["month"], r["day"]) for r in requests] == [
        (["2011"], ["02"], ["27", "28"]), (["2011"], ["03"], ["01", "02"])]
    assert requests[0]["area"] == [72.0, -180.0, 50.0, -129.0]
    assert sorted(requests[0]["variable"]) == sorted(era5.VARIABLES)


def _cds_file(path, xr, np, start, hours, names):
    times = [start + dt.timedelta(hours=h) for h in range(hours)]
    lat, lon = np.array([40.0, 39.75]), np.array([-105.0, -104.75])
    data = {n: (("valid_time", "latitude", "longitude"), np.full((hours, 2, 2), i, "f4")) for i, n in enumerate(names)}
    xr.Dataset(data, coords={"valid_time": times, "latitude": lat, "longitude": lon,
                             "number": 0, "expver": ("valid_time", ["0001"] * hours)}).to_netcdf(path)


def test_era5_combine_gives_the_engine_names(tmp_path):
    xr = pytest.importorskip("xarray")
    np = pytest.importorskip("numpy")
    netCDF4 = pytest.importorskip("netCDF4")
    instant = ["t2m", "d2m", "u10", "v10", "sp"]
    means = ["avg_tprate", "avg_sdswrf", "avg_sdlwrf"]
    paths = []
    for month, start, hours in ((2, dt.datetime(2011, 2, 28), 24), (3, dt.datetime(2011, 3, 1), 24)):
        for kind, names in (("instant", instant), ("accum", means)):
            paths.append(str(tmp_path / f"{month}_{kind}.nc"))
            _cds_file(paths[-1], xr, np, start, hours, names)
    out = tmp_path / "ERA5.nc"
    era5.combine(paths, dt.datetime(2011, 2, 28, 22), dt.datetime(2011, 3, 1, 2), str(out))
    with netCDF4.Dataset(out) as nc:  # regrid_era5 reads 'time' with its units, and the names of 23
        times = netCDF4.num2date(nc["time"][:], nc["time"].units, only_use_cftime_datetimes=False)
        assert [t.strftime("%d %H") for t in times] == ["28 22", "28 23", "01 00", "01 01", "01 02"]
        assert set(era5.VARIABLES.values()) <= set(nc.variables)


def test_era5_combine_rejects_missing_fields(tmp_path):
    xr = pytest.importorskip("xarray")
    np = pytest.importorskip("numpy")
    _cds_file(tmp_path / "a.nc", xr, np, dt.datetime(2011, 3, 1), 3, ["t2m", "d2m"])
    with pytest.raises(fdb.DownloadError, match="The CDS files lack u10, v10, mtpr"):
        era5.combine([str(tmp_path / "a.nc")], dt.datetime(2011, 3, 1), dt.datetime(2011, 3, 1, 2), str(tmp_path / "o.nc"))
