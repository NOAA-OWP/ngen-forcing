"""
ERA5 reanalysis downloader, through the Copernicus Climate Data Store (CDS) API.

Needs the ``cdsapi`` package with a CDS API key (``~/.cdsapirc``), and xarray and netCDF4 to combine the
CDS files into the one the engine reads; the minimal extraction environment has none of them.
"""

from __future__ import annotations

import glob
import logging
import os
import shutil
import tempfile
import typing
import uuid
import zipfile
from dataclasses import dataclass
from datetime import datetime, timedelta

from Forcing_Extraction_Scripts.forecast_download_base import (
    DataSource,
    DownloadError,
    Region,
    RunWindowDownloader,
    utc_now,
)

__all__ = ["ERA5Downloader"]

LOG = logging.getLogger(__name__)

DATASET = "reanalysis-era5-single-levels"

#: CDS request name -> the name the engine reads (netcdf_var_names of InputForcings 23).
VARIABLES = {
    "2m_temperature": "t2m",
    "2m_dewpoint_temperature": "d2m",
    "10m_u_component_of_wind": "u10",
    "10m_v_component_of_wind": "v10",
    "mean_total_precipitation_rate": "mtpr",
    "mean_surface_downward_short_wave_radiation_flux": "msdwswrf",
    "mean_surface_downward_long_wave_radiation_flux": "msdwlwrf",
    "surface_pressure": "sp",
}

#: Names in CDS NetCDF files (since the 2024 CDS) -> the names the engine reads.
RENAMES = {"valid_time": "time", "avg_tprate": "mtpr", "avg_sdswrf": "msdwswrf", "avg_sdlwrf": "msdwlwrf"}


@dataclass(frozen=True)
class ERA5Area:
    """A domain's area in a CDS request: north, west, south, east (degrees)."""

    north: float
    west: float
    south: float
    east: float

    def request(self) -> list[float]:
        return [self.north, self.west, self.south, self.east]


class ERA5Downloader(RunWindowDownloader):
    """
    Downloader for the ERA5 fields the engine reads for InputForcings ERA5 (23), for the hours of a run.

    The engine reads one NetCDF file, the first in its directory (find_era5_neighbors), so the hours
    from the run's first hour to ``max_forecast_hour`` hours later (``default_hours`` without it) are
    requested, a calendar month per request, and combined into ``ERA5_<first>_<last>.nc``, with the
    variable and time names the engine reads. Nothing else should be in the directory.
    """

    SOURCE = DataSource.ERA5
    probe_skip = "requested through the CDS API, which needs an account"
    REGIONS = {
        Region.CONUS: ERA5Area(55.0, -130.0, 20.0, -60.0),
        Region.ALASKA: ERA5Area(72.0, -180.0, 50.0, -129.0),
        Region.HAWAII: ERA5Area(23.0, -161.0, 18.0, -154.0),
        Region.PUERTO_RICO: ERA5Area(19.0, -68.0, 17.0, -64.0),
        Region.GUAM: ERA5Area(14.0, 144.0, 13.0, 146.0),
    }

    @property
    def base_url(self) -> str:
        return f"cds://{DATASET}"

    def get_download_targets(self, d_start: datetime) -> list[typing.Any]:
        return [self.run_last_hour()]  # one file for the whole run

    def build_file_url_and_name(self, d_start: datetime, target: typing.Any, ens_number: str) -> tuple[str, str]:
        last = d_start + timedelta(hours=target)
        return f"{self.base_url}#{d_start:%Y-%m-%dT%H}/{last:%Y-%m-%dT%H}", f"ERA5_{d_start:%Y%m%d%H}_{last:%Y%m%d%H}.nc"

    @staticmethod
    def _span(url: str) -> tuple[datetime, datetime]:
        first, last = url.rsplit("#", 1)[1].split("/")
        return datetime.strptime(first, "%Y-%m-%dT%H"), datetime.strptime(last, "%Y-%m-%dT%H")

    def _needs_download(self, out_path: str, url: str) -> bool:
        others = [n for n in os.listdir(os.path.dirname(out_path) or ".")
                  if n != os.path.basename(out_path)] if os.path.isdir(os.path.dirname(out_path) or ".") else []
        if others:
            LOG.warning("%s holds other files (%s); the engine reads only the first file it lists.",
                        os.path.dirname(out_path), ", ".join(sorted(others)[:3]))
        return not os.path.isfile(out_path)

    def _head(self, url: str) -> typing.Mapping[str, str] | None:
        # The CDS has no cheap availability check; ERA5 is final about three months after the hour.
        _, last = self._span(url)
        return {} if last < utc_now() - timedelta(days=5) else None

    def _requests(self, first: datetime, last: datetime) -> list[dict[str, typing.Any]]:
        """CDS requests for the days from ``first`` to ``last``, one per calendar month."""
        days: dict[tuple[int, int], list[int]] = {}
        day = first.replace(hour=0)
        while day <= last:
            days.setdefault((day.year, day.month), []).append(day.day)
            day += timedelta(days=1)
        return [{
            "product_type": ["reanalysis"],
            "variable": list(VARIABLES),
            "year": [f"{year}"],
            "month": [f"{month:02d}"],
            "day": [f"{d:02d}" for d in month_days],
            "time": [f"{h:02d}:00" for h in range(24)],
            "area": self.domain.request(),
            "data_format": "netcdf",
            "download_format": "zip",
        } for (year, month), month_days in sorted(days.items())]

    def _download_file(self, url: str, out_path: str) -> bool:
        try:
            import cdsapi
        except ImportError:
            raise DownloadError("ERA5 needs the cdsapi package and a CDS API key (~/.cdsapirc).") from None
        first, last = self._span(url)
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        work = tempfile.mkdtemp(prefix=".era5.", dir=os.path.dirname(out_path) or ".")
        try:
            client = cdsapi.Client()
            for i, request in enumerate(self._requests(first, last)):
                target = os.path.join(work, f"request{i}.zip")
                LOG.info("Requesting ERA5 %s-%s from the CDS", request["year"][0], request["month"][0])
                client.retrieve(DATASET, request, target)
                if zipfile.is_zipfile(target):
                    with zipfile.ZipFile(target) as archive:
                        archive.extractall(os.path.join(work, f"request{i}"))
                    os.remove(target)
                else:
                    os.rename(target, os.path.join(work, f"request{i}.nc"))
            temp = os.path.join(os.path.dirname(out_path) or ".", f".{os.path.basename(out_path)}.tmp.{uuid.uuid4()}")
            combine(sorted(glob.glob(os.path.join(work, "**", "*.nc"), recursive=True)), first, last, temp)
            self._publish(temp, out_path)
        except DownloadError:
            raise
        except Exception as exc:
            raise DownloadError(f"ERA5 request failed: {exc}") from exc
        finally:
            shutil.rmtree(work, ignore_errors=True)
        LOG.info("Downloaded %s", out_path)
        return True


def combine(paths: list[str], first: datetime, last: datetime, out_path: str) -> None:
    """
    Combine CDS NetCDF files into one, with the hours from ``first`` to ``last`` and the variable and
    time names the engine reads; raises DownloadError if any variable or hour is missing.
    """
    try:
        import xarray
    except ImportError:
        raise DownloadError("ERA5 needs xarray and netCDF4 to combine the CDS files.") from None
    if not paths:
        raise DownloadError("The CDS returned no NetCDF files.")
    parts = []
    for path in paths:
        with xarray.open_dataset(path) as part:
            part = part.rename({k: v for k, v in RENAMES.items() if k in part.variables or k in part.dims})
            parts.append(part.drop_vars([v for v in ("number", "expver") if v in part.variables]).load())
    ds = xarray.combine_by_coords(parts, combine_attrs="drop_conflicts")
    missing = [v for v in VARIABLES.values() if v not in ds.data_vars]
    if missing:
        raise DownloadError(f"The CDS files lack {', '.join(missing)}; they have {', '.join(ds.data_vars)}.")
    ds = ds[list(VARIABLES.values())].sel(time=slice(first, last)).sortby("time")
    expected = int((last - first) / timedelta(hours=1)) + 1
    if ds.sizes["time"] != expected:
        raise DownloadError(f"The CDS files have {ds.sizes['time']} of the {expected} hours {first} to {last}.")
    ds.to_netcdf(out_path, format="NETCDF4",
                 encoding={"time": {"units": "hours since 1900-01-01 00:00:00", "calendar": "gregorian"}})
