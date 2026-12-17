"""
Analysis of Record for Calibration (AORC) downloader: hourly NetCDF files from the AWS zarr stores.

Needs xarray, zarr, s3fs and netCDF4, which the minimal extraction environment does not have.
"""

from __future__ import annotations

import logging
import os
import typing
import uuid
from datetime import datetime, timedelta

from Forcing_Extraction_Scripts.forecast_download_base import DataSource, DownloadError, HourlyFileDownloader, Region

__all__ = ["AORCDownloader"]

LOG = logging.getLogger(__name__)

#: Variables of the store, which the engine reads for InputForcings AORC (netcdf_var_names of 12).
VARIABLES = ("APCP_surface", "DLWRF_surface", "DSWRF_surface", "PRES_surface", "SPFH_2maboveground",
             "TMP_2maboveground", "UGRD_10maboveground", "VGRD_10maboveground")


def _modules() -> tuple[typing.Any, typing.Any, typing.Any]:
    try:
        import netCDF4
        import s3fs
        import xarray
    except ImportError as exc:
        raise DownloadError(f"AORC needs xarray, zarr, s3fs and netCDF4 ({exc}); install them to download it.") from None
    return xarray, s3fs, netCDF4


class AORCDownloader(HourlyFileDownloader):
    """
    Downloader for hourly AORC v1.1 forcing, written as ``AORC-OWP_YYYYMMDDHH[z].nc4`` files in
    ``out_dir``, the files the engine reads for InputForcings AORC (12) from a local directory
    (find_aorc_neighbors; the ``z`` is in the names of hours before 2020). Without the directory the
    engine reads the same zarr stores itself.

    AORC is published only as one zarr store per year, chunked in blocks of 144 hours, so the hours of
    a run are read together, a band of latitudes at a time, and the hourly files written from them.
    The values keep the store's packing (int16 with scale factors). ``bbox`` (west, south, east,
    north, in degrees) limits the files to the domain; by default they cover the store's whole grid.
    """

    SOURCE = DataSource.AORC
    #: The CONUS store; the engine's Alaska AORC (21) has no published source.
    REGIONS = {Region.CONUS: "noaa-nws-aorc-v1-1-1km"}
    probe_skip = "read from zarr stores, not files"

    def __init__(self, *args: typing.Any, bbox: tuple[float, float, float, float] | None = None,
                 **kwargs: typing.Any) -> None:
        super().__init__(*args, **kwargs)
        self.bbox = bbox
        self._stores: dict[int, typing.Any] = {}

    @property
    def base_url(self) -> str:
        return f"https://{self.domain}.s3.amazonaws.com"

    def hour_file(self, time: datetime) -> tuple[str, str]:
        name = f"AORC-OWP_{time:%Y%m%d%H}{'' if time.year > 2019 else 'z'}.nc4"
        return f"{self.base_url}/{time:%Y}.zarr#{time:%Y-%m-%dT%H}", name

    @staticmethod
    def _time(url: str) -> datetime:
        return datetime.strptime(url.rsplit("#", 1)[1], "%Y-%m-%dT%H")

    def _store(self, year: int) -> typing.Any:
        if year not in self._stores:
            xarray, s3fs, _ = _modules()
            mapper = s3fs.S3Map(f"{self.domain}/{year}.zarr", s3=s3fs.S3FileSystem(anon=True), check=False)
            self._stores[year] = xarray.open_zarr(mapper, consolidated=True, mask_and_scale=False)
        return self._stores[year]

    def _head(self, url: str) -> typing.Mapping[str, str] | None:
        time = self._time(url)
        try:
            present = bool((self._store(time.year).indexes["time"] == time).any())
        except (OSError, KeyError, ValueError) as exc:
            LOG.error("Cannot read the AORC store for %d: %s", time.year, exc)
            return None
        return {} if present else None

    def _download_data(self) -> None:
        LOG.info("%s: converting from %s", self.label(self.region), self.base_url)
        wanted: dict[int, list[tuple[datetime, str]]] = {}
        for _, files in self._cycles():
            for url, out_path in files:
                if self._needs_download(out_path, url):
                    time = self._time(url)
                    wanted.setdefault(time.year, []).append((time, out_path))
        for year, hours in sorted(wanted.items()):
            self._convert(self._store(year), sorted(hours))

    def _window_slices(self, ds: typing.Any) -> tuple[slice, slice]:
        if self.bbox is None:
            return slice(None), slice(None)
        west, south, east, north = self.bbox
        lat, lon = ds.indexes["latitude"], ds.indexes["longitude"]
        rows = [i for i, v in enumerate(lat) if south <= v <= north]
        cols = [i for i, v in enumerate(lon) if west <= v <= east]
        if not rows or not cols:
            raise DownloadError(f"AORC has no cells in {self.bbox}.")
        return slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1)

    def _convert(self, ds: typing.Any, hours: list[tuple[datetime, str]]) -> None:
        _, _, netCDF4 = _modules()
        index = ds.indexes["time"]
        positions = []
        for time, _ in hours:
            found = index.get_indexer([time])[0]
            if found < 0:
                raise DownloadError(f"AORC has no data for {time:%Y-%m-%d %H}Z.")
            positions.append(int(found))
        rows, cols = self._window_slices(ds)
        lat = ds["latitude"].values[rows]
        lon = ds["longitude"].values[cols]
        band = ds[VARIABLES[0]].encoding.get("chunks", (144, 128, 256))[1]
        time_block = ds[VARIABLES[0]].encoding.get("chunks", (144, 128, 256))[0]

        os.makedirs(str(self.out_dir), exist_ok=True)
        temps = [os.path.join(os.path.dirname(path), f".{os.path.basename(path)}.tmp.{uuid.uuid4()}")
                 for _, path in hours]
        outputs = []
        try:
            for (time, _), temp in zip(hours, temps):
                nc = netCDF4.Dataset(temp, "w", format="NETCDF4")
                nc.createDimension("time", 1)
                nc.createDimension("latitude", len(lat))
                nc.createDimension("longitude", len(lon))
                tvar = nc.createVariable("time", "f8", ("time",))
                tvar.units, tvar.calendar = "hours since 1970-01-01 00:00:00", "standard"
                tvar[:] = [(time - datetime(1970, 1, 1)) / timedelta(hours=1)]
                for name, values in (("latitude", lat), ("longitude", lon)):
                    var = nc.createVariable(name, "f8", (name,))
                    var.setncatts({k: v for k, v in ds[name].attrs.items() if not k.startswith("_")})
                    var[:] = values
                for name in VARIABLES:
                    source = ds[name]
                    fill = source.attrs.get("_FillValue", source.encoding.get("_FillValue"))
                    var = nc.createVariable(name, source.dtype.newbyteorder("="), ("time", "latitude", "longitude"), zlib=True,
                                            complevel=4, fill_value=fill,
                                            chunksizes=(1, min(band, len(lat)), min(256, len(lon))))
                    var.set_auto_maskandscale(False)
                    var.setncatts({k: v for k, v in source.attrs.items() if k != "_FillValue"})
                outputs.append(nc)

            # Read each block of the store's time chunks once, a band of latitudes at a time.
            blocks: dict[int, list[int]] = {}
            for i, position in enumerate(positions):
                blocks.setdefault(position // time_block, []).append(i)
            first_row = rows.start or 0
            for members in blocks.values():
                lo, hi = positions[members[0]], positions[members[-1]] + 1
                for name in VARIABLES:
                    for start in range(0, len(lat), band):
                        stop = min(start + band, len(lat))
                        data = ds[name].isel(time=slice(lo, hi),
                                             latitude=slice(first_row + start, first_row + stop),
                                             longitude=cols).values
                        for i in members:
                            outputs[i][name][0, start:stop, :] = data[positions[i] - lo]
                LOG.info("AORC: read %d hours from %s", hi - lo, hours[members[0]][0].strftime("%Y-%m-%d %H"))
            for nc in outputs:
                nc.close()
            outputs = []
            for (time, path), temp in zip(hours, temps):
                self._publish(temp, path)
                LOG.info("Wrote %s", path)
        except Exception as exc:
            raise DownloadError(f"AORC conversion failed: {exc}") from exc
        finally:
            for nc in outputs:
                nc.close()
            for temp in temps:
                if os.path.exists(temp):
                    os.remove(temp)
