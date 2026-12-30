"""National Blend of Models (NBM) downloaders."""

from __future__ import annotations

import os

from Forcing_Extraction_Scripts.forecast_download_base import DataSource, ForecastDownloader, Region

__all__ = ["NBMDownloader", "NBMAnADownloader"]


class _NBMBase(ForecastDownloader):
    """File naming shared by the NBM core downloaders. ``REGIONS`` maps to the domain tag in file names."""

    SOURCE = DataSource.NBM

    REGIONS = {Region.CONUS: "co", Region.ALASKA: "ak", Region.HAWAII: "hi", Region.PUERTO_RICO: "pr",
               Region.GUAM: "gu"}

    @property
    def base_url(self):
        return "https://noaa-nbm-grib2-pds.s3.amazonaws.com"

    def build_output_dir(self, d_start, _):
        return os.path.join(self.out_dir, f"blend.{d_start.strftime('%Y%m%d')}", d_start.strftime('%H'), "core")

    def build_file_url_and_name(self, d_start, forecast_hour, _):
        filename = f"blend.t{d_start.strftime('%H')}z.core.f{forecast_hour:03d}.{self.domain}.grib2"
        url = "/".join([self.base_url, f"blend.{d_start.strftime('%Y%m%d')}", d_start.strftime('%H'), "core", filename])
        return url, filename

    @property
    def recursive_cleanup(self) -> bool:
        return True


class NBMDownloader(_NBMBase):
    """Downloader for NBM core forecasts (GRIB2)."""

    def should_process_hour(self, d_start):
        # Alaska short range forecasts read the cycle 3 hours before theirs, which is every 3 hours.
        return d_start.hour % (3 if self.region is Region.ALASKA else 6) == 0

    def get_download_targets(self, d_start):
        hourly = range(1, 37)
        # Later files are for 00, 03, ... 21Z, and then for 00, 06, 12 and 18Z.
        last_3h = 192 - d_start.hour % 6
        every_3h = range(39, last_3h + 1, 3)
        every_6h = range(last_3h + 6, 265, 6)
        return list(hourly) + list(every_3h) + list(every_6h)


class NBMAnADownloader(_NBMBase):
    """Downloader for the NBM core forecast hour an Analysis and Assimilation (AnA) run reads."""

    MODE = "AnA"

    def get_download_targets(self, _):
        # NBM core has no f000; f001 is the earliest forecast hour.
        return [1]
