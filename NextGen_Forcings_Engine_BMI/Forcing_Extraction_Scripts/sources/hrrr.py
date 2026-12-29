"""High-Resolution Rapid Refresh (HRRR) downloaders."""

from __future__ import annotations

import os
import typing
from dataclasses import dataclass
from datetime import datetime, timedelta

from Forcing_Extraction_Scripts.forecast_download_base import DataSource, ForecastDownloader, Region

__all__ = [
    "HRRRDownloader",
    "HRRRAnADownloader",
    "HRRRExtAnADownloader",
    "HRRRSubhourlyDownloader",
    "HRRRSubhourlyAnADownloader",
]


@dataclass(frozen=True)
class HRRRDomain:
    """How one HRRR domain is published."""

    #: Directory under ``hrrr.YYYYMMDD/`` on the server and locally.
    subdir: str
    #: Text between the forecast hour and ``.grib2`` in file names.
    suffix: str
    #: Hours between cycles.
    cycle_step: int
    #: Forecast hours an AnA downloader fetches from each cycle in its window, except Alaska
    #: HRRRAnADownloader, which fetches the hours of earlier cycles the engine reads.
    ana_hours: tuple[int, ...]


CONUS = HRRRDomain("conus", "", 1, (1,))
# Alaska's AnA hours are fetched only by HRRRSubhourlyAnADownloader, for an Alaska sub-hourly AnA
# product the engine does not have yet.
ALASKA = HRRRDomain("alaska", ".ak", 3, (1, 2, 3, 4))


def alaska_cycle(time: datetime) -> datetime:
    """The 3-hourly Alaska HRRR cycle the engine reads for ``time``: 6 to 8 hours before it."""
    time = time.replace(minute=0, second=0, microsecond=0)
    return time - timedelta(hours=time.hour % 3 + 6)


class _HRRRBase(ForecastDownloader):
    """File naming shared by the HRRR downloaders."""

    SOURCE = DataSource.HRRR

    REGIONS = {Region.CONUS: CONUS, Region.ALASKA: ALASKA}

    default_lookback = 30
    default_cleanback = 240
    default_lagback = 1

    #: File-name product: wrfsfc (hourly surface) or wrfsubh (15-minute).
    product = "wrfsfc"

    @property
    def base_url(self):
        return "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"

    def should_process_hour(self, d_start):
        return d_start.hour % self.domain.cycle_step == 0

    def local_subdir(self) -> str:
        return self.domain.subdir

    def build_output_dir(self, d_start, _):
        return os.path.join(self.out_dir, f"hrrr.{d_start.strftime('%Y%m%d')}", self.local_subdir())

    def build_file_url_and_name(self, d_start, forecast_hour, _):
        filename = f"hrrr.t{d_start.strftime('%H')}z.{self.product}f{forecast_hour:02d}{self.domain.suffix}.grib2"
        url = "/".join([
            self.base_url.rstrip("/"),
            f"hrrr.{d_start.strftime('%Y%m%d')}",
            self.domain.subdir,
            filename,
        ])
        return url, filename


class HRRRDownloader(_HRRRBase):
    """Downloader for HRRR surface forecasts."""

    def get_download_targets(self, d_start):
        # 00, 06, 12 and 18Z cycles run to 48 hours; the others to 18 hours.
        return range(0, 49) if d_start.hour % 6 == 0 else range(0, 19)


class HRRRAnADownloader(_HRRRBase):
    """
    Downloader for the HRRR surface forecast hours an Analysis and Assimilation (AnA) run reads.

    CONUS: ``ana_hours`` of each cycle in the window. Alaska: the window is the hours the run
    processes, one per step, oldest first, and the cycles fetched are the earlier 3-hourly cycles
    those hours read (find_ak_hrrr_neighbors in core/time_handling.py). For InputForcings HRRR/AnA,
    that is the forecast hour valid at each hour, from the cycle 6 to 8 hours before the last hour of
    a window of up to 3 hours, or before each hour of a longer one.
    """

    MODE = "AnA"

    @classmethod
    def window_defaults(cls, region: Region | None) -> tuple[int, int, int]:
        if region is Region.ALASKA:
            # Match a standard 3-hour Alaska AnA window (no forecast lagback).
            return 3, cls.default_cleanback, 0
        return super().window_defaults(region)

    def _alaska_reads(self, hours: list[datetime]) -> typing.Iterator[tuple[datetime, int]]:
        """Yield ``(cycle, forecast_hour)`` pairs matching the NCAR deck."""
        if len(hours) <= 3:
            cycle = alaska_cycle(hours[-1])
            for hour in hours:
                yield cycle, (hour - cycle) // timedelta(hours=1)
        else:
            for hour in hours:
                cycle = alaska_cycle(hour)
                yield cycle, (hour - cycle) // timedelta(hours=1)

    def _alaska_targets(self) -> dict[datetime, list[int]]:
        hours = [d for _, d in super()._window()]
        targets: dict[datetime, set[int]] = {}
        for cycle, fh in (self._alaska_reads(hours) if hours else ()):
            targets.setdefault(cycle, set()).add(fh)
        return {cycle: sorted(found) for cycle, found in sorted(targets.items())}

    def _window(self) -> typing.Iterator[tuple[int, datetime]]:
        if self.region is not Region.ALASKA:
            yield from super()._window()
            return
        for cycle in self._alaska_targets():
            yield (self.start_time - cycle) // timedelta(hours=1), cycle

    def _protected_cycles(self) -> typing.Iterator[datetime]:
        if self.region is Region.ALASKA:
            yield from self._alaska_targets()
        yield from super()._protected_cycles()

    def get_download_targets(self, d_start):
        if self.region is Region.ALASKA:
            return self._alaska_targets().get(d_start, [])
        return list(self.domain.ana_hours)


class HRRRExtAnADownloader(HRRRAnADownloader):
    """
    Downloader for the HRRR forecast hours an Alaska extended AnA run (InputForcings HRRR/ExtAnA)
    reads: for each hour processed, the forecast hour valid then, from the cycle 6 to 8 hours before it.
    """

    MODE = "ExtAnA"
    REGIONS = {Region.ALASKA: ALASKA}

    @classmethod
    def window_defaults(cls, region: Region | None) -> tuple[int, int, int]:
        # The 32-hour lookback of the operational Alaska extended AnA (no forecast lagback). CONUS's is
        # 28 hours; its extended AnA reads HRRRAnADownloader's files, like its regular one.
        return 32, cls.default_cleanback, 0

    def _alaska_reads(self, hours: list[datetime]) -> typing.Iterator[tuple[datetime, int]]:
        for hour in hours:
            cycle = alaska_cycle(hour)
            yield cycle, (hour - cycle) // timedelta(hours=1)


class _HRRRSubhourlyBase(_HRRRBase):
    """HRRR 15-minute output, stored locally under ``subhourly/``."""

    SOURCE = DataSource.HRRR_SUBHOURLY

    product = "wrfsubh"

    def local_subdir(self) -> str:
        return "subhourly"


class HRRRSubhourlyDownloader(_HRRRSubhourlyBase):
    """Downloader for HRRR sub-hourly (15-minute) forecasts."""

    def get_download_targets(self, _):
        return range(0, 19)


class HRRRSubhourlyAnADownloader(_HRRRSubhourlyBase):
    """Downloader for the HRRR sub-hourly (15-minute) forecast hours an AnA run reads."""

    MODE = "AnA"

    def get_download_targets(self, _):
        return list(self.domain.ana_hours)
