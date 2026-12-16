"""National Water Model (NWM) v3.0 retrospective forcing downloader."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from Forcing_Extraction_Scripts.forecast_download_base import DataSource, HourlyFileDownloader, Region

__all__ = ["NWMV3RetrospectiveDownloader"]


@dataclass(frozen=True)
class NWMDomain:
    """How one domain's retrospective forcing is published."""

    #: Domain directory in the bucket.
    subdir: str
    #: Time stamp of the file names: CONUS files carry minutes, the others do not.
    stamp: str


class NWMV3RetrospectiveDownloader(HourlyFileDownloader):
    """
    Downloader for the hourly NWM v3.0 retrospective forcing (``LDASIN_DOMAIN1``) files.

    Stored flat in ``out_dir`` under their upstream names, which is where the engine reads InputForcings
    NWMV3Retrospective (27) from a local directory (find_nwm_neighbors); without the directory it reads the bucket's
    zarr stores instead. The record covers 1979-2023 (CONUS), with later starts in other domains.
    """

    SOURCE = DataSource.NWM_V3_RETROSPECTIVE
    probe_cycle = datetime(2010, 1, 1, 0)  # a retrospective record: probed at an hour within it
    REGIONS = {
        Region.CONUS: NWMDomain("CONUS", "%Y%m%d%H%M"),
        Region.ALASKA: NWMDomain("Alaska", "%Y%m%d%H"),
        Region.HAWAII: NWMDomain("Hawaii", "%Y%m%d%H"),
        Region.PUERTO_RICO: NWMDomain("PR", "%Y%m%d%H"),
    }

    @property
    def base_url(self) -> str:
        return "https://noaa-nwm-retrospective-3-0-pds.s3.amazonaws.com"

    def hour_file(self, time: datetime) -> tuple[str, str]:
        name = f"{time.strftime(self.domain.stamp)}.LDASIN_DOMAIN1"
        return f"{self.base_url}/{self.domain.subdir}/netcdf/FORCING/{time:%Y}/{name}", name
