"""North American Land Data Assimilation System (NLDAS-2) forcing downloader."""

from __future__ import annotations

import os
from datetime import datetime

import requests

from Forcing_Extraction_Scripts.forecast_download_base import DataSource, HourlyFileDownloader, Region

__all__ = ["NLDAS2Downloader"]

#: Environment variable holding an Earthdata Login bearer token, if ~/.netrc is not used.
TOKEN_VARIABLE = "EARTHDATA_TOKEN"
#: The Earthdata Login host, whose credentials ~/.netrc holds.
LOGIN_HOST = "urs.earthdata.nasa.gov"


def earthdata_login() -> bool:
    """Whether an Earthdata Login is available: a token in ``EARTHDATA_TOKEN``, or ``LOGIN_HOST`` in ~/.netrc."""
    return bool(os.environ.get(TOKEN_VARIABLE)) or requests.utils.get_netrc_auth(f"https://{LOGIN_HOST}") is not None


class NLDAS2Downloader(HourlyFileDownloader):
    """
    Downloader for hourly NLDAS-2 primary forcing (``NLDAS_FORA0125_H``, version 2.0, NetCDF) from
    NASA GES DISC, stored flat in ``out_dir`` under its upstream names.

    GES DISC needs an Earthdata Login: credentials for ``urs.earthdata.nasa.gov`` in ``~/.netrc``,
    or a token in the ``EARTHDATA_TOKEN`` environment variable.

    The engine on this branch (find_nldas_neighbors) reads ``NLDAS_FORA0125_H.A<date>.<time>.002.grb``,
    the GRIB files of version 002, which GES DISC no longer serves; the engine change that reads these
    files instead (InputForcingTypes NETCDF) is on the engine-fixes-on-ensemble branch.

    ``hydro1`` is GES DISC's on-premises host; CMR lists ``data.gesdisc.earthdata.nasa.gov`` (cloud), which
    answers HEAD with a redirect that the availability check does not follow.
    """

    SOURCE = DataSource.NLDAS2
    REGIONS = {Region.CONUS: "NLDAS_FORA0125_H.2.0"}

    archived_after_hours = 24 * 7  # published about four days after the hour
    probe_age_hours = 24 * 6

    @classmethod
    def probe_skip_reason(cls) -> str:
        if earthdata_login():
            return ""
        return f"GES DISC needs an Earthdata Login: {LOGIN_HOST} in ~/.netrc, or a token in {TOKEN_VARIABLE}"

    @property
    def base_url(self) -> str:
        return "https://hydro1.gesdisc.eosdis.nasa.gov/data/NLDAS"

    def request_headers(self) -> dict[str, str]:
        headers = super().request_headers()
        token = os.environ.get(TOKEN_VARIABLE)
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def hour_file(self, time: datetime) -> tuple[str, str]:
        name = f"NLDAS_FORA0125_H.A{time:%Y%m%d.%H%M}.020.nc"
        return f"{self.base_url}/{self.domain}/{time:%Y}/{time:%j}/{name}", name
