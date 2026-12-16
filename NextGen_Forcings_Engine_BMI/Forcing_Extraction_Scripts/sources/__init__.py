"""
Downloaders, one class per source, each parameterized over the regions it covers.

Analysis and Assimilation (AnA) variants are separate classes from the forecast ones.
"""

from __future__ import annotations

import importlib
import pkgutil

from Forcing_Extraction_Scripts.forecast_download_base import DataSource, ForecastDownloader, Region
from NextGen_Forcings_Engine.forcing_sources import split_region


def _downloaders() -> tuple[type[ForecastDownloader], ...]:
    """The downloader classes the modules of this package export (name in their ``__all__``)."""
    found: list[type[ForecastDownloader]] = []
    for info in sorted(pkgutil.iter_modules(__path__), key=lambda info: info.name):
        module = importlib.import_module(f"{__name__}.{info.name}")
        for name in getattr(module, "__all__", ()):
            cls = getattr(module, name)
            if isinstance(cls, type) and issubclass(cls, ForecastDownloader):
                found.append(cls)
    return tuple(found)


#: Every concrete downloader class, also an attribute of this package under its own name.
DOWNLOADERS: tuple[type[ForecastDownloader], ...] = _downloaders()
globals().update({cls.__name__: cls for cls in DOWNLOADERS})

#: Downloader name (its DataSource and MODE, e.g. ``HRRRAnA``) -> class, as used on command lines.
SOURCES: dict[str, type[ForecastDownloader]] = {cls.source_name(): cls for cls in DOWNLOADERS}

#: A source in one region; the region is None for a source without regional variants.
Source = tuple[type[ForecastDownloader], Region | None]


def all_sources() -> list[Source]:
    """Every (downloader class, region) combination."""
    return [(cls, region) for cls in DOWNLOADERS for region in cls.REGIONS]


def parse_source(text: str) -> list[Source]:
    """
    Sources named by ``NAME`` (every region of that source, or a global source) or ``NAME[Region]`` /
    ``NAME:Region``.

    Names are matched without regard to case.
    """
    name, region = split_region(text)
    by_lower = {key.lower(): cls for key, cls in SOURCES.items()}
    cls = by_lower.get(name.lower())
    if cls is None:
        raise ValueError(f"Unknown source {name!r}; expected one of {', '.join(SOURCES)}.")
    if region is not None:
        return [(cls, cls.resolve_region(region))]
    return [(cls, r) for r in cls.REGIONS]


__all__ = ["DOWNLOADERS", "DataSource", "SOURCES", "Source", "all_sources", "parse_source", "Region",
           *(cls.__name__ for cls in DOWNLOADERS)]
