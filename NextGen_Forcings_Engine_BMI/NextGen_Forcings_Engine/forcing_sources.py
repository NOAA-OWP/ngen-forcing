"""
Regions, data sources and forcing products, shared by the forcings engine and the forcing extraction.

A configuration may name its region of interest with the ``Region`` key, and name entries of
``InputForcings`` and ``SuppPcp`` by product instead of by number. Names and numbers can be mixed.
A product name is a data source, optionally followed by a variant: ``HRRR``, ``NAMNest/RadiationOnly``.
It selects the product of that source and variant for the region, which comes from ``Region`` or
from the name itself (``HRRR:Alaska``, or ``HRRR[Alaska]``, which YAML needs quoted in a list:
``["HRRR[Alaska]"]``). Numbers keep their meaning; with ``Region`` set, a number for a product of
another region is an error.

This module needs only the standard library: the minimal forcing extraction environment imports it.
"""

from __future__ import annotations

import enum
import re
import typing
from dataclasses import dataclass


class Region(enum.Enum):
    """Geographic domain: of a configuration, of a forcing product, or that a downloader fetches."""

    CONUS = "CONUS"
    ALASKA = "Alaska"
    HAWAII = "Hawaii"
    PUERTO_RICO = "Puerto_Rico"
    GUAM = "Guam"

    def __str__(self) -> str:
        return self.value

    @classmethod
    def parse(cls, value: Region | str) -> Region:
        """Return the region named by ``value``, ignoring case and spaces/underscores/hyphens."""
        if isinstance(value, cls):
            return value
        key = re.sub(r"[\s_-]+", "", str(value)).lower()
        for region in cls:
            if key in (region.value.replace("_", "").lower(), region.name.replace("_", "").lower()):
                return region
        raise ValueError(f"Unknown region {value!r}; expected one of {', '.join(r.value for r in cls)}.")


class _Named(enum.Enum):
    """An enumeration whose members are written, and parsed without regard to case, by value."""

    def __str__(self) -> str:
        return self.value

    @classmethod
    def parse(cls, value: typing.Any) -> typing.Any:
        if isinstance(value, cls):
            return value
        key = str(value).strip().lower()
        for member in cls:
            if member.value.lower() == key:
                return member
        raise ValueError(f"Unknown {cls._kind()} {value!r}; expected one of {', '.join(m.value for m in cls)}.")


class DataSource(_Named):
    """
    Name of a data source (model, analysis or observation product), independent of region.

    The downloaders in ``Forcing_Extraction_Scripts/sources/`` are named by these, followed by the
    run mode of a variant for Analysis and Assimilation runs (``HRRRAnA``, ``HRRRExtAnA``).
    """

    @classmethod
    def _kind(cls) -> str:
        return "data source"

    AORC = "AORC"
    CFSV2 = "CFSv2"
    CUSTOM_HOURLY = "CustomHourly"
    ERA5 = "ERA5"
    GFS = "GFS"
    HIRESW_ARW = "HiResWARW"
    HRRR = "HRRR"
    HRRR_SUBHOURLY = "HRRRSubhourly"
    MRMS_LIQUID_WATER_FRACTION = "MRMSLiquidWaterFraction"
    MRMS_MULTISENSOR = "MRMSMultiSensor"
    MRMS_PRECIP_FLAG = "MRMSPrecipFlag"
    MRMS_PRECIP_RATE = "MRMSPrecipRate"
    MRMS_RADAR_ONLY = "MRMSRadarOnly"
    NAM_NEST = "NAMNest"
    NBM = "NBM"
    NDFD = "NDFD"
    NLDAS2 = "NLDAS2"
    NWM_V3_RETROSPECTIVE = "NWMV3Retrospective"
    RAP = "RAP"
    STAGE_IV = "StageIV"


class Variant(_Named):
    """How a product uses its source, where one source and region has several products."""

    @classmethod
    def _kind(cls) -> str:
        return "variant"

    #: GFS read as the 0.25-degree production product.
    GFS_0P25 = "0p25"
    #: Radiation fields only.
    RADIATION_ONLY = "RadiationOnly"
    #: Alaska Analysis and Assimilation: forecast hours 4-8, of one cycle 6-8 hours before the run's end.
    ANA = "AnA"
    #: Alaska extended Analysis and Assimilation: forecast hours 6-8, of the cycle 6-8 hours before each hour.
    EXT_ANA = "ExtAnA"
    #: Sub-hourly precipitation rate, bias-corrected with hourly MRMS MultiSensor QPE.
    SUBHOURLY_CYCLING = "SubhourlyCycling"


class ForcingKey(enum.Enum):
    """The configuration key a product is selected by."""

    INPUT_FORCINGS = "InputForcings"
    SUPP_PCP = "SuppPcp"

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class ForcingProduct:
    """A forcing product: what one ``InputForcings`` or ``SuppPcp`` number selects."""

    #: Key the product is selected by, and its number there.
    key: ForcingKey
    number: int
    #: The engine's product name.
    description: str
    #: Source the product is named by in configurations; None if it is selected only by its number.
    source: DataSource | None
    #: Region the product covers; None if it is not tied to one (a global model, or files whose
    #: domain the engine takes from the files themselves).
    region: Region | None
    #: How the product uses its source, where that source has several products in one region.
    variant: Variant | None = None

    @property
    def name(self) -> str | None:
        """The product's name in configurations, e.g. ``HRRR`` or ``NAMNest/RadiationOnly``."""
        if self.source is None:
            return None
        return str(self.source) if self.variant is None else f"{self.source}/{self.variant}"

    @property
    def label(self) -> str:
        """The product with its region, or its number if it has no name, e.g. ``HRRR[Alaska]``."""
        name = self.name or f"{self.key} {self.number}"
        return name if self.region is None else f"{name}[{self.region}]"

    def __str__(self) -> str:
        return self.label


def _table(key: ForcingKey, rows: typing.Iterable[tuple]) -> typing.Mapping[int, ForcingProduct]:
    return {number: ForcingProduct(key, number, *rest) for number, *rest in rows}


_S, _R, _V = DataSource, Region, Variant

#: ``InputForcings`` numbers. Descriptions follow ``product_names`` in core/forcingInputMod.py. 2 (NARR)
#: and 4 (NAM CONUS nest) have no reader in the engine, and no name.
INPUT_FORCINGS: typing.Mapping[int, ForcingProduct] = _table(ForcingKey.INPUT_FORCINGS, [
    # number description                               source                   region          variant
    (1,      "NLDAS2_GRIB1",                           _S.NLDAS2,               _R.CONUS),
    (2,      "NARR_GRIB1",                             None,                    None),
    (3,      "GFS_Production_GRIB2",                   _S.GFS,                  None),
    (4,      "NAM_Conus_Nest_GRIB2",                   None,                    _R.CONUS),
    (5,      "HRRR_Conus_GRIB2",                       _S.HRRR,                 _R.CONUS),
    (6,      "RAP_Conus_GRIB2",                        _S.RAP,                  _R.CONUS),
    (7,      "CFSv2_6Hr_Global_GRIB2",                 _S.CFSV2,                None),
    (8,      "WRF_ARW_Hawaii_GRIB2",                   _S.HIRESW_ARW,           _R.HAWAII),
    (9,      "GFS_Production_025d_GRIB2",              _S.GFS,                  None,           _V.GFS_0P25),
    (10,     "Custom_NetCDF_Hourly",                   _S.CUSTOM_HOURLY,        None),
    (11,     "Custom_NetCDF_Hourly",                   _S.CUSTOM_HOURLY,        None),
    (12,     "AORC",                                   _S.AORC,                 _R.CONUS),
    (13,     "NAM_Nest_3km_Hawaii",                    _S.NAM_NEST,             _R.HAWAII),
    (14,     "NAM_Nest_3km_PuertoRico",                _S.NAM_NEST,             _R.PUERTO_RICO),
    (15,     "NAM_Nest_3km_Alaska",                    _S.NAM_NEST,             _R.ALASKA),
    (16,     "NAM_Nest_3km_Hawaii_Radiation-Only",     _S.NAM_NEST,             _R.HAWAII,      _V.RADIATION_ONLY),
    (17,     "NAM_Nest_3km_PuertoRico_Radiation-Only", _S.NAM_NEST,             _R.PUERTO_RICO, _V.RADIATION_ONLY),
    (18,     "WRF_ARW_PuertoRico_GRIB2",               _S.HIRESW_ARW,           _R.PUERTO_RICO),
    (19,     "HRRR_Alaska_GRIB2",                      _S.HRRR,                 _R.ALASKA),
    (20,     "Alaska_AnA",                             _S.HRRR,                 _R.ALASKA,      _V.ANA),
    (21,     "AORC_Alaska",                            _S.AORC,                 _R.ALASKA),
    (22,     "Alaska_ExtAnA",                          _S.HRRR,                 _R.ALASKA,      _V.EXT_ANA),
    (23,     "ERA5",                                   _S.ERA5,                 None),
    (24,     "NBM",                                    _S.NBM,                  _R.CONUS),
    (25,     "NDFD",                                   _S.NDFD,                 _R.CONUS),
    (26,     "HRRR_15min",                             _S.HRRR_SUBHOURLY,       _R.CONUS),
    (27,     "NWM",                                    _S.NWM_V3_RETROSPECTIVE, None),
])

#: ``SuppPcp`` numbers. Descriptions follow ``product_names`` in core/suppPrecipMod.py, except 5, which
#: the engine labels CONUS but reads like 6, from whichever domain's files are in the directory; 5 is
#: Puerto Rico, as the extraction downloads it and the Puerto Rico configurations use it. 15 and 16
#: are those of the ensemble engine (ensemble_mvp_fy2026_work); this engine accepts up to 14.
SUPP_PCP: typing.Mapping[int, ForcingProduct] = _table(ForcingKey.SUPP_PCP, [
    # number description                        source                         region         variant
    (1,      "MRMS_1HR_Radar_Only",             _S.MRMS_RADAR_ONLY,            _R.CONUS),
    (2,      "MRMS_1HR_Gage_Corrected",         _S.MRMS_MULTISENSOR,           _R.CONUS),
    (3,      "WRF_ARW_Hawaii_2p5km_PCP",        _S.HIRESW_ARW,                 _R.HAWAII),
    (4,      "WRF_ARW_PuertoRico_2p5km_PCP",    _S.HIRESW_ARW,                 _R.PUERTO_RICO),
    (5,      "PuertoRico_MRMS_1HR_MultiSensor", _S.MRMS_MULTISENSOR,           _R.PUERTO_RICO),
    (6,      "Hawaii_MRMS_1HR_MultiSensor",     _S.MRMS_MULTISENSOR,           _R.HAWAII),
    (7,      "MRMS_LiquidWaterFraction",        _S.MRMS_LIQUID_WATER_FRACTION, None),
    (8,      "NBM_CORE_CONUS_APCP",             _S.NBM,                        _R.CONUS),
    (9,      "NBM_CORE_ALASKA_APCP",            _S.NBM,                        _R.ALASKA),
    (10,     "AK_MRMS",                         _S.MRMS_MULTISENSOR,           _R.ALASKA),
    (11,     "AK_Stage_IV_Precip-MRMS",         _S.STAGE_IV,                   _R.ALASKA),
    (12,     "CONUS_Stage_IV_Precip-MRMS",      _S.STAGE_IV,                   _R.CONUS),
    (13,     "MRMS PrecipFlag",                 _S.MRMS_PRECIP_FLAG,           None),
    (14,     "Custom_Freq_Supp_Pcp",            _S.MRMS_PRECIP_RATE,           None),
    (15,     "NBM_CORE_PR_APCP",                _S.NBM,                        _R.PUERTO_RICO),
    (16,     "MRMS_Subhourly_Cycling",          _S.MRMS_PRECIP_RATE,           _R.CONUS,      _V.SUBHOURLY_CYCLING),
])

del _S, _R, _V

TABLES: typing.Mapping[ForcingKey, typing.Mapping[int, ForcingProduct]] = {
    ForcingKey.INPUT_FORCINGS: INPUT_FORCINGS, ForcingKey.SUPP_PCP: SUPP_PCP}


def product(key: ForcingKey | str, number: int) -> ForcingProduct:
    """The product ``number`` selects under ``key``."""
    key = ForcingKey(str(key))
    try:
        return TABLES[key][number]
    except KeyError:
        raise ValueError(f"{key} has unknown value {number}; known values are "
                         f"{', '.join(map(str, TABLES[key]))}.") from None


def split_region(text: str) -> tuple[str, Region | None]:
    """``NAME``, ``NAME[Region]`` or ``NAME:Region`` as the name and the region it gives, if any."""
    name, sep, region = text.replace("[", ":").rstrip("]").partition(":")
    return name.strip(), Region.parse(region) if sep else None


def parse_name(text: str) -> tuple[DataSource, Variant | None, Region | None]:
    """``SOURCE[/VARIANT]``, optionally followed by ``[Region]`` or ``:Region``."""
    name, region = split_region(text)
    source, slash, variant = name.partition("/")
    return DataSource.parse(source), Variant.parse(variant) if slash else None, region


def _resolve_name(value: str, table: typing.Mapping[int, ForcingProduct], region: Region | None,
                  key: str, taken: set[int]) -> ForcingProduct:
    try:
        source, variant, named_region = parse_name(value)
    except ValueError as err:
        raise ValueError(f"{key} entry {value!r}: {err}") from None
    if region is not None and named_region not in (None, region):
        raise ValueError(f"{key} entry {value!r} names region {named_region}, "
                         f"not the configured Region {region}.")
    want = named_region or region
    of_source = [p for p in table.values() if p.source is source]
    if not of_source:
        names = sorted({p.name for p in table.values() if p.name is not None and p.variant is None})
        raise ValueError(f"{key} has no {source} product; {key} sources are {', '.join(names)}.")
    candidates = [p for p in of_source if p.variant is variant]
    name = str(source) if variant is None else f"{source}/{variant}"
    if not candidates:
        names = ", ".join(dict.fromkeys(p.name for p in of_source))
        raise ValueError(f"{key} has no {name} product; {source} products are {names}.")
    covered = ", ".join(dict.fromkeys(str(p.region) for p in candidates if p.region is not None))
    if want is not None:
        candidates = [p for p in candidates if p.region in (None, want)]
        if not candidates:
            raise ValueError(f"{key} {name} has no product for region {want}; it covers {covered}.")
    if len({p.region for p in candidates}) > 1:
        raise ValueError(f"{key} {name} needs a region: set Region, or write {name}:<region> "
                         f"with one of {covered}.")
    # Several products of one name and region are slots (CustomHourly), taken in turn.
    for candidate in candidates:
        if candidate.number not in taken:
            return candidate
    raise ValueError(f"{key} gives {name} more than {len(candidates)} time{'s' * (len(candidates) > 1)}.")


def find_product(key: ForcingKey | str, name: str, region: Region | str | None = None) -> ForcingProduct:
    """The product ``name`` (``SOURCE[/VARIANT]``) selects under ``key`` in ``region``."""
    key = ForcingKey(str(key))
    return _resolve_name(name, TABLES[key], Region.parse(region) if region else None, str(key), set())


def resolve_products(values: typing.Iterable[typing.Any], key: ForcingKey | str,
                     region: Region | None) -> list[ForcingProduct]:
    """
    Return the products ``values`` select under ``key``.

    ``values`` may hold numbers, product names (``SOURCE[/VARIANT]``, with an optional
    ``[Region]`` or ``:Region``) and products. ``region`` is the configured Region, or None. Raises ValueError for
    unknown values, ambiguous names, names given too often, and products of another region.
    """
    key = ForcingKey(str(key))
    table = TABLES[key]
    values = list(values)
    taken = {v.number if isinstance(v, ForcingProduct) else v for v in values
             if isinstance(v, ForcingProduct) or (isinstance(v, int) and not isinstance(v, bool))}
    products: list[ForcingProduct] = []
    for value in values:
        if isinstance(value, str) and value.strip().isdigit():
            value = int(value)
        if isinstance(value, ForcingProduct):
            if value.key is not key:
                raise ValueError(f"{key} entry {value} is a {value.key} product.")
            value = value.number
        if isinstance(value, int) and not isinstance(value, bool):
            found = product(key, value)
            if region is not None and found.region not in (None, region):
                raise ValueError(f"{key} {value} ({found.description}) is for region {found.region}, "
                                 f"not the configured Region {region}.")
        elif isinstance(value, str):
            found = _resolve_name(value, table, region, str(key), taken)
            taken.add(found.number)
        else:
            raise ValueError(f"{key} entries must be numbers or product names, not {value!r}.")
        products.append(found)
    return products


def resolve_numbers(values: typing.Iterable[typing.Any], key: ForcingKey | str,
                    region: Region | None) -> list[int]:
    """The numbers of the products ``values`` select under ``key``; see resolve_products."""
    return [p.number for p in resolve_products(values, key, region)]


#: Domain at the end of an NWM_Geogrid file name -> its region, as core/config.py reads it for NWM input.
NWM_GEOGRID_REGIONS: typing.Mapping[str, Region] = {
    "CONUS": Region.CONUS, "HI": Region.HAWAII, "PRVI": Region.PUERTO_RICO, "AK": Region.ALASKA}


def nwm_geogrid_region(geogrid: str) -> Region:
    """The region of an ``NWM_Geogrid`` file (``geo_em_<domain>.nc``)."""
    suffix = str(geogrid).split("/")[-1].split("_")[-1].split(".")[0]
    if suffix not in NWM_GEOGRID_REGIONS:
        raise ValueError(f"{geogrid!r} names no known domain; its file name must end in "
                         f"{', '.join('_' + s for s in NWM_GEOGRID_REGIONS)}.")
    return NWM_GEOGRID_REGIONS[suffix]


def config_region(cfg: typing.Mapping[str, typing.Any]) -> Region | None:
    """The ``Region`` of a configuration, or None when it has none (absent, null or empty)."""
    value = cfg.get("Region")
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return Region.parse(value)


__all__ = ["DataSource", "ForcingKey", "ForcingProduct", "INPUT_FORCINGS", "Region", "SUPP_PCP", "TABLES",
           "Variant", "config_region", "find_product", "nwm_geogrid_region", "parse_name", "product", "resolve_numbers",
           "resolve_products", "split_region"]
