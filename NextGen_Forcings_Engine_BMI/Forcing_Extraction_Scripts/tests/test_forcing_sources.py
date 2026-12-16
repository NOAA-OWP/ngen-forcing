"""
Tests for NextGen_Forcings_Engine.forcing_sources: the Region and DataSource names shared by the
engine and the extraction, and the resolution of InputForcings / SuppPcp values.
"""


import pytest

import forcing_extraction as fe
from config_models import ForcingExtractionConfig
from Forcing_Extraction_Scripts import forecast_download_base as fdb
from Forcing_Extraction_Scripts import sources as src
from NextGen_Forcings_Engine import forcing_sources as fs
from NextGen_Forcings_Engine.forcing_sources import DataSource, Region


CONUS, ALASKA, HAWAII, PR = Region.CONUS, Region.ALASKA, Region.HAWAII, Region.PUERTO_RICO


def resolve_input_forcings(values, region):
    return fs.resolve_numbers(values, "InputForcings", region)


def resolve_supp_pcp(values, region):
    return fs.resolve_numbers(values, "SuppPcp", region)

# ----------------------------------------------------------------------------- shared names

def test_downloaders_use_the_shared_region():
    assert fdb.Region is Region and src.Region is Region


def test_downloader_names_come_from_their_data_source():
    assert all(name == cls.__name__.removesuffix("Downloader") for name, cls in src.SOURCES.items())
    assert all(isinstance(cls.SOURCE, DataSource) for cls in src.DOWNLOADERS)
    assert {cls: cls.MODE for cls in src.DOWNLOADERS if cls.MODE} == {
        src.HRRRAnADownloader: "AnA", src.HRRRExtAnADownloader: "ExtAnA", src.HRRRSubhourlyAnADownloader: "AnA",
        src.NAMNestAnADownloader: "AnA", src.NBMAnADownloader: "AnA", src.RAPAnADownloader: "AnA"}


@pytest.mark.parametrize("table", [fs.INPUT_FORCINGS, fs.SUPP_PCP], ids=["InputForcings", "SuppPcp"])
def test_a_name_selects_one_product_per_region(table):
    named = [(p.name, p.region) for p in table.values() if p.name is not None]
    repeated = {n for n in named if named.count(n) > 1}
    assert repeated <= {("CustomHourly", None)}  # two slots, taken in turn
    for name in {n for n, _ in named}:  # a product is either global or regional, never both
        regions = [r for n, r in named if n == name]
        assert set(regions) == {None} or None not in regions


def test_every_product_the_engine_reads_has_a_name():
    unnamed = {p.number for p in fs.INPUT_FORCINGS.values() if p.name is None}
    assert unnamed == {2, 4}  # NARR and the NAM CONUS nest have no reader in the engine
    assert all(p.name for p in fs.SUPP_PCP.values())


def test_products_carry_their_key_and_number():
    p = fs.product("InputForcings", 16)
    assert (p.key, p.number, p.name, p.label) == (fs.ForcingKey.INPUT_FORCINGS, 16, "NAMNest/RadiationOnly",
                                                  "NAMNest/RadiationOnly[Hawaii]")
    assert fs.find_product("SuppPcp", "MRMSPrecipRate/SubhourlyCycling") is fs.SUPP_PCP[16]
    assert str(fs.product("InputForcings", 2)) == "InputForcings 2"


def _registered():
    """(product, downloader, whether the downloader fetches the product's own source) of each registration."""
    for ana, products in ((False, fe.FORECAST_PRODUCTS), (True, fe.ANA_PRODUCTS)):
        for prod in products:
            cls = src.downloader_for(prod, ana)
            yield pytest.param(prod, cls, True, id=f"{'AnA' if ana else 'forecast'}-{prod}-{cls and cls.__name__}")
    for prod, (cls, _) in fe.SECOND_DIR_SRC.items():  # the Stage IV options also fetch MRMS
        yield pytest.param(prod, cls, False, id=f"{prod}-{cls.__name__}")


@pytest.mark.parametrize("prod,cls,own_source", list(_registered()))
def test_extraction_registry_agrees_with_the_shared_tables(prod, cls, own_source):
    assert prod.region in cls.REGIONS or (prod.region is None and None not in cls.REGIONS)
    if own_source:
        assert cls.SOURCE is prod.source


# ----------------------------------------------------------------------------- resolution

@pytest.mark.parametrize("values,region,expected", [
    # values                         region  expected
    ([5, 19],                        None,   [5, 19]),
    (["5"],                          None,   [5]),
    (["HRRR"],                       CONUS,  [5]),
    (["hrrr"],                       ALASKA, [19]),
    (["HRRR[Alaska]"],               None,   [19]),
    (["HRRR:alaska"],                ALASKA, [19]),
    (["GFS"],                        None,   [3]),
    (["GFS"],                        HAWAII, [3]),
    ([3],                            HAWAII, [3]),
    (["NDFD"],                       None,   [25]),
    (["RAP", "HRRR"],                CONUS,  [6, 5]),
    (["RAP", 5],                     CONUS,  [6, 5]),
    (["NAMNest", "HiResWARW"],       PR,     [14, 18]),
    ([16, "HiResWARW"],              HAWAII, [16, 8]),
    (["AORC"],                       ALASKA, [21]),
    (["AORC", "ERA5"],               CONUS,  [12, 23]),
    (["NWMV3Retrospective"],         HAWAII, [27]),
    (["HRRRSubhourly"],              None,   [26]),
])
def test_resolve_input_forcings(values, region, expected):
    assert resolve_input_forcings(values, region) == expected


@pytest.mark.parametrize("values,region,expected", [
    # values                         region  expected
    ([],                             CONUS,  []),
    (["NBM"],                        CONUS,  [8]),
    (["NBM"],                        ALASKA, [9]),
    (["NBM"],                        PR,     [15]),
    (["MRMSMultiSensor"],            CONUS,  [2]),
    (["MRMSMultiSensor"],            PR,     [5]),
    (["MRMSMultiSensor"],            HAWAII, [6]),
    (["MRMSMultiSensor"],            ALASKA, [10]),
    (["StageIV"],                    ALASKA, [11]),
    (["MRMSRadarOnly", 2],           CONUS,  [1, 2]),
    (["HiResWARW"],                  HAWAII, [3]),
    ([14],                           ALASKA, [14]),
])
def test_resolve_supp_pcp(values, region, expected):
    assert resolve_supp_pcp(values, region) == expected


@pytest.mark.parametrize("resolve,values,region,match", [
    # resolve                   values            region  match
    (resolve_input_forcings, [19],             CONUS,  r"InputForcings 19 \(HRRR_Alaska_GRIB2\) is for region Alaska, not the configured Region CONUS"),
    (resolve_input_forcings, [5, 13],          CONUS,  r"InputForcings 13 \(NAM_Nest_3km_Hawaii\) is for region Hawaii"),
    (resolve_supp_pcp,       [8],              ALASKA, r"SuppPcp 8 \(NBM_CORE_CONUS_APCP\) is for region CONUS, not the configured Region Alaska"),
    (resolve_input_forcings, ["HRRR"],         None,   r"InputForcings HRRR needs a region: set Region, or write HRRR:<region> with one of CONUS, Alaska"),
    (resolve_input_forcings, ["HRRR"],         HAWAII, r"InputForcings HRRR has no product for region Hawaii; it covers CONUS, Alaska"),
    (resolve_input_forcings, ["HRRR[Alaska]"], CONUS,  r"'HRRR\[Alaska\]' names region Alaska, not the configured Region CONUS"),
    (resolve_input_forcings, ["StageIV"],      CONUS,  r"InputForcings has no StageIV product"),
    (resolve_supp_pcp,       ["GFS"],          None,   r"SuppPcp has no GFS product"),
    (resolve_input_forcings, ["ECMWF"],        None,   r"InputForcings entry 'ECMWF': Unknown data source"),
    (resolve_input_forcings, ["HRRR[Samoa]"],  None,   r"Unknown region 'Samoa'"),
    (resolve_input_forcings, [99],             None,   r"InputForcings has unknown value 99"),
    (resolve_supp_pcp,       [None],           None,   r"SuppPcp entries must be numbers or product names"),
])
def test_resolve_rejects(resolve, values, region, match):
    with pytest.raises(ValueError, match=match):
        resolve(values, region)


@pytest.mark.parametrize("cfg,expected", [
    ({},                         None),
    ({"Region": None},           None),
    ({"Region": ""},             None),
    ({"Region": "puerto rico"},  PR),
    ({"Region": "Alaska"},       ALASKA),
])
def test_config_region(cfg, expected):
    assert fs.config_region(cfg) is expected


def test_config_region_rejects_unknown_names():
    with pytest.raises(ValueError, match="Unknown region 'Samoa'"):
        fs.config_region({"Region": "Samoa"})


# ----------------------------------------------------------------------------- extraction config

def _extraction_config(**overrides):
    data = {"RefcstBDateProc": "202611101200", "InputForcingDirectories": ["/in"], "SuppPcpDirectories": ["/supp"],
            "ForecastInputHorizons": [60], "AnAFlag": 0, "LookBack": 0, **overrides}
    return ForcingExtractionConfig.from_dict(data)


def test_extraction_config_resolves_names_for_its_region():
    cfg = _extraction_config(Region="Alaska", InputForcings=["HRRR"], SuppPcp=["NBM"])
    assert (cfg.region, cfg.input_forcings, cfg.supp_precip_forcings) == (ALASKA, [fs.INPUT_FORCINGS[19]], [fs.SUPP_PCP[9]])
    assert [(j.downloader, j.region) for j in fe.build_jobs(cfg)] == [
        (src.HRRRDownloader, ALASKA), (src.NBMDownloader, ALASKA)]


def test_extraction_config_without_region_is_unchanged():
    cfg = _extraction_config(InputForcings=[3], SuppPcp=[8])
    assert (cfg.region, cfg.input_forcings, cfg.supp_precip_forcings) == (None, [fs.INPUT_FORCINGS[3]], [fs.SUPP_PCP[8]])


def test_extraction_config_rejects_a_number_for_another_region():
    with pytest.raises(ValueError, match="SuppPcp 8 .* is for region CONUS, not the configured Region Alaska"):
        _extraction_config(Region="Alaska", InputForcings=[3], SuppPcp=[8])
