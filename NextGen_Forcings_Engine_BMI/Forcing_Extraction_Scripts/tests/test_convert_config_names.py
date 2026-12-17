"""Tests for convert_config_names.py: converting configurations to name their region and sources."""

import re

import pytest
import yaml

import convert_config_names as ccn
from conftest import SHIPPED_CONFIGS, config_id
from config_models import ForcingExtractionConfig


BASE = """\
# a comment that must survive
RefcstBDateProc: "202611101200"
{lines}
InputForcingDirectories: ["/in"]  # trailing comment
"""


def config(*lines: str) -> str:
    return BASE.format(lines="\n".join(lines))


def problems(text: str, region: str | None = None) -> list[str]:
    with pytest.raises(ccn.ConversionError) as err:
        ccn.convert(text, region)
    return err.value.problems


# ----------------------------------------------------------------------------- shipped configurations

@pytest.mark.parametrize("path", SHIPPED_CONFIGS, ids=config_id)
def test_shipped_config_converts_to_the_same_products(path, tmp_path):
    region = config_id(path).split("/")[0]
    converted, _ = ccn.convert(path.read_text(), region)
    assert ccn.convert(converted)[0] == converted  # idempotent, and needs no --region once converted
    out = tmp_path / "config.yml"
    out.write_text(converted)
    before, after = ForcingExtractionConfig.from_yaml_file(path), ForcingExtractionConfig.from_yaml_file(out)
    assert (after.input_forcings, after.supp_precip_forcings) == (before.input_forcings, before.supp_precip_forcings)
    assert str(after.region) == region


# ----------------------------------------------------------------------------- conversion

@pytest.mark.parametrize("lines,region,expected", [
    # lines                                                     region  expected lines
    (("InputForcings: [19]", "SuppPcp: [9]"),                  None,   ("Region: Alaska", "InputForcings: [HRRR]", "SuppPcp: [NBM]")),
    (("InputForcings: [6,5]", "SuppPcp: []"),                  None,   ("Region: CONUS", "InputForcings: [RAP, HRRR]", "SuppPcp: []")),
    (("InputForcings: [16,8]", "SuppPcp: []"),                 None,   ("Region: Hawaii", "InputForcings: [NAMNest/RadiationOnly, HiResWARW]", "SuppPcp: []")),
    (("InputForcings: [3]", "SuppPcp: []"),                    "conus", ("Region: CONUS", "InputForcings: [GFS]", "SuppPcp: []")),
    (("InputForcings: [3, HRRR]", "SuppPcp: [8]"),             None,   ("Region: CONUS", "InputForcings: [GFS, HRRR]", "SuppPcp: [NBM]")),
    (("InputForcings: [HRRR:Alaska]", "SuppPcp: []"),          None,   ("Region: Alaska", "InputForcings: [HRRR]", "SuppPcp: []")),
    (('InputForcings: ["HRRR[Alaska]"]', "SuppPcp: []"),       None,   ("Region: Alaska", "InputForcings: [HRRR]", "SuppPcp: []")),
    (("Region: alaska", "InputForcings: [3]", "SuppPcp: []"),  None,   ("Region: Alaska", "InputForcings: [GFS]", "SuppPcp: []")),
    (("InputForcings: [20]  # AnA", "SuppPcp: [11]"),          None,   ("Region: Alaska", "InputForcings: [HRRR/AnA]  # AnA", "SuppPcp: [StageIV]")),
    (("InputForcings: [10, 11]", "SuppPcp: [7]"),              "CONUS", ("Region: CONUS", "InputForcings: [CustomHourly, CustomHourly]", "SuppPcp: [MRMSLiquidWaterFraction]")),
    (("InputForcings: [5]  # see [1]", "SuppPcp: []"),         None,   ("Region: CONUS", "InputForcings: [HRRR]  # see [1]", "SuppPcp: []")),
    (("SuppPcp: [14]", "InputForcings: [12]"),                 None,   ("Region: CONUS", "SuppPcp: [MRMSPrecipRate]", "InputForcings: [AORC]")),
    (("InputForcings: [2, 4]", "SuppPcp: []"),                 None,   ("Region: CONUS", "InputForcings: [2, 4]", "SuppPcp: []")),
])
def test_convert(lines, region, expected):
    converted, _ = ccn.convert(config(*lines), region)
    assert converted == config(*expected)


def test_nwm_region_comes_from_its_geogrid():
    text = config('NWM_Geogrid: "./domain/geo_em_PRVI.nc"', "InputForcings: [27]", "SuppPcp: []")
    converted, _ = ccn.convert(text)
    assert yaml.safe_load(converted)["Region"] == "Puerto_Rico"


# ----------------------------------------------------------------------------- inconsistencies

@pytest.mark.parametrize("lines,region,match", [
    # lines                                                                       region    match
    (("InputForcings: [19]", "SuppPcp: [8]"),                                    None,     "more than one region:\n  Alaska: InputForcings 19 .*\n  CONUS: SuppPcp 8"),
    (("InputForcings: [6,5]", "SuppPcp: []"),                                    "Alaska", "more than one region:\n  Alaska: --region\n  CONUS: InputForcings 6"),
    (("Region: Hawaii", "InputForcings: [5]", "SuppPcp: []"),                    None,     "  Hawaii: Region\n  CONUS: InputForcings 5"),
    (("Region: Hawaii", "InputForcings: [3]", "SuppPcp: []"),                    "CONUS",  "  CONUS: --region\n  Hawaii: Region"),
    (("InputForcings: [HRRR:Alaska]", "SuppPcp: [8]"),                           None,     "  Alaska: InputForcings entry 'HRRR:Alaska'"),
    (("InputForcings: [HRRR[Alaska]]", "SuppPcp: []"),                           None,     "Not valid YAML"),
    (("InputForcings: [3]", "SuppPcp: []"),                                      None,     "No region can be determined"),
    (("InputForcings: [99]", "SuppPcp: []"),                                     "CONUS",  "InputForcings has unknown value 99"),
    (("InputForcings: [HRRR]", "SuppPcp: []"),                                   "Hawaii", "HRRR has no product for region Hawaii"),
    (("InputForcings: [ECMWF]", "SuppPcp: []"),                                  "CONUS",  "Unknown data source 'ECMWF'"),
    (("InputForcings: [3]", "SuppPcp: []"),                                      "Samoa",  "--region: Unknown region 'Samoa'"),
    (("Region: Samoa", "InputForcings: [3]", "SuppPcp: []"),                     None,     "Region: Unknown region 'Samoa'"),
    (("InputForcings: [27]", "SuppPcp: []"),                                     None,     "NWM_Geogrid: missing"),
    (('NWM_Geogrid: "geo_em_XX.nc"', "InputForcings: [27]", "SuppPcp: []"),      None,     "NWM_Geogrid: 'geo_em_XX.nc' names no known domain"),
    (('NWM_Geogrid: "geo_em_AK.nc"', "InputForcings: [27]", "SuppPcp: [8]"),     None,     "  Alaska: NWM_Geogrid\n  CONUS: SuppPcp 8"),
    (("InputForcings: [3]", "InputForcings: [5]", "SuppPcp: []"),                "CONUS",  "InputForcings appears 2 times"),
    (("Region: CONUS", "Region: CONUS", "InputForcings: [5]", "SuppPcp: []"),    None,     "Region appears 2 times"),
    (("InputForcings:", "  - 5", "SuppPcp: []"),                                 "CONUS",  "InputForcings must be a single-line list"),
    (("InputForcings: [5]", "SuppPcp: 8"),                                       "CONUS",  "SuppPcp must be a single-line list"),
    (("RegridOpt: [1]",),                                                        "CONUS",  "neither InputForcings nor SuppPcp"),
])
def test_inconsistencies_are_reported(lines, region, match):
    found = problems(config(*lines), region)
    assert any(re.search(match, p) for p in found), found


def test_every_problem_is_reported():
    found = problems(config("Region: Samoa", "InputForcings: [99, 19]", "SuppPcp: [8]"))
    assert len(found) == 3
    assert found[0].startswith("Region: Unknown region")
    assert found[1].startswith("InputForcings has unknown value 99")
    assert found[2].startswith("The configuration covers more than one region")


# ----------------------------------------------------------------------------- command line

def test_cli_writes_nothing_on_error(tmp_path, capsys):
    path = tmp_path / "config.yml"
    path.write_text(original := config("InputForcings: [19]", "SuppPcp: [8]"))
    assert ccn.main([str(path), "--in-place"]) == 1
    assert path.read_text() == original
    err = capsys.readouterr().err
    assert f"{path}: error: The configuration covers more than one region" in err


def test_cli_in_place_and_output(tmp_path, capsys):
    path = tmp_path / "config.yml"
    path.write_text(config("InputForcings: [19]", "SuppPcp: [9]"))
    out = tmp_path / "named.yml"
    assert ccn.main([str(path), "-o", str(out)]) == 0
    assert ccn.main([str(path), "-i"]) == 0
    assert path.read_text() == out.read_text() == config("Region: Alaska", "InputForcings: [HRRR]", "SuppPcp: [NBM]")
    assert f"{path}: InputForcings: [19] -> [HRRR]" in capsys.readouterr().err
