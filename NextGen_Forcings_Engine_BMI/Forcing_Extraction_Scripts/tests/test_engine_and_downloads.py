"""
The engine against the extraction and the operational National Water Model (NWM), for every shipped
configuration: does each step of a run open files that the extraction downloads, valid at the time of
the step, and is the run an operational cycle?

The engine's own configuration parsing, products, time stepping (model.py) and file lookups
(core/time_handling.py) are run. Regridding and what follows it, and the packages those need (ESMF,
MPI), are replaced by stubs, and the files are only names.

EXPECTED_FAILURES lists the known disagreements. They are strict: a change that resolves one must
remove it from the list.
"""

import copy
import datetime as dt
import fnmatch
import functools
import importlib
import re
import sys
import types
from dataclasses import dataclass, field
from unittest.mock import MagicMock

import pytest
import yaml

import forcing_extraction as fe
from conftest import SHIPPED_CONFIGS, config_id
from config_models import ForcingExtractionConfig

np = pytest.importorskip("numpy")
pytest.importorskip("pandas")

HOUR = dt.timedelta(hours=1)
ENGINE = "NextGen_Forcings_Engine"
#: Packages the engine imports that these tests do without.
STUBBED_PACKAGES = ("ESMF", "esmpy", "dask", "dask.delayed", "mpi4py", "mpi4py.futures", "netCDF4", "pywgrib2_s",
                    "s3fs", "scipy", "xarray")

#: Known disagreements: the reason, the tests it fails (as named in the calls of parameters() below), and
#: patterns of the configurations, with the product for the tests of products.
EXPECTED_FAILURES = [
    ("Alaska short range reads HRRR and NBM of its own cycle, not of the one 3 hours before", "cycle",
     ["Alaska/Short_Range/*"]),
    ("Alaska short range is 48 hours long; the 06Z cycle is 15 hours long", "operations", ["Alaska/Short_Range/*"]),
    ("Alaska medium range is 16 days long, not 10", "operations", ["Alaska/Medium_Range/*"]),
]


def expected_failure(test, name):
    """The marks for a test of ``name``: xfail if it is in EXPECTED_FAILURES."""
    reasons = [reason for reason, tests, names in EXPECTED_FAILURES
               if test in tests.split() and any(fnmatch.fnmatchcase(name, pattern) for pattern in names)]
    return [pytest.mark.xfail(strict=True, reason="; ".join(reasons))] if reasons else []


# ----------------------------------------------------------------------------- the engine

class EngineError(Exception):
    """The engine stopped with an error."""


@pytest.fixture(scope="module")
def engine():
    """The engine's modules, imported with stubs for the packages the tests do without."""
    saved = {name: module for name, module in sys.modules.items() if name.startswith(f"{ENGINE}.core")}
    with pytest.MonkeyPatch.context() as patch:
        for name in STUBBED_PACKAGES:
            patch.setitem(sys.modules, name, MagicMock(__path__=[]))
        core = {name: importlib.import_module(f"{ENGINE}.core.{name}") for name in (
            "bias_correction", "config", "disaggregateMod", "downscale", "err_handler", "forcingInputMod", "layeringMod",
            "suppPrecipMod", "time_handling")}
        model = importlib.import_module(f"{ENGINE}.model")

        def stop(*_):
            raise EngineError("the engine stopped")

        def stop_with_message(message, *_):
            raise EngineError(message)

        for name in ("log_msg", "log_warning", "log_critical", "init_log", "check_program_status", "check_forcing_bounds",
                     "check_supp_pcp_bounds"):
            patch.setattr(core["err_handler"], name, lambda *_: None)
        patch.setattr(core["err_handler"], "err_out_screen", stop_with_message)
        patch.setattr(core["err_handler"], "err_out_screen_para", stop)
        for module, name in (("bias_correction", "run_bias_correction"), ("downscale", "run_downscaling"),
                             ("layeringMod", "layer_final_forcings"), ("layeringMod", "layer_supplemental_forcing")):
            patch.setattr(core[module], name, lambda *_: None)
        patch.setattr(core["disaggregateMod"], "disaggregate_factory", lambda _: lambda *_: None)
        patch.setattr(model, "print", lambda *_: None, raising=False)
        yield types.SimpleNamespace(model=model, **core)
    for name in [name for name in sys.modules if name.startswith((f"{ENGINE}.core", f"{ENGINE}.model"))]:
        del sys.modules[name]
    sys.modules.update(saved)


@dataclass
class Step:
    """One step of a run."""

    #: The time the step is for: an AnA step for the hour at its start, a forecast step for its end.
    time: dt.datetime
    #: The time the engine gives its output.
    label: dt.datetime
    #: The file each product opens, by its position in InputForcings and then SuppPcp.
    opened: list
    #: Minutes into its cycle of the field a sub-hourly product reads from its file.
    minutes: dict = field(default_factory=dict)


def in_directories(data):
    """A configuration with the files of its products in directories /0, /1, ..."""
    data = copy.deepcopy(data)
    inputs, supp = data["InputForcings"], data.get("SuppPcpDirectories") or []
    data["InputForcingDirectories"] = [f"/{i}" for i in range(len(inputs))]
    if data.get("SuppPcp"):
        data["SuppPcpDirectories"] = [f"/{len(inputs) + i}" for i in range(len(supp))]
    return data


def read_config(engine, patch, data):
    """The engine's options for a configuration, as if every path in it existed."""
    for check in ("isdir", "isfile", "exists"):
        patch.setattr(engine.config.os.path, check, lambda _: True)
    options = engine.config.ConfigOptions(None)
    options.read_config(copy.deepcopy(data))
    return options


def run_engine(engine, data, files):
    """Run a configuration where only ``files`` exist, and return its steps."""
    with pytest.MonkeyPatch.context() as patch:
        options = read_config(engine, patch, data)
        options.nwmConfig, options.nwmVersion, options.forcing_output = "", 4, 0
        geo = MagicMock(**{size: 1 for size in ("nx_local", "ny_local", "nx_global", "ny_global", "ny_local_elem")})
        mpi = types.SimpleNamespace(rank=0, size=1, comm=MagicMock())
        inputs = list(engine.forcingInputMod.initDict(options, geo, mpi).items())
        supp = list(engine.suppPrecipMod.initDict(options, geo).items()) if options.number_supp_pcp else []
        for _, product in inputs + supp:
            stub_regridding(product, options.grid_type == "gridded")

        for check in ("isfile", "exists"):
            patch.setattr(engine.time_handling.os.path, check, lambda path: path in files)
        # glob promises no order; this one is the order that shows a lookup relying on it (pgrb before bgrb).
        patch.setattr(engine.time_handling.glob, "glob",
                      lambda pattern: sorted((f for f in files if matches(f, pattern)), reverse=True))
        patch.setattr(engine.time_handling.os, "listdir", lambda path: [f[len(path) + 1:] for f in files if f.startswith(f"{path}/")])

        seconds = data.get("time_step_seconds", 3600)
        count = options.nFcsts if options.ana_flag else options.cycle_length_minutes * 60 // seconds
        end = parse_time(data["RefcstBDateProc"])
        first = end.replace(minute=0) - (count - 1) * HOUR if options.ana_flag else end + dt.timedelta(seconds=seconds)
        steps = []
        for i in range(count):  # BMI update(): the time is advanced, then the step is run
            engine.model.NWMv3_Forcing_Engine_model().run(
                {}, float((i + 1) * seconds), options, geo, dict(inputs), dict(supp), mpi, MagicMock())
            steps.append(Step(first + i * dt.timedelta(seconds=seconds), options.current_time,
                              [opened_file(product) for _, product in inputs + supp],
                              {n: getattr(product, "fcst_min2", None) for n, (_, product) in enumerate(inputs) if 0 < product.cycleFreq < 60}))
        return steps


def stub_regridding(product, gridded):
    """Have a product's regridding only make the arrays that later lookups copy or fill, of one point."""
    point = (1, 1) if gridded else (1,)
    shapes = {"regridded_forcings": (9, *point), "regridded_precip": point, "regridded_rqi": point,
              "globalPcpRate": (1, 1), "coarse_input_forcings": (9, 1, 1)}

    def regrid(*_):
        for name, shape in shapes.items():
            for suffix in ("1", "2", "1_elem", "2_elem"):
                setattr(product, name + suffix, np.zeros(shape))

    product.regrid_inputs = regrid
    product.temporal_interpolate_inputs = lambda *_: None
    product.rstFlag = 0


def opened_file(product):
    """The file a product's regridding opens: file_in2, except for NBM, whose "next" file is file_in1."""
    return product.file_in1 if "NBM" in product.productName else product.file_in2


def matches(path, pattern):
    """Whether glob would return ``path`` for ``pattern``: unlike in fnmatch, * does not match a /."""
    parts, patterns = path.split("/"), pattern.split("/")
    return len(parts) == len(patterns) and all(map(fnmatch.fnmatchcase, parts, patterns))


def parse_time(text):
    return dt.datetime.strptime(str(text), "%Y%m%d%H%M")


# ----------------------------------------------------------------------------- the extraction

def downloads(data):
    """The files the extraction downloads for a configuration."""
    cfg = ForcingExtractionConfig.from_dict(copy.deepcopy(data))
    return {path for job in fe.build_jobs(cfg) for _, _, path in fe.make_downloader(cfg, job).iter_remote_files()}


@functools.cache
def configuration(path):
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


@functools.cache
def run_times(path):
    """The RefcstBDateProc values to run a configuration for: AnA runs are hourly, at hours of every remainder by 6."""
    time = parse_time(configuration(path)["RefcstBDateProc"])
    return [time.replace(hour=hour) for hour in (0, 1, 5, 10, 15, 20)] if configuration(path)["AnAFlag"] else [time]


class Results:
    """The steps of each run of a configuration, with the files downloaded for it; each run is made once."""

    def __init__(self, engine):
        self.engine = engine
        self.made = {}

    def __call__(self, path):
        if path not in self.made:
            self.made[path] = [self.run(configuration(path), time) for time in run_times(path)]
        for result in self.made[path]:
            if isinstance(result, Exception):
                raise result
        return self.made[path]

    def run(self, data, time):
        try:
            data = in_directories(data) | {"RefcstBDateProc": f"{time:%Y%m%d%H%M}"}
            files = downloads(data)
            return run_engine(self.engine, data, files), files
        except Exception as exc:  # raised again for each test of the configuration
            return exc


@pytest.fixture(scope="module")
def results(engine):
    return Results(engine)


# ----------------------------------------------------------------------------- file names

#: The parts of forecast file names: cycle day, cycle hour and forecast hour.
FORECAST_NAMES = [re.compile(pattern) for pattern in (
    r"/(?:hrrr|rap|nam|hiresw)\.(\d{8})/(?:\w+/)?\w+\.t(\d\d)z\..*?f(\d\d)\b",
    r"/gfs\.(\d{8})/\d\d/atmos/gfs\.t(\d\d)z\.sfluxgrbf(\d{3})\.",
    r"/blend\.(\d{8})/\d\d/core/blend\.t(\d\d)z\.core\.f(\d{3})\.",
)]
#: The time in names of files of a single time: MRMS, NLDAS, AORC, NWM and CFSv2.
TIME_NAMES = [re.compile(pattern) for pattern in (
    r"_(\d{8})-(\d\d)0000\.grib2\.gz$", r"\.A(\d{8})\.(\d\d)00\.", r"AORC-OWP_(\d{8})(\d\d)", r"/(\d{8})(\d\d)(?:00)?\.LDASIN",
    r"/flxf(\d{8})(\d\d)\.",
)]
#: The last forecast hour of NBM.
NBM_LAST_HOUR = 264
#: Products whose files are not of one time: a file holds many (ERA5, NDFD).
MANY_TIMES = ("ERA5", "NDFD")


def cycle_and_lead(path):
    """The cycle and forecast hour of a file, or None and 0 for a file of a single time that names no cycle."""
    for pattern in FORECAST_NAMES:
        if match := pattern.search(path):
            return dt.datetime.strptime(match[1] + match[2], "%Y%m%d%H"), int(match[3])
    return None, 0


def valid_time(path):
    """The time a file is valid at, from its name."""
    cycle, lead = cycle_and_lead(path)
    if cycle:
        return cycle + lead * HOUR
    for pattern in TIME_NAMES:
        if match := pattern.search(path):
            return dt.datetime.strptime(match[1] + match[2], "%Y%m%d%H")
    raise ValueError(f"no time in {path}")


def interval(path):
    """The time between a product's files, at the forecast hour of ``path``."""
    lead = cycle_and_lead(path)[1]
    if "/gfs." in path:
        return HOUR if lead <= 120 else 3 * HOUR
    if "/blend." in path:
        return HOUR if lead <= 36 else 6 * HOUR
    return 6 * HOUR if "/flxf" in path else HOUR


# ----------------------------------------------------------------------------- tests

def parameters(test, products=False):
    """A parameter for each shipped configuration, or for each product of each."""
    found = []
    for path in SHIPPED_CONFIGS:
        names = [None]
        if products:
            data = configuration(path)
            names = [str(name) for name in [*data["InputForcings"], *(data.get("SuppPcp") or [])]]
        for i, name in enumerate(names):
            label = f"{config_id(path)}/{name}" if name else config_id(path)
            if name == "AORC" and label.startswith("Alaska"):
                continue  # has no source to download it from: test_shipped_config_builds_downloaders
            found.append(pytest.param(*(path, i) if products else (path,), id=label, marks=expected_failure(test, label)))
    return found


@pytest.mark.parametrize("path", parameters("read"))
def test_engine_reads_configuration(engine, monkeypatch, path):
    read_config(engine, monkeypatch, configuration(path))
    assert {"NWM_CONFIG", "NWM_VERSION", "initial_time", "time_step_seconds"} <= configuration(path).keys()  # bmi_model.py


@pytest.mark.parametrize("hours", [264, 264.0, [264]])
def test_supplemental_precipitation_ends_at_its_maximum_hour(engine, monkeypatch, hours):
    data = configuration(next(p for p in SHIPPED_CONFIGS if config_id(p) == "CONUS/GFS_13km/hydrofabric"))
    options = read_config(engine, monkeypatch, data | {"SuppPcpMaxHours": hours})
    options.current_fcst_cycle = start = parse_time(data["RefcstBDateProc"])
    used = []
    for hour in (264, 265):
        options.current_output_date = start + hour * HOUR
        used.append(options.use_data_at_current_time)
    assert used == [True, False]


@pytest.mark.parametrize("path", [p for p in parameters("label") if "Alaska/AORC" not in p.id])
def test_output_has_the_time_of_the_step(results, path):
    for steps, _ in results(path):
        assert [step.label for step in steps] == [step.time for step in steps]


@pytest.mark.parametrize("path,product", parameters("time", products=True))
def test_opened_file_is_valid_at_the_step(results, path, product):
    """The file opened is the first one valid at or after the time of the step."""
    wrong = []
    for steps, _ in results(path):
        for step in steps:
            opened = step.opened[product]
            assert opened is not None, "no file was looked up"
            if product < len(configuration(path)["InputForcings"]) and configuration(path)["InputForcings"][product] in MANY_TIMES:
                continue
            valid = valid_time(opened)
            if product in step.minutes:
                valid = cycle_and_lead(opened)[0] + dt.timedelta(minutes=step.minutes[product])
            if not dt.timedelta(0) <= valid - step.time < interval(opened):
                wrong.append(f"{step.time:%d/%H:%M}: {opened} is for {valid:%d/%H:%M}")
    assert wrong == []


@pytest.mark.parametrize("path,product", parameters("download", products=True))
def test_opened_file_is_downloaded(results, path, product):
    missing = {}
    for steps, files in results(path):
        for step in steps:
            opened = str(step.opened[product])
            if "/blend." in opened and cycle_and_lead(opened)[1] > NBM_LAST_HOUR:
                continue  # the engine goes on with the precipitation of the input forcing
            # NDFD has a file for each field.
            if not any(matches(file, opened.replace("%FIELD%", "*")) for file in files):
                missing[opened] = f"{step.time:%d/%H:%M}"
    assert missing == {}


@pytest.mark.parametrize("name,look_back", [
    ("Alaska/AnA", 120), ("Alaska/AnA", 180), ("Alaska/AnA", 240), ("Alaska/AnA", 1680),
    ("Alaska/extended_AnA", 1440), ("Alaska/extended_AnA", 1920),
])
@pytest.mark.parametrize("minute", [0, 30])
def test_alaska_ana_of_other_windows(engine, name, look_back, minute):
    """Runs of another LookBack, or that do not end on the hour, open downloaded HRRR files valid at each step."""
    data = in_directories(configuration(next(p for p in SHIPPED_CONFIGS if config_id(p) == f"{name}/hydrofabric")))
    for hour in range(24):
        run = data | {"LookBack": look_back, "RefcstBDateProc": f"20230927{hour:02d}{minute:02d}"}
        files = downloads(run)
        steps = run_engine(engine, run, files)
        assert steps and [valid_time(step.opened[0]) for step in steps] == [step.time for step in steps]
        assert {step.opened[0] for step in steps} <= files


@pytest.mark.parametrize("name,offset,horizon", [
    ("CONUS/Short_Range", 60, 1020), ("CONUS/Medium_Range", 360, 14400), ("CONUS/Long_Range", 360, 2880),
    ("CONUS/HRRR_15min", 60, 720),
])
def test_forecast_input_offsets(engine, name, offset, horizon):
    """ForecastInputOffsets is in minutes: the input files are of the cycle that long before the run's."""
    data = in_directories(configuration(next(p for p in SHIPPED_CONFIGS if config_id(p) == f"{name}/hydrofabric")))
    data |= {key: [value] * len(data["InputForcings"]) for key, value in (
        ("ForecastInputOffsets", offset), ("ForecastInputHorizons", horizon))}
    files = downloads(data)
    steps = run_engine(engine, data, files)
    opened = {path for step in steps for path in step.opened}
    assert opened <= files
    assert all(valid_time(step.opened[0]) - step.time < interval(step.opened[0]) for step in steps)
    cycle = parse_time(data["RefcstBDateProc"]) - dt.timedelta(minutes=offset)
    assert all(re.search(rf"\.{cycle:%Y%m%d}/.*(\.t{cycle:%H}z\.|\.{cycle:%Y%m%d%H}\.)", path) for path in opened)


def test_quarter_hour_steps_of_subhourly_hrrr(engine):
    """With a step for each quarter of an hour, each reads the field of its own time."""
    data = in_directories(configuration(next(p for p in SHIPPED_CONFIGS if config_id(p) == "CONUS/HRRR_15min/hydrofabric")))
    files = downloads(data)
    steps = run_engine(engine, data | {"time_step_seconds": 900}, files)
    start, hrrr = parse_time(data["RefcstBDateProc"]), data["InputForcings"].index("HRRRSubhourly")
    assert [step.minutes[hrrr] for step in steps] == [15 * (i + 1) for i in range(48)]
    assert [step.label for step in steps] == [start + dt.timedelta(minutes=step.minutes[hrrr]) for step in steps]
    assert [cycle_and_lead(step.opened[hrrr])[1] for step in steps] == [i // 4 + 1 for i in range(48)]
    assert {step.opened[hrrr] for step in steps} <= files


@pytest.mark.parametrize("name,precipitation", [
    ("CONUS/extended_AnA", "MRMSRadarOnly"), ("CONUS/extended_AnA", "MRMSMultiSensor"), ("Alaska/AnA", "MRMSMultiSensor"),
])
def test_ana_with_other_precipitation(engine, name, precipitation):
    """Precipitation products of AnA runs that no shipped configuration has."""
    data = configuration(next(p for p in SHIPPED_CONFIGS if config_id(p) == f"{name}/hydrofabric"))
    data = in_directories(data | {"SuppPcp": [precipitation], "SuppPcpDirectories": ["/x"]})
    files = downloads(data)
    steps = run_engine(engine, data, files)
    assert [valid_time(step.opened[-1]) for step in steps] == [step.time for step in steps]
    assert {step.opened[-1] for step in steps} <= files


@pytest.mark.parametrize("grid", ["gridded_test", "hydrofabric", "unstructured"])
def test_missing_rap_and_hrrr_files_are_named(engine, monkeypatch, grid):
    """Without the files, the engine names those it expects, and goes on where they are not mandatory."""
    errors = []
    monkeypatch.setattr(engine.err_handler, "log_critical", lambda options, _: errors.append(options.errMsg))
    data = in_directories(configuration(next(p for p in SHIPPED_CONFIGS if config_id(p) == f"CONUS/extended_AnA/{grid}")))
    assert len(run_engine(engine, data | {"InputMandatory": [0, 0]}, set())) == 28 and errors == []
    run_engine(engine, data | {"InputMandatory": [1, 1]}, set())
    assert errors[0] == "Expected input file: /0/*.20230821/*12z*01.grib2 not found."


@pytest.mark.parametrize("path,product", [p for p in parameters("rap", products=True) if p.id.endswith("/RAP")])
def test_rap_file_has_radiation(results, path, product):
    """Of the two files of the RAP 13 km grid, only bgrb has DSWRF and DLWRF."""
    assert {bool(re.search("awp130bgrb", str(step.opened[product]))) for steps, _ in results(path) for step in steps} == {True}


def three_hourly(time):
    return time - time.hour % 3 * HOUR


def nam_cycle(time):
    """The 6-hourly cycle, giving forecast hours of at least 4, that the first hour of an AnA run has."""
    return time - (time.hour % 6 + (6 if time.hour % 6 < 4 else 0)) * HOUR


#: The cycle whose files the operational NWM uses for a product, given the time of a step and RefcstBDateProc,
#: where it is not the cycle at RefcstBDateProc. Alaska is as in the NCAR Alaska forcing engine configurations
#: of 2021-03-10 (slides 5, 6 and 13-20). These were confirmed by matching operational forcing files to the
#: products' files: Alaska and CONUS of December 2026, Hawaii and Puerto Rico of September 2023 (except for RAP).
OPERATIONAL_CYCLE = {
    "Alaska/AnA/*/HRRR*": lambda time, end: three_hourly(end) - 6 * HOUR,
    "Alaska/extended_AnA/*/HRRR*": lambda time, end: three_hourly(time) - 6 * HOUR,
    "Alaska/Short_Range/*": lambda time, start: three_hourly(start) - 3 * HOUR,
    "CONUS/extended_AnA/*/HRRR": lambda time, end: time - HOUR,
    "CONUS/extended_AnA/*/RAP": lambda time, end: time - HOUR,
    "*/extended_AnA/*/NAMNest": lambda time, end: nam_cycle(end - 2 * HOUR),
}


@pytest.mark.parametrize("path,product", parameters("cycle", products=True))
def test_opened_file_is_of_the_operational_cycle(request, results, path, product):
    label = request.node.callspec.id
    expected = next((cycle for pattern, cycle in OPERATIONAL_CYCLE.items() if fnmatch.fnmatchcase(label, pattern)),
                    lambda time, start: start)
    wrong = set()
    for (steps, _), end in zip(results(path), run_times(path)):
        for step in steps:
            cycle, lead = cycle_and_lead(str(step.opened[product]))
            assert step.opened[product] is not None, "no file was looked up"
            if cycle not in (None, expected(step.time, end)):
                wrong.add(f"{step.time:%d/%H:%M}: {cycle:%d/%HZ} f{lead:02d}, not {expected(step.time, end):%d/%HZ}")
    assert wrong == set()


#: Cycles of the operational NWM: hours of the day, and the hours of forecast or lookback of each. From the
#: forcing files in the noaa-nwm-pds bucket in December 2026.
EVERY_HOUR = range(24)
SIX_HOURLY = (0, 6, 12, 18)
OPERATIONS = {
    "Alaska/AnA": dict.fromkeys(EVERY_HOUR, 3),
    "Alaska/extended_AnA": {20: 32},
    "Alaska/Short_Range": {0: 15, 3: 45, 6: 15, 9: 45, 12: 15, 15: 45, 18: 15, 21: 45},
    "Alaska/Medium_Range": dict.fromkeys(SIX_HOURLY, 240),
    "Alaska/Medium_Range_Blend": dict.fromkeys(SIX_HOURLY, 240),
    "CONUS/extended_AnA": {16: 28},
    "CONUS/Short_Range": dict.fromkeys(EVERY_HOUR, 18),
    "CONUS/Medium_Range": dict.fromkeys(SIX_HOURLY, 240),
    "CONUS/Medium_Range_Blend": dict.fromkeys(SIX_HOURLY, 240),
    "CONUS/Long_Range": dict.fromkeys(SIX_HOURLY, 720),
    # Operations have no extended AnA for these; the configurations are of the regular one.
    "Hawaii/extended_AnA": dict.fromkeys(EVERY_HOUR, 3),
    "Puerto_Rico/extended_AnA": dict.fromkeys(EVERY_HOUR, 3),
    "Hawaii/Short_Range": {0: 48, 12: 48},
    "Puerto_Rico/Short_Range": dict.fromkeys(SIX_HOURLY, 48),
}


@pytest.mark.parametrize("path", [p for p in parameters("operations") if p.id.rpartition("/")[0] in OPERATIONS])
def test_configuration_is_an_operational_cycle(path):
    data = configuration(path)
    length = data["LookBack"] if data["AnAFlag"] else max(data["ForecastInputHorizons"])
    cycles = OPERATIONS[config_id(path).rpartition("/")[0]]
    hour = parse_time(data["RefcstBDateProc"]).hour
    assert hour in cycles and length / 60 == cycles[hour]
