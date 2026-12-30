from __future__ import annotations

import argparse
import logging
import math
import sys
import typing
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from config_models import ForcingExtractionConfig
from Forcing_Extraction_Scripts.forecast_download_base import (
    DownloadError,
    ForecastDownloader,
    Region,
    configure_logging,
)
from Forcing_Extraction_Scripts import sources
from NextGen_Forcings_Engine.forcing_sources import (
    DataSource,
    ForcingKey,
    ForcingProduct,
    Variant,
    find_product,
    nwm_geogrid_region,
)

LOG = logging.getLogger(__name__)

Downloader = type[ForecastDownloader]


def _input(name: str, region: Region | None = None) -> ForcingProduct:
    return find_product(ForcingKey.INPUT_FORCINGS, name, region)


def _supp(name: str, region: Region | None = None) -> ForcingProduct:
    return find_product(ForcingKey.SUPP_PCP, name, region)


CONUS, ALASKA, HAWAII, PUERTO_RICO = Region.CONUS, Region.ALASKA, Region.HAWAII, Region.PUERTO_RICO

#: Products downloaded in forecast runs (AnAFlag 0), each by its downloader (sources.downloader_for),
#: for the product's region or, for a product not tied to one, for the configured Region.
FORECAST_PRODUCTS: tuple[ForcingProduct, ...] = (
    _input("NLDAS2", CONUS),
    _input("AORC", CONUS),
    _input("ERA5"),
    _input("NWMV3Retrospective"),
    _input("GFS"),
    _input("GFS/0p25"),
    _input("HRRR", CONUS),
    _input("RAP", CONUS),
    _input("CFSv2"),
    _input("HiResWARW", HAWAII),
    _input("NAMNest", HAWAII),
    _input("NAMNest", PUERTO_RICO),
    _input("NAMNest", ALASKA),
    _input("NAMNest/RadiationOnly", HAWAII),
    _input("NAMNest/RadiationOnly", PUERTO_RICO),
    _input("HiResWARW", PUERTO_RICO),
    _input("HRRR", ALASKA),
    _input("NBM", CONUS),
    _input("NDFD", CONUS),
    _input("HRRRSubhourly", CONUS),
    _supp("HiResWARW", HAWAII),
    _supp("HiResWARW", PUERTO_RICO),
    _supp("NBM", CONUS),
    _supp("NBM", ALASKA),
    _supp("StageIV", ALASKA),
    _supp("StageIV", CONUS),
    _supp("MRMSPrecipFlag"),
    _supp("MRMSPrecipRate"),
    _supp("NBM", PUERTO_RICO),
)

#: Products downloaded in Analysis and Assimilation runs (AnAFlag 1).
ANA_PRODUCTS: tuple[ForcingProduct, ...] = (
    _input("HRRR", CONUS),
    _input("RAP", CONUS),
    _input("NAMNest", HAWAII),
    _input("NAMNest", PUERTO_RICO),
    _input("HRRR", ALASKA),
    _input("HRRR/AnA", ALASKA),
    _input("HRRR/ExtAnA", ALASKA),
    _input("NBM", CONUS),
    _input("HRRRSubhourly", CONUS),
    _supp("MRMSRadarOnly", CONUS),
    _supp("MRMSMultiSensor", CONUS),
    _supp("MRMSMultiSensor", PUERTO_RICO),
    _supp("MRMSMultiSensor", HAWAII),
    _supp("NBM", CONUS),
    _supp("NBM", ALASKA),
    _supp("MRMSMultiSensor", ALASKA),
    _supp("StageIV", ALASKA),
    _supp("StageIV", CONUS),
    _supp("MRMSPrecipFlag"),
    _supp("MRMSPrecipRate"),
    _supp("NBM", PUERTO_RICO),
    _supp("MRMSPrecipRate/SubhourlyCycling", CONUS),
)

#: Products read as one comma-joined "<first dir>,<second dir>" SuppPcp input, with the downloader
#: and local layout of the second directory: Stage IV with MRMS MultiSensor.
SECOND_DIR_SRC: dict[ForcingProduct, tuple[Downloader, str]] = {
    _supp("StageIV", ALASKA): (sources.MRMSMultiSensorDownloader, sources.MRMSMultiSensorDownloader.LAYOUT_STAGE4_BLEND),
    _supp("StageIV", CONUS): (sources.MRMSMultiSensorDownloader, sources.MRMSMultiSensorDownloader.LAYOUT_STAGE4_BLEND),
}

#: Sources of products no downloader fetches, whose files the engine reads from a directory filled
#: outside the extraction: CustomHourly (supplied by the user) and MRMS liquid water fraction (not
#: published by MRMS). A configuration naming them is not an error; they are left out of the downloads.
SUPPLIED_LOCALLY: frozenset[DataSource] = frozenset({DataSource.CUSTOM_HOURLY, DataSource.MRMS_LIQUID_WATER_FRACTION})

HRRR_ALASKA = _input("HRRR", ALASKA)
NBM_ALASKA = _supp("NBM", ALASKA)
#: Hourly MRMS MultiSensor QPE, which sub-hourly MRMS cycling also needs for bias correction.
HOURLY_MRMS = _supp("MRMSMultiSensor", CONUS)


@dataclass
class ExtractionJob:
    """One downloader invocation."""

    product: ForcingProduct
    downloader: Downloader
    region: Region | None
    out_dir: str
    horizon_minutes: int | None = None
    local_layout: str | None = None
    #: The product's InputMandatory or SuppPcpMandatory value: whether the engine stops without its files.
    mandatory: bool = True
    #: The product's ForecastInputOffsets or SuppPcpInputOffsets value, in minutes.
    offset: int = 0

    @property
    def label(self) -> str:
        """The source and region, e.g. ``HRRR[Alaska]`` or ``GFS``."""
        return self.downloader.label(self.region)


def _supp_dirs(cfg: ForcingExtractionConfig) -> list[str]:
    raw = cfg.supp_precip_dirs
    if isinstance(raw, str):
        return [raw] if raw.strip() else []
    return list(raw or [])


def build_jobs(cfg: ForcingExtractionConfig) -> list[ExtractionJob]:
    """
    Translate a configuration into the list of downloader invocations it needs.

    Raises ValueError, naming every problem, if any product the configuration asks for cannot be
    downloaded.
    """
    problems: list[str] = []
    jobs = _collect_jobs(cfg, problems)
    if problems:
        raise ValueError("Cannot download every product the configuration asks for:\n  " + "\n  ".join(problems))
    return jobs


def _offset(offsets: list[int] | None, i: int) -> int:
    """The offset of product ``i``: 0 if the configuration gives none for it."""
    return offsets[i] if offsets is not None and i < len(offsets) else 0


def _mandatory(flags: list[int] | None, i: int) -> bool:
    """Whether product ``i`` is mandatory: its flag is 1, or the configuration gives none for it."""
    return flags is None or i >= len(flags) or flags[i] != 0


def _collect_jobs(cfg: ForcingExtractionConfig, problems: list[str]) -> list[ExtractionJob]:
    ana = cfg.ana_flag == 1
    products, other_products = (ANA_PRODUCTS, FORECAST_PRODUCTS) if ana else (FORECAST_PRODUCTS, ANA_PRODUCTS)
    mode, other_mode = ("AnA", "forecast") if ana else ("forecast", "AnA")
    horizons = list(cfg.fcst_input_horizons)
    jobs: list[ExtractionJob] = []

    def add(product: ForcingProduct, out_dir: str, horizon: int | None, mandatory: bool,
            downloader: Downloader | None = None, local_layout: str | None = None, offset: int = 0) -> None:
        if downloader is None and product in products:
            downloader = sources.downloader_for(product, ana)
        if downloader is None and product.source in SUPPLIED_LOCALLY:
            LOG.info("%s (%s %s) is not downloaded; its files are supplied locally, in %s.",
                     product, product.key, product.number, out_dir)
            return
        if downloader is None:
            why = (f"is downloaded only in {other_mode} runs, and AnAFlag is {cfg.ana_flag}"
                   if product in other_products else "has no source to download it from")
            problems.append(f"{product} ({product.key} {product.number}) {why}.")
            return
        region = product.region
        if region is None and None not in downloader.REGIONS:
            # A product not tied to one region is fetched for the configuration's: its Region, or for
            # NWM input the domain of NWM_Geogrid, as the engine reads it.
            region = cfg.region
            if product.source is DataSource.NWM_V3_RETROSPECTIVE and cfg.nwm_geogrid:
                domain = nwm_geogrid_region(cfg.nwm_geogrid)
                if region not in (None, domain):
                    raise ValueError(f"NWM_Geogrid {cfg.nwm_geogrid!r} is for {domain}, not the configured Region {region}.")
                region = domain
            if region is None:
                problems.append(f"{product.key} {product.name or product.number} is not tied to a region "
                                "and the configuration has no Region.")
                return
        jobs.append(ExtractionJob(product, downloader, region, out_dir, horizon, local_layout, mandatory, offset))

    if len(cfg.input_force_dirs) < len(cfg.input_forcings):
        raise ValueError("InputForcingDirectories must have one entry per InputForcings value.")
    for i, product in enumerate(cfg.input_forcings):
        add(product, cfg.input_force_dirs[i], horizons[i] if i < len(horizons) else None,
            _mandatory(cfg.input_mandatory, i), offset=_offset(cfg.fcst_input_offsets, i))

    supp = list(cfg.supp_precip_forcings)
    if not supp:
        return jobs
    supp_dirs = _supp_dirs(cfg)
    supp_horizon = horizons[0] if horizons else None

    joined = [p for p in supp if p in SECOND_DIR_SRC]
    if joined:
        # The engine reads these as one comma-joined "<first dir>,<second dir>" input (config.py),
        # so they are only supported as the sole SuppPcp option.
        (product,) = joined
        if len(supp) != 1 or not supp_dirs:
            raise ValueError(f"SuppPcp {product.name} must be the only SuppPcp option and needs a directory.")
        mandatory = _mandatory(cfg.supp_precip_mandatory, 0)
        add(product, supp_dirs[0], supp_horizon, mandatory)
        if len(supp_dirs) > 1:
            downloader, layout = SECOND_DIR_SRC[product]
            add(product, supp_dirs[1], supp_horizon, mandatory, downloader=downloader, local_layout=layout)
        else:
            problems.append(f"{product} needs a second SuppPcpDirectories entry, for its MRMS MultiSensor files.")
        return jobs

    if len(supp_dirs) < len(supp):
        raise ValueError("SuppPcpDirectories must have one entry per SuppPcp value.")
    for i, (product, out_dir) in enumerate(zip(supp, supp_dirs)):
        mandatory = _mandatory(cfg.supp_precip_mandatory, i)
        if product.variant is Variant.SUBHOURLY_CYCLING:
            # Sub-hourly MRMS cycling also needs hourly MultiSensor MRMS for bias correction.
            add(product, f"{out_dir}/MRMS_SubHourly", supp_horizon, mandatory)
            add(HOURLY_MRMS, f"{out_dir}/MRMS_Hourly", supp_horizon, mandatory,
                local_layout=sources.MRMSMultiSensorDownloader.LAYOUT_DATED)
        else:
            add(product, out_dir, supp_horizon, mandatory, offset=_offset(cfg.supp_input_offsets, i))
    return jobs


#: Sources of which a forecast run reads an earlier cycle, by the product's offset (core/time_handling.py).
OFFSET_SOURCES: frozenset[DataSource] = frozenset({
    DataSource.CFSV2, DataSource.GFS, DataSource.HRRR, DataSource.HRRR_SUBHOURLY, DataSource.NAM_NEST, DataSource.NBM, DataSource.RAP})


def forecast_cycle(cfg: ForcingExtractionConfig, job: ExtractionJob) -> datetime:
    """The cycle of a product that the engine reads in a forecast run."""
    cycle = cfg.b_date_proc - timedelta(minutes=job.offset if job.product.source in OFFSET_SOURCES else 0)
    if job.product == HRRR_ALASKA:
        cycle -= timedelta(hours=cycle.hour % 3)
    elif job.product == NBM_ALASKA and cfg.fcst_freq == 180:
        cycle -= timedelta(hours=3)
    return cycle


def engine_ana_begin(cfg: ForcingExtractionConfig) -> datetime:
    """The engine's b_date_proc for an AnA run: core/time_handling.py calculate_lookback_window."""
    d_lookback = cfg.b_date_proc - timedelta(minutes=cfg.look_back - cfg.output_freq)
    step = math.ceil((d_lookback.hour * 60 + d_lookback.minute) / cfg.fcst_freq)
    begin = datetime(d_lookback.year, d_lookback.month, d_lookback.day) + timedelta(minutes=cfg.fcst_freq * step)
    return begin + timedelta(minutes=cfg.fcst_shift) if cfg.fcst_shift > 0 else begin


def engine_ana_steps(cfg: ForcingExtractionConfig) -> tuple[datetime, int]:
    """The first hour an AnA run processes, and how many (hourly) steps it takes."""
    begin = engine_ana_begin(cfg)
    span = cfg.b_date_proc - begin
    return begin, math.floor((span.days * 1440 + span.seconds / 60) / cfg.fcst_freq) + 1


def validate(cfg: ForcingExtractionConfig) -> None:
    """Reject configurations the extraction cannot interpret."""
    if cfg.ana_flag not in (0, 1):
        raise ValueError(f"AnAFlag must be 0 or 1, got {cfg.ana_flag!r}.")
    if cfg.ana_flag == 1 and cfg.look_back < 60:
        raise ValueError(f"LookBack must be at least 60 minutes for an AnA run, got {cfg.look_back!r}.")
    for key, flags, products in (("InputMandatory", cfg.input_mandatory, cfg.input_forcings),
                                 ("SuppPcpMandatory", cfg.supp_precip_mandatory, cfg.supp_precip_forcings)):
        if flags is None or not products:
            continue
        if len(flags) != len(products):
            raise ValueError(f"{key} must have one value per product, got {len(flags)} for {len(products)}.")
        if any(flag not in (0, 1) or isinstance(flag, bool) for flag in flags):
            raise ValueError(f"{key} values must be 0 or 1, got {flags!r}.")


def make_downloader(cfg: ForcingExtractionConfig, job: ExtractionJob) -> ForecastDownloader:
    """Instantiate the downloader for one job, with the processing window the engine run needs."""
    refcstbdate: datetime = cfg.b_date_proc
    if cfg.ana_flag == 0:
        look_back_hours = 1
        cycle = forecast_cycle(cfg, job)
        start_time = cycle + timedelta(hours=1)
        subhourly_avg = False
        # The horizon is from RefcstBDateProc.
        max_forecast_hour = (math.ceil((refcstbdate - cycle) / timedelta(hours=1) + job.horizon_minutes / 60)
                             if job.horizon_minutes else None)
    else:
        look_back_hours = int(cfg.look_back / 60) + 1
        # Sub-hourly MRMS cycling averages sub-hourly rates into hours, and needs an hour more of both.
        subhourly_avg = (any(p.variant is Variant.SUBHOURLY_CYCLING for p in cfg.supp_precip_forcings)
                         and job.product in (*cfg.supp_precip_forcings, HOURLY_MRMS)
                         and job.product.source in (DataSource.MRMS_PRECIP_RATE, DataSource.MRMS_MULTISENSOR))
        if subhourly_avg:
            look_back_hours += 1
        start_time = refcstbdate + timedelta(hours=1) + job.downloader.ana_window_shift
        max_forecast_hour = None

    options: dict[str, typing.Any] = {"local_layout": job.local_layout} if job.local_layout is not None else {}
    if cfg.ana_flag == 1 and job.downloader.takes_processed_hours(job.region):
        # Alaska HRRR and the NAM nests: their downloaders take the hours the run processes as their window.
        begin, look_back_hours = engine_ana_steps(cfg)
        start_time = begin + timedelta(hours=look_back_hours)

    ens_number = cfg.cfsv2EnsMember
    return job.downloader(
        region=job.region,
        out_dir=job.out_dir,
        start_time=start_time,
        lookback_hours=look_back_hours,
        cleanback_hours=0,
        lagback_hours=0,
        ens_number=int(ens_number) if ens_number not in ("", None) else None,
        max_download_attempts=cfg.max_download_attempts,
        download_attempt_interval=cfg.download_attempt_interval,
        check_file_availability=cfg.check_file_availability,
        subhourly_avg=subhourly_avg,
        max_forecast_hour=max_forecast_hour,
        mandatory=job.mandatory,
        **options,
    )


def retrieve_forcing(cfg: ForcingExtractionConfig) -> None:
    """
    Download the forcing data a configuration needs, or check that it is available.

    Every product is attempted. One whose files cannot all be downloaded, or are not all available,
    is treated as the engine treats it: a product it runs on without (InputMandatory or
    SuppPcpMandatory 0) is reported with a warning; any other ends the run, once every product has
    been attempted, with a DownloadError naming each.
    """
    validate(cfg)
    checking = cfg.check_file_availability == 1
    failed: list[str] = []
    for job in build_jobs(cfg):
        downloader = make_downloader(cfg, job)
        try:
            if downloader.run():
                continue
            problem = ("files are missing upstream" if checking else
                       f"{len(downloader.failures)} download(s) failed")
        except DownloadError as exc:
            problem = str(exc)
        name = str(job.product) if job.label == str(job.product) else f"{job.product} ({job.label})"
        if job.mandatory:
            failed.append(f"{name}: {problem}")
        else:
            LOG.warning("%s is not mandatory, and the engine runs without the missing files: %s", name, problem)

    if failed:
        raise DownloadError("Mandatory products are incomplete:\n  " + "\n  ".join(failed))


def main() -> None:
    """Download forecast forcing data using CLI YAML config input."""
    configure_logging()
    parser = argparse.ArgumentParser(description="Download forecast forcing data")
    parser.add_argument("cfg", type=Path, help="Path to YAML config file")
    args = parser.parse_args()

    try:
        cfg: ForcingExtractionConfig = ForcingExtractionConfig.from_yaml_file(args.cfg)
        retrieve_forcing(cfg)
    except (DownloadError, ValueError) as exc:
        LOG.error("%s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
