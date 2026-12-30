from __future__ import annotations

import dataclasses
import os
import pathlib
import typing
import yaml
import datetime

from NextGen_Forcings_Engine.forcing_sources import (
    ForcingKey,
    ForcingProduct,
    Region,
    config_region,
    resolve_products,
)


@dataclasses.dataclass
class ConfigOptionsSubset:
    """Subset of Forcings Engine configuration options required for mesh creation."""

    Geopackage: str
    GeogridIn: str
    Parquet_Path: typing.Optional[str] = dataclasses.field(default=None)

    def __post_init__(self) -> None:
        if self.Parquet_Path is not None:
            cleaned_path = str(self.Parquet_Path).strip()
            if not cleaned_path or not os.path.isfile(cleaned_path):
                print(
                    f"NOTICE: Parquet file '{self.Parquet_Path}' is empty or does not exist. "
                    "Setting Parquet_Path to None; bias correction and downscaling methods will not be applied "
                    "in the NextGen Forcings Engine BMI workflow unless a valid parquet file is prescribed."
                )
                self.Parquet_Path = None
            else:
                self.Parquet_Path = cleaned_path

    @classmethod
    def from_yaml_file(cls, path: pathlib.Path | str) -> typing.Self:
        """Instantiate ConfigOptionsSubset directly from a YAML config file."""
        with open(path, "r", encoding="utf-8") as yaml_file:
            loaded_data = yaml.safe_load(yaml_file) or {}
            return cls.from_dict(loaded_data)

    @classmethod
    def from_dict(cls, data: dict[str, typing.Any]) -> typing.Self:
        """Extract and initialize only the fields defined in this dataclass with alias resolution."""
        parquet_val = None
        for key in ("Parquet_Path", "parquet_path", "Parquet", "parquet"):
            if key in data and data[key] is not None:
                parquet_val = data[key]
                break

        data["Parquet_Path"] = parquet_val

        field_names: set[str] = {
            field.name for field in dataclasses.fields(cls) if field.init
        }
        relevant_data: dict[str, typing.Any] = {
            key: value for key, value in data.items() if key in field_names
        }
        return cls(**relevant_data)


@dataclasses.dataclass
class ForcingExtractionConfig:
    """Strongly typed configuration options for operational forcing extraction."""

    b_date_proc: datetime.datetime
    #: Products, given as numbers or names and resolved for the region when the configuration is made.
    input_forcings: list[ForcingProduct]
    supp_precip_forcings: list[ForcingProduct]
    input_force_dirs: list[str]
    supp_precip_dirs: typing.Optional[list[str]]
    fcst_input_horizons: list[int]
    cfsv2EnsMember: typing.Optional[typing.Union[int, str]]
    ana_flag: int
    look_back: int
    max_download_attempts: int = 10
    download_attempt_interval: int = 10
    check_file_availability: int = 0
    #: Region of interest, or None if the configuration names none.
    region: typing.Optional[Region] = None
    #: Minutes between output steps, between forecast cycles, and forecast cycle offset.
    output_freq: int = 60
    fcst_freq: int = 60
    fcst_shift: int = 0
    #: NWM_Geogrid, whose domain is the region of NWM input.
    nwm_geogrid: typing.Optional[str] = None
    #: InputMandatory and SuppPcpMandatory, one value per product: 1 where the engine stops without the
    #: product's files, 0 where it runs on without them. None where the configuration gives none.
    input_mandatory: typing.Optional[list[int]] = None
    supp_precip_mandatory: typing.Optional[list[int]] = None
    #: ForecastInputOffsets and SuppPcpInputOffsets, one value per product: minutes by which a forecast run
    #: reads an earlier cycle. None where the configuration gives none.
    fcst_input_offsets: typing.Optional[list[int]] = None
    supp_input_offsets: typing.Optional[list[int]] = None

    def __post_init__(self) -> None:
        if self.region is not None:
            self.region = Region.parse(self.region)
        self.input_forcings = resolve_products(self.input_forcings, ForcingKey.INPUT_FORCINGS, self.region)
        self.supp_precip_forcings = resolve_products(self.supp_precip_forcings, ForcingKey.SUPP_PCP, self.region)

    @classmethod
    def from_yaml_file(cls, path: pathlib.Path | str) -> typing.Self:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
            return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, typing.Any]) -> typing.Self:
        raw_bdate = data.get("RefcstBDateProc")
        if isinstance(raw_bdate, int):
            raw_bdate = str(raw_bdate)
        if isinstance(raw_bdate, str):
            try:
                b_date = datetime.datetime.strptime(raw_bdate, "%Y-%m-%d %H:%M:%S")
            except ValueError:
                b_date = datetime.datetime.strptime(raw_bdate, "%Y%m%d%H%M")
        else:
            b_date = raw_bdate
        region = config_region(data)
        return cls(
            b_date_proc=b_date,
            input_forcings=list(data.get("InputForcings", [])),
            supp_precip_forcings=list(data.get("SuppPcp", [])),
            input_force_dirs=list(data.get("InputForcingDirectories", [])),
            supp_precip_dirs=data.get("SuppPcpDirectories"),
            fcst_input_horizons=list(data.get("ForecastInputHorizons", [])),
            cfsv2EnsMember=data.get("cfsEnsNumber"),
            ana_flag=int(data.get("AnAFlag", 0)),
            look_back=int(data.get("LookBack", 0)),
            max_download_attempts=int(data.get("max_download_attempts", 10)),
            download_attempt_interval=int(data.get("download_attempt_interval", 10)),
            check_file_availability=int(data.get("check_file_availability", 0)),
            region=region,
            output_freq=int(data.get("OutputFrequency", 60)),
            fcst_freq=int(data.get("ForecastFrequency", 60)),
            fcst_shift=int(data.get("ForecastShift", 0)),
            nwm_geogrid=data.get("NWM_Geogrid"),
            input_mandatory=_flags(data.get("InputMandatory")),
            supp_precip_mandatory=_flags(data.get("SuppPcpMandatory")),
            fcst_input_offsets=_flags(data.get("ForecastInputOffsets")),
            supp_input_offsets=_flags(data.get("SuppPcpInputOffsets")),
        )


def _flags(value: typing.Any) -> typing.Optional[list[int]]:
    """An option with a value for each product, such as InputMandatory, as a list, or None if not given."""
    if value is None:
        return None
    return list(value) if isinstance(value, list) else [value]
