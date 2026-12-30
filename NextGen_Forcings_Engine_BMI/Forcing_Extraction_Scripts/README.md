# Forcing Extraction Workflow

The `Forcing_Extraction_Scripts` subsystem provides modular downloaders for retrieving and staging atmospheric and hydrologic model forcing data required by the National Water Model v4 (NWMv4) NextGen framework.

---

## Architecture Overview

There is one downloader class per source (model or observation product), in `sources/`, and each class is parameterized over the regions it covers:

| Module | Classes | Regions |
|:---|:---|:---|
| `sources/gfs.py` | `GFSDownloader` | none (global) |
| `sources/aorc.py` | `AORCDownloader` (zarr to hourly NetCDF; needs xarray, zarr, s3fs, netCDF4) | CONUS |
| `sources/cfs.py` | `CFSv2Downloader` | none (global) |
| `sources/era5.py` | `ERA5Downloader` (CDS API; needs cdsapi with a CDS key, xarray, netCDF4) | CONUS, Alaska, Hawaii, Puerto Rico, Guam |
| `sources/hrrr.py` | `HRRRDownloader`, `HRRRAnADownloader`, `HRRRSubhourlyDownloader`, `HRRRSubhourlyAnADownloader` | CONUS, Alaska |
| `sources/hrrr.py` | `HRRRExtAnADownloader` | Alaska |
| `sources/rap.py` | `RAPDownloader`, `RAPAnADownloader` | CONUS, Alaska, Hawaii, Puerto Rico |
| `sources/nam.py` | `NAMNestDownloader`, `NAMNestAnADownloader` | CONUS, Alaska, Hawaii, Puerto Rico |
| `sources/hiresw.py` | `HiResWARWDownloader` | Hawaii, Puerto Rico, Guam |
| `sources/nbm.py` | `NBMDownloader`, `NBMAnADownloader` | CONUS, Alaska, Hawaii, Puerto Rico, Guam |
| `sources/ndfd.py` | `NDFDDownloader` | CONUS, Alaska, Hawaii, Puerto Rico, Guam (no QPF) |
| `sources/nldas.py` | `NLDAS2Downloader` (Earthdata Login) | CONUS |
| `sources/nwm_v3_retrospective.py` | `NWMV3RetrospectiveDownloader` | CONUS, Alaska, Hawaii, Puerto Rico |
| `sources/stage_iv.py` | `StageIVDownloader` | CONUS (hourly), Alaska (6-hourly), Puerto Rico (hourly) |
| `sources/mrms.py` | `MRMSMultiSensorDownloader`, `MRMSRadarOnlyDownloader`, `MRMSPrecipRateDownloader` | CONUS, Alaska, Hawaii, Puerto Rico, Guam |

A class covers every region its source is published for upstream, whether or not a forcing identifier uses it yet; the tables below list the combinations that are registered.

Each class lists its regions in `REGIONS`, a mapping from `Region` (`CONUS`, `ALASKA`, `HAWAII`, `PUERTO_RICO`, `GUAM`) to what differs for that region: directory and file-name tags, cycle hours, and so on. A downloader is constructed with a required `region=...` argument and reads its region's settings from `self.domain`; a region the source does not cover is rejected. The global models (GFS, CFSv2) have no regional variants and take `region=None`. Analysis and Assimilation (AnA) variants are separate classes from the forecast ones. The tables in `forcing_extraction.py` map each forcing identifier to a `(downloader class, Region)` pair, with `None` as the region of a global model.

All downloaders inherit from `ForecastDownloader` (`forecast_download_base.py`), establishing a standard lifecycle across datasets:
1. **Cycle Window Evaluation**: Computes lookback/lagback windows aligned to model operational cadences, optionally limited to the configured forecast horizon.
2. **Cleanup**: Removes data of cycles older than the window (standalone runs only; never data the window needs).
3. **Download**: Fetches each needed file with retries and timeouts, verifies the byte count (and the MD5 when the ETag is a plain MD5), and publishes it atomically. Interrupted transfers resume with `Range`/`If-Range`.
4. **Availability Verification** (`check_file_availability: 1`): Sends `HTTP HEAD` requests instead of downloading and classifies each file as missing upstream, not downloaded, current, changed upstream, size mismatch, or without stored validators.

### Mandatory products

`forcing_extraction.py` treats a product whose files cannot all be downloaded, or are not all available upstream, as the engine treats its missing files, by its `InputMandatory` or `SuppPcpMandatory` value:

- **0** (the engine runs on without the files): the files that can be downloaded are, and the rest are reported with a warning.
- **1**, or no value given: the product's download stops at its first failure. The other products are still downloaded, and the run then fails, listing every mandatory product that is incomplete.

Stage IV and its MRMS MultiSensor files (`supp11`, `supp12`), and sub-hourly MRMS with its hourly MRMS, take the value of their `SuppPcp` entry.

### Change detection

Each downloaded file gets a sidecar `.<name>.meta.json` recording the upstream `ETag`, `Last-Modified` and size. On later runs:

- **Products rewritten upstream** (`mutable_upstream`: Stage IV, whose analyses are re-issued about 24 h after valid time, and NDFD) are revalidated with `If-None-Match` / `If-Modified-Since`; a `304 Not Modified` keeps the local file, a `200` replaces it. NDFD stores validators per valid-period part.
- **Other products** are not requested again unless the local size disagrees with the recorded size. `--revalidate` forces conditional requests for them too.
- If an existing file cannot be revalidated (for example the server is down, or NDFD now holds an issuance from another cycle), the existing file is kept.
- A `404` for a cycle more than 48 h old is final and is not retried.

File modification times are set from `Last-Modified`.

`FixedFileDownloader` is the base of the observation products (MRMS, Stage IV), which have one or more fixed files per hour. NDFD additionally concatenates its valid-period bins into one GRIB2 file per field.

A failed download raises `DownloadError`; the standalone command line and `forcing_extraction.py` exit with status 1.

---

## Registered Forecast Forcing Datasets (`AnAFlag: 0`)

Listed in `FORECAST_PRODUCTS` in `NextGen_Forcings_Engine_BMI/forcing_extraction.py`; each product is fetched by the downloader named after it (`sources.downloader_for`). Downloads are limited to the hours needed for `ForecastInputHorizons`.

| Forcing ID | Region | Model / Product | Downloader class | Source Endpoint | Forecast Hours Available |
|:---:|:---|:---|:---|:---|:---:|
| **1** | CONUS | NLDAS-2 forcing, version 2.0 NetCDF (the engine still reads the retired 002 GRIB) | `NLDAS2Downloader` | NASA GES DISC HTTPS, Earthdata Login | hours of the run |
| **3** | (global) | GFS | `GFSDownloader` | AWS S3 (`noaa-gfs-bdp-pds`) | 1-384 |
| **5** | CONUS | HRRR | `HRRRDownloader` | AWS S3 (`noaa-hrrr-bdp-pds`) | 0-48 (00/06/12/18Z), 0-18 otherwise |
| **6** | CONUS | RAP (`pgrb` and `bgrb`) | `RAPDownloader` | AWS S3 (`noaa-rap-pds`) | 0-51 (03/09/15/21Z), 0-18 otherwise |
| **7** | (global) | CFSv2 (members 01-04) | `CFSv2Downloader` | AWS S3 (`noaa-cfs-pds`) | 0-720, 6-hourly |
| **8** | Hawaii | HIRESW WRF-ARW | `HiResWARWDownloader` | NOMADS HTTPS | 1-48 |
| **9** | (global) | GFS (read as the 0.25-degree product; same files as 3) | `GFSDownloader` | AWS S3 (`noaa-gfs-bdp-pds`) | 1-384 |
| **12** | CONUS | AORC v1.1, hourly `AORC-OWP_YYYYMMDDHH[z].nc4` converted from the yearly zarr stores | `AORCDownloader` | AWS S3 (`noaa-nws-aorc-v1-1-1km`) | hours of the run |
| **13** | Hawaii | NAM Nest Hawaii | `NAMNestDownloader` | AWS S3 (`noaa-nam-pds`) | 1-60 |
| **14** | Puerto Rico | NAM Nest Puerto Rico | `NAMNestDownloader` | AWS S3 (`noaa-nam-pds`) | 1-60 |
| **15** | Alaska | NAM Nest Alaska | `NAMNestDownloader` | AWS S3 (`noaa-nam-pds`) | 1-60 |
| **16** | Hawaii | NAM Nest Hawaii (radiation only) | `NAMNestDownloader` | AWS S3 (`noaa-nam-pds`) | 1-60 |
| **17** | Puerto Rico | NAM Nest Puerto Rico (radiation only) | `NAMNestDownloader` | AWS S3 (`noaa-nam-pds`) | 1-60 |
| **18** | Puerto Rico | HIRESW WRF-ARW | `HiResWARWDownloader` | NOMADS HTTPS | 1-48 |
| **19** | Alaska | Alaska HRRR | `HRRRDownloader` | AWS S3 (`noaa-hrrr-bdp-pds`) | 0-48 (00/06/12/18Z), 0-18 otherwise |
| **23** | `Region` | ERA5, one NetCDF file for the run | `ERA5Downloader` | Copernicus CDS API | hours of the run |
| **24** | CONUS | NBM CONUS | `NBMDownloader` | AWS S3 (`noaa-nbm-grib2-pds`) | 1-264 |
| **25** | CONUS | NDFD CONUS | `NDFDDownloader` | AWS S3 (`noaa-ndfd-pds`, latest issuance only) | Day 1-7 (QPF Day 1-3) |
| **26** | CONUS | HRRR 15-minute | `HRRRSubhourlyDownloader` | AWS S3 (`noaa-hrrr-bdp-pds`) | 0-18 |
| **27** | `Region` or `NWM_Geogrid` | NWM v3.0 retrospective forcing (`LDASIN_DOMAIN1`) | `NWMV3RetrospectiveDownloader` | AWS S3 (`noaa-nwm-retrospective-3-0-pds`) | hours of the run |
| **supp3** | Hawaii | HIRESW WRF-ARW precipitation | `HiResWARWDownloader` | NOMADS HTTPS | 1-48 |
| **supp4** | Puerto Rico | HIRESW WRF-ARW precipitation | `HiResWARWDownloader` | NOMADS HTTPS | 1-48 |
| **supp8** | CONUS | NBM CONUS APCP | `NBMDownloader` | AWS S3 (`noaa-nbm-grib2-pds`) | 1-264 |
| **supp9** | Alaska | NBM Alaska APCP | `NBMDownloader` | AWS S3 (`noaa-nbm-grib2-pds`) | 1-264 |
| **supp11** | Alaska | Stage IV + MRMS | `StageIVDownloader` (+ MRMS, see below) | NOMADS HTTPS | 6-hourly analyses |
| **supp12** | CONUS | Stage IV + MRMS | `StageIVDownloader` (+ MRMS, see below) | NOMADS HTTPS | hourly analyses |
| **supp13** | `Region` | MRMS precipitation flag (hourly) | `MRMSPrecipFlagDownloader` | AWS S3 (`noaa-mrms-pds`) | analyses |
| **supp14** | `Region` | MRMS 2-minute precipitation rate | `MRMSPrecipRateDownloader` | AWS S3 (`noaa-mrms-pds`) | analyses |
| **supp15** | Puerto Rico | NBM Puerto Rico APCP | `NBMDownloader` | AWS S3 (`noaa-nbm-grib2-pds`) | 1-264 |

> **Retired products**: NAM (forcings 13-17 and AnA 13/14) and HiResW Hawaii/Puerto Rico (8, 18) were retired on 2026-11-03 and replaced by RRFS ([SCN 26-47](https://www.weather.gov/media/notification/pdf_2026/SCN26-47_Updated_Retire_NAM_SREF_HREF_HiresW_NAM_MOS.aab.pdf), [SCN 26-48](https://www.weather.gov/media/notification/pdf_2026/scn26-048_Updated_RRFS_and_REFS_Implementation_aae.pdf)). Their downloaders still fetch cycles up to the last one (2026-11-03 06Z), for retrospective runs, and fail immediately for later cycles. HiResW Guam was not retired. The S3 NAM archive (`noaa-nam-pds`) holds the Alaska, Hawaii and Puerto Rico nests; HiResW Hawaii/Puerto Rico was only on NOMADS, which keeps about two days, so its history is not available from this source.

---

## Analysis & Assimilation Sources (`AnAFlag: 1`)

Listed in `ANA_PRODUCTS`; an AnA run uses a source's AnA downloader where it has one:

| Forcing ID | Region | Product | Downloader class |
|:---:|:---|:---|:---|
| **5** | CONUS | HRRR f01 | `HRRRAnADownloader` |
| **6** | CONUS | RAP f01 (`pgrb` and `bgrb`) | `RAPAnADownloader` |
| **13** | Hawaii | NAM Nest Hawaii: from the last 6-hourly cycle at least 4 hours before the run's first hour, the forecast hour valid at each hour processed (f04-f11) | `NAMNestAnADownloader` |
| **14** | Puerto Rico | NAM Nest Puerto Rico: from the last 6-hourly cycle at least 4 hours before the run's first hour, the forecast hour valid at each hour processed (f04-f11) | `NAMNestAnADownloader` |
| **19** | Alaska | Alaska HRRR | `HRRRDownloader` |
| **20** | Alaska | Alaska HRRR: from the 3-hourly cycle 6-8 hours before the run's last hour, the forecast hour valid at each hour processed (f04-f08); in a run of more than 3 hours, from the cycle 6-8 hours before each hour (f06-f08) | `HRRRAnADownloader` |
| **22** | Alaska | Alaska HRRR: for each hour processed, the forecast hour valid then, from the 3-hourly cycle 6-8 hours before it (f06-f08) | `HRRRExtAnADownloader` |
| **24** | CONUS | NBM CONUS f001 | `NBMAnADownloader` |
| **26** | CONUS | HRRR 15-minute f01 | `HRRRSubhourlyAnADownloader` |
| **supp1** | CONUS | MRMS Radar-Only QPE | `MRMSRadarOnlyDownloader` |
| **supp2** | CONUS | MRMS MultiSensor QPE (hourly) | `MRMSMultiSensorDownloader` |
| **supp5** | Puerto Rico | MRMS MultiSensor QPE (hourly) | `MRMSMultiSensorDownloader` |
| **supp6** | Hawaii | MRMS MultiSensor QPE (hourly) | `MRMSMultiSensorDownloader` |
| **supp8** | CONUS | NBM CONUS APCP f001 | `NBMAnADownloader` |
| **supp9** | Alaska | NBM Alaska APCP f001 | `NBMAnADownloader` |
| **supp10** | Alaska | MRMS MultiSensor QPE (hourly) | `MRMSMultiSensorDownloader` |
| **supp11** | Alaska | Stage IV + MRMS | `StageIVDownloader` (+ MRMS, see below) |
| **supp12** | CONUS | Stage IV + MRMS | `StageIVDownloader` (+ MRMS, see below) |
| **supp13** | `Region` | MRMS precipitation flag (hourly) | `MRMSPrecipFlagDownloader` |
| **supp14** | `Region` | MRMS 2-minute precipitation rate | `MRMSPrecipRateDownloader` |
| **supp15** | Puerto Rico | NBM Puerto Rico f001 | `NBMAnADownloader` |
| **supp16** | CONUS | MRMS 2-minute precipitation rate | `MRMSPrecipRateDownloader` |

> **Alaska HRRR and NAM nest AnA downloaders** (`HRRRAnADownloader` and `HRRRExtAnADownloader` for Alaska, `NAMNestAnADownloader`) take as their window the hours the AnA run processes (`--lookback` hours ending before `start_time`), and fetch the forecast hours of the earlier cycles that `find_ak_hrrr_neighbors` and `find_nam_nest_neighbors` read for them. `forcing_extraction.py` sets that window from `RefcstBDateProc` and `LookBack` as the engine does; on their own, they default to the operational lookbacks of 3 hours (AnA) and 32 hours (Alaska extended AnA).

A configuration that names an engine product without an entry for its run mode (for example `ERA5` with `AnAFlag: 1`, or `AORC[Alaska]`, which has no published source) is rejected before anything is downloaded, with every such product listed. The exceptions are `CustomHourly` and `MRMSLiquidWaterFraction`, whose files are supplied locally: they are left out of the downloads, with an `INFO` message. Numbers that are not engine products (for example `SuppPcp: [30]`) are rejected when the configuration is read.

> **`supp11` / `supp12`**: the engine reads these as one `"<Stage IV dir>,<MRMS dir>"` input, so they must be the only `SuppPcp` option. Stage IV is downloaded into the first `SuppPcpDirectories` entry and MRMS MultiSensor (Alaska or CONUS) into the second, under `MultiSensor_QPE_01H_PassN/YYYYMMDD/`. A configuration without the second directory is rejected.
>
> **`supp16`**: sub-hourly MRMS is downloaded under `<dir>/MRMS_SubHourly/YYYYMMDD/`, and hourly MultiSensor MRMS for bias correction under `<dir>/MRMS_Hourly/MultiSensor_QPE_01H_PassN_00.00/YYYYMMDD/`.
>
> **MRMS MultiSensor** for `supp2`, `supp6` and `supp10` is stored flat under `MultiSensor_QPE_01H_PassN_00.00/`.

---

## Configuration & Pipeline Integration

Download parameters are set in the YAML configs in `BMI_NextGen_Configs/`:

```yaml
# Network resilience parameters
max_download_attempts: 10
download_attempt_interval: 10
check_file_availability: 0

# Forcing specification
InputForcings: [25]                 # CONUS NDFD
InputForcingDirectories: ["./data"] # NDFD files go to ./data/NDFD/YYYYMMDD/wgrbbul/ndfd_conus/
ForecastInputHorizons: [10080]      # minutes (7 days)

# Supplemental precipitation parameters
SuppPcp: []
SuppPcpDirectories: ''
```

### Naming the region and the sources

A configuration may name its region of interest, and name `InputForcings` and `SuppPcp` entries by product instead of by number. Names and numbers can be mixed, so a configuration can be converted one entry at a time:

```yaml
Region: Alaska              # CONUS, Alaska, Hawaii, Puerto_Rico or Guam
InputForcings: [HRRR]       # = 19, HRRR Alaska
SuppPcp: [NBM]              # = 9, NBM Alaska APCP
```

A product name is a data source, followed by a variant where the source has several products in one region (`NAMNest/RadiationOnly`, `HRRR/ExtAnA`). It selects that product for the region. Without `Region`, a product in several regions needs the region in the name: `HRRR:Alaska`, or `HRRR[Alaska]`, which YAML only accepts quoted in a list (`["HRRR[Alaska]"]`); a global source (`GFS`, `CFSv2`, `ERA5`) or one with a single product (`NDFD`) needs none. With `Region` set, a number for a product of another region (for example `SuppPcp: [8]`, NBM CONUS, with `Region: Alaska`) is an error, in both the engine and the extraction.

`Region` also chooses the domain downloaded for products not tied to one (marked `Region` in the tables above), and for NWM input `NWM_Geogrid` does, as for the engine (the two must agree). Without either, a configuration naming such a product is rejected.

| Key | Names (numbers) |
|:---|:---|
| `InputForcings` | `NLDAS2` (1), `GFS` (3), `GFS/0p25` (9), `HRRR` (5 CONUS, 19 Alaska), `HRRR/AnA` (20), `HRRR/ExtAnA` (22), `RAP` (6), `CFSv2` (7), `HiResWARW` (8 Hawaii, 18 Puerto Rico), `CustomHourly` (10, then 11), `AORC` (12 CONUS, 21 Alaska), `NAMNest` (13 Hawaii, 14 Puerto Rico, 15 Alaska), `NAMNest/RadiationOnly` (16 Hawaii, 17 Puerto Rico), `ERA5` (23), `NBM` (24), `NDFD` (25), `HRRRSubhourly` (26), `NWMV3Retrospective` (27) |
| `SuppPcp` | `MRMSRadarOnly` (1), `MRMSMultiSensor` (2 CONUS, 5 Puerto Rico, 6 Hawaii, 10 Alaska), `HiResWARW` (3 Hawaii, 4 Puerto Rico), `MRMSLiquidWaterFraction` (7), `NBM` (8 CONUS, 9 Alaska, 15 Puerto Rico), `StageIV` (11 Alaska, 12 CONUS), `MRMSPrecipFlag` (13), `MRMSPrecipRate` (14), `MRMSPrecipRate/SubhourlyCycling` (16) |

The data source names are those of the downloaders above without their run mode (`AnA`, `ExtAnA`; the `AnAFlag` and the product select it). `InputForcings` 2 (NARR) and 4 (NAM CONUS nest) have no reader in the engine and no name. The regions, sources, variants and products are defined in `NextGen_Forcings_Engine/forcing_sources.py`, shared by the engine and the downloaders; the extraction works with these products throughout, and numbers are only read from configurations.

Retrospective and reanalysis products (AORC, ERA5, NLDAS-2, NWM) are fetched for the hours of the run: from `RefcstBDateProc` to the end of its `ForecastInputHorizons`.

- **AORC and NWM**: without its input directory the engine opens the AWS zarr stores itself (`s3fs` with `xarray.open_mfdataset`), one per year for AORC (`noaa-nws-aorc-v1-1-1km/<year>.zarr`) and per domain for NWM. With the directory it reads hourly files from it, which these downloaders provide: NWM's retrospective NetCDF files as published, and AORC converted from the zarr stores (AORC is published only as zarr). Alaska AORC (21) has no published source.
- **ERA5** needs a Copernicus CDS account (`~/.cdsapirc`). The engine reads the first file in its directory, so the directory should hold only the downloaded file.
- **NLDAS-2** needs an Earthdata Login (`~/.netrc` or `EARTHDATA_TOKEN`); without one, `probe_sources.py` and the live tests skip it. GES DISC now serves only version 2.0 NetCDF files; the engine here still reads the retired version 002 GRIB files. The engine change to read the NetCDF files (`InputForcingTypes: ["NETCDF"]`) is on the `engine-fixes-on-ensemble` branch, based on `ensemble_mvp_fy2026_work`.
- **No downloader**: `MRMSLiquidWaterFraction` (not published by MRMS) and `CustomHourly` (supplied by the user). A configuration may name them; the extraction leaves them out.

`convert_config_names.py` converts an existing configuration: it adds `Region` and replaces the numbers that have a name, changing only those lines. The region is taken from the products the configuration selects (and from `NWM_Geogrid` for NWM input, an existing `Region`, or `--region`); a configuration of global products only, such as GFS, needs `--region`. If these disagree, or anything else is inconsistent, it lists every problem, writes nothing and exits with status 1.

```bash
python convert_config_names.py ./BMI_NextGen_Configs/Alaska/Short_Range/hydrofabric/config.yml --in-place
python convert_config_names.py ./BMI_NextGen_Configs/CONUS/Medium_Range/hydrofabric/config.yml --region CONUS -o named.yml
```

## Preprocessing and Extraction Are Separate Steps

A forcing engine run needs two things prepared from its configuration file, by two separate commands run from `NextGen_Forcings_Engine_BMI/`:

| Step | Command | When to run |
|:---|:---|:---|
| ESMF mesh production | `python preprocessing_wrapper.py <config.yml>` | Once per mesh. It is idempotent: running it again for the same mesh produces the same result. |
| Forcing extraction (downloads) | `python forcing_extraction.py <config.yml>` | For every cycle run, with the configuration of that cycle (`RefcstBDateProc`, `LookBack`, `ForecastInputHorizons`). |

`preprocessing_wrapper.py` does not download anything, and `forcing_extraction.py` does not touch the mesh, so a cycle that reuses an existing mesh only needs the second command:

```bash
cd ngen-forcing/NextGen_Forcings_Engine_BMI

# Once, when the mesh for a domain is first needed (requires the forcing engine environment, with ESMF)
python preprocessing_wrapper.py ./BMI_NextGen_Configs/CONUS/Medium_Range_Blend/hydrofabric/config.yml

# For each cycle run (the minimal forcing_extraction environment below is enough)
python forcing_extraction.py ./BMI_NextGen_Configs/CONUS/Medium_Range_Blend/hydrofabric/config.yml
```

`forcing_extraction.py` exits with status 1 if a required file could not be downloaded, or, with `check_file_availability: 1`, if any file is missing upstream. Files already downloaded are not fetched again, so it can be re-run for the same cycle.

## Example to Execute the Extraction

Follow these steps from the root of the repository to set up the minimal environment and execute the extraction step end-to-end:

```bash
# 1. Navigate to the Forcing Extraction Script Directory
cd ngen-forcing/NextGen_Forcings_Engine_BMI/Forcing_Extraction_Scripts

# 2. Create the dedicated conda environment from the minimal specification
conda env create -f environment.yml

# 3. Activate the environment
conda activate forcing_extraction

# 4. Navigate into the BMI engine directory
cd ../

# 5. Execute the extraction with the target hydrofabric configuration
python forcing_extraction.py ./BMI_NextGen_Configs/CONUS/Medium_Range_Blend/hydrofabric/config.yml
```

Individual downloaders can also be run directly from `NextGen_Forcings_Engine_BMI/`, naming the source (the class name without `Downloader`) and the region (global models take none):

```bash
python -m Forcing_Extraction_Scripts.download HRRR ./HRRR "2026-11-10 12:00:00" --region CONUS --lookBackHours 6
python -m Forcing_Extraction_Scripts.download HRRR ./HRRR_AK "2026-11-10 12:00:00" --region Alaska
python -m Forcing_Extraction_Scripts.download GFS ./GFS "2026-11-10 12:00:00"
python -m Forcing_Extraction_Scripts.download --help        # lists the sources
python -m Forcing_Extraction_Scripts.download NBM --help    # options and regions of one source
```

## Testing

From `NextGen_Forcings_Engine_BMI/Forcing_Extraction_Scripts` (requires `pytest`):

```bash
python -m pytest tests            # offline tests; upstream servers are simulated
python -m pytest tests --live     # also probe every downloader, in every region, against its live upstream server
```

The offline tests run on every pull request and on pushes to `master` (`.github/workflows/tests.yml`), with Python 3.11, 3.12 and 3.14. They need `requests` and `pyyaml`; those that run the engine are skipped without `numpy` and `pandas`, and those of the NetCDF and zarr formats without `xarray`, `netCDF4`, `zarr` and `s3fs`.

`tests/test_engine_and_downloads.py` runs the engine's own configuration parsing, time stepping and file lookups for every shipped configuration, without ESMF, MPI or data. It checks that each step opens files that the extraction downloads, valid at the time of the step and of the cycle the operational NWM uses, and that the configuration is of an operational cycle. Known disagreements are listed in its `EXPECTED_FAILURES`; a change that resolves one must remove it from the list.

The live probe can also be run on its own from `NextGen_Forcings_Engine_BMI/`. For each source and region it picks a recently published cycle, lists the files the downloader would fetch, and checks a sample of them with `HEAD` plus a ranged `GET` that must contain a GRIB2 message:

```bash
python -m Forcing_Extraction_Scripts.probe_sources                      # all sources and regions, three files each
python -m Forcing_Extraction_Scripts.probe_sources HRRR "NBM[Alaska]" --all  # every HRRR region, and NBM for Alaska
```

`check_server_behavior` re-checks the assumptions the downloaders make about server metadata: that HEAD and GET agree, that `Content-Length` matches the bytes served, that an MD5-style ETag (plain or multipart) matches the content, that no transfer compression is applied, that the content is GRIB2 as named, and that conditional requests (`If-None-Match`, `If-Modified-Since`) and byte ranges (`Range`, `If-Range`) behave as the change detection above relies on. It downloads a sample of each product in full (up to `--max-mb`, default 64), and also notes whether each server would compress transfers if allowed to (the downloaders request identity encoding):

```bash
python -m Forcing_Extraction_Scripts.check_server_behavior                       # all sources and regions
python -m Forcing_Extraction_Scripts.check_server_behavior GFS --max-mb 400
python -m Forcing_Extraction_Scripts.check_server_behavior --url https://host/path/file.grib2
```

The downloaders report the same kinds of disagreement at run time: a body whose length differs from `Content-Length`, or whose content is not what its name says, is logged at ERROR as a server inconsistency and retried; so is an ETag/MD5 mismatch, a `304` that contradicts the request, or a `206` whose `Content-Range` does not continue the partial file.
