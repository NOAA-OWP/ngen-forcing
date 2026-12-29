"""Regression test for unstructured element masks on a single MPI rank."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import netCDF4 as nc
import numpy as np
import yaml

from NextGen_Forcings_Engine.bmi_model import NWMv3_Forcing_Engine_BMI_model
from NextGen_Forcings_Engine.core.regrid import ESMF


def write_inputs(root):
    """Create uniform rain and two faces, one inside the source grid and one outside."""
    with nc.Dataset(root / "AORC-OWP_2024010101.nc4", "w") as ds:
        ds.createDimension("time", 1)
        for axis, values in [("longitude", [-80, -79.9, -79.8]), ("latitude", [35, 35.1, 35.2])]:
            ds.createDimension(axis, 3)
            ds.createVariable(axis, "f8", (axis,))[:] = values
        fields = {
            "APCP_surface": 3.6, "TMP_2maboveground": 290, "PRES_surface": 100000,
            "SPFH_2maboveground": 0.005, "UGRD_10maboveground": 2,
            "VGRD_10maboveground": 1, "DSWRF_surface": 300, "DLWRF_surface": 310,
        }
        for name, value in fields.items():
            ds.createVariable(name, "f4", ("time", "latitude", "longitude"))[:] = value

    with nc.Dataset(root / "mesh.nc", "w") as ds:
        ds.gridType = "unstructured"
        ds.version = "0.9"
        ds.createDimension("coordDim", 2)
        ds.createDimension("maxNodePElement", 4)
        ds.createDimension("nodeCount", 6)
        ds.createDimension("elementCount", 2)
        nodes = ds.createVariable("nodeCoords", "f8", ("nodeCount", "coordDim"))
        centers = ds.createVariable("centerCoords", "f8", ("elementCount", "coordDim"))
        nodes.units = centers.units = "degrees"
        nodes[:] = [(x, y) for y in (35.05, 35.15) for x in (-79.95, -79.8, -79.65)]
        centers[:] = [(-79.875, 35.1), (-79.725, 35.1)]
        ds.createVariable("numElementConn", "i1", ("elementCount",))[:] = 4
        conn = ds.createVariable("elementConn", "i4", ("elementCount", "maxNodePElement"))
        conn[:] = [[1, 2, 5, 4], [2, 3, 6, 5]]


class TestCachedElementWeights(unittest.TestCase):
    def test_element_mask(self):
        """Both fresh and cached operators must map the source validity mask."""
        template = Path(__file__).resolve().parents[1] / "BMI_NextGen_Configs/CONUS/AORC/unstructured/config.yml"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_inputs(root)
            scratch = root / "scratch"
            scratch.mkdir()
            cfg = yaml.safe_load(template.read_text())
            cfg.update(InputForcingDirectories=[tmp], RefcstBDateProc="202401010000",
                       GeogridIn=str(root / "mesh.nc"), RegridWeightsDir=tmp, Output=0,
                       ScratchDir=str(scratch), DownscalingParamDirs=[str(scratch)])
            config = root / "config.yml"
            config.write_text(yaml.safe_dump(cfg))

            for cached in (False, True):
                bmi = NWMv3_Forcing_Engine_BMI_model()
                bmi.initialize(str(config))
                try:
                    aorc = bmi._inputForcingMod[12]
                    # Make a skipped mask assignment observable regardless of np.empty contents.
                    aorc.regridded_mask_elem.fill(np.nan)
                    bmi.update()
                    self.assertEqual(isinstance(aorc.regridObj_elem, ESMF.RegridFromFile), cached)
                    np.testing.assert_array_equal(aorc.regridded_mask_elem, [1, 0])
                    rain = bmi.get_value("RAINRATE_ELEMENT", np.empty(2))
                    np.testing.assert_allclose(rain * 3600, [3.6, 0], rtol=1e-6)
                finally:
                    bmi.finalize()
