"""Single-rank AORC regression for switching methods in a shared cache."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import netCDF4 as nc
import numpy as np
import yaml

from NextGen_Forcings_Engine.bmi_model import NWMv3_Forcing_Engine_BMI_model
from NextGen_Forcings_Engine.core.regrid import ESMF


def write_inputs(root):
    """Create a precipitation gradient and a two-face target mesh."""
    with nc.Dataset(root / "AORC-OWP_2024010101.nc4", "w") as data:
        data.createDimension("time", 1)
        for axis, values in {
            "longitude": [-80.0, -79.9, -79.8],
            "latitude": [35.0, 35.1, 35.2],
        }.items():
            data.createDimension(axis, len(values))
            data.createVariable(axis, "f8", (axis,))[:] = values
        fields = {
            "APCP_surface": np.broadcast_to([1.0, 9.0, 16.0], (1, 3, 3)),
            "TMP_2maboveground": 290, "PRES_surface": 100000, "SPFH_2maboveground": 0.005,
            "UGRD_10maboveground": 2, "VGRD_10maboveground": 1,
            "DSWRF_surface": 300, "DLWRF_surface": 310,
        }
        for name, value in fields.items():
            data.createVariable(name, "f4", ("time", "latitude", "longitude"))[:] = value

    with nc.Dataset(root / "mesh.nc", "w") as mesh:
        mesh.gridType = "unstructured"
        mesh.version = "0.9"
        for name, size in {"coordDim": 2, "maxNodePElement": 4, "nodeCount": 6, "elementCount": 2}.items():
            mesh.createDimension(name, size)
        nodes = mesh.createVariable("nodeCoords", "f8", ("nodeCount", "coordDim"))
        faces = mesh.createVariable("centerCoords", "f8", ("elementCount", "coordDim"))
        nodes.units = faces.units = "degrees"
        nodes[:] = [(lon, lat) for lat in (35.05, 35.15) for lon in (-79.95, -79.8, -79.65)]
        faces[:] = [(-79.875, 35.1), (-79.725, 35.1)]
        mesh.createVariable("numElementConn", "i1", ("elementCount",))[:] = 4
        mesh.createVariable("elementConn", "i4", ("elementCount", "maxNodePElement"))[:] = [
            [1, 2, 5, 4], [2, 3, 6, 5],
        ]


class TestRegridMethod(unittest.TestCase):
    def test_switch_method(self):
        """Generate each method once and reuse only its own node and element weights."""
        template = Path(__file__).resolve().parents[1] / "BMI_NextGen_Configs/CONUS/AORC/unstructured/config.yml"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_inputs(root)
            for folder in ("shared", "fresh", "scratch"):
                (root / folder).mkdir()
            cfg = yaml.safe_load(template.read_text())
            cfg.update(InputForcingDirectories=[tmp], RefcstBDateProc="202401010000",
                       GeogridIn=str(root / "mesh.nc"), Output=0,
                       ScratchDir=str(root / "scratch"), DownscalingParamDirs=[str(root / "scratch")])
            path = root / "config.yml"

            def run(method, folder, cached):
                """Return node rainfall after checking both operators for this request."""
                cfg.update(RegridOpt=[method], RegridWeightsDir=str(root / folder))
                path.write_text(yaml.safe_dump(cfg))
                bmi = NWMv3_Forcing_Engine_BMI_model()
                bmi.initialize(str(path))
                try:
                    aorc = bmi._inputForcingMod[12]
                    # Keep this test independent of the cached element mask in issue #50.
                    aorc.regridded_mask_elem.fill(0)
                    bmi.update()
                    expected = ESMF.RegridFromFile if cached else ESMF.Regrid
                    self.assertIsInstance(aorc.regridObj, expected)
                    self.assertIsInstance(aorc.regridObj_elem, expected)
                    return bmi.get_value("RAINRATE_NODE", np.empty(6))
                finally:
                    bmi.finalize()

            bilinear = run(1, "shared", cached=False)
            nearest = run(2, "fresh", cached=False)
            self.assertFalse(np.allclose(bilinear, nearest))
            np.testing.assert_allclose(run(2, "shared", cached=False), nearest, rtol=1e-6)
            np.testing.assert_allclose(run(2, "shared", cached=True), nearest, rtol=1e-6)
            np.testing.assert_allclose(run(1, "shared", cached=True), bilinear, rtol=1e-6)
