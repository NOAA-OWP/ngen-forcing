__version__ = '0.0.1'


def __getattr__(name):
    # The BMI model (and with it ESMF and MPI) is imported on first use, so that modules of this
    # package with no such dependencies, such as forcing_sources, import without them.
    if name == "NWMv3_Forcing_Engine_BMI_model":
        from .bmi_model import NWMv3_Forcing_Engine_BMI_model
        return NWMv3_Forcing_Engine_BMI_model
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
