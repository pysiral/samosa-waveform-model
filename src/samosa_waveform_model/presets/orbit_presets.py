# -*- coding: utf-8 -*-
"""

"""

__author__ = "Stefan Hendricks <stefan.hendricks@awi.de>"
__all__ = ["ORBIT_EXAMPLE", "ORBIT_EXAMPLE_CRISTAL_REF"]

from samosa_waveform_model.datamodels import PlatformLocation


ORBIT_EXAMPLE = PlatformLocation(
    latitude=83.9625006,
    longitude=27.407605,
    altitude=728518.615,
    height_rate=0.,
    pitch=0.,
    roll=0.,
    velocity=7518.711587141643
)

# This is a reference orbit scenario for the CRISTAL SAMOSA+ lookup-table
# auxiliary data file (CRISTAL Level-2 processor)
ORBIT_EXAMPLE_CRISTAL_REF = PlatformLocation(
    latitude=80.0,
    longitude=0.0,
    altitude=698900.0,
    velocity=7508.0,
    height_rate=0.0,
    pitch=0.0,
    roll=0.0
)

