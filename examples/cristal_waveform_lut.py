# -*- coding: utf-8 -*-
"""
Mockup-Script
"""

__author__ = "Stefan Hendricks <stefan.hendricks@awi.de>"

from pathlib import Path

import sys
import numpy as np
import numpy.typing as npt
import xarray as xr

from samosa_waveform_model import SAMOSAWaveformModel, WaveformModelParameters
from samosa_waveform_model.presets import get_scenario_preset, ORBIT_EXAMPLE_CRISTAL_REF


def main() -> None:
    """
    Get the output folder and generated waveforms foth both Ku-band and Ka-band.
    The results are written into the specified output folder.
    """

    # The output must exist
    output_directory = Path(sys.argv[1])
    if not output_directory.exists():
        raise ValueError(f"Output directory {output_directory} does not exist.")

    # Loop over the radar modes for which to compute the lookup tables
    for mode in ["ku_sin", "ka_sar"]:
        compute_lookup_table(mode, output_directory)


def compute_lookup_table(mode: str, output_directory: Path) -> None:
    """
    Compute the lookup table for a given radar mode (e.g., "ku_sin" or "ka_sar").

    :param mode: The radar mode for which to compute the lookup table.
    :param output_directory: The directory where the lookup table CSV will be saved.
    """

    # Initialize the SAMOSA waveform model with CRISTAL sensor
    # and the reference orbit scenario for the CRISTAL
    scenario_data_cristal = get_scenario_preset(
        platform="cristal",
        mode=mode,
        geo_params=ORBIT_EXAMPLE_CRISTAL_REF
    )
    samosap = SAMOSAWaveformModel("samosa+", scenario_data_cristal)

    # Get the lookup table parameter space
    swhs = atbd_swh_axis()
    nus = atbd_nu_axis()

    # Compute waveforms for all combinations of significant wave height (swh) and nu
    n_range_gates = scenario_data_cristal.rp.tau.size
    waveforms = np.ndarray(shape=(swhs.size, nus.size, n_range_gates), dtype=np.float64)
    for ix, swh in enumerate(swhs):
        for iy, nu in enumerate(nus):
            model_params = WaveformModelParameters(
                significant_wave_height=swh,
                nu=nu,
                epoch=0.0
            )
            result = samosap.generate_delay_doppler_waveform(model_params)
            waveforms[ix, iy, :] = result.power

    ds = xr.Dataset(
        {
            "waveforms": (["swh", "nu", "time"], waveforms)
        },
        coords={
            "swh": swhs,
            "nu": nus,
            "time": scenario_data_cristal.rp.tau
        }
    )
    ds.to_netcdf(output_directory / f"cristal_samosaplut_lookup_table_{mode}.nc")


def atbd_swh_axis() -> npt.NDArray[np.float64]:
    """-0.5:0.05:15 m (ATBD Table 6)"""
    return np.round(np.arange(-0.5, 15.0 + 1e-9, 0.05), 4)


def atbd_nu_axis() -> npt.NDArray[np.float64]:
    """1000:500:9500, 10000:5000:95000, 100000:50000:950000, 1e6:5e5:4e6 (ATBD Table 6)"""
    return np.concatenate(
        [
            np.arange(1000, 9501, 500),
            np.arange(10000, 95001, 5000),
            np.arange(100000, 950001, 50000),
            np.arange(1e6, 4e6 + 1, 5e5),
        ]
    ).astype(float)


if __name__ == "__main__":
    main()
