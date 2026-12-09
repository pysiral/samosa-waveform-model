# -*- coding: utf-8 -*-
"""
Generate SAMOSA+ waveforms for different sensors but the same scenario.
This is a script to compare the waveforms generated for CryoSat-2, Sentinel-3, and CRISTAL
"""

__author__ = "Stefan Hendricks <stefan.hendricks@awi.de>"

import matplotlib.pyplot as plt

from samosa_waveform_model import SAMOSAWaveformModel, WaveformModelParameters
from samosa_waveform_model.presets import get_scenario_preset


def main() -> None:
    """
    Load the preset scenarios for CryoSat-2, Sentinel-3, and CRISTAL,
    generate the corresponding waveforms using the SAMOSA+ model,
    and plot them for comparison.
    """

    # The function `get_scenario_preset` can be used to retrieve predefined scenarios for different sensors.
    # The scenarios include sensor parameters, example orbit and attitude parameter, as well as the
    # SAR processing options.
    scenarios = [
        get_scenario_preset("cryosat2", "ku_sar"),
        get_scenario_preset("sentinel3", "ku_sar"),
        get_scenario_preset("cristal", "ku_sin"),
    ]

    # This is an example surface scenario for sea ice
    model_params = WaveformModelParameters(
        significant_wave_height=0.6,
        nu=5_000_000.,
        epoch=0.0
    )

    plt.figure()
    for i, scenario in enumerate(scenarios):
        samosap_model = SAMOSAWaveformModel("samosa+", scenario)
        waveform_model = samosap_model.generate_delay_doppler_waveform(model_params)
        plt.plot(
            waveform_model.tau*1e9,
            waveform_model.power,
            label=f"{scenario.rp.platform} {scenario.rp.mode}",
            lw=2-i*0.5
        )

    plt.legend()
    plt.xlabel("Tau (ns)")
    plt.ylabel("Power")
    plt.xlim(-10, 20)
    plt.title(f"SAMOSA+ Sensor Intercomparison\nSWH: {model_params.significant_wave_height} m, Nu: {model_params.nu}, Epoch: {model_params.epoch}")
    plt.show()


if __name__ == "__main__":
    main()
