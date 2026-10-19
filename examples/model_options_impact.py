# -*- coding: utf-8 -*-

"""
A test/development script for the sampy sea ice conversion
"""

__author__ = "Stefan Hendricks <stefan.hendricks@awi.de>"

import copy

import matplotlib.pyplot as plt

from samosa_waveform_model import SAMOSAWaveformModel
from samosa_waveform_model.presets import get_scenario_preset, SurfaceTypeSeaIce


def main():
    """
    :return:
    """

    # Initialize the SAMOSA waveform model with sensor
    # definition, orbit parameters and SAR options
    scenario_data = get_scenario_preset(platform="cryosat2", mode="sar")

    # hamming_no_hamming(scenario_data)
    ddm_mask_no_mask(scenario_data)
    # beamsamp_factor(scenario_data)


def hamming_no_hamming(scenario_data_hamming):
    """
    Compare the effect of using a hamming window or not in the waveform model
    :param scenario_data:
    :return:
    """

    waveform_model_hamming = SAMOSAWaveformModel("samosa+", scenario_data_hamming)
    scenario_data_no_hamming = copy.copy(scenario_data_hamming)
    scenario_data_no_hamming.sar.hamming_weighting = False
    waveform_model_no_hamming = SAMOSAWaveformModel("samosa+", scenario_data_no_hamming)

    model_input = SurfaceTypeSeaIce()
    model_result_hamming = waveform_model_hamming.generate_delay_doppler_waveform(model_input)
    model_result_no_hamming = waveform_model_no_hamming.generate_delay_doppler_waveform(model_input)

    plt.figure(dpi=150, figsize=(5, 5))
    plt.plot(model_result_hamming.tau, model_result_hamming.power, label="Hamming Window")
    plt.plot(model_result_no_hamming.tau, model_result_no_hamming.power, label="No Hamming Window")
    plt.title(f"SWH: {model_result_hamming.significant_wave_height:.2f}m, MSS={model_result_hamming.mean_square_slope}")
    plt.xlabel(r"$\tau$ (seconds)")
    plt.ylabel("Power (normed)")
    plt.legend()
    plt.show()


def ddm_mask_no_mask(scenario_data):
    """
    Compare the effect of using a hamming window or not in the waveform model
    :param scenario_data:
    :return:
    """

    waveform_model_masked = SAMOSAWaveformModel("samosa+", scenario_data)
    waveform_model_no_mask = SAMOSAWaveformModel("samosa+", scenario_data, use_masked_ddm=False)

    model_input = SurfaceTypeSeaIce()
    model_result_masked = waveform_model_masked.generate_delay_doppler_waveform(model_input)
    model_result_no_mask = waveform_model_no_mask.generate_delay_doppler_waveform(model_input)

    plt.figure(dpi=150, figsize=(5, 5))
    plt.plot(model_result_masked.tau, model_result_masked.power, label="Masked DDM")
    plt.plot(model_result_no_mask.tau, model_result_no_mask.power, label="Full DDM")
    plt.title(f"SWH: {model_result_masked.significant_wave_height:.2f}m, MSS={model_result_masked.mean_square_slope}")
    plt.xlabel(r"$\tau$ (seconds)")
    plt.ylabel("Power (normed)")
    plt.legend()
    plt.show()


def beamsamp_factor(scenario_data):
    """
    Compare the effect of using a hamming window or not in the waveform model
    :param scenario_data:
    :return:
    """

    scenario_data_low_beamsamp = copy.deepcopy(scenario_data)

    scenario_data_low_beamsamp.rp.beamsamp_factor = 1.0
    scenario_data_low_beamsamp.sar.compute_multi_look_parameters(
        scenario_data_low_beamsamp.geo, scenario_data_low_beamsamp.rp
    )

    waveform_model = SAMOSAWaveformModel("samosa+", scenario_data)
    waveform_model_low_beamsamp = SAMOSAWaveformModel("samosa+", scenario_data_low_beamsamp)

    model_input = SurfaceTypeSeaIce()
    model_result = waveform_model.generate_delay_doppler_waveform(model_input)
    model_result_low_beamsamp = waveform_model_low_beamsamp.generate_delay_doppler_waveform(model_input)

    plt.figure(dpi=150, figsize=(5, 5))
    plt.plot(model_result.tau, model_result.power, lw=2, label="Beamsamp Factor 2.0")
    plt.plot(model_result_low_beamsamp.tau, model_result_low_beamsamp.power, lw=1, alpha=0.9, label="Beamsamp Factor 1.0")
    plt.title(f"SWH: {model_result.significant_wave_height:.2f}m, MSS={model_result.mean_square_slope}")
    plt.xlabel(r"$\tau$ (seconds)")
    plt.ylabel("Power (normed)")
    plt.legend()
    plt.show()



if __name__ == "__main__":
    main()
