import os
from multiprocessing import Pool

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from natsort import natsorted
from tqdm import tqdm

from CrossCorr.crosscorr import CrossCorrelate as CC
from field_analyzer import Fields as FDS

matplotlib.use("QtAgg")

num_cores = os.cpu_count()

templates = "Literature_Data/MILES_library_v9.1_FITS"
field_list = [
    "CenA_2dF_Final_Spectra/field1_combined_latest.fits",
    "CenA_2dF_Final_Spectra/field2_combined.fits",
    "CenA_2dF_Final_Spectra/field3_combined_mar15_2022.fits",
    "CenA_2dF_Final_Spectra/field4_combined.fits",
    "CenA_2dF_Final_Spectra/field5_combined_mar24_2022.fits",
    "CenA_2dF_Final_Spectra/field6_combined_mar25_2022.fits",
]

template_list = natsorted(
    [f for f in os.listdir(templates) if os.path.isfile(os.path.join(templates, f))]
)


def cc_repeat(spectra, save_directory, window, debug=False, wl=95, po=2, sigma=31):
    fig, ax = plt.subplots(nrows=5, ncols=5)
    ax = ax.ravel()
    for i, template_entry in enumerate(template_list[0:25], start=0):
        template = f"{templates}/{template_entry}"
        analyze = CC(save_directory, template, spectra, window, printinfo=debug)
        cc_data = analyze.crosscorr(wl=wl, po=po).smoothen(sigma).result()
        rv, cc = cc_data["RVcorr"][0]
        ax[i].plot(rv, cc)
    plt.show()


# shortcut: a
def main():
    save_directory = "Fits_Processing"
    debug = False

    fieldnum = 1
    fibernum = 86
    window = [5000, 5250]
    spectra = (
        f"{save_directory}/rows_fits_output/field_{fieldnum}/fibre_{fibernum}.fits"
    )
    cc_repeat(spectra, save_directory, window, debug)


if __name__ == "__main__":
    main()
