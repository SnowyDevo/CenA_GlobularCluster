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


# shortcut: c
def compared_data(field, field_number, matched_data):
    hduf = fits.open(field)
    dataf = hduf[2].data

    hduc = fits.open(matched_data)
    datac = hduc[1].data

    datac_map = {row[0]: idx for idx, row in enumerate(datac)}
    # print(datac_map)
    data = []
    for fibre_number, row in enumerate(dataf, start=0):
        if row[0] in datac_map:
            rvidx = datac_map[row[0]]
            radial_velocity = datac[rvidx][1]
            # print(f"DEBUG: {radial_velocity} RV : {row[0]}")
            if radial_velocity <= 2000:
                data.append([field_number, fibre_number, radial_velocity])
    return data


# shortcut: p
def comparison(
    data, template, save_directory, window, debug=False, wl=95, po=2, sigma=31
):
    y = []
    x = []
    for fieldnum, fibrenum, rv in data:
        spectra = (
            f"{save_directory}/rows_fits_output/field_{fieldnum}/fibre_{fibrenum}.fits"
        )
        analyze = CC(save_directory, template, spectra, window, printinfo=debug)
        cc_data = analyze.crosscorr(wl=wl, po=po).smoothen(sigma).result()
        rvdata = cc_data["RVcorr"][0][0]
        peak_idx = cc_data["peak"]
        peak_rv = rvdata[peak_idx]
        y.append(peak_rv)
        x.append(rv)
    plt.plot(x, y, "ro")
    plt.ylabel(rf"$v_r-$Beasely")
    plt.xlabel(rf"Beasely")
    plt.show()
    return x, y


# shortcut: a
def main():
    save_directory = "Fits_Processing"
    debug = False

    fieldnum = 1
    field = field_list[fieldnum - 1]
    matchdata = "Literature_Data/beasely2008_matches.fits"
    data = compared_data(field, fieldnum, matchdata)
    # print(data)
    template_num = 2
    template = f"{templates}/{template_list[template_num-1]}"
    # print(template)
    window = [5000, 5250]
    comparison(data, template, save_directory, window, debug)
    print("finish")


if __name__ == "__main__":
    main()
