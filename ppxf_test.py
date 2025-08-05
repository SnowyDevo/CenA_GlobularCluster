import os  # noqa:D100
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import ppxf.ppxf_util as util
from astropy.io import fits

sys.path.insert(0, "ppxfanalyze")

import warnings

from ppxfanalyze import analyze as ad
from ppxfanalyze import velocity as vd

warnings.filterwarnings("ignore")
mpl.use("QtAgg")

ppxf_dir = Path(util.__file__).parent

save_directory = Path("Fits_Processing")

num_cores = os.cpu_count()

fielddir = Path("CenA_2dF_Final_Spectra")
field_list = [
    fielddir / "field1_combined_latest.fits",
    fielddir / "field2_combined.fits",
    fielddir / "field3_combined_mar15_2022.fits",
    fielddir / "field4_combined.fits",
    fielddir / "field5_combined_mar24_2022.fits",
    fielddir / "field6_combined_mar25_2022.fits",
]


def plot_single(field, fibre, redshift, fwhm, window, sps_name, start, bounds=None):
    file = field_list[field - 1]
    hdu = fits.open(file)
    data = hdu[0].data[fibre - 1]  # type: ignore[attr-defined]
    header = hdu[0].header  # type: ignore[attr-defined]
    variance = hdu[1].data[fibre - 1]  # type: ignore[attr-defined]
    vget = vd.Velocity(data, header, variance, window)
    pp = vget.pp(sps_name, fwhm, redshift, start=start, bounds=bounds)

    pp.plot()
    plt.title(f"pPXF Fit With {sps_name} SPS Templates (SNR: {vget.snr})")
    plt.show()


def main() -> None:
    fwhm = 3.4
    redshift = 0.00183
    window = (3750, 5500)
    bounds = [[-1000, 1000], [1, 1000]]
    max_magnitude = 100
    c = 299792.458
    vel = c * np.log(1 + redshift)  # eq.(8) of Cappellari (2017)
    start = (vel, 15)  # (km/s), starting guess for [V, sigma]
    sps_name = "emiles"

    # field = 1
    # fibre = 362
    # plot_single(field, fibre, redshift, fwhm, window, sps_name, start, bounds=None)

    matchdata = "Literature_Data/beasely2008_matches_redo.fits"
    # matchdata = "Literature_Data/hughesmatches.fits"
    compare = ad.Compare(field_list, 1, save_directory)
    compareddata = compare.compare_data(matchdata)

    # x, y, yerr, mags, _ = compareddata.velcompare(
    #     sps_name,
    #     fwhm,
    #     window,
    #     redshift,
    #     start,
    #     bounds=bounds,
    #     mag=max_magnitude,
    #     debug=True,
    #     gpactive=False,
    #     saveppxf=True,
    #     snr_colormap=True,
    #     snr_target=10.0,
    # )

    compare.full_data(
        sps_name,
        fwhm,
        window,
        redshift,
        start,
        bounds=bounds,
        mag=max_magnitude,
        gpactive=True,
    )

    # df = pd.dataframe(
    #     {
    #         "rv b08": x,
    #         "rv aao - rv b08": y,
    #         "rv error": yerr,
    #         "magnitude": mags,
    #     }
    # )
    #
    # csvdirectory = save_directory / "csv"
    # csvdirectory.mkdir(parents=true, exist_ok=true)
    # csvfile = str(csvdirectory / "data.txt")
    # df.to_csv(csvfile)


if __name__ == "__main__":  # just good practice tbh
    main()
# TODO: ADD COLUMNS - pmra, pmdec, fill empty with 99, get reported error on those
# TODO: ADD COLUMNS - GAIA's RA and DEC + ours
# TODO: if errors are large
# TODO: sqrt((ra_AAO - ra_GAIA)**2 + (dec_AAO - dec_GAIA)**2) is our reported difference (units of arcsec)
# TODO: ADD COLUMN - Apparent Magnitude
