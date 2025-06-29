import os
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter as clock
from urllib import request

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import ppxf.ppxf_util as util
import ppxf.sps_util as lib
from astropy.io import fits
from natsort import natsorted
from ppxf.ppxf import ppxf
from tqdm import tqdm

matplotlib.use("QtAgg")

ppxf_dir = Path(util.__file__).parent

save_directory = Path("Fits_Processing")

num_cores = os.cpu_count()

templates = "MILES_library_v9.1_FITS"
fielddir = Path("CenA_2dF_Final_Spectra")
field_list = [
    fielddir / "field1_combined_latest.fits",
    fielddir / "field2_combined.fits",
    fielddir / "field3_combined_mar15_2022.fits",
    fielddir / "field4_combined.fits",
    fielddir / "field5_combined_mar24_2022.fits",
    fielddir / "field6_combined_mar25_2022.fits",
]
field_listtxt = [
    fielddir / "field1_fibres.txt",
    fielddir / "field2_fibres.txt",
    fielddir / "field3_fibres.txt",
    fielddir / "field4_fibres.txt",
    fielddir / "field5_fibres.txt",
    fielddir / "field6_fibres.txt",
]

template_list = natsorted(
    [f for f in os.listdir(templates) if os.path.isfile(os.path.join(templates, f))]
)


def opendata(file):
    hdu = fits.open(file)
    data = hdu[0].data  # type:ignore
    header = hdu[0].header  # type:ignore

    crval = header["CRVAL1"]
    cdelt = header["CDELT1"]
    crpix = header.get("CRPIX1", 1.0)  # default to 1 if missing

    f = np.array(data)
    w = crval + (np.arange(len(f)) - (crpix - 1)) * cdelt
    return f, w


# add some range filtering here btw
def trim(f, w, extrusion, window):
    if window == None:
        return f, w
    else:
        nans = np.isnan(f)
        x = np.arange(len(f))
        f[nans] = np.interp(x[nans], x[~nans], f[~nans])
        minimum, maximum = window
        min = np.abs(w - (minimum - extrusion)).argmin()
        max = np.abs(w - (maximum + extrusion)).argmin()
        f_trim = f[min:max]
        w_trim = w[min:max]
        return f_trim, w_trim


# just copying in some code cause i have no idea what any of this means right now
def rebin_wavelengths(f, w):
    ln_f, ln_w, velscale = util.log_rebin(w, f)
    ln_f = ln_f / np.median(ln_f)  # normalize spectrum to avoid numerical issues
    noise = np.full_like(ln_f, 0.0047)  # assume constant noise per pixel here
    return noise, ln_f, ln_w, velscale


# plots via ppxf method
def ppxf_plot(
    sps_name,
    velscale,
    fwhm,
    gc,
    ln_lam1,
    redshift,
    noise,
    start,
    debug=False,
    fixed=[0, 0],
    bounds=[[0, 1000], [1, 50]],
):
    basename = f"spectra_{sps_name}_9.0.npz"
    filename = ppxf_dir / "sps_models" / basename
    if not filename.is_file():
        url = "https://raw.githubusercontent.com/micappe/ppxf_data/main/" + basename
        request.urlretrieve(url, filename)
    sps = lib.sps_lib(filename, velscale, fwhm)
    t = clock()
    pp = ppxf(
        sps.templates,
        gc,
        noise,
        velscale,
        start,
        moments=2,
        fixed=fixed,
        lam=np.exp(ln_lam1),
        lam_temp=sps.lam_temp,
        degree=4,
        quiet=True,
        bounds=bounds,
    )
    if debug:
        print("Elapsed time in pPXF: %.2f s" % (clock() - t))
        c = 299792.458
        errors = pp.error * np.sqrt(pp.chi2)  # Assume the fit is good chi2/DOF=1
        redshift_fit = (1 + redshift) * np.exp(pp.sol[0] / c) - 1  # eq. (5c) C23
        redshift_err = (1 + redshift_fit) * errors[0] / c  # eq. (5d) C23

        print("Formal errors:")
        print("     dV    dsigma")
        print("".join("%8.2g" % f for f in errors))
        prec = 1 - np.floor(np.log10(redshift_err))
        if prec <= 1000:
            prec = int(prec)  # two digits of uncertainty
            print(
                f"Best-fitting redshift z = {redshift_fit:#.{prec}f} "
                f"+/- {redshift_err:#.{prec}f}"
            )
        else:
            print(f"Not Applicable")
    return pp


# shortcut: c
def compared_data(field, field_number, matched_data):
    hduf = fits.open(field)
    dataf = hduf[2].data  # type: ignore

    hduc = fits.open(matched_data)
    datac = hduc[1].data  # type: ignore

    datac_map = {row[1]: [idx, row[0]] for idx, row in enumerate(datac)}
    data = []
    for fibre_number, row in enumerate(dataf, start=1):
        if row[0] in datac_map:
            rvidx = datac_map[row[0]][0]
            radial_velocity = datac[rvidx][7]
            # fibre_numberdebug = datac_map[row[0]][1]
            # print(
            #     f"DEBUG: {radial_velocity} RV : {row[0]}\n       {fibre_numberdebug} {fibre_number}"
            # )
            if radial_velocity <= 2000:
                data.append([field_number, fibre_number, radial_velocity])
    return data


def _velcompare_multi(args):
    (
        fieldnum,
        fibrenum,
        window,
        df,
        sps_name,
        fwhm,
        redshift,
        start,
        fixed,
        bounds,
        data_rv,
        mag,
    ) = args
    spectra = (
        f"{save_directory}/rows_fits_output/field_{fieldnum}/fibre_{fibrenum}.fits"
    )
    f, w = opendata(spectra)
    f, w = trim(f, w, extrusion=25, window=window)
    magnitude = df.loc[df["Index"] == fibrenum, "Mag"].values[0]
    if np.all(f == 0.0) == False and magnitude < mag:
        noise, gc, ln_lam1, velscale = rebin_wavelengths(f, w)
        pp = ppxf_plot(
            sps_name,
            velscale,
            fwhm,
            gc,
            ln_lam1,
            redshift,
            noise,
            start,
            fixed=fixed,
            bounds=bounds,
        )
        ppxf_rv = pp.sol[0]
        ppxf_sigma = pp.sol[1]
        results = ppxf_rv, data_rv, magnitude, pp.lam, pp.galaxy, pp.bestfit, ppxf_sigma
        # print(
        #     f"> Values: {ppxf_rv} {data_rv} {magnitude}\n> Fibre: {fibrenum, fieldnum}"
        # )
        return results
    else:
        return None


def velcompare(
    fielddir,
    data,
    sps_name,
    fwhm,
    window,
    redshift,
    start,
    fixed=[0, 0],
    bounds=None,
    mag=20,
    debug=False,
):
    df = pd.read_csv(
        str(fielddir),
        sep=r"\s+",
        comment="#",
        header=None,
        names=["Index", "Name", "Type", "Piv", "RA", "DEC", "Mag"],
    )
    y = []
    x = []
    mags = []
    fits = []
    yerr = []
    tasks = [
        (
            fieldnum,
            fibrenum,
            window,
            df,
            sps_name,
            fwhm,
            redshift,
            start,
            fixed,
            bounds,
            data_rv,
            mag,
        )
        for fieldnum, fibrenum, data_rv in data
    ]
    with Pool(processes=num_cores) as pool:
        results = tqdm(
            pool.imap(_velcompare_multi, tasks),
            total=len(tasks),
            desc="Finding Velocities",
        )
        for xymag in results:
            if xymag != None:
                ppxf_rv, data_rv, magnitude, lam, gal, fit, sigma = xymag
                y.append(ppxf_rv - data_rv)
                x.append(data_rv)
                mags.append(magnitude)
                fits.append((lam, gal, fit))
                yerr.append(sigma)
    if debug:  # whatever tf
        _, ax = plt.subplots(ncols=4, nrows=25)
        ax = ax.ravel()
        for i, p in enumerate(fits):
            lam, gal, fit = p
            ax[i].plot(lam, gal, "k", label=f"B08: {x[i]}")
            ax[i].plot(lam, fit, "r", label=f"OURDATA: {(y[i]+x[i]):.0f}")
        plt.show()

    plt.figure()
    plt.errorbar(x, y, yerr, capsize=5, barsabove=False, fmt=" b")
    scatter = plt.scatter(x, y, c=mags, cmap="viridis")
    cb = plt.colorbar(scatter)
    cb.set_label("Magnitude")  # label for colorbar
    plt.ylabel(rf"$v_r-$Beasely")
    plt.xlabel(rf"Beasely")
    plt.title("pPXF Radial Velocity to Beasely2008 Matches")
    plt.grid()
    plt.show()
    return x, y, yerr, mags, fits


def plot_single(field, fibre, redshift, fwhm, window, sps_name, start, bounds=None):
    file = (
        save_directory / "rows_fits_output" / f"field_{field}" / f"fibre_{fibre}.fits"
    )

    f, w = opendata(file)
    f, w = trim(f, w, extrusion=25, window=window)
    noise, gc, ln_lam1, velscale = rebin_wavelengths(f, w)

    pp = ppxf_plot(
        sps_name, velscale, fwhm, gc, ln_lam1, redshift, noise, start, bounds=bounds
    )

    pp.plot()
    plt.title(f"pPXF Fit With {sps_name} SPS Templates")
    plt.show()


def main():
    fwhm = 0.5
    redshift = 0.00183
    window = [4750, 5300]
    bounds = [[-200, 1000], [1, 100]]
    max_magnitude = 19
    c = 299792.458
    vel = c * np.log(1 + redshift)  # eq.(8) of Cappellari (2017)
    start = [vel, 15]  # (km/s), starting guess for [V, sigma]
    sps_name = "emiles"

    # field = 1
    # fibre = 362
    # plot_single(field, fibre, redshift, fwhm, window, sps_name, start, bounds=bounds)

    matchdata = "Literature_Data/beasely2008_matches_redo.fits"
    fieldnum = 1
    field_fits = field_list[fieldnum - 1]
    field_file = field_listtxt[fieldnum - 1]
    data = compared_data(field_fits, fieldnum, matchdata)

    x, y, yerr, mags, _ = velcompare(
        field_file,
        data,
        sps_name,
        fwhm,
        window,
        redshift,
        start,
        bounds=bounds,
        mag=max_magnitude,
    )

    df = pd.DataFrame(
        {
            "RV B08": x,
            "RV AAO - RV B08": y,
            "RV Error": yerr,
            "Magnitude": mags,
        }
    )

    csvdirectory = save_directory / "CSV"
    os.makedirs(csvdirectory, exist_ok=True)
    csvfile = str(csvdirectory / "data.csv")
    df.to_csv(csvfile)


if __name__ == "__main__":
    main()

# Green flag b/c emiles is giving me
# resample dimmer spectras
