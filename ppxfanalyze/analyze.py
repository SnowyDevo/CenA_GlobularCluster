import os
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter as clock
from urllib import request

import astropy.units as u
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import ppxf.ppxf_util as util
import ppxf.sps_util as lib
from astropy.io import fits
from ppxf.ppxf import ppxf
from specutils import Spectrum
from specutils.manipulation import FluxConservingResampler
from tqdm import tqdm

matplotlib.use("QtAgg")

save_directory = Path("Fits_Processing")

ppxf_dir = Path(util.__file__).parent

num_cores = os.cpu_count()


class Velocity:
    def __init__(self, data, header, variance, window) -> None:
        crval = header["CRVAL1"]
        cdelt = header["CDELT1"]
        naxis = header["NAXIS1"]
        crpix = header.get("CRPIX1", 1.0)  # default to 1 if missing

        f = np.array(data)
        var = np.array(variance)
        w = np.sort(crval + (np.arange(naxis) - (crpix - 1)) * cdelt)
        if window == None:
            fnans = np.isnan(f)
            x = np.arange(len(f))
            f[fnans] = np.interp(x[fnans], x[~fnans], f[~fnans])

            vnans = np.isnan(variance)
            var[vnans] = 0.0

            self.var = np.sqrt(var)
            self.f = f
            self.w = w
        else:
            nans = np.isnan(f)
            x = np.arange(len(f))
            f[nans] = np.interp(x[nans], x[~nans], f[~nans])

            vnans = np.isnan(variance)
            var[vnans] = 0.0

            minimum, maximum = window
            min = np.abs(w - (minimum)).argmin()
            max = np.abs(w - (maximum)).argmin()
            f_trim = f[min:max]
            w_trim = w[min:max]
            var_trim = var[min:max]
            self.var = np.sqrt(var_trim)
            self.f = f_trim
            self.w = w_trim

        ln_f, ln_w, velscale = util.log_rebin(self.w, self.f)
        ln_f = ln_f / np.median(ln_f)
        noise, _, _ = util.log_rebin(self.w, self.var)
        self.ln_flux = ln_f
        self.ln_lam1 = ln_w
        self.velscale = velscale
        self.noise = noise

    def pp(
        self,
        sps_name,
        fwhm,
        redshift,
        start,
        fixed=[0, 0],
        bounds=[[0, 1000], [1, 50]],
        debug=False,
        gpactive=True,
    ):
        velscale = self.velscale
        gc = self.ln_flux
        ln_lam1 = self.ln_lam1
        noise = self.noise

        basename = f"spectra_{sps_name}_9.0.npz"
        filename = ppxf_dir / "sps_models" / basename
        if not filename.is_file():
            url = "https://raw.githubusercontent.com/micappe/ppxf_data/main/" + basename
            request.urlretrieve(url, filename)
        sps = lib.sps_lib(filename, velscale, fwhm)
        t = clock()
        if gpactive:
            lam_range_temp = [np.min(sps.lam_temp), np.max(sps.lam_temp)]
            goodPixels = util.determine_goodpixels(ln_lam1, lam_range_temp, redshift)
        else:
            goodPixels = None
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
            goodpixels=goodPixels,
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
                    f"Best-fitting redshift z = {redshift_fit:#.{prec}f}"
                    f"+/- {redshift_err:#.{prec}f}"
                )
            else:
                print(f"Not Applicable")
        return pp


def _velcompare_multi(args):
    (
        field,
        fibrenum,
        window,
        sps_name,
        fwhm,
        redshift,
        start,
        fixed,
        bounds,
        literature_rv,
        mag,
        gpactive,
    ) = args

    hdu = fits.open(field)
    data = hdu[0].data[fibrenum - 1]  # type: ignore
    header = hdu[0].header  # type: ignore
    variance = hdu[1].data[fibrenum - 1]  # type:ignore
    vget = Velocity(data, header, variance, window)
    magnitude = hdu[2].data[fibrenum - 1][10]  # type: ignore

    if np.all(vget.f == 0.0) == False and magnitude < mag:
        pp = vget.pp(sps_name, fwhm, redshift, start, fixed, bounds, gpactive=gpactive)
        results = pp, literature_rv, magnitude
        return results
    else:
        return None


class Compare:
    def __init__(self, fieldlist, fieldnum, save_directory):
        self.fieldlist = fieldlist
        self.fieldnum = fieldnum
        self.save_dir = save_directory

    def compare_data(self, matchdata, debug=False):
        fielddata = self.fieldlist[self.fieldnum - 1]
        self.fielddata = fielddata
        hduf = fits.open(fielddata)
        dataf = hduf[2].data  # type: ignore

        hduc = fits.open(matchdata)
        datac = hduc[1].data  # type: ignore

        datac_map = {row[1]: [idx, row[0]] for idx, row in enumerate(datac)}
        data = []
        for fibrenum, row in enumerate(dataf, start=1):
            if row[0] in datac_map:
                rvidx = datac_map[row[0]][0]
                radial_velocity = datac[rvidx][7]
                if debug:
                    fibre_numberdebug = datac_map[row[0]][1]
                    print(
                        f"DEBUG: {radial_velocity} RV : {row[0]}\n       {fibre_numberdebug} {fibrenum}"
                    )
                if radial_velocity <= 2000:
                    data.append([fibrenum, radial_velocity])
        return data

    def velcompare(
        self,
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
        gpactive=True,
        saveppxf=False,
    ):
        y = []
        x = []
        mags = []
        fits = []
        yerr = []
        pplist = []
        tasks = [
            (
                self.fielddata,
                fibrenum,
                window,
                sps_name,
                fwhm,
                redshift,
                start,
                fixed,
                bounds,
                literature_rv,
                mag,
                gpactive,
            )
            for fibrenum, literature_rv in data
        ]
        with Pool(processes=num_cores) as pool:
            results = tqdm(
                pool.imap(_velcompare_multi, tasks),
                total=len(tasks),
                desc="Finding Velocities",
            )
            for xymag in results:
                if xymag != None:
                    pp, data_rv, magnitude = xymag
                    # get pp data
                    ppxf_rv = pp.sol[0]
                    lam = pp.lam
                    gal = pp.galaxy
                    fit = pp.bestfit
                    sigma = pp.sol[1]
                    # append into arrays
                    y.append(ppxf_rv - data_rv)
                    x.append(data_rv)
                    mags.append(magnitude)
                    fits.append((lam, gal, fit))
                    yerr.append(sigma)
                    pplist.append(pp)
        if debug:
            _, ax = plt.subplots(ncols=2, nrows=5)
            ax = ax.ravel()
            for i, p in enumerate(fits):
                if i < 10:
                    lam, gal, fit = p
                    ax[i].plot(lam, gal, "k", label=f"B08: {x[i]}")
                    ax[i].plot(lam, fit, "r", label=f"OURDATA: {(y[i]+x[i]):.0f}")
                    ax[i].set_ylim(-1, 6)
            plt.show()

        if saveppxf:
            directory = "Fits_Processing/pPXF_results"
            os.makedirs(directory, exist_ok=True)
            for i, pp in enumerate(pplist):
                pp.plot()
                plt.title(f"pPXF of data with RV = {pp.sol[0]}")
                plt.savefig(f"{directory}/{x[i]:.4g}.png")
                plt.close()

        plt.figure()
        plt.errorbar(
            x,
            y,
            yerr,
            capsize=5,
            barsabove=False,
            fmt="none",
            ecolor="gray",
            alpha=0.7,
            zorder=1,
        )
        scatter = plt.scatter(x, y, c=mags, cmap="viridis", zorder=2)
        cb = plt.colorbar(scatter)
        cb.set_label("Magnitude")  # label for colorbar
        plt.ylabel(r"$v_{AAO}-v_{B08}$")
        plt.xlabel(r"$v_{B08}$")
        plt.title("pPXF Radial Velocity to Beasely2008 Matches")
        plt.grid()
        plt.show()
        return x, y, yerr, mags, fits
