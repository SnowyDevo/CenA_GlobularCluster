import os
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter as clock
from urllib import request

import astropy.units as u
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import ppxf.ppxf_util as util
import ppxf.sps_util as lib
from astropy.io import fits
from ppxf.ppxf import ppxf
from specutils import Spectrum
from specutils.manipulation import FluxConservingResampler
from tqdm import tqdm

mpl.use("QtAgg")

save_directory = Path("Fits_Processing")

ppxf_dir = Path(util.__file__).parent

num_cores = os.cpu_count()


class SNRResample:
    def __init__(self, input: np.ndarray, wavelength: np.ndarray) -> None:
        self.input = input
        self.lam = wavelength
        self.spec = Spectrum(
            flux=self.input * u.count,  # type:ignore
            spectral_axis=self.lam * u.AA,  # type:ignore
        )

    def resample(self, binwidth):
        num_bins = int(len(self.input) // binwidth)
        trimmed_lam = (
            np.linspace(self.lam.min(), self.lam.max(), num_bins) * u.AA  # type: ignore
        )  # type:ignore
        resampler = FluxConservingResampler()
        rebinned = resampler(self.spec, trimmed_lam)

        input_resamp = rebinned.flux.value
        lam_resamp = rebinned.spectral_axis.value

        return input_resamp, lam_resamp


class Velocity:
    def __init__(self, data, header, variance, window) -> None:

        epsilon = 1e-8  # small positive floor to avoid zeroes
        crval = header["CRVAL1"]
        cdelt = header["CDELT1"]
        naxis = header["NAXIS1"]
        crpix = header.get("CRPIX1", 1.0)  # default to 1 if missing

        f = np.array(data)
        var = np.array(variance)
        w = np.sort(crval + (np.arange(naxis) - (crpix - 1)) * cdelt)

        fnans = np.isnan(f)
        x = np.arange(len(f))
        f[fnans] = np.interp(x[fnans], x[~fnans], f[~fnans])
        fzeroes = f == 0.0
        f[fzeroes] = epsilon

        vnans = np.isnan(variance)
        var[vnans] = epsilon

        if window is None:
            # export self variables
            self.var = var
            self.std = np.sqrt(var)
            self.f = f
            self.w = w
        else:
            # trimming the spectra to a specified window
            minimum, maximum = window
            min = np.abs(w - (minimum)).argmin()
            max = np.abs(w - (maximum)).argmin()
            f_trim = f[min:max]
            w_trim = w[min:max]
            var_trim = var[min:max]
            # export again
            self.var = var_trim
            self.std = np.sqrt(var_trim)
            self.f = f_trim
            self.w = w_trim

        ln_f, ln_w, velscale = util.log_rebin(self.w, self.f)
        ln_f = ln_f / np.median(ln_f)
        noise, _, _ = util.log_rebin(self.w, self.std)
        noise = np.nan_to_num(noise, nan=epsilon, posinf=epsilon, neginf=epsilon)
        noise = np.abs(noise)
        noise = np.clip(noise, epsilon, np.inf)
        self.ln_flux = ln_f
        self.ln_lam1 = ln_w
        self.velscale = velscale
        self.noise = noise
        self.snr = np.median(self.f / self.std)

    def resample(self, binwidth):
        # flux resample
        epsilon = 1e-8
        fluxresampler = SNRResample(self.f, self.w)
        f, w = fluxresampler.resample(binwidth)
        # variance resample
        varresampler = SNRResample(self.var, self.w)
        var, w = varresampler.resample(binwidth)

        fnans = np.isnan(f)
        x = np.arange(len(f))
        f[fnans] = np.interp(x[fnans], x[~fnans], f[~fnans])
        fzeroes = f == 0.0
        f[fzeroes] = epsilon

        varnans = np.isnan(var)
        var[varnans] = epsilon

        self.f = f
        self.var = var
        self.std = np.sqrt(var)
        self.w = w

        ln_f, ln_w, velscale = util.log_rebin(self.w, self.f)
        ln_f = ln_f / np.median(ln_f)
        noise, _, _ = util.log_rebin(self.w, self.std)
        noise = np.nan_to_num(noise, nan=epsilon, posinf=epsilon, neginf=epsilon)
        noise = np.abs(noise)
        noise = np.clip(noise, epsilon, np.inf)
        self.ln_flux = ln_f
        self.ln_lam1 = ln_w
        self.velscale = velscale
        self.noise = noise
        self.snr = np.median(self.f / self.std)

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
            print("".join(f"{f:8.2g}" for f in errors))
            prec = 1 - np.floor(np.log10(redshift_err))
            if prec <= 1000:
                prec = int(prec)  # two digits of uncertainty
                print(
                    f"Best-fitting redshift z = {redshift_fit:#.{prec}f}"
                    f"+/- {redshift_err:#.{prec}f}"
                )
            else:
                print("Not Applicable")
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
        snr_target,
    ) = args

    hdu = fits.open(field)
    data = hdu[0].data[fibrenum - 1]  # type: ignore
    header = hdu[0].header  # type: ignore
    variance = hdu[1].data[fibrenum - 1]  # type:ignore
    vget = Velocity(data, header, variance, window)
    magnitude = hdu[2].data[fibrenum - 1][10]  # type: ignore
    snr_old = vget.snr
    if snr_old < snr_target:
        rebin_width = (snr_target / snr_old) ** 2
        # i just remember this from observational astrophysics
        vget.resample(rebin_width)
        snr = vget.snr
        print(rebin_width, snr_old, snr)
    if not np.all(vget.f == 0.0) and magnitude < mag:
        pp = vget.pp(sps_name, fwhm, redshift, start, fixed, bounds, gpactive=gpactive)
        snr = vget.snr
        return pp, snr, magnitude, literature_rv
    return None


def _getvel_multi(args):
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
        mag,
        gpactive,
        snr_target,
    ) = args

    hdu = fits.open(field)
    data = hdu[0].data[fibrenum - 1]  # type:ignore
    header = hdu[0].header  # type:ignore
    variance = hdu[1].data[fibrenum - 1]  # type:ignore
    vget = Velocity(data, header, variance, window)
    magnitude = hdu[2].data[fibrenum - 1][10]  # type:ignore
    ra = hdu[2].data[fibrenum - 1][1]  # type:ignore
    dec = hdu[2].data[fibrenum - 1][2]  # type:ignore
    if vget.snr < snr_target:
        rebin_width = (snr_target / vget.snr) ** 2
        # i just remember this from observational astrophysics
        vget.resample(rebin_width)

    if np.all(vget.f == 0.0) and magnitude < mag:
        pp = vget.pp(sps_name, fwhm, redshift, start, fixed, bounds, gpactive=gpactive)
        snr = vget.snr
        return ra, dec, pp, snr, magnitude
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
                    print(f"DEBUG: {radial_velocity} RV : {row[0]}")
                    print(f"       {fibre_numberdebug} {fibrenum}")
                if radial_velocity <= 2000:
                    data.append([fibrenum, radial_velocity])
        return _CompareResult(data, fielddata=fielddata)

    def full_data(self):
        data = []
        for fieldnum, field in enumerate(self.fieldlist, start=1):
            hduf = fits.open(field)
            dataf = hduf[2].data  # type: ignore
            data_fibres = []
            for fibrenum, _ in enumerate(dataf, start=1):
                data_fibres.append(fibrenum)
            data.append([field, fieldnum, data_fibres])
        return _CompareResult(data)


class _CompareResult:
    def __init__(self, data, fielddata=None) -> None:
        self.data = data
        self.fielddata = fielddata

    def getvel(
        self,
        sps_name,
        fwhm,
        window,
        redshift,
        start,
        fixed=[0, 0],
        bounds=None,
        mag=20,
        # debug=False,
        gpactive=True,
        # saveppxf=False,
        snr_target=20.0,
    ):
        tasks = []
        mags = []
        x = []
        y = []
        rv = []
        snr_list = []
        for field, _, fibre_data in self.data:
            for fibrenum in fibre_data:
                args = (
                    field,
                    fibrenum,
                    window,
                    sps_name,
                    fwhm,
                    redshift,
                    start,
                    fixed,
                    bounds,
                    mag,
                    gpactive,
                    snr_target,
                )
                tasks.append(args)
        with Pool(processes=num_cores) as pool:
            results = tqdm(
                pool.imap(_getvel_multi, tasks),
                total=len(tasks),
                desc="Finding velocities",
            )
            for processes_result in results:
                if processes_result is not None:
                    ra, dec, pp, snr, magnitude = processes_result
                    ppxf_rv = pp.sol[0]
                    # sigma = pp.sol[1]
                    # lam = pp.lam
                    # gal = pp.galaxy
                    # fit = pp.bestfit

                    x.append(ra)
                    y.append(dec)
                    rv.append(ppxf_rv)
                    mags.append(magnitude)
                    snr_list.append(snr)
            plt.figure()
            scatter = plt.scatter(x, y, c=rv, cmap="coolwarm")
            cb = plt.colorbar(scatter)
            cb.set_label("Radial Velocity ('km/s')")
            plt.xlabel("RA (radians)")
            plt.ylabel("DEC (radians)")
            plt.grid()
            plt.show()

    def velcompare(
        self,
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
        show=True,
        snr_colormap=False,
        snr_target=20.0,
    ):
        y = []
        x = []
        mags = []
        fits = []
        yerr = []
        pplist = []
        snr = []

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
                snr_target,
            )
            for fibrenum, literature_rv in self.data
        ]

        with Pool(processes=num_cores) as pool:
            results = tqdm(
                pool.imap(_velcompare_multi, tasks),
                total=len(tasks),
                desc="Finding velocities",
            )
            for xymag in results:
                if xymag is not None:
                    pp, snrval, magnitude, data_rv = xymag
                    # get pp data
                    ppxf_rv = pp.sol[0]
                    lam = pp.lam
                    gal = pp.galaxy
                    fit = pp.bestfit
                    error = pp.error[0]

                    # append into arrays
                    y.append(ppxf_rv - data_rv)
                    x.append(data_rv)
                    mags.append(magnitude)
                    snr.append(snrval)
                    fits.append((lam, gal, fit))
                    yerr.append(error)
                    pplist.append(pp)
        if debug:
            _, ax = plt.subplots(ncols=2, nrows=5)
            ax = ax.ravel()
            for i, p in enumerate(fits):
                if i < 10:
                    lam, gal, fit = p
                    ax[i].plot(lam, gal, "k", label=f"Literature: {x[i]}")
                    ax[i].plot(lam, fit, "r", label=f"OURDATA: {(y[i]+x[i]):.0f}")
                    ax[i].set_ylim(-1, 6)
            plt.show()

        if saveppxf:
            directory = Path("Fits_Processing/pPXF_results")
            directory.mkdir(parents=True, exist_ok=True)
            for i, pp in enumerate(pplist):
                pp.plot()
                plt.title(f"pPXF of data with RV = {pp.sol[0]}")
                plt.savefig(f"{directory}/{x[i]:.4g}.png")
                plt.close()

        if show:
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
            if snr_colormap:
                scatter = plt.scatter(x, y, c=snr, cmap="viridis", zorder=2)
                cb = plt.colorbar(scatter)
                cb.set_label("SNR")
            else:
                scatter = plt.scatter(x, y, c=mags, cmap="viridis", zorder=2)
                cb = plt.colorbar(scatter)
                cb.set_label("magnitude")  # label for colorbar
            plt.ylabel(r"$v_{AAO}-v_{lit}$")
            plt.xlabel(r"$v_{lit}$")
            plt.show()
        return x, y, yerr, mags, fits


# GOALS:
# column 1 is GCID
# column 2 is RA
# column 3 in DEC (not in radians)
# column 4 in RV by ppxf
# column 5 is dRV by ppxf
# column 6 is S/N as median f/ median err
# look up velocity dispersion for cen A
# draw up histogram of measured velocities


# simbad has 562kms^-1 for CenA limit as 3sigma as GC (round 1)
# measure proper motion for potential MW stars (query GAIA catalogue)
