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
from astropy.table import Table
from ppxf.ppxf import ppxf
from specutils import Spectrum
from specutils.manipulation import FluxConservingResampler
from tqdm import tqdm

mpl.use("QtAgg")

save_directory = Path("Fits_Processing")

ppxf_dir = Path(util.__file__).parent

num_cores = os.cpu_count()


class Error:
    """
    Calculates Error using Monte-Carlo simulation

    Parameters
    -------------


    Attributes
    -------------

    """

    def __init__(self) -> None:
        pass


class SNRResample:
    """
    A class for resampling a spectrum using flux-conserving resampling

    This class takes an input flux array and a corresponding wavelength axis.
    This allows the user to resample the array into a coarser grid using `specutils`
    FluxConservingResampler.

    Parameters
    -------------
        input (np.ndarray): 1D array of input flux array
        wavelength (np.ndarray): 1D array of corresponding wavelength.

    Attributes
    -------------
        input (np.ndarray): Original flux values
        lam (np.ndarray): Original wavelength array.
        spec (Spectrum): specutils.Spectrum object used for resampling

    Methods
    -------------
        resample(binwidth): Resamples the spectrum into fewer binds and returns new flux
                            and wavelength arrays.
    """

    def __init__(self, input: np.ndarray, wavelength: np.ndarray) -> None:
        self.input = input
        self.lam = wavelength
        self.spec = Spectrum(
            flux=self.input * u.count,  # type:ignore
            spectral_axis=self.lam * u.AA,  # type:ignore
        )

    def resample(self, binwidth: float):
        """
        Resample the input spectrum using flux-conserving resampling.

        The number of bins is determined by dividing the input length by the given bin width.
        A new wavelength grid is generated accordingly, and the spectrum is
        rebinned to match.

        Parameters
        -------------
            binwidth (float): Defines bin spacing.

        Returns
        -------------
            tuple[np.ndarray, np.ndarray]: The resampled flux and wavelength arrays.
        """
        # Takes the entire length of the array, divides it by bin width
        num_bins = int(len(self.input) // binwidth)
        trimmed_lam = (
            np.linspace(self.lam.min(), self.lam.max(), num_bins) * u.AA  # type: ignore
        )  # Trims the input wavelength to the new bin (will have smaller array entries)
        resampler = FluxConservingResampler()  # Object for resampling
        # Resamples bin
        rebinned = resampler(self.spec, trimmed_lam)

        # Gets the values of each resampled 1D arrays.
        input_resamp = rebinned.flux.value
        lam_resamp = rebinned.spectral_axis.value

        return input_resamp, lam_resamp


class Velocity:
    """
    A class for processing and fitting 1D spectra to determine stellar kinematics using pPXF.

    This class handles NaN masking, optional wavelength trimming, variance treatment,
    flux-conserving resampling, log-rebinning, SNR calculation, and velocity fitting
    via pPXF using an SPS model grid.

    Attributes
    -------------
        f (np.ndarray): Processed flux array (possibly trimmed and resampled).
        var (np.ndarray): Variance array corresponding to `f`.
        std (np.ndarray): Standard deviation (sqrt(var)).
        w (np.ndarray): Wavelength array corresponding to `f`.
        ln_flux (np.ndarray): Log-rebinned, normalized flux array.
        ln_lam1 (np.ndarray): Log wavelength grid.
        velscale (float): Constant velocity scale (km/s per pixel) after log-rebinning.
        noise (np.ndarray): Normalized noise vector for use in pPXF.
        snr (float): Median signal-to-noise ratio of the spectrum.

    Parameters
    -------------
        data (array-like): 1D flux array from the spectrum.
        header (dict-like): FITS header containing CRVAL1, CDELT1, NAXIS1, and optionally CRPIX1.
        variance (array-like): 1D variance array matching the flux.
        window (tuple or None): Optional (min_wavelength, max_wavelength) to crop spectrum.

    Methods
    -------------
        resample(binwidth): Downsamples the flux and variance arrays using flux-conserving resampling.
        pp(...): Runs the pPXF fit on the preprocessed spectrum and returns the fit result object.
    """

    def __init__(self, data, header, variance, window=None) -> None:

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
        noise = noise / np.median(noise)
        self.ln_flux = ln_f
        self.ln_lam1 = ln_w
        self.velscale = velscale
        self.noise = noise
        self.snr = np.median(self.f / self.std)

    def resample(self, binwidth: float):
        """
        Resample the flux and variance arrays to reduce resolution while conserving flux.

        Parameters
        -------------
            binwidth (float): Multiplicity of bin width to the current bin width

        Updates:
        -------------
            self.f, self.var, self.std, self.w, self.ln_flux, self.ln_lam1,
            self.velscale, self.noise, self.snr: updated for the resampled spectrum.
        """
        # flux resample
        epsilon = 1e-8
        fluxresampler = SNRResample(self.f, self.w)
        f, w = fluxresampler.resample(binwidth)

        # variance resample
        varresampler = SNRResample(self.var, self.w)
        var, w = varresampler.resample(binwidth)

        # gets rid of problematic datapoints (infinities and NaNs)
        fnans = np.isnan(f)
        x = np.arange(len(f))
        f[fnans] = np.interp(x[fnans], x[~fnans], f[~fnans])
        fzeroes = f == 0.0
        f[fzeroes] = epsilon
        varnans = np.isnan(var)
        var[varnans] = epsilon

        # Rebins to log space and cleans up NaNs again (idk why i have to do this again tbh)
        ln_f, ln_w, velscale = util.log_rebin(self.w, self.f)
        ln_f = ln_f / np.median(ln_f)
        noise, _, _ = util.log_rebin(self.w, self.std)
        noise = np.nan_to_num(noise, nan=epsilon, posinf=epsilon, neginf=epsilon)
        noise = np.abs(noise)
        noise = np.clip(noise, epsilon, np.inf)
        noise = noise / np.median(noise)

        # Updates the values for the resampled spectra
        self.f = f
        self.var = var
        self.std = np.sqrt(var)
        self.w = w
        self.ln_flux = ln_f
        self.ln_lam1 = ln_w
        self.velscale = velscale
        self.noise = noise
        self.snr = np.median(self.f / self.std)

    def pp(
        self,
        sps_name: str,
        fwhm: float,
        redshift,
        start,
        fixed=[0, 0],
        bounds=[[0, 1000], [1, 50]],
        debug=False,
        gpactive=True,
    ):
        """
        Run pPXF velocity and dispersion fitting on the preprocessed spectrum.

        Downloads the relevant SPS template if not found locally, constructs the pPXF
        input grid, and returns the fit result.

        Parameters
        -------------
            sps_name (str): Identifier for the SPS model file (e.g., 'E-MILES').
            fwhm (float): FWHM resolution of the model templates.
            redshift (float): Initial guess redshift for goodpixels masking.
            start (list or tuple): Initial guess [V, sigma] for pPXF fit.
            fixed (list): List of fixed values for pPXF moments (e.g., [0, 0]).
            bounds (list of lists): Lower and upper bounds for pPXF moments.
            debug (bool): If True, prints timing and fit error estimates.
            gpactive (bool): If True, computes goodpixels mask from redshift and template range.

        Returns
        -------------
            ppxf.ppxf: The pPXF fit result object.
        """
        # Turns attributes into variables inside the method
        velscale = self.velscale
        gc = self.ln_flux
        ln_lam1 = self.ln_lam1
        noise = self.noise

        # Grabs the database model (emiles is used by standard)
        basename = f"spectra_{sps_name}_9.0.npz"
        filename = ppxf_dir / "sps_models" / basename
        if not filename.is_file():
            url = "https://raw.githubusercontent.com/micappe/ppxf_data/main/" + basename
            request.urlretrieve(url, filename)
        sps = lib.sps_lib(filename, velscale, fwhm)

        # Grabs system time
        t = clock()

        if gpactive:  # If goodpixels filtering is activated, do this
            lam_range_temp = [np.min(sps.lam_temp), np.max(sps.lam_temp)]
            goodPixels = util.determine_goodpixels(ln_lam1, lam_range_temp, redshift)
        else:  # Otherwise, just set it was none
            goodPixels = None

        # Pass through pPXF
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
            degree=6,
            quiet=True,
            bounds=bounds,
            goodpixels=goodPixels,
        )

        if debug:  # just for the sake of seeing what the outputs are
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
    rebin_width = 0
    if snr_old < snr_target:
        rebin_width = (snr_target / snr_old) ** 2
        # i just remember this from observational astrophysics
        vget.resample(rebin_width)
    if not np.all(vget.f == 0.0) and magnitude < mag:
        pp = vget.pp(sps_name, fwhm, redshift, start, fixed, bounds, gpactive=gpactive)
        snr = vget.snr
        print(rebin_width, snr_old, snr, pp.chi2)
        return pp, snr, magnitude, literature_rv
    return None


def _getvel_multi(args):
    (
        field,
        fibrenum,
        gcid,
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

    if not np.all(vget.f == 0.0) and magnitude < mag:
        pp = vget.pp(sps_name, fwhm, redshift, start, fixed, bounds, gpactive=gpactive)

        snr = vget.snr
        return gcid, ra, dec, pp, snr, magnitude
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

    def full_data(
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
        args = (
            sps_name,
            fwhm,
            window,
            redshift,
            start,
            fixed,
            bounds,
            mag,
            # debug=False,
            gpactive,
            # saveppxf=False,
            snr_target,
        )
        data = []
        for fieldnum, field in enumerate(self.fieldlist, start=1):
            hduf = fits.open(field)
            dataf = hduf[2].data  # type: ignore
            data_fibres = []
            for fibrenum, fibredata in enumerate(dataf, start=1):
                gcid = fibredata[0]
                data_fibres.append([fibrenum, gcid])
            data.append([field, fieldnum, data_fibres])
        return _CompareResult(data)._getvel(*args)


class _CompareResult:
    def __init__(self, data, fielddata=None) -> None:
        self.data = data
        self.fielddata = fielddata

    def _getvel(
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
        mags = []
        x = []
        y = []
        rv = []
        drv = []
        snr_list = []
        gcid_list = []

        tasks = []
        for field, _, fibre_data in self.data:
            for fibrenum, gcid in fibre_data:
                args = (
                    field,
                    fibrenum,
                    gcid,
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
                    gcid, ra, dec, pp, snr, magnitude = processes_result
                    ppxf_rv = pp.sol[0]
                    ppxf_drv = pp.error[0]
                    # sigma = pp.sol[1]
                    # lam = pp.lam
                    # gal = pp.galaxy
                    # fit = pp.bestfit

                    x.append(ra)
                    y.append(dec)
                    rv.append(ppxf_rv)
                    drv.append(ppxf_drv)
                    mags.append(magnitude)
                    snr_list.append(snr)

            plt.figure()
            scatter = plt.scatter(x, y, c=rv, cmap="coolwarm")
            cb = plt.colorbar(scatter)
            cb.set_label(r"Radial Velocity ($km s^{-1}$)")
            plt.xlabel("RA (deg)")
            plt.ylabel("DEC (deg)")
            plt.grid()
            plt.show()
            savedir = Path("Fits_Processing/Map")
            savedir.mkdir(parents=True, exist_ok=True)
            plt.savefig(f"{savedir}/velocitymap.png")
            plt.close()

            table = Table(
                [gcid_list, x, y, rv, drv, snr_list],
                names=("GCID", "RA", "DEC", "RV", "dRV", "S/N"),
            )
            table.write(
                f"{savedir}/output.txt", format="ascii.fixed_width", overwrite=True
            )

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
            plt.ylim(-800, 800)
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
# monte carlo error estimation
# get default error spectrum, add gaussian of mean of that error
# wtf
