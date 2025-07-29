"""Module for spectral data processing and stellar kinematic fitting.

Provides tools for flux-conserving resampling and spectral velocity/dispersion
fitting using pPXF and SPS templates.

Classes
-------
SNRResample
    Resamples 1D spectra while conserving flux using `specutils`.

Velocity
    Handles 1D spectral data preprocessing and performs kinematic fitting
    using the pPXF method with SPS templates.

Notes
-----
This module uses the following third-party libraries:
- NumPy
- Astropy
- specutils
- matplotlib
- pPXF (Cappellari et al.)

Examples
--------
>>> from mymodule import Velocity
>>> vel = Velocity(data, header, variance)
>>> vel.resample(binwidth=4)
>>> result = vel.pp("E-MILES", fwhm=2.5, redshift=0.003, start=(100., 150.))

Author
------
Carl Aquino
carl.aquino@ucalgary.ca

"""

from __future__ import annotations

import os
from pathlib import Path
from time import perf_counter as clock
from typing import TYPE_CHECKING

import astropy.units as u
import matplotlib as mpl
import numpy as np
import ppxf.ppxf_util as util
import ppxf.sps_util as lib
from ppxf.ppxf import ppxf
from specutils import Spectrum
from specutils.manipulation import FluxConservingResampler

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike

mpl.use("QtAgg")

save_directory = Path("Fits_Processing")

ppxf_dir = Path(util.__file__).parent

num_cores = os.cpu_count()


class SNRResample:
    """A class for resampling a spectrum using flux-conserving resampling.

    This class takes an input flux array and a corresponding wavelength axis.
    This allows the user to resample the array into a coarser grid using `specutils`
    FluxConservingResampler.

    Parameters
    ----------
    inputflux : np.ndarray or list
        1D array of input flux values.
    wavelength : np.ndarray
        1D array of corresponding wavelengths.

    Attributes
    ----------
    input : np.ndarray or list
        Original flux values.
    lam : np.ndarray
        Original wavelength array.
    spec : Spectrum
        specutils Spectrum object used for resampling.

    Methods
    -------
    resample(binwidth)
        Resamples the spectrum into fewer bins and returns new flux
        and wavelength arrays.

    """

    def __init__(self, inputflux: np.ndarray | list, wavelength: np.ndarray) -> None:
        """Initialize a SNRResample instance.

        Parameters
        ----------
        inputflux : np.ndarray or list
            1D array or list of input flux values to be resampled.
        wavelength : np.ndarray
            1D array of corresponding wavelength values.

        """
        self.input = inputflux
        self.lam = wavelength
        self.spec = Spectrum(
            flux=self.input * u.count,  # type: ignore[attr-defined]
            spectral_axis=self.lam * u.AA,  # type: ignore[attr-defined]
        )

    def resample(self, binwidth: float) -> tuple[np.ndarray, np.ndarray]:
        """Resample the input spectrum using flux-conserving resampling.

        The number of bins is determined by dividing the input length by the given bin width.
        A new wavelength grid is generated accordingly, and the spectrum is
        rebinned to match.

        Parameters
        ----------
        binwidth : float
            Defines the bin spacing factor relative to the original data.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            The resampled flux and wavelength arrays.

        """
        # Takes the entire length of the array, divides it by bin width
        num_bins = int(len(self.input) // binwidth)
        trimmed_lam = (
            np.linspace(self.lam.min(), self.lam.max(), num_bins) * u.AA  # type: ignore[attr-defined]
        )  # Trims the input wavelength to the new bin (will have smaller array entries)
        resampler = FluxConservingResampler()  # Object for resampling
        # Resamples bin
        rebinned = resampler(self.spec, trimmed_lam)

        # Gets the values of each resampled 1D arrays.
        input_resamp = rebinned.flux.value
        lam_resamp = rebinned.spectral_axis.value

        return input_resamp, lam_resamp


class Velocity:
    """A class for processing and fitting 1D spectra to determine stellar kinematics using pPXF.

    This class handles NaN masking, optional wavelength trimming, variance treatment,
    flux-conserving resampling, log-rebinning, SNR calculation, and velocity fitting
    via pPXF using an SPS model grid.

    Parameters
    ----------
    data : array-like
        1D flux array from the spectrum.
    header : dict-like
        FITS header containing CRVAL1, CDELT1, NAXIS1, and optionally CRPIX1.
    variance : array-like
        1D variance array matching the flux.
    window : tuple[int, int] or None, optional
        Optional (min_wavelength, max_wavelength) to crop the spectrum.

    Attributes
    ----------
    f : np.ndarray
        Processed flux array (possibly trimmed and resampled).
    var : np.ndarray
        Variance array corresponding to `f`.
    std : np.ndarray
        Standard deviation (sqrt of `var`).
    w : np.ndarray
        Wavelength array corresponding to `f`.
    ln_flux : np.ndarray
        Log-rebinned, normalized flux array.
    ln_lam1 : np.ndarray
        Log wavelength grid.
    velscale : float
        Constant velocity scale (km/s per pixel) after log-rebinning.
    noise : np.ndarray
        Normalized noise vector for use in pPXF.
    snr : float
        Median signal-to-noise ratio of the spectrum.

    Methods
    -------
    resample(binwidth)
        Downsamples the flux and variance arrays using flux-conserving resampling.
    pp(...)
        Runs the pPXF fit on the preprocessed spectrum and returns the fit result object.

    """

    def __init__(
        self,
        data: ArrayLike,
        wave: ArrayLike,
        variance: ArrayLike,
        window: tuple[int, int] | None = None,
    ) -> None:
        """Initialize a Velocity instance for spectral processing and fitting.

        Parameters
        ----------
        data : array-like
            1D flux array of the spectrum.
        wave : array-like
            1D wave array of the spectrum.
        variance : array-like
            1D variance array corresponding to `data`.
        window : tuple of int, optional
            Optional wavelength window (min, max) to trim the spectrum before processing.
            If None, the full spectrum is used.

        """
        epsilon = 1e-8  # small positive floor to avoid zeroes

        f = np.array(data)
        var = np.array(variance)
        w = np.array(wave)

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
            min_idx = np.abs(w - (minimum)).argmin()
            max_idx = np.abs(w - (maximum)).argmin()
            f_trim = f[min_idx:max_idx]
            w_trim = w[min_idx:max_idx]
            var_trim = var[min_idx:max_idx]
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

    def resample(self, binwidth: float) -> None:
        """Resample the flux and variance arrays to reduce resolution while conserving flux.

        Parameters
        ----------
        binwidth : float
            Multiplicity of bin width relative to the current bin width.

        Updates
        -------
        self.f, self.var, self.std, self.w, self.ln_flux, self.ln_lam1,
        self.velscale, self.noise, self.snr
            Updated attributes for the resampled spectrum.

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
        redshift: float,
        start: tuple[float, float],
        fixed: None | tuple[int, int] = None,
        bounds: None | Sequence[Sequence[int]] = None,
        debug: bool = False,
        gpactive: bool = True,
        goodpixels: None | np.ndarray = None,
        sps: None | lib.sps_lib = None,
    ) -> ppxf:  # type: ignore[attr-defined]
        """Run pPXF velocity and dispersion fitting on the preprocessed spectrum.

        Downloads the relevant SPS template if not found locally, constructs the pPXF
        input grid, and returns the fit result.

        Parameters
        ----------
        sps_name : str
            Identifier for the SPS model file (e.g., 'E-MILES').
        fwhm : float
            FWHM resolution of the model templates.
        redshift : float
            Initial guess redshift for goodpixels masking.
        start : tuple[float, float]
            Initial guess [V, sigma] for pPXF fit.
        fixed : tuple[int, int] or None, optional
            Fixed values for pPXF moments (default is (0, 0)).
        bounds : Sequence[Sequence[int]] or None, optional
            Lower and upper bounds for pPXF moments (default is [[0, 1000], [1, 50]]).
        debug : bool, optional
            If True, prints timing and fit error estimates (default False).
        gpactive : bool, optional
            If True, computes goodpixels mask from redshift and template range (default True).
        goodpixels : np.ndarray
            Sets a goodpixels array.
        sps : sps_lib
            Sets a stellar library.

        Returns
        -------
        ppxf.ppxf
            The pPXF fit result object.

        """
        # Turns attributes into variables inside the method
        velscale = self.velscale
        gc = self.ln_flux
        ln_lam1 = self.ln_lam1
        noise = self.noise

        if fixed is None:
            fixed = (0, 0)
        if bounds is None:
            bounds = [[0, 1000], [1, 50]]

        # Grabs the database model (emiles is used by standard)
        if sps is None:
            basename = f"spectra_{sps_name}_9.0.npz"
            filename = ppxf_dir / "sps_models" / basename
            sps = lib.sps_lib(filename, velscale, fwhm)

        # Grabs system time
        t = clock()

        if gpactive:  # If self-goodpixels filtering is activated, do this
            lam_range_temp = [np.min(sps.lam_temp), np.max(sps.lam_temp)]
            goodpixels = util.determine_goodpixels(ln_lam1, lam_range_temp, redshift)  # type: ignore[attr-defined]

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
            degree=4,
            quiet=True,
            bounds=bounds,
            goodpixels=goodpixels,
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
            prec_limit = 1000
            if prec <= prec_limit:
                prec = int(prec)  # two digits of uncertainty
                print(
                    f"Best-fitting redshift z = {redshift_fit:#.{prec}f}",
                    f"+/- {redshift_err:#.{prec}f}",
                )
            else:
                print("Not Applicable")
        return pp
