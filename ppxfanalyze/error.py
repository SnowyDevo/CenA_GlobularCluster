"""Spectrum error analysis and velocity estimation via Monte Carlo simulations.

This module defines the `Error` class, which processes spectral data (flux,
wavelength, variance), prepares it for velocity fitting using pPXF, and estimates
velocity and dispersion uncertainties using noise-based resampling.

The simulation results are cached on disk using pickle files to avoid redundant
computation, allowing the script to resume after interruption.

Dependencies
------------
- NumPy
- CuPy
- pPXF (Penalized Pixel-Fitting)
- specutils-based SPS templates via `ppxf.sps_util`
- velocity.Velocity wrapper for spectral fitting

Notes
-----
- Cached `.pkl` files are stored under `Fits_Processing/Map/Cache/`.
- `pickle.load()` is used for internal trusted caching only and may trigger
  Ruff's S301 warning; this is safe in this controlled context.

See Also
--------
ppxf.ppxf : Main fitting function used within `Velocity.pp`

Author
------
Carl Aquino
carl.aquino@ucalgary.ca

"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import TYPE_CHECKING

import cupy as cp
import numpy as np
import ppxf.ppxf_util as util
import ppxf.sps_util as lib
from velocity import Velocity

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import ArrayLike

PPXF_DIR = Path(util.__file__).parent

CACHE_PATH = Path("Fits_Processing/Map/Cache")

CACHE_PATH.mkdir(parents=True, exist_ok=True)


class Error:
    """A class for handling spectrum error propagation and Monte Carlo velocity fitting.

    This class prepares a spectrum and its associated variance, applies optional
    wavelength window trimming, and supports Monte Carlo simulation of pPXF-based
    velocity fitting to estimate uncertainties.

    Parameters
    ----------
    data : ArrayLike
        The flux values of the spectrum.
    header : Mapping[str, float | int]
        FITS header containing spectral axis metadata (CRVAL1, CDELT1, etc.).
    variance : ArrayLike
        The per-pixel variance of the flux array.
    window : tuple of int, optional
        Minimum and maximum wavelength values for trimming the spectrum.
    cachepath : str or Path, optional
        Path to store cached results. Defaults to `CACHE_PATH`.

    Attributes
    ----------
    f : np.ndarray
        The processed flux array (NaNs filled, zeroes clipped).
    var : np.ndarray
        The processed variance array (NaNs clipped).
    std : np.ndarray
        The standard deviation derived from the variance.
    w : np.ndarray
        The wavelength array calculated from header metadata.
    cachepath : Path
        Directory path where cached results are saved.

    Methods
    -------
    errorvelocity(...)
        Estimate velocity and velocity dispersion using Monte Carlo simulations.

    """

    def __init__(
        self,
        data: ArrayLike,
        header: Mapping[str, float | int],
        variance: ArrayLike,
        window: tuple[int, int] | None = None,
        cachepath: str | Path = CACHE_PATH,
    ) -> None:
        """Initialize the Error object and prepare the spectrum.

        Fills NaNs, replaces zeroes with small epsilon, calculates wavelength array,
        and optionally trims the data to a specified wavelength window.

        Parameters
        ----------
        data : ArrayLike
            The flux values of the spectrum.
        header : Mapping[str, float | int]
            FITS header with required keys: CRVAL1, CDELT1, NAXIS1, and optionally CRPIX1.
        variance : ArrayLike
            The variance associated with each flux value.
        window : tuple of int, optional
            Minimum and maximum wavelength values to trim the spectrum.
        cachepath : str or Path, optional
            Directory path to save cache files. Defaults to CACHE_PATH.

        """
        epsilon = 1e-8  # small positive floor to avoid zeroes
        crval = header["CRVAL1"]
        cdelt = header["CDELT1"]
        naxis = header["NAXIS1"]
        crpix = header.get("CRPIX1", 1.0)  # default to 1 if missing
        w = np.sort(crval + (np.arange(naxis) - (crpix - 1)) * cdelt)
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
        self.cachepath = cachepath

    def errorvelocity(
        self,
        fibrenum: int,
        fieldnum: int,
        sps_name: str,
        fwhm: float,
        redshift: float,
        start: tuple[float, float],
        fixed: None | tuple[int, int] = None,
        bounds: None | Sequence[Sequence[int]] = None,
        num_realizations: int = 200,
        debug: bool = False,
        gpactive: bool = True,
    ) -> tuple[list[np.floating], list[np.floating]]:
        """Estimate velocity and velocity dispersion errors using Monte Carlo noise simulations.

        This method perturbs the input flux using Gaussian noise derived from its
        variance, runs multiple pPXF fits on the noisy spectra, and calculates the
        mean and standard deviation of the fitted velocities and dispersions.

        Parameters
        ----------
        fibrenum : int
            The fibre number associated with the spectrum.
        fieldnum : int
            The field number associated with the observation.
        sps_name : str
            Name of the stellar population synthesis model to use.
        fwhm : float
            Full-width at half-maximum of the template spectra (in Angstroms).
        redshift : float
            Redshift of the galaxy or object.
        start : tuple of float
            Initial guess for velocity and velocity dispersion.
        fixed : tuple of int, optional
            Tuple of booleans (0 or 1) indicating which parameters are fixed during fitting.
        bounds : sequence of sequence of int, optional
            Bounds for the pPXF fit parameters.
        num_realizations : int, default=200
            Number of noise simulations to perform.
        debug : bool, default=False
            If True, enables pPXF debug output.
        gpactive : bool, default=True
            If True, determines good pixels using the template wavelength range.

        Returns
        -------
        tuple of list[np.floating], list[np.floating]
            The first list contains the mean velocity and its standard deviation.
            The second list contains the mean velocity dispersion and its standard deviation.

        Notes
        -----
        This function caches the result to disk using a `.pkl` file. If the cache exists,
        the stored result is returned instead of recomputing.

        See Also
        --------
        ppxf.ppxf : Penalized pixel-fitting method used internally
        Velocity.pp : Wrapper around pPXF used to perform fitting

        """
        cachefile = Path(f"FLD{fieldnum}_FIB{fibrenum}.pkl")
        cachepath = self.cachepath / cachefile

        # Check Cache
        if cachepath.exists():
            with Path.open(cachepath, "rb") as f:
                return pickle.load(f)  # noqa: S301

        f = self.f
        var = self.var

        _, ln_lam1, velscale = util.log_rebin(self.w, self.f)
        basename = f"spectra_{sps_name}_9.0.npz"
        filename = PPXF_DIR / "sps_models" / basename
        sps = lib.sps_lib(filename, velscale, fwhm)
        if gpactive:
            lam_range_temp = [np.min(sps.lam_temp), np.max(sps.lam_temp)]
            goodpixels = util.determine_goodpixels(ln_lam1, lam_range_temp, redshift)  # type: ignore[attr-defined]
            owngpactive = False
        else:
            goodpixels = None
            owngpactive = True
        cupy_f = cp.asarray(f)
        cupy_var = cp.asarray(var)
        n = cupy_f.shape[0]
        cupy_std = cp.sqrt(cupy_var)
        noise = (
            cp.random.normal(
                loc=0.0,
                scale=1.0,
                size=(num_realizations, n),
            )
            * cupy_std[cp.newaxis, :]
        )
        noisy_fluxes = cp.asnumpy(cupy_f[cp.newaxis, :] + noise)

        vel_list = []
        sigma_list = []

        for flux in noisy_fluxes:
            vel_obj = Velocity(flux, self.w, var)
            pp = vel_obj.pp(
                sps_name,
                fwhm,
                redshift,
                start,
                fixed=fixed,
                bounds=bounds,
                debug=debug,
                sps=sps,
                gpactive=owngpactive,
                goodpixels=goodpixels,
            )
            vel_list.append(pp.sol[0])
            sigma_list.append(pp.sol[1])

        vel = np.mean(vel_list)
        vel_err = np.std(vel_list)

        sigma = np.mean(sigma_list)
        sigma_err = np.std(sigma_list)

        velresult = [vel, vel_err]
        sigresult = [sigma, sigma_err]

        # cache results
        with Path.open(cachepath, "wb") as f:
            pickle.dump((velresult, sigresult), f)

        return velresult, sigresult
