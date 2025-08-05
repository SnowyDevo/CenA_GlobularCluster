"""Module for spectral velocity and dispersion fitting using pPXF.

This module provides functionality to preprocess and fit observed spectra
using the penalized pixel-fitting (pPXF) method. It includes support for:
- Loading and smoothing SPS (stellar population synthesis) templates.
- Performing velocity and velocity dispersion fitting.
- Applying goodpixels masking based on redshift and template range.
- Downloading E-MILES model files if not found locally.

Classes
-------
Compare
    Main interface for performing pPXF fits on preprocessed spectra.

Functions
---------
None explicitly defined at module level.

Dependencies
------------
- pPXF (Penalized Pixel-fitting)

Notes
-----
Requires the `ppxf` package, NumPy, and SciPy. Downloads model files from
`https://github.com/micappe/ppxf_data`.

Examples
--------
>>> obj = YourClassName(...)
>>> result = obj.pp("E-MILES", fwhm=2.51, redshift=0.003, start=(100.0, 150.0))
>>> print(result.sol)

Author
------
Carl Aquino
carl.aquino@ucalgary.ca

"""

from __future__ import annotations

import pickle
from multiprocessing import Pool
from pathlib import Path
from typing import TYPE_CHECKING

import astropy.units as u
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import ppxf.ppxf_util as util
from astropy.coordinates import Angle
from astropy.io import fits
from astropy.table import Table
from error import Error
from tqdm import tqdm
from velocity import Velocity

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike
    from ppxf.ppxf import ppxf

# I'm on linux, I use QtAgg backend for matplotlib interactive plots
mpl.use("QtAgg")

# Directory to save FITS processing results
SAVE_DIRECTORY = Path("Fits_Processing")

# Directory containing pPXF utility files and SPS models
PPXF_DIR = Path(util.__file__).parent

# Number of CPU cores available for multiprocessing
NUM_CORES = 14


def _velcompare_multi(args: tuple) -> None | tuple[ppxf, float, float, float, tuple]:  # type: ignore[attr-defined]
    """Multiprocessing helper function to perform velocity comparison for a given fiber spectrum.

    Parameters
    ----------
    args : tuple
        Unpacked tuple containing:
        - field : Path or str
            Path to the FITS file containing spectral data.
        - fibrenum : int
            Fiber number (1-indexed) within the FITS file.
        - window : tuple[int, int]
            Wavelength range (min, max) to use for processing.
        - sps_name : str
            Identifier for the SPS model to use.
        - fwhm : float
            Spectral resolution FWHM of templates.
        - redshift : float
            Initial redshift guess.
        - start : tuple[float, float]
            Initial guess of velocity and velocity dispersion for pPXF.
        - fixed : tuple[int, int] or None
            Moments fixed during fitting (default None).
        - bounds : list or None
            Parameter bounds for fitting (default None).
        - literature_rv : float
            Radial velocity from literature to compare against.
        - mag : float
            Magnitude threshold to filter spectra.
        - gpactive : bool
            Whether to use goodpixels masking in pPXF.
        - snr_target : float
            Desired minimum signal-to-noise ratio.

    Returns
    -------
    tuple or None
        Returns tuple (ppxf_result, snr, magnitude, literature_rv) if fit was successful,
        otherwise None if spectrum did not meet criteria.

    """
    (
        field,
        fieldnum,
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

    # Open FITS file and extract fiber spectrum, header, and variance
    hdu = fits.open(field)
    data = hdu[0].data[fibrenum - 1]  # type: ignore[attr-defined]
    header = hdu[0].header  # type: ignore[attr-defined]
    variance = hdu[1].data[fibrenum - 1]  # type: ignore[attr-defined]
    crval = header["CRVAL1"]
    cdelt = header["CDELT1"]
    naxis = header["NAXIS1"]
    crpix = header.get("CRPIX1", 1.0)  # default to 1 if missing
    wave = np.sort(crval + (np.arange(naxis) - (crpix - 1)) * cdelt)
    # Initialize velocity fitter object with spectrum and metadata
    vget = Velocity(data, wave, variance, window)
    errget = Error(data, header, variance, window)
    magnitude = float(hdu[2].data[fibrenum - 1][10])  # type: ignore[attr-defined]
    snr_old = vget.snr
    literature_rv = float(literature_rv)
    # Resample spectrum if SNR below target, to improve SNR by binning
    rebin_width = 0
    if snr_old < snr_target:
        rebin_width = (snr_target / snr_old) ** 2
        # vget.resample(rebin_width)

    # If flux is nonzero and magnitude threshold met, run pPXF fitting
    if not np.all(vget.f == 0.0) and magnitude < mag:
        pp = vget.pp(sps_name, fwhm, redshift, start, fixed, bounds, gpactive=gpactive)
        err = errget.errorvelocity(
            fibrenum,
            fieldnum,
            sps_name,
            fwhm,
            redshift,
            start,
            fixed,
            bounds,
            gpactive=gpactive,
        )
        snr = float(vget.snr)
        return pp, snr, magnitude, literature_rv, err

    return None


def _getvel_multi(
    args: tuple,
) -> None | tuple[str, float, float, ppxf, float, float, tuple]:
    """Multiprocessing helper function to extract velocities, RA, DEC, and other metadata.

    Parameter
    ----------
    args : tuple
        Unpacked tuple containing:
        - field : Path or str
            FITS file path.
        - fibrenum : int
            Fiber number within the FITS.
        - gcid : int or str
            Globular cluster ID or unique spectrum ID.
        - window : tuple[int, int]
            Wavelength window for trimming.
        - sps_name : str
            SPS model identifier.
        - fwhm : float
            Template resolution.
        - redshift : float
            Initial redshift guess.
        - start : tuple[float, float]
            Initial velocity and dispersion guesses.
        - fixed : tuple[int, int] or None
            Fixed moments in pPXF.
        - bounds : list or None
            Bounds on pPXF parameters.
        - mag : float
            Magnitude cutoff.
        - gpactive : bool
            Enable goodpixels masking.
        - snr_target : float
            Target SNR for resampling.

    Returns
    -------
    tuple or None
        Returns (gcid, RA, DEC, pPXF fit result, snr, magnitude) on success,
        None otherwise.

    """
    (
        field,
        fieldnum,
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

    # Open FITS file and extract fiber spectrum, header, variance
    hdu = fits.open(field)
    data = hdu[0].data[fibrenum - 1]  # type: ignore[attr-defined]
    header = hdu[0].header  # type: ignore[attr-defined]
    variance = hdu[1].data[fibrenum - 1]  # type: ignore[attr-defined]
    crval = header["CRVAL1"]
    cdelt = header["CDELT1"]
    naxis = header["NAXIS1"]
    crpix = header.get("CRPIX1", 1.0)  # default to 1 if missing
    wave = np.sort(crval + (np.arange(naxis) - (crpix - 1)) * cdelt)

    # Initialize Velocity object
    vget = Velocity(data, wave, variance, window)
    errget = Error(data, header, variance, window)

    # Extract magnitude, RA, DEC from fiber metadata table extension
    magnitude = float(hdu[2].data[fibrenum - 1][10])  # type: ignore[attr-defined]
    ra = float(hdu[2].data[fibrenum - 1][1])  # type: ignore[attr-defined]
    dec = float(hdu[2].data[fibrenum - 1][2])  # type: ignore[attr-defined]

    # Type Correct
    gcid = str(gcid)

    # Resample spectrum if SNR below target threshold
    if vget.snr < snr_target:
        rebin_width = (snr_target / vget.snr) ** 2
        # vget.resample(rebin_width)

    # Cache
    cachefile = Path(f"PP_FLD{fieldnum}_FIB{fibrenum}.pkl")
    cachedir = Path("Fits_Processing/Map/Cache")
    cachepath = cachedir / cachefile

    cachedir.mkdir(parents=True, exist_ok=True)

    # Proceed only if spectrum has nonzero flux and magnitude passes threshold
    if (not np.all(vget.f == 0.0)) and (magnitude < mag):
        if cachepath.exists():
            with Path.open(cachepath, "rb") as f:
                pp = pickle.load(f)  # noqa: S301
        else:
            pp = vget.pp(
                sps_name,
                fwhm,
                redshift,
                start,
                fixed,
                bounds,
                gpactive=gpactive,
            )
            with Path.open(cachepath, "wb") as f:
                pickle.dump(pp, f)

        err = errget.errorvelocity(
            fibrenum,
            fieldnum,
            sps_name,
            fwhm,
            redshift,
            start,
            fixed,
            bounds,
            gpactive=gpactive,
        )
        snr = float(vget.snr)
        return gcid, ra, dec, pp, snr, magnitude, err

    return None


class Compare:
    """Class to manage comparing spectral data across fields and fibers.

    This class uses the velocity.py module for spectral fitting, and handling batch processing.

    Parameters
    ----------
    fieldlist : list or np.ndarray
        List of paths to FITS files representing different fields.
    fieldnum : int
        Index of the field currently being processed (1-indexed).
    save_directory : Path or str
        Directory path where results will be saved.

    """

    def __init__(
        self,
        fieldlist: np.ndarray | list,
        fieldnum: int,
        save_directory: Path | str,
    ) -> None:
        """Initialize the object with FITS paths, field index, and output directory.

        Parameters
        ----------
        fieldlist : list or np.ndarray
            List of paths to FITS files representing different fields.
        fieldnum : int
            Index of the field currently being processed (1-indexed).
        save_directory : Path or str
            Directory path where results will be saved.

        """
        self.fieldlist = fieldlist
        self.fieldnum = fieldnum
        self.save_dir = save_directory

    def compare_data(
        self,
        matchdata: Path | str,
        debug: bool = False,
    ) -> _CompareResult:
        """Compare radial velocities between current field and provided literature data.

        Parameters
        ----------
        matchdata : Path or str
            Path to FITS file with literature velocities for matching.
        debug : bool, optional
            If True, print debug information (default False).

        Returns
        -------
        _CompareResult
            Object holding comparison results and prepared for further processing.

        """
        # Open current field FITS file and extract fiber metadata
        fielddata = self.fieldlist[self.fieldnum - 1]
        self.fielddata = fielddata
        hduf = fits.open(fielddata)
        dataf = hduf[2].data  # type: ignore[attr-defined]

        # Open literature data FITS and create lookup dict mapping fiber ID to data
        hduc = fits.open(matchdata)
        datac = hduc[1].data  # type: ignore[attr-defined]

        datac_map = {row[1]: [idx, row[0]] for idx, row in enumerate(datac)}

        data = []
        # For each fiber in current field, check if it exists in literature, then compare RV
        for fibrenum, row in enumerate(dataf, start=1):
            if row[0] in datac_map:
                rvidx = datac_map[row[0]][0]
                radial_velocity = datac[rvidx][7]
                if debug:
                    fibre_numberdebug = datac_map[row[0]][1]
                    print(f"DEBUG: {radial_velocity} RV : {row[0]}")
                    print(f"       {fibre_numberdebug} {fibrenum}")
                if radial_velocity <= 2000:  # noqa: PLR2004
                    data.append([fibrenum, radial_velocity])

        return _CompareResult(data, fielddata=fielddata, fieldnum=self.fieldnum)

    def full_data(
        self,
        sps_name: str,
        fwhm: float,
        window: tuple[int, int],
        redshift: float,
        start: tuple[float, float],
        fixed: None | list[int] | tuple[int, int] = None,
        bounds: None | Sequence[Sequence[int]] = None,
        mag: float = 20.0,
        snr_target: float = 20.0,
        gpactive: bool = True,
    ) -> None:
        """Prepare full dataset from all fields for velocity fitting.

        Parameters
        ----------
        sps_name : str
            SPS model identifier.
        fwhm : float
            FWHM of model templates.
        window : tuple[int, int]
            Wavelength window for trimming spectra.
        redshift : float
            Initial redshift guess.
        start : tuple[float, float]
            Initial velocity and dispersion guesses.
        fixed : list or tuple, optional
            Moments fixed during pPXF fitting (default [0, 0]).
        bounds : list or None, optional
            Bounds for fitting parameters.
        mag : float, optional
            Magnitude cutoff for spectra (default 20).
        gpactive : bool, optional
            Use goodpixels masking in pPXF (default True).
        snr_target : float, optional
            Target minimum SNR for resampling (default 20.0).

        Returns
        -------
        _CompareResult
            Object with prepared fiber data ready for velocity fitting.

        """
        args = (
            sps_name,
            fwhm,
            window,
            redshift,
            start,
            fixed,
            bounds,
            mag,
            snr_target,
            gpactive,
        )

        if fixed is None:
            fixed = (0, 0)
        if bounds is None:
            bounds = [[0, 1000], [1, 50]]

        data = []
        # Iterate over all fields, extract fiber IDs for all fibers
        for fieldnum, field in enumerate(self.fieldlist, start=1):
            hduf = fits.open(field)
            dataf = hduf[2].data  # type: ignore[attr-defined]
            data_fibres = []
            for fibrenum, fibredata in enumerate(dataf, start=1):
                gcid = fibredata[0]
                data_fibres.append([fibrenum, gcid])
            data.append([field, fieldnum, data_fibres])

        return _CompareResult(data)._getvel(*args)  # noqa: SLF001


class _CompareResult:
    """Internal class to hold comparison or velocity fitting results.

    This class performs multiprocessing velocity fitting tasks.

    Parameters
    ----------
    data : list
        List of fiber data tuples or comparison data.
    fielddata : Path or str, optional
        Path to FITS file for current field (used in comparison).

    """

    def __init__(
        self,
        data: list,
        fielddata: None | str = None,
        fieldnum: None | int = None,
    ) -> None:
        self.data = data
        self.fielddata = fielddata
        self.fieldnum = fieldnum

    def _getvel(
        self,
        sps_name: str,
        fwhm: float,
        window: tuple[int, int] | list[float],
        redshift: float,
        start: tuple[float, float] | list[float],
        fixed: None | list[int] | tuple[int, int] = None,
        bounds: None | Sequence[Sequence[int]] = None,
        mag: float = 20.0,
        snr_target: float = 20.0,
        gpactive: bool = True,
    ) -> None:
        """Run multiprocessing velocity extraction on all fiber spectra.

        Parameters
        ----------
        sps_name : str
            SPS model identifier.
        fwhm : float
            Template FWHM resolution.
        window : tuple[int, int]
            Wavelength window for trimming.
        redshift : float
            Initial redshift guess.
        start : tuple[float, float]
            Initial velocity and velocity dispersion.
        fixed : list or tuple, optional
            Fixed moments for pPXF fitting.
        bounds : list or None, optional
            Bounds on fitting parameters.
        mag : float, optional
            Magnitude cutoff for processing.
        gpactive : bool, optional
            Use goodpixels masking.
        snr_target : float, optional
            Target SNR threshold for resampling.

        Returns
        -------
        None
            This method saves velocity maps and data tables, and produces plots.

        """
        mags = []
        x = []
        y = []
        rv = []
        mcrv = []  # monte carlo RV
        drv = []
        snr_list = []
        gcid_list = []

        gaiara = []
        gaiadec = []

        tasks = []
        # Create tasks list for multiprocessing pool
        for field, fieldnum, fibre_data in self.data:
            for fibrenum, gcid in fibre_data:
                args = (
                    field,
                    fieldnum,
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

        # Multiprocessing pool to parallelize velocity extraction
        with Pool(processes=NUM_CORES) as pool:
            results = tqdm(
                pool.imap(_getvel_multi, tasks),
                total=len(tasks),
                desc="Finding velocities",
            )
            for processes_result in results:
                if processes_result is not None:
                    gcid, ra, dec, pp, snr, magnitude, err = processes_result
                    ppxf_rv = pp.sol[0]
                    ppxf_mcrv = err[0][0]
                    ppxf_drv = err[0][1]

                    ra_deg = ra * 180 / np.pi
                    dec_deg = dec * 180 / np.pi

                    ra_angle = Angle(ra_deg * u.deg)
                    dec_angle = Angle(dec_deg * u.deg)

                    ra_hms = ra_angle.to_string(unit=u.hour, sep=":", pad=True)
                    dec_dms = dec_angle.to_string(unit=u.deg, sep=":", pad=True)

                    x.append(ra_deg)
                    y.append(dec_deg)
                    gaiara.append(ra_hms)
                    gaiadec.append(dec_dms)
                    rv.append(ppxf_rv)
                    mcrv.append(ppxf_mcrv)
                    drv.append(ppxf_drv)
                    mags.append(magnitude)
                    snr_list.append(snr)
                    gcid_list.append(gcid)

            # Plot spatial map of radial velocities
            plt.figure()
            scatter = plt.scatter(x, y, c=mcrv, cmap="coolwarm")
            cb = plt.colorbar(scatter)
            cb.set_label(r"Radial Velocity ($km s^{-1}$)")
            plt.xlabel("RA (deg)")
            plt.ylabel("DEC (deg)")
            plt.grid()
            plt.show()

            # Save the velocity map figure
            savedir = Path("Fits_Processing/Map")
            savedir.mkdir(parents=True, exist_ok=True)
            plt.savefig(f"{savedir}/velocitymap.png")
            plt.close()

            # Save output table with results
            table = Table(
                [gcid_list, x, y, mcrv, drv, snr_list],
                names=("GCID", "RA", "DEC", "RV", "dRV", "S/N"),
            )
            table.write(
                f"{savedir}/output.txt",
                format="ascii",
                overwrite=True,
            )
            table.write(f"{savedir}/output.csv", format="ascii.csv", overwrite=True)

            # Save as GAIA LIST
            gaia = Table([gaiara, gaiadec])
            gaia.write(
                f"{savedir}/gaia.txt",
                format="ascii",
                overwrite=True,
            )

    def velcompare(
        self,
        sps_name: str,
        fwhm: float,
        window: tuple[int, int],
        redshift: float,
        start: tuple[float, float],
        fixed: None | list[int] | tuple[int, int] = None,
        bounds: None | Sequence[Sequence[int]] = None,
        mag: float = 20.0,
        snr_target: float = 20.0,
        *,
        debug: bool = False,
        gpactive: bool = True,
        saveppxf: bool = False,
        show: bool = True,
        snr_colormap: bool = False,
    ) -> tuple[list[float], list[float], list[float], list[float], ArrayLike]:
        """Compare velocities from current data with literature values using multiprocessing.

        Parameters
        ----------
        sps_name : str
            SPS model identifier.
        fwhm : float
            Template resolution.
        window : tuple[int, int]
            Wavelength trimming window.
        redshift : float
            Initial redshift guess.
        start : tuple[float, float]
            Initial velocity and velocity dispersion guesses.
        fixed : list or tuple, optional
            Fixed pPXF moments.
        bounds : list or None, optional
            Bounds on fitting parameters.
        mag : float, optional
            Magnitude cutoff.
        debug : bool, optional
            Enable debug plotting (default False).
        gpactive : bool, optional
            Enable goodpixels masking.
        saveppxf : bool, optional
            Save pPXF fit plots to disk.
        show : bool, optional
            Show comparison plot.
        snr_colormap : bool, optional
            Use SNR as colormap in plot instead of magnitude.
        snr_target : float, optional
            Target minimum SNR for resampling.

        Returns
        -------
        tuple
            Arrays of literature RV (x), difference RV (y), errors (yerr),
            magnitudes (mags), and fit data (fits).

        """
        y = []
        x = []
        mags = []
        fits = []
        yerr = []
        pplist = []
        snr = []

        # Build tasks for multiprocessing
        tasks = [
            (
                self.fielddata,
                self.fieldnum,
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

        with Pool(processes=NUM_CORES) as pool:
            results = tqdm(
                pool.imap(_velcompare_multi, tasks),
                total=len(tasks),
                desc="Finding velocities",
            )
            for xymag in results:
                if xymag is not None:
                    pp, snrval, magnitude, data_rv, err = xymag
                    lam = pp.lam
                    gal = pp.galaxy
                    fit = pp.bestfit
                    error = err[0][1]
                    mcrv = err[0][0]

                    y.append(mcrv - data_rv)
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
                if i < 10:  # noqa: PLR2004
                    lam, gal, fit = p
                    ax[i].plot(lam, gal, "k", label=f"Literature: {x[i]}")
                    ax[i].plot(lam, fit, "r", label=f"OURDATA: {(y[i]+x[i]):.0f}")
                    ax[i].set_ylim(-1, 6)
            plt.show()
        if saveppxf:
            directory = SAVE_DIRECTORY / "pPXF_results"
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
            plt.axhline(y=0, color="k", linestyle="--")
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
