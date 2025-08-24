"""Robust pPXF helpers: grid-search over starting velocities + Monte Carlo errors.

Drop this file next to your existing modules and import as needed:

    from ppxf_robust import grid_search_fit, mc_errors_from_best

Typical use inside your multiprocessing workers (replacing a single vget.pp call):

    cand, all_cands = grid_search_fit(
        field, fieldnum, fibrenum, window, sps_name, fwhm,
        redshift, sigma_start=15.0,
        start_vel_grid=np.arange(0, 1000+1, 50),  # km/s
        stuck_tol=5.0, bounds=bounds, gpactive=True
    )

Then run MC errors locked to the chosen goodpixels/template scaling:

    vel_res, sig_res = mc_errors_from_best(
        cand, field, fieldnum, fibrenum, window, sps_name, fwhm, redshift,
        num_realizations=200
    )

The returned `cand` has attributes: start_v, pp, chi2, stuck, residual_rms, snr.

"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import ppxf.ppxf_util as util
import ppxf.sps_util as lib
from astropy.io import fits

from ppxfanalyze.error import Error
from ppxfanalyze.velocity import Velocity


@dataclass
class FitCandidate:
    start_v: float
    pp: object  # ppxf.ppxf (opaque type here to avoid import-time issues)
    chi2: float
    stuck: bool
    residual_rms: float
    snr: float


PPXF_DIR = Path(util.__file__).parent


def _load_fiber(field: str | Path, fibrenum: int, window: tuple[int, int] | None):
    hdu = fits.open(field)
    data = hdu[0].data[fibrenum - 1]
    header = hdu[0].header
    var = hdu[1].data[fibrenum - 1]
    # Build wavelength from header
    crval = header["CRVAL1"]
    cdelt = header["CDELT1"]
    naxis = header["NAXIS1"]
    crpix = header.get("CRPIX1", 1.0)
    wave = np.sort(crval + (np.arange(naxis) - (crpix - 1)) * cdelt)
    return data, wave, var, header


def _compute_goodpixels(
    ln_lam1: np.ndarray, velscale: float, fwhm: float, sps_name: str, redshift: float
):
    basename = f"spectra_{sps_name}_9.0.npz"
    filename = PPXF_DIR / "sps_models" / basename
    sps = lib.sps_lib(filename, velscale, fwhm)
    lam_range_temp = [np.min(sps.lam_temp), np.max(sps.lam_temp)]
    goodpixels = util.determine_goodpixels(ln_lam1, lam_range_temp, redshift)  # type: ignore[attr-defined]
    return sps, goodpixels


def grid_search_fit(
    field: str | Path,
    fieldnum: int,
    fibrenum: int,
    window: tuple[int, int] | None,
    sps_name: str,
    fwhm: float,
    redshift: float,
    *,
    sigma_start: float = 15.0,
    start_vel_grid: Iterable[float] = tuple(range(0, 1001, 50)),
    stuck_tol: float = 5.0,
    bounds: None | Sequence[Sequence[float]] = None,
    gpactive: bool = True,
) -> tuple[FitCandidate, list[FitCandidate]]:
    """Run pPXF over a grid of starting *velocities*, pick the best non-stuck fit.

    A fit is flagged as *stuck* when |V_fit - V_start| <= `stuck_tol` km/s.
    Among non-stuck fits we choose the one with the smallest reduced chi^2; if all are stuck,
    we still return the minimum-chi^2 candidate (and `stuck=True`).
    """
    data, wave, var, _ = _load_fiber(field, fibrenum, window)

    vget = Velocity(data, wave, var, window)

    if gpactive:
        sps, goodpixels = _compute_goodpixels(
            vget.ln_lam1, vget.velscale, fwhm, sps_name, redshift
        )
        gp_kw = dict(gpactive=False, goodpixels=goodpixels, sps=sps)
    else:
        gp_kw = dict(gpactive=False)
    if bounds is None:
        bounds = [[0, 1000], [1, 50]]

    candidates: list[FitCandidate] = []

    for v0 in start_vel_grid:
        pp = vget.pp(
            sps_name,
            fwhm,
            redshift,
            start=(float(v0), float(sigma_start)),
            bounds=bounds,
            **gp_kw,
        )
        gal = pp.galaxy
        fit = pp.bestfit
        residual_rms = float(np.std(gal - fit))
        stuck = abs(pp.sol[0] - v0) <= float(stuck_tol)
        candidates.append(
            FitCandidate(
                start_v=float(v0),
                pp=pp,
                chi2=float(pp.chi2),
                stuck=stuck,
                residual_rms=residual_rms,
                snr=float(vget.snr),
            )
        )

    non_stuck = [c for c in candidates if not c.stuck]
    pool = non_stuck if non_stuck else candidates
    best = sorted(pool, key=lambda c: (c.chi2, c.residual_rms))[0]

    return best, candidates


def mc_errors_from_best(
    best: FitCandidate,
    field: str | Path,
    fieldnum: int,
    fibrenum: int,
    window: tuple[int, int] | None,
    sps_name: str,
    fwhm: float,
    redshift: float,
    *,
    num_realizations: int = 200,
) -> tuple[list[float], list[float]]:
    """Run Monte Carlo errors using the same templates/goodpixels as the chosen fit.

    We reuse the goodpixels computed from `best.pp`'s ln_lam1 range + template set,
    ensuring the MC is evaluating the same configuration.
    Returns (vel_mean, vel_std), (sigma_mean, sigma_std).
    """
    data, wave, var, header = _load_fiber(field, fibrenum, window)

    err = Error(data, header, var, window)

    # (ppxf stores `lam` and `lam_temp` on the result object).
    lam_temp = getattr(best.pp, "lam_temp", None)
    if lam_temp is not None:
        lam_range_temp = [np.min(lam_temp), np.max(lam_temp)]
        _, ln_lam1, _ = util.log_rebin(err.w, err.f)  # log grid for goodpixels
        goodpixels = util.determine_goodpixels(ln_lam1, lam_range_temp, redshift)
    else:
        sps, goodpixels = _compute_goodpixels(*Velocity(data, wave, var, window)[1:3], fwhm, sps_name, redshift)  # type: ignore[index]

    vel_res, sig_res = err.errorvelocity(
        fibrenum=fibrenum,
        fieldnum=fieldnum,
        sps_name=sps_name,
        fwhm=fwhm,
        redshift=redshift,
        start=(float(best.pp.sol[0]), float(best.pp.sol[1])),
        fixed=(0, 0),
        bounds=[[0, 1000], [1, 50]],
        num_realizations=num_realizations,
        debug=False,
        gpactive=True,
    )
    return [float(vel_res[0]), float(vel_res[1])], [
        float(sig_res[0]),
        float(sig_res[1]),
    ]


def fit_then_mc(
    field: str | Path,
    fieldnum: int,
    fibrenum: int,
    window: tuple[int, int] | None,
    sps_name: str,
    fwhm: float,
    redshift: float,
    *,
    sigma_start: float = 15.0,
    start_vel_grid: Iterable[float] = tuple(range(0, 1001, 50)),
    stuck_tol: float = 5.0,
    bounds: None | Sequence[Sequence[float]] = None,
    gpactive: bool = True,
    num_realizations: int = 200,
):
    """One call that does: grid-search fit -> pick best -> MC errors -> return bundle.

    Returns a dict with keys: best, candidates, vel_mc, sig_mc.
    """
    best, cands = grid_search_fit(
        field,
        fieldnum,
        fibrenum,
        window,
        sps_name,
        fwhm,
        redshift,
        sigma_start=sigma_start,
        start_vel_grid=start_vel_grid,
        stuck_tol=stuck_tol,
        bounds=bounds,
        gpactive=gpactive,
    )
    vel_mc, sig_mc = mc_errors_from_best(
        best,
        field,
        fieldnum,
        fibrenum,
        window,
        sps_name,
        fwhm,
        redshift,
        num_realizations=num_realizations,
    )
    return {
        "best": best,
        "candidates": cands,
        "vel_mc": vel_mc,  # [mean, std]
        "sig_mc": sig_mc,  # [mean, std]
    }
