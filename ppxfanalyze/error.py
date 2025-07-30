from __future__ import annotations  # noqa: D100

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

CACHE_PATH = Path("Cache")


class Error:

    def __init__(
        self,
        data: ArrayLike,
        header: Mapping[str, float | int],
        variance: ArrayLike,
        window: tuple[int, int] | None = None,
        cachepath: str | Path = CACHE_PATH,
    ) -> None:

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

        return velresult, sigresult
