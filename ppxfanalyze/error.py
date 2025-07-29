from __future__ import annotations  # noqa: D100

import os
from multiprocessing import Pool
from pathlib import Path
from typing import TYPE_CHECKING

import cupy as cp
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import ppxf
import ppxf.ppxf_util as util
from astropy.io import fits
from astropy.table import Table
from tqdm import tqdm
from velocity import Velocity

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from astropy.io.fits import Header
    from numpy.typing import ArrayLike


class Error:

    def __init__(
        self,
        data: ArrayLike,
        header: Mapping[str, float | int],
        variance: ArrayLike,
        window: tuple[int, int] | None = None,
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
        sps_name: str,
        fwhm: float,
        redshift: float,
        start: tuple[float, float],
        fixed: None | tuple[int, int] = None,
        bounds: None | Sequence[Sequence[int]] = None,
        num_realizations: int = 1000,
        *,
        debug: bool = False,
        gpactive: bool = True,
    ):
        f = self.f
        var = self.var

        cupy_f = cp.asarray(f)
        cupy_var = cp.asarray(var)
        n = cupy_f.shape[0]

        noise = cp.random.normal(
            loc=0.0, scale=1.0, size=(num_realizations, n) * cupy_var[cp.newaxis, :]
        )
        noisy_fluxes = cupy_f[cp.newaxis, :] + noise
