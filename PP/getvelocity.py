import os
from pathlib import Path
from time import perf_counter as clock
from urllib import request

import matplotlib
import numpy as np
import ppxf.ppxf_util as util
import ppxf.sps_util as lib
from ppxf.ppxf import ppxf

matplotlib.use("QtAgg")

ppxf_dir = Path(util.__file__).parent

save_directory = Path("Fits_Processing")

num_cores = os.cpu_count()


class Velocity:
    def __init__(self, data, header, window) -> None:
        crval = header["CRVAL1"]
        cdelt = header["CDELT1"]
        crpix = header.get("CRPIX1", 1.0)  # default to 1 if missing

        f = np.array(data)
        w = crval + (np.arange(len(f)) - (crpix - 1)) * cdelt

        if window == None:
            self.f = f
            self.w = w
        else:
            nans = np.isnan(f)
            x = np.arange(len(f))
            f[nans] = np.interp(x[nans], x[~nans], f[~nans])
            minimum, maximum = window
            min = np.abs(w - (minimum)).argmin()
            max = np.abs(w - (maximum)).argmin()
            f_trim = f[min:max]
            w_trim = w[min:max]
            self.f = f_trim
            self.w = w_trim

        ln_f, ln_w, velscale = util.log_rebin(self.w, self.f)
        ln_f = ln_f / np.median(ln_f)
        noise = np.full_like(ln_f, 0.0047)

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
                    f"Best-fitting redshift z = {redshift_fit:#.{prec}f} "
                    f"+/- {redshift_err:#.{prec}f}"
                )
            else:
                print(f"Not Applicable")
        return pp
