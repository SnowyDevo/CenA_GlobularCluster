import os
from multiprocessing import Pool
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import ppxf.ppxf_util as util
from astropy.io import fits
from getvelocity import Velocity
from tqdm import tqdm

matplotlib.use("QtAgg")

ppxf_dir = Path(util.__file__).parent

num_cores = os.cpu_count()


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
    vget = Velocity(data, header, window)
    magnitude = hdu[2].data[fibrenum - 1][10]  # type: ignore

    if np.all(vget.f == 0.0) == False and magnitude < mag:
        pp = vget.pp(sps_name, fwhm, redshift, start, fixed, bounds, gpactive=gpactive)

        ppxf_rv = pp.sol[0]
        sigma = pp.sol[1]
        lam = pp.lam
        gal = pp.galaxy
        bestfit = pp.bestfit
        results = ppxf_rv, literature_rv, magnitude, lam, gal, bestfit, sigma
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
    ):
        y = []
        x = []
        mags = []
        fits = []
        yerr = []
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
                    ppxf_rv, data_rv, magnitude, lam, gal, fit, sigma = xymag
                    y.append(ppxf_rv - data_rv)
                    x.append(data_rv)
                    mags.append(magnitude)
                    fits.append((lam, gal, fit))
                    yerr.append(sigma)
        if debug:
            _, ax = plt.subplots(ncols=2, nrows=5)
            ax = ax.ravel()
            for i, p in enumerate(fits):
                if i < 10:
                    lam, gal, fit = p
                    ax[i].plot(lam, gal, "k", label=f"B08: {x[i]}")
                    ax[i].plot(lam, fit, "r", label=f"OURDATA: {(y[i]+x[i]):.0f}")
            plt.show()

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
