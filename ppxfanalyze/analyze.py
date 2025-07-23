import os
from multiprocessing import Pool
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import ppxf.ppxf_util as util
from astropy.io import fits
from astropy.table import Table
from tqdm import tqdm
from velocity import Velocity

mpl.use("QtAgg")

save_directory = Path("Fits_Processing")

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

    if (not np.all(vget.f == 0.0)) and (magnitude < mag):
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
                    gcid_list.append(gcid)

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
            table.write(f"{savedir}/output.csv", format="ascii.csv", overwrite=True)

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
