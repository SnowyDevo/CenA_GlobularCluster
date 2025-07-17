import multiprocessing
import random
from time import sleep

import numpy as np
import ppxf.ppxf_util as util
import ppxf.sps_util as lib
from ppxf.ppxf import ppxf, rebin
from progressbar import ProgressBar, SimpleProgress
from tqdm import tqdm

########################################################################


def degrade_n_fit(
    f_array,
    e_array,
    wave,
    templates,
    wave_tem,
    velscale,
    mask,
    start,
    moments,
    dim,
    fixed,
):
    """
    Add random gaussian noise to each pixel in bin, then resum and refit kinematics using ppxf.

    f_array and e_array: contain the individual spectra for each pixel in bin being refit. The un-log-rebinned flux and error
        spectra. Not 'galaxy' array that is fed into ppxf, the raw spectrum and associated error.
    wave: wavelength array associated with the flux array
    templates: template spectra used to fit kinematics used by ppxf
    wave_tem: wavelength array of template spectra

    velscale: velocity scale, I use 1, but have done fits where I change it so I have just kept the input
    mask: array to mask out cosmic ray hits and other data anomalies. Same shape as f_array,
        True means wavelengths will be fit, False is masked out

    start: initial starting guess for kinematics
    moments: number of moments to fit (radial velocity and dispersion are 1 and 2, higher moments are h3 and h4 but
        you don't fit those.)

    dim: dimensions/length of f_array.

    fixed: are any kinematics fixed to start value? 1 to fix, 0 to be fit. This is irrelevant for you.

    Returns the best fit kinematics (pp.sol)
    """

    # empty arrays for degraded flux and error spectra
    new_flux = np.zeros_like(wave)
    new_err = np.zeros_like(wave)

    # for a single spectrum
    for j in range(dim[0]):  # each wavelength pixel in the spectrum
        # random error corresponding to each wavelength of each pixel
        value = random.gauss(mu=0.0, sigma=e_array[j])
        new_flux[j] += f_array[j] + value  # add random noise

    new_err += e_array

    # log rebinning and normalize galaxy and error
    galaxy, lnLam, velscale = util.log_rebin(wave, np.nan_to_num(new_flux))

    # normalize galaxy and error spectra by same value, galaxy median. ST Apr 14, 2025
    norm = np.nanmedian(galaxy)
    galaxy /= norm
    new_err /= norm

    Lam = np.exp(lnLam)

    # kinematics of random noise gaussian spectrum
    pp = ppxf(
        templates,
        galaxy,
        new_err,
        velscale,
        start,
        lam=Lam,
        lam_temp=wave_tem,
        quiet=True,
        mask=mask,
        moments=moments,
        degree=4,
        mdegree=0,
        fixed=fixed,
    )

    return pp.sol


########################################################################


def err_boot(
    f_array,
    e_array,
    wave,
    templates,
    wave_tem,
    velscale,
    mask,
    start,
    moments,
    count=1000,
    fixed=None,
    cores=None,
    progbar=False,
):
    """
    Compute errors using bootstrapping procedure. Random gaussian noise is added to pixel spectra and refit 'count' times.

    f_array and e_array: contain the individual spectra for each pixel in bin being refit. The un-log-rebinned flux and error
        spectra. Not 'galaxy' array that is fed into ppxf, the raw spectrum and associated error.
    wave: wavelength array associated with the flux array
    templates: template spectra used to fit kinematics used by ppxf
    wave_tem: wavelength array of template spectra

    velscale: velocity scale, I use 1, but have done fits where I change it so I have just kept the input
    mask: array to mask out cosmic ray hits and other data anomalies. Same shape as f_array,
        True means wavelengths will be fit, False is masked out

    start: initial starting guess for kinematics
    moments: number of moments to fit (radial velocity and dispersion are 1 and 2, higher moments are h3 and h4 but
        you don't fit those.)

    count: how many times the experiment is run

    fixed: are any kinematics fixed to start value? 1 to fix, 0 to be fit. This is irrelevant for you.

    core: number of cores to use for parallel processing
    progbar: display how many of total runs have been completed.

    Returns the error on the kinematics
    """
    vel_list = []
    sig_list = []
    h3_list = []
    h4_list = []

    # shape of f_array
    dim = np.shape(f_array)  # (pixel, wavelength)

    # number of cores for parallel processing
    if cores is not None:
        # array for outputs of bootstrapping procedure
        results = []

        pool = multiprocessing.Pool(processes=cores)
        # print('Starting parallel processes ...')

        # display bootstrapping progess bar
        if progbar:
            pbar = ProgressBar(widgets=[SimpleProgress()], maxval=count).start()

        # parallel processing
        r = [
            pool.apply_async(
                degrade_n_fit,
                (
                    f_array,
                    e_array,
                    wave,
                    templates,
                    wave_tem,
                    velscale,
                    mask,
                    start,
                    moments,
                    dim,
                    fixed,
                ),
                callback=results.append,
            )
            for x in range(count)
        ]
        # print('Processes queued...')

        if progbar:
            # update progress bar
            while len(results) != count:
                pbar.update(len(results))
                sleep(3)
            pbar.finish()

        else:
            pool.close()
            pool.join()

        # results of adding noise, then refitting *count number* of times,
        results = np.array(results)

        vel_list = results[:, 0]
        sig_list = results[:, 1]

        if moments == 4:
            h3_list = results[:, 2]
            h4_list = results[:, 3]

    # No parallel processing
    else:
        counter = 0
        while counter < count:

            pp = degrade_n_fit(
                f_array,
                e_array,
                wave,
                templates,
                wave_tem,
                velscale,
                mask,
                start,
                moments,
                dim,
                fixed=None,
            )

            vel_list.append(pp.sol[0])
            sig_list.append(pp.sol[1])

            if moments == 4:
                h3_list.append(pp.sol[2])
                h4_list.append(pp.sol[3])

            counter += 1

    # error is the standard deviation of refitted kinematics
    vel_err = np.std(vel_list)
    sig_err = np.std(sig_list)

    if moments == 4:
        h3_err = np.std(h3_list)
        h4_err = np.std(h4_list)

    if moments == 2:
        outputs = vel_err, sig_err

    elif moments == 4:
        outputs = vel_err, sig_err, h3_err, h4_err

    return outputs


########################################################################

##
## Do all the ppxf prep with templates, log rebinning, actual ppxf fit to data, etc before computing errors
##

vel_err, sig_err = err_boot(
    f_array,
    e_array,
    wave_trim,
    templates,
    wave_tem,
    velscale,
    mask,
    start[:moments],
    moments,
    count=1000,
    fixed=fixed[:moments],
    cores=5,
    progbar=True,
)  #
