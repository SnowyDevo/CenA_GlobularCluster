import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as signal
from astropy.io import fits
from PyAstronomy import pyasl
from scipy.ndimage import gaussian_filter1d

matplotlib.use("QtAgg")


class CrossCorrelate:
    def __init__(
        self, save_dir, template_dir, spectra_dir, window_dim, printinfo: bool = False
    ):
        self.savedir = save_dir
        self.spectra = spectra_dir
        self.template = template_dir
        self.printinfo = printinfo
        self.window = window_dim

    def spectrum(self):
        # Compared Spectra
        hdu = fits.open(self.spectra)
        header = hdu[0].header
        f = np.array(hdu[0].data)
        crval = header["CRVAL1"]
        cdelt = header["CDELT1"]
        crpix = header.get("CRPIX1", 1.0)  # default to 1.0 if missing
        w = crval + (np.arange(len(f)) - (crpix - 1)) * cdelt
        # This entire section just interpolates in NaN data, which breaks cross-correlations
        nans = np.isnan(f)
        x = np.arange(len(f))
        f[nans] = np.interp(x[nans], x[~nans], f[~nans])

        # Template Spectra
        hdut = fits.open(self.template)
        headert = hdut[0].header
        tf = np.array(hdut[0].data)[0]
        crvalt = headert["CRVAL1"]
        cdeltt = headert["CDELT1"]
        crpixt = headert.get("CRPIX1", 1.0)  # default to 1.0 if missing
        tw = crvalt + (np.arange(len(f)) - (crpixt - 1)) * cdeltt
        return f, w, tf, tw

    def _normalize(self, f, w, extrude=0.0, wl=200.0, po=2.0):
        minimum, maximum = self.window
        min = np.abs(w - (minimum - extrude)).argmin()
        max = np.abs(w - (maximum + extrude)).argmin()
        f_trim = f[min:max]
        w_trim = w[min:max]
        continuum = signal.savgol_filter(f_trim, window_length=wl, polyorder=po)

        return f_trim, w_trim, continuum

    def crosscorr(
        self,
        wl: float,
        po: float,
        minRV: float = -200.0,
        maxRV: float = 1000.0,
        dRV: float = 1.0,
    ):
        f, w, tf, tw = self.spectrum()
        f, w, c = self._normalize(f, w, wl=wl, po=po)
        f_norm = f / c
        tf, tw, tc = self._normalize(tf, tw, extrude=25, wl=wl, po=po)
        tf_norm = tf / tc
        rv, cc = pyasl.crosscorrRV(  # pyright: ignore[reportAttributeAccessIssue]
            w, f_norm, tw, tf_norm, minRV, maxRV, dRV
        )

        data = ([w, f_norm], [tw, tf_norm], [[rv, cc], [f, c], [tf, tc]])
        return _CrossCorrResult(data)

    def display_cc(self, data, idx, showplot=False, dir_name="cross_correlation_plots"):
        peak_rv = data["peak"]
        w, f_norm = data["norm_spectra"]
        tw, tf_norm = data["norm_template"]
        rv, cc = data["RVcorr"][0]
        t, c = data["RVcorr"][1]
        tf, tc = data["RVcorr"][2]

        minwindow = tw.min()
        maxwindow = tw.max()

        field, fibre, templatenum = idx

        fig, ax = plt.subplots(2, 2, figsize=[17, 7])

        fig.suptitle(
            f"Correlation of Template {templatenum} and Fibre {fibre} in Field {field} (Peak RV: {rv[peak_rv]})"
        )
        ax[0, 0].plot(w, t, "b-", label=("Fiberoptic Spectra"), linewidth=0.8)
        ax[0, 0].plot(w, c, "r-", label=("Fit Spectra"), linewidth=0.8)
        ax[0, 0].grid()
        ax[0, 0].legend()
        ax[0, 0].set_xlim(minwindow, maxwindow)
        ax[0, 0].set_xlabel(r"Wavelength ($\lambda$)")
        ax[0, 0].set_ylabel(r"Flux (Unitless)")

        ax[1, 0].plot(tw, tf, "b-", label=("Template Spectra"), linewidth=0.8)
        ax[1, 0].plot(tw, tc, "r-", label=("Fit Spectra"), linewidth=0.8)
        ax[1, 0].grid()
        ax[1, 0].legend()
        ax[1, 0].set_xlim(minwindow, maxwindow)
        ax[1, 0].set_xlabel(r"Wavelength ($\lambda$)")
        ax[1, 0].set_ylabel(r"Flux (Unitless)")

        ax[0, 1].plot(w, f_norm, "b-", label=("Fiberoptic Spectra"), linewidth=0.8)
        ax[0, 1].plot(tw, tf_norm, "r-", label=("Template Star"), linewidth=0.8)
        ax[0, 1].grid()
        ax[0, 1].legend()
        ax[0, 1].set_xlim(minwindow, maxwindow)
        ax[0, 1].set_xlabel(r"Wavelength ($\lambda$)")
        ax[0, 1].set_ylabel(r"Normalized Flux (Unitless)")

        ax[1, 1].plot(rv, cc, label=("Cross-Correlation Function"))
        for method_name in data["_methods"]:
            _, cc_new = data[method_name]
            ax[1, 1].plot(rv, cc_new, label=(f"Filters: {method_name}"))
            ax[1, 1].plot(rv[peak_rv], cc_new[peak_rv], "o")
        ax[1, 1].grid()
        ax[1, 1].legend()
        ax[1, 1].set_xlim(-200, 1000)
        ax[1, 1].set_xlabel(r"Radial Velocity ($km/s$)")
        ax[1, 1].set_ylabel(r"Correlation Value")

        output_dir = f"{self.savedir}/{dir_name}/field_{field}/fibre_{fibre}"
        os.makedirs(output_dir, exist_ok=True)
        if showplot == False:
            plt.savefig(f"{output_dir}/test_{templatenum}.png")
            plt.close()
        elif showplot:
            print("Showing")
            plt.show()


class _CrossCorrResult:
    def __init__(self, data):
        spectral_data, template, correlation_data = data
        self.data = {
            "norm_spectra": spectral_data,
            "norm_template": template,
            "RVcorr": correlation_data,
            "peak": None,
            "_methods": [],
        }  # Sets up data as a dictionary, so data is accessed as a dictionary

    def smoothen(self, sigma):
        rv, cc = self.data["RVcorr"][0]
        new_cc = gaussian_filter1d(cc, sigma=sigma)
        self.data["_methods"].append("RVcorr_smoothen")
        self.data["RVcorr_smoothen"] = self.data.get("RVcorr_smoothen", ())
        self.data["RVcorr_smoothen"] = (rv, new_cc)
        peak_idx = np.argmax(new_cc)
        self.data["peak"] = peak_idx
        return self

    def result(self):
        return self.data
