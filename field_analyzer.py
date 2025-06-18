import os
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import matplotlib
import matplotlib.pyplot as plt
from astropy.io import fits
from tqdm import tqdm

matplotlib.use("QtAgg")


#########################################
# MULTI-THREADING/MULTI-PROCESS
#########################################
def _thread_io(args):
    header, row, output_dir, i = args
    headerl = header.copy()
    # headerl['RA      ']
    # headerl['DEC     ']
    hdul = fits.PrimaryHDU(row, header=headerl)
    hdul.verify(
        "silentfix"
    )  # RA and DEC is fake news, took me so long to figure out why I needed to add this line
    hdul.writeto(f"{output_dir}/fibre_{i+1}.fits", overwrite=True)


def _process_save(args):
    fieldlist, field_number, savedir, printinfo = args
    # Collects all the data from the field, from each fields
    field = fieldlist[field_number]  # Opens field via indexing in field_list
    hdu = fits.open(field)
    data = hdu[0].data  # Extracts Data
    header = hdu[0].header
    # Creates directory, or overwrites directory if existing
    output_dir = f"{savedir}/rows_fits_output/field_{field_number+1}"
    os.makedirs(output_dir, exist_ok=True)

    # Takes the row of each data and writes into a new FITS file
    tasks = []
    for i, row in enumerate(data, start=0):
        headerl = header.copy()
        hdul = fits.PrimaryHDU(row, header=headerl)
        hdul.verify("silentfix")
        hdul.writeto(f"{output_dir}/fibre_{i+1}.fits", overwrite=True)
    if printinfo:
        print(f"Saved {len(data)} row FITS files in '{output_dir}/'")


#########################################
# FIELDS CLASS
#########################################
class Fields:
    """
    Useful for managing fields, using AAO data
    """

    def __init__(self, savedir, field_list_dir, printinfo: bool = False):
        self.savedir = savedir
        self.fieldlist = field_list_dir
        self.printinfo = printinfo
        self.data = None

    def extract_field(self):
        fieldlist = self.fieldlist
        savedir = self.savedir
        printinfo = self.printinfo
        # Repeat the same extraction for each fields listed
        tasks = []
        for field_number in range(len(self.fieldlist)):
            tasks.append((fieldlist, field_number, savedir, printinfo))
        with Pool(processes=8) as pool:
            process = tqdm(
                pool.imap_unordered(_process_save, tasks),
                total=len(tasks),
                desc="Saving Fields",
            )
            for _ in process:
                pass

    def target_flux(self, threshold: float = 18.5, mode="lessthan"):
        filtered_data = []

        for field_number, field in enumerate(self.fieldlist, start=1):
            hdu = fits.open(field)  # Header Unit
            data = hdu[2].data  # Extracts Data

            if self.printinfo:  # Prevents printing if false
                print(f"Field {field_number}")

            for fiber_number, row in enumerate(data, start=1):
                magnitude = row[10]

                if (magnitude >= threshold) and (mode == "morethan"):
                    if self.printinfo:
                        print(f"    - Fiber {fiber_number} Magnitude: {magnitude:0.6g}")
                    filtered_data.append(
                        [field_number, fiber_number]
                    )  # Generates a table of values of the brightest potential GCs
                elif ((magnitude <= threshold) and (magnitude > 0)) and (
                    mode == "lessthan"
                ):
                    if self.printinfo:
                        print(f"    - Fiber {fiber_number} Magnitude: {magnitude:0.6g}")
                    filtered_data.append([field_number, fiber_number])
                elif mode == "all":
                    if self.printinfo:
                        print(f"    - Fiber {fiber_number} Magnitude: {magnitude:0.6g}")
                    filtered_data.append([field_number, fiber_number])
        return filtered_data

    def plot_all(self, data):
        for field_number, fibre_number in data:
            field = f"{self.savedir}/rows_fits_output/field_{field_number}"
            fibre = f"{field}/fibre_{fibre_number}.fits"

            # Opens the fits file
            hdu = fits.open(fibre)
            data = hdu[0].data
            header = hdu[0].header
            # Creates a table of wavelengths based on the header in each field.
            wavelengths = [
                (header["CRVAL1"] + i * header["CDELT1"]) for i in range(len(data))
            ]

            # Plots everything
            output_dir = f"{self.savedir}/figures/field_{field_number}"
            os.makedirs(output_dir, exist_ok=True)
            if os.path.exists(f"{output_dir}/fig_{field_number}_{fibre_number}.png"):
                fig, ax = plt.subplots(2, 1)
                ax[0].plot(wavelengths, data, "b-")
                ax[0].set_ylabel(r"Intensity (Unitless)")
                fig.suptitle(
                    f"Spectrum in Field {field_number} for Fibre {fibre_number}"
                )
                ax[1].plot(wavelengths, data, "b-")
                ax[1].set_xlabel(r"Wavelength ($\AA$)")
                ax[1].set_ylabel(r"Intensity (Unitless)")
                ax[1].set_xlim(4750, 5300)

                # Save plots
                plt.savefig(f"{output_dir}/fig_{field_number}_{fibre_number}")
                plt.close()
            elif self.printinfo:
                print("Skipped Print")

    def plot_specific(self, field_number, fibre_number):
        field = f"{self.savedir}/rows_fits_output/field_{field_number}"
        fibre = f"{field}/fibre_{fibre_number}.fits"

        # Opens the fits file
        hdu = fits.open(fibre)
        data = hdu[0].data
        header = hdu[0].header
        # Creates a table of wavelengths based on the header in each field.
        wavelengths = [
            (header["CRVAL1"] + i * header["CDELT1"]) for i in range(len(data))
        ]

        fig, ax = plt.subplots(2, 1)
        fig.suptitle(f"Spectrum in Field {field_number} for Fibre {fibre_number}")

        ax[0].plot(wavelengths, data, "b-")
        ax[0].set_ylabel(r"Intensity (Unitless)")

        ax[1].plot(wavelengths, data, "b-")
        ax[1].set_xlabel(r"Wavelength ($\AA$)")
        ax[1].set_ylabel(r"Intensity (Unitless)")
        ax[1].set_xlim(4750, 5300)
        plt.show()
