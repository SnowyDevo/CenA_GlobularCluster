import os
from multiprocessing import Pool

from natsort import natsorted
from tqdm import tqdm

from CrossCorr.crosscorr import CrossCorrelate as CC
from field_analyzer import Fields as FDS

num_cores = os.cpu_count()

templates = "Literature_Data/MILES_library_v9.1_FITS"
field_list = [
    "CenA_2dF_Final_Spectra/field1_combined_latest.fits",
    "CenA_2dF_Final_Spectra/field2_combined.fits",
    "CenA_2dF_Final_Spectra/field3_combined_mar15_2022.fits",
    "CenA_2dF_Final_Spectra/field4_combined.fits",
    "CenA_2dF_Final_Spectra/field5_combined_mar24_2022.fits",
    "CenA_2dF_Final_Spectra/field6_combined_mar25_2022.fits",
]

template_list = natsorted(
    [f for f in os.listdir(templates) if os.path.isfile(os.path.join(templates, f))]
)


def _process_crosscor_task(args):
    (
        fieldnum,
        fibrenum,
        templatenum,
        file,
        save_directory,
        window,
        debug,
        wl,
        po,
        sigma,
    ) = args
    template = f"{templates}/{file}"
    spectra = (
        f"{save_directory}/rows_fits_output/field_{fieldnum}/fibre_{fibrenum}.fits"
    )
    idx = [fieldnum, fibrenum, templatenum]
    analyze = CC(save_directory, template, spectra, window, printinfo=debug)
    cc_data = analyze.crosscorr(wl=wl, po=po).smoothen(sigma).result()
    analyze.display_cc(
        cc_data, idx, showplot=debug, dir_name="brightest_cross_correlation_figures"
    )
    return f"Fibre {fibrenum} Field {fieldnum} with Template {templatenum} Complete"


def plot_all_cc(
    data, template_files, save_directory, window, debug, wl=95, po=2, sigma=31
):
    tasks = []
    for fieldnum, fibrenum in data:
        for templatenum, file in enumerate(template_files[:5], start=1):
            args = (
                fieldnum,
                fibrenum,
                templatenum,
                file,
                save_directory,
                window,
                debug,
                wl,
                po,
                sigma,
            )
            tasks.append(args)
    with Pool(processes=num_cores) as pool:
        processes = tqdm(
            pool.imap_unordered(_process_crosscor_task, tasks),
            total=len(tasks),
            desc="Plotting All",
        )
        for _ in processes:
            pass


def _process_getpeaks_task(args):
    (
        fieldnum,
        fibrenum,
        template_list,
        template_idx,
        save_directory,
        window,
        debug,
        wl,
        po,
        sigma,
    ) = args
    file = template_list[template_idx]
    spectra = (
        f"{save_directory}/rows_fits_output/field_{fieldnum}/fibre_{fibrenum}.fits"
    )
    template = f"{templates}/{file}"
    analyze = CC(save_directory, template, spectra, window, printinfo=debug)
    cc_data = analyze.crosscorr(wl=wl, po=po).smoothen(sigma).result()
    rv, _ = cc_data["RVcorr_smoothen"]
    peak_w = rv[cc_data["peak"]]
    print(f"Field {fieldnum} Fibre {fibrenum} Peaks at {peak_w:.4g} km/s with {file}")
    return ([fieldnum, fibrenum], peak_w)


def getpeaks(
    data,
    template_list,
    template_idx,
    save_directory,
    window,
    debug,
    wl=95,
    po=2,
    sigma=31,
    cores=num_cores,
):
    peak_data = []
    tasks = [
        (
            fieldnum,
            fibrenum,
            template_list,
            template_idx,
            save_directory,
            window,
            debug,
            wl,
            po,
            sigma,
        )
        for fieldnum, fibrenum in data
    ]

    with Pool(processes=cores) as pool:
        results = tqdm(
            pool.imap(_process_getpeaks_task, tasks),
            total=len(tasks),
            desc="Finding Peaks",
        )
        for peak in results:
            peak_data.append(peak)
    return peak_data


def main():
    save_directory = "Fits_Processing"
    debug = False

    if True:
        print(f"{num_cores} Cores")

    os.makedirs(save_directory, exist_ok=True)
    field = FDS(save_directory, field_list, printinfo=debug)

    if os.path.exists(f"{save_directory}/rows_fits_output"):
        print("Directory already exists. Skipping.")
    else:
        field.extract_field()

    brightest_GC = field.target_flux(18.5, mode="lessthan")
    dimmest_GC = field.target_flux(20, mode="morethan")
    all_GC = field.target_flux(0, mode="all")

    # field.plot_all(brightest_GC)
    # field.plot_all(dimmest_GC)

    window = [5100, 5300]

    # fieldnum = 1
    # fibrenum = 8
    # idx = [fieldnum, fibrenum, 2]
    # spectra = (
    #     f"{save_directory}/rows_fits_output/field_{fieldnum}/fibre_{fibrenum}.fits"
    # )
    # template = f"{templates}/s0001.fits"
    # analyze = CC(save_directory, template, spectra, window, printinfo=debug)
    # cc_data = analyze.crosscorr(95, 2).smoothen(31).result()
    #
    # analyze.display_cc(cc_data, idx, showplot=True, dir_name="cross_correlation_data")

    # template_idx = 2

    plot_all_cc(brightest_GC, template_list, save_directory, window, debug)

    # peaks_data = getpeaks(all_GC, template_list, template_idx, save_directory, window, debug, cores=num_cores, wl=95)
    # df = pd.DataFrame(peaks_data, columns=['field_fib','peak_w'])
    # df[['Field','Fibre']] = pd.DataFrame(df['field_fib'].tolist(), index=df.index)
    # df = df.drop(columns=['field_fib'])
    # table = df.pivot(index='Field', columns='Fibre', values='peak_w')
    # # Fill NaN with a placeholder if you want (e.g. empty or 0)
    # table = table.fillna('')
    # with open(f'{save_directory}/peaks.txt', 'w') as f:
    #     f.write(table.to_string())
    # print(f"Table saved to {save_directory}")


if __name__ == "__main__":
    main()

# Clear Results (least noisy)

# Field 5, Fibre 7
# Field 6, Fibre 2
# look at 2017 paper
# look at vizier catalogue matt's 2017 paper
# michael beasely's paper 2008

# GC0372 in Taylor 2010 is reported 699(10) km/s, but I'm getting 654.0 km/s.
# ^ this is fibre 342 in field 1
# GC0227 has 496(11) but my code gets 463.0km/s (fibre 97 in field 1)
# both are down by ~35km/s, let's do some heliocentric correction

# Adding more things, analyzing data from literature values, and i just now realized the data is in radians????? wtf

# tried to so some heliocentric correction, realized pretty late that the data was already heliocentre corrected
# ex. https://i.gyazo.com/3dbf52fd22856a36f1f94c2c74ea9bda.png
