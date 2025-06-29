from pathlib import Path

from astropy.io import fits


class Compare:
    def __init__(self, fieldlist, fieldtxt):
        self.fieldlist = fieldlist
        self.fieldtxt = fieldtxt

    def compare_data(self, fieldnum, matchdata):
        fielddata = self.fieldlist[fieldnum - 1]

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
                # fibre_numberdebug = datac_map[row[0]][1]
                # print(
                #     f"DEBUG: {radial_velocity} RV : {row[0]}\n       {fibre_numberdebug} {fibre_number}"
                # )
                if radial_velocity <= 2000:
                    data.append([fieldnum, fibrenum, radial_velocity])
        return data
