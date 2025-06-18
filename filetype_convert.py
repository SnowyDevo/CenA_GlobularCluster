import astropy.units as u
from astropy.coordinates import Angle, SkyCoord
from astropy.io import ascii, fits

table = ascii.read(
    "Literature_Data/taylor2010.txt",
    delimiter="\t",
    names=[
        "oldid",
        "newid",
        "exptime",
        "progid",
        "RAJ2000",
        "DEJ2000",
        "vmag",
        "sn",
        "sn2",
    ],
)
for line in table:
    ra = Angle(str(line[4].copy()), unit=u.hourangle)
    dec = Angle(str(line[5].copy()), unit=u.deg)
    ra_deg = ra.degree
    dec_deg = dec.degree
    print(f"HMS: {ra},{dec} | DEG:{ra_deg},{dec_deg}")
    line[4] = ra_deg
    line[5] = dec_deg

table.write("Literature_Data/taylor2010.csv", format="csv", overwrite=True)
