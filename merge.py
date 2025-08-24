from pathlib import Path

from astropy.table import Table, join

output_dir = Path("Fits_Processing/Map")
output1 = Table.read(output_dir / "output.txt", format="ascii")
output2 = Table.read(output_dir / "output_gaia.txt", format="ascii")

merged = join(output1, output2, keys="AAO_ID", join_type="outer")
merged.write(output_dir / "merged_table.txt", format="ascii", overwrite=True)
