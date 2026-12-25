"""Archive the physical-property fields of the fixed ExpansionRx v1 release."""
import argparse
import csv
from hashlib import sha256
import io
from pathlib import Path
from urllib.request import urlopen

URL = "https://zenodo.org/records/21504733/files/expansion_data_raw.csv?download=1"
SOURCE_HASH = "f674ec74cca1146bc386f832a32d4b8d921d3c312f92cb436cc005901c724a3c"
COLUMNS = ("Molecule Name", "SMILES", "KSOL", "LogD")
EXTRACT = Path(__file__).resolve().parents[1] / "data/raw/expansion_properties.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", help="Optional provider CSV for offline use")
    args = parser.parse_args()
    if args.source:
        data = args.source.read_bytes()
    else:
        with urlopen(URL, timeout=60) as stream:
            data = stream.read()
    if sha256(data).hexdigest() != SOURCE_HASH:
        raise ValueError("Unexpected raw ExpansionRx v1 file")
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    for row in csv.DictReader(io.StringIO(data.decode("utf-8-sig"))):
        writer.writerow({key: row[key] for key in COLUMNS})
    EXTRACT.write_bytes(output.getvalue().encode())
    print(EXTRACT.name, sha256(EXTRACT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
