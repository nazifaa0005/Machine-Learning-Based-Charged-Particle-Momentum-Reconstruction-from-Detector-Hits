
from pathlib import Path
import zipfile
import pandas as pd

DATA_DIR = Path("data/raw")

zip_files = list(DATA_DIR.glob("*.zip"))

if not zip_files:
    print("No ZIP file found in data/raw.")
else:
    zip_path = zip_files[0]

    print(f"Dataset: {zip_path.name}\n")

    with zipfile.ZipFile(zip_path, "r") as archive:
        csv_files = [
            name for name in archive.namelist()
            if name.endswith(".csv")
        ]

        print(f"Total CSV files: {len(csv_files)}")

        for name in csv_files:
            print(name)

        if csv_files:
            first_file = csv_files[0]

            with archive.open(first_file) as file:
                df = pd.read_csv(file, nrows=5)

            print("\nFirst CSV:", first_file)
            print("\nColumns:")
            print(df.columns.tolist())

            print("\nSample records:")
            print(df)
