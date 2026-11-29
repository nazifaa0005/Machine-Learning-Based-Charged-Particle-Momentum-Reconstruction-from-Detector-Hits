
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "data" / "kaggle_dataset"
DESTINATION = ROOT / "data" / "kaggle_dataset_expanded.zip"

with zipfile.ZipFile(
    DESTINATION, "w", zipfile.ZIP_DEFLATED
) as archive:

    for file in sorted(SOURCE.rglob("*")):

        if file.is_file():

            archive_name = file.relative_to(
                SOURCE
            ).as_posix()

            archive.write(file, arcname=archive_name)

            print("Added:", archive_name)

# Verify archive
with zipfile.ZipFile(DESTINATION, "r") as archive:

    names = archive.namelist()

    assert all("\\" not in name for name in names)
    assert len(names) == 50

    print("\nTotal files:", len(names))
    print("Path validation: PASSED")

print("ZIP created successfully.")
print("Size (MB):", round(
    DESTINATION.stat().st_size / 1024**2, 2
))
