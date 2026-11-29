
from pathlib import Path
import zipfile
import shutil

ROOT = Path(__file__).resolve().parents[1]

ZIP_PATH = ROOT / "data/raw/train_sample.zip"
OUTPUT = ROOT / "data/working"

OUTPUT.mkdir(parents=True, exist_ok=True)

EVENT_IDS = [
    f"event{i:09d}" for i in range(1000, 1005)
]

REQUIRED_FILES = ["hits", "truth", "particles"]

with zipfile.ZipFile(ZIP_PATH, "r") as archive:

    members = {
        Path(name).name: name
        for name in archive.namelist()
        if not name.endswith("/")
    }

    for event_id in EVENT_IDS:

        print(f"\nProcessing {event_id}")

        for file_type in REQUIRED_FILES:

            filename = f"{event_id}-{file_type}.csv"
            destination = OUTPUT / filename

            if destination.exists():
                print(f"Already exists: {filename}")
                continue

            if filename not in members:
                raise FileNotFoundError(filename)

            with archive.open(members[filename]) as source:
                with destination.open("wb") as target:
                    shutil.copyfileobj(source, target)

            print(f"Extracted: {filename}")

print("\nExtraction completed.")
print("Selected events:", len(EVENT_IDS))
print("Total required CSV files:", len(EVENT_IDS) * 3)
