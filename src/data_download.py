"""Fetch the TrackML training sample into data/raw for the event extractor."""

import shutil
import subprocess
import sysconfig
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

COMPETITION = "trackml-particle-identification"
ARCHIVE_NAME = "train_sample.zip"
REQUIRED_FILES = {
    f"event{event_id:09d}-{kind}.csv"
    for event_id in range(1000, 1005)
    for kind in ("hits", "truth", "particles")
}


def check_archive(path):
    with ZipFile(path) as archive:
        files = {Path(member.filename).name for member in archive.infolist()
                 if not member.is_dir() and member.file_size > 0}
    missing = REQUIRED_FILES - files
    if missing:
        raise ValueError(f"{path} is missing: {', '.join(sorted(missing))}")


def main():
    raw_dir = Path(__file__).resolve().parents[1] / "data" / "raw"
    archive = raw_dir / ARCHIVE_NAME
    if archive.exists():
        check_archive(archive)
        print(f"Using existing archive: {archive}")
        return

    cli_dir = sysconfig.get_path("scripts")
    kaggle = shutil.which("kaggle", path=cli_dir) or shutil.which("kaggle")
    if kaggle is None:
        raise RuntimeError("Install the Kaggle CLI in this environment: python -m pip install kaggle")

    raw_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="trackml-", dir=raw_dir) as temp_dir:
        subprocess.run(
            [kaggle, "competitions", "download", "-c", COMPETITION,
             "-f", ARCHIVE_NAME, "-p", temp_dir],
            check=True,
        )
        staged = Path(temp_dir) / ARCHIVE_NAME
        check_archive(staged)
        staged.replace(archive)

    print(f"Downloaded: {archive}")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(
            f"Kaggle download failed (exit {error.returncode}). "
            "Check the CLI error above, your Kaggle sign-in, and competition access."
        ) from None
    except (OSError, BadZipFile, RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from None
