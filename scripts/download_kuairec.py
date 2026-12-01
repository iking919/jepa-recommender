
"""Download and extract the KuaiRec dataset.

Usage (from the repository root):
    python -m scripts.download_kuairec
    python -m scripts.download_kuairec --raw-dir data/raw
    python -m scripts.download_kuairec --force

Output:
    data/raw/kuairec/big_matrix.csv
    data/raw/kuairec/  (other extracted KuaiRec files)
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.error
import zipfile
from pathlib import Path, PurePosixPath

from src.data.download import download_file, get_ssl_context
from src.utils.paths import RAW_DATA_ROOT

DATASET_URL = "https://zenodo.org/records/18164998/files/KuaiRec.zip"
DATASET = "kuairec"
EXPECTED_FILES = ("big_matrix.csv",)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and extract the KuaiRec dataset."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=RAW_DATA_ROOT,
        help="Directory where the kuairec folder will be stored.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and extract even if the dataset already exists.",
    )
    return parser.parse_args()


def dataset_is_present(dataset_dir: Path) -> bool:
    return all((dataset_dir / filename).is_file() for filename in EXPECTED_FILES)


def validate_archive_paths(archive: zipfile.ZipFile) -> None:
    """Reject archive members that could escape the extraction directory."""

    for member in archive.infolist():
        path = PurePosixPath(member.filename)

        if path.is_absolute() or ".." in path.parts:
            raise RuntimeError(
                f"Unsafe path in KuaiRec archive: {member.filename}"
            )


def extract_dataset(zip_path: Path, dataset_dir: Path) -> Path:
    """Extract KuaiRec and normalize big_matrix.csv to the dataset root."""

    print(f"Extracting {zip_path}...")

    dataset_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as archive:
        validate_archive_paths(archive)
        archive.extractall(dataset_dir)

    candidates = sorted(dataset_dir.rglob("big_matrix.csv"))

    if not candidates:
        raise RuntimeError(
            "Extraction completed, but big_matrix.csv was not found."
        )

    if len(candidates) > 1:
        raise RuntimeError(
            "Found multiple big_matrix.csv files. "
            f"Cannot determine which one to use: {candidates}"
        )

    source = candidates[0]
    destination = dataset_dir / "big_matrix.csv"

    if source.resolve() != destination.resolve():
        shutil.copy2(source, destination)

    if not destination.is_file() or destination.stat().st_size == 0:
        raise RuntimeError("big_matrix.csv is missing or empty.")

    return dataset_dir


def main() -> int:
    args = parse_args()

    raw_dir = args.raw_dir.resolve()
    dataset_dir = raw_dir / DATASET
    zip_path = raw_dir / "KuaiRec.zip"

    raw_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("KuaiRec Downloader")
    print("=" * 70)

    if dataset_is_present(dataset_dir) and not args.force:
        print("\nKuaiRec big matrix is already present:")
        print(f"  {dataset_dir / 'big_matrix.csv'}")
        return 0

    if args.force and dataset_dir.exists():
        print("\nRemoving existing KuaiRec directory...")
        shutil.rmtree(dataset_dir)

    context = get_ssl_context()

    try:
        download_file(
            DATASET_URL,
            zip_path,
            context,
            require_nonempty=True,
        )
        extract_dataset(zip_path, dataset_dir)

    except urllib.error.URLError as exc:
        print("\nERROR: Could not download KuaiRec.", file=sys.stderr)
        print(f"Reason: {exc}", file=sys.stderr)
        print("\nTry installing/updating certifi:", file=sys.stderr)
        print("  pip install --upgrade certifi", file=sys.stderr)
        return 1

    except zipfile.BadZipFile:
        print(
            "\nERROR: The downloaded file is not a valid ZIP archive.",
            file=sys.stderr,
        )
        return 1

    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1

    finally:
        if zip_path.exists():
            print(f"\nRemoving temporary archive: {zip_path}")
            zip_path.unlink()

    print("\n" + "=" * 70)
    print("KuaiRec download complete.")
    print("=" * 70)

    print("\nDataset:")
    print(f"  {dataset_dir}")

    print("\nMain interaction file:")
    big_matrix = dataset_dir / "big_matrix.csv"
    print(f"  {big_matrix}")
    print(f"  {big_matrix.stat().st_size / 1024**2:.2f} MB")

    print("\nNext step:")
    print("  python -m scripts.preprocess_kuairec --max-seq-len 100")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
