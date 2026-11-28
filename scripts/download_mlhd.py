
"""Download and extract the MetaBrainz MLHD+ complete dataset.

Source:
    https://data.metabrainz.org/pub/musicbrainz/listenbrainz/mlhd/

Usage (from the repository root):
    python -m scripts.download_mlhd
    python -m scripts.download_mlhd --shard 0
    python -m scripts.download_mlhd --shard 1
    python -m scripts.download_mlhd --shard 0 --force

Output:
    data/raw/mlhd/00/*.txt.zst
    data/raw/mlhd/01/*.txt.zst
    ...
    (one Zstandard-compressed listening history per user)

The dataset contains 16 complete TAR archives (0-f).
Each archive contains 16 directories of user listening histories.
Only complete archives are downloaded; partial archives are excluded.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import urllib.error
from pathlib import Path, PurePosixPath

from src.data.download import download_file, get_ssl_context

DATASET_URL = (
    "https://data.metabrainz.org/pub/musicbrainz/"
    "listenbrainz/mlhd/"
)

ARCHIVE_FILENAME = "mlhdplus-complete-{shard}.tar"

SHARDS = tuple("0123456789abcdef")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and extract the MetaBrainz MLHD+ dataset."
    )

    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw/mlhd"),
        help="Directory where MLHD+ user histories will be stored.",
    )

    parser.add_argument(
        "--shard",
        type=str.lower,
        choices=SHARDS,
        default="0",
        help="Complete archive shard to download (0-f). Default: 0.",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and replace the selected shard.",
    )

    return parser.parse_args()


def shard_directories(raw_dir: Path, shard: str) -> list[Path]:
    """Return the 16 directories belonging to an archive shard."""

    return [
        raw_dir / f"{shard}{character}"
        for character in SHARDS
    ]


def dataset_is_present(raw_dir: Path, shard: str) -> bool:
    """Check whether the selected shard has extracted user histories."""

    for directory in shard_directories(raw_dir, shard):
        if directory.is_dir():
            if next(directory.glob("*.txt.zst"), None) is not None:
                return True

    return False


def remove_existing_shard(raw_dir: Path, shard: str) -> None:
    """Remove previously extracted directories for one shard."""

    for directory in shard_directories(raw_dir, shard):
        if directory.exists():
            shutil.rmtree(directory)


def extract_dataset(archive_path: Path, raw_dir: Path, shard: str) -> int:
    """Safely extract the selected MLHD+ TAR archive.

    Only regular .txt.zst files belonging to the selected shard
    are extracted. Unexpected paths and links are rejected.
    """

    extracted_files = 0
    expected_prefix = shard

    print(f"Extracting {archive_path}...")

    try:
        with tarfile.open(archive_path, mode="r:") as archive:
            for member in archive:
                member_path = PurePosixPath(member.name)

                if (
                    member_path.is_absolute()
                    or ".." in member_path.parts
                ):
                    raise RuntimeError(
                        f"Unsafe TAR archive path: {member.name}"
                    )

                if not member.isfile():
                    continue

                if (
                    len(member_path.parts) != 2
                    or not member_path.name.endswith(".txt.zst")
                    or len(member_path.parts[0]) != 2
                    or member_path.parts[0][0] != expected_prefix
                    or member.issym()
                    or member.islnk()
                ):
                    raise RuntimeError(
                        f"Unexpected file in MLHD+ archive: {member.name}"
                    )

                destination = raw_dir.joinpath(*member_path.parts)
                destination.parent.mkdir(parents=True, exist_ok=True)

                source = archive.extractfile(member)

                if source is None:
                    raise RuntimeError(
                        f"Could not read archive member: {member.name}"
                    )

                with source, destination.open("wb") as output:
                    shutil.copyfileobj(
                        source,
                        output,
                        length=1024 * 1024,
                    )

                extracted_files += 1

                if extracted_files % 1000 == 0:
                    print(
                        f"  Extracted {extracted_files:,} user histories..."
                    )

        if extracted_files == 0:
            raise RuntimeError(
                "Extraction completed, but no MLHD+ user histories "
                "were found."
            )

    except Exception:
        remove_existing_shard(raw_dir, shard)
        raise

    return extracted_files


def main() -> int:
    args = parse_args()

    raw_dir = args.raw_dir.resolve()
    shard = args.shard

    raw_dir.mkdir(parents=True, exist_ok=True)

    archive_filename = ARCHIVE_FILENAME.format(shard=shard)
    archive_path = raw_dir / archive_filename
    dataset_url = DATASET_URL + archive_filename

    print("=" * 70)
    print("MetaBrainz - MLHD+ Complete Dataset Downloader")
    print("=" * 70)

    print(f"\nSelected shard: {shard}")
    print(f"Output directory: {raw_dir}")

    if dataset_is_present(raw_dir, shard) and not args.force:
        print("\nMLHD+ shard is already present.")
        print("\nUse --force to download and replace it.")
        return 0

    if args.force:
        remove_existing_shard(raw_dir, shard)

    context = get_ssl_context()
    extraction_successful = False

    try:
        print(f"\nDownloading: {dataset_url}")
        print("WARNING: Each complete archive is approximately 15 GB.")

        download_file(
            dataset_url,
            archive_path,
            context,
            require_nonempty=True,
        )

        extracted_files = extract_dataset(
            archive_path,
            raw_dir,
            shard,
        )

        extraction_successful = True

    except urllib.error.URLError as exc:
        print(
            "\nERROR: Could not download the MetaBrainz MLHD+ dataset.",
            file=sys.stderr,
        )
        print(f"Reason: {exc}", file=sys.stderr)
        return 1

    except (tarfile.TarError, EOFError):
        print(
            "\nERROR: The downloaded file is not a valid "
            "or complete TAR archive.",
            file=sys.stderr,
        )
        return 1

    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1

    finally:
        if extraction_successful and archive_path.exists():
            print(f"\nRemoving temporary archive: {archive_path}")
            archive_path.unlink()

    print("\n" + "=" * 70)
    print("MetaBrainz - MLHD+ download complete.")
    print("=" * 70)

    print(f"\nShard: {shard}")
    print(f"Extracted user histories: {extracted_files:,}")
    print(f"Dataset directory: {raw_dir}")

    print("\nNext step:")
    print("  python -m scripts.preprocess_mlhd")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
