
"""Preprocess the MetaBrainz MLHD+ complete dataset.

Source: MetaBrainz Music Listening Histories Dataset+
(https://metabrainz.org/datasets/derived-dumps).

Fetch the dataset with ``scripts.download_mlhd``.

Usage (from the repository root):
    python -m scripts.preprocess_mlhd
    python -m scripts.preprocess_mlhd --max-users 1000
    python -m scripts.preprocess_mlhd --max-users 2000 --max-seq-len 500
    python -m scripts.preprocess_mlhd --max-users 2000 --max-seq-len 1000
    python -m scripts.preprocess_mlhd --max-users 0

Reads:
    data/raw/mlhd/**/*.txt.zst

Writes:
    data/interim/mlhd/                  shared intermediate files
    data/processed/mlhd/bert4rec/       BERT4Rec train/validation/test
    data/processed/mlhd/jepa/           JEPA context-target pairs

MLHD+ format (no header):
    timestamp, artist_mbids, release_mbid, recording_mbid

The recording MBID is used as the item identifier.

The default configuration samples 2,000 users and retains at most
2,000 listening events per user to keep initial experiments manageable.
Set --max-users 0 to process every available user history.
"""

from __future__ import annotations

import argparse
import io
import logging
import random
from collections import deque
from pathlib import Path

import pandas as pd

try:
    import zstandard
except ImportError as exc:
    raise ImportError(
        "The MLHD+ preprocessing script requires zstandard. "
        "Install it with: pip install zstandard"
    ) from exc

from src.data.preprocessing import (
    MAX_SEQ_LEN,
    MIN_ITEM_INTERACTIONS,
    apply_item_id_map,
    build_item_id_map,
    preprocess_ratings,
    write_datasets,
)
from src.utils.logging_utils import setup_logging
from src.utils.paths import (
    INTERIM_DATA_ROOT,
    PROCESSED_DATA_ROOT,
    RAW_DATA_ROOT,
)

logger = logging.getLogger("preprocess_mlhd")

DATASET = "mlhd"
RAW_DIR = RAW_DATA_ROOT / DATASET

MIN_USER_INTERACTIONS = 20
DEFAULT_MAX_USERS = 2000
DEFAULT_MAX_EVENTS_PER_USER = 2000
RANDOM_SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess the MetaBrainz MLHD+ dataset."
    )

    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=RAW_DIR,
        help="Directory containing extracted MLHD+ user histories.",
    )

    parser.add_argument(
        "--interim-dir",
        type=Path,
        default=INTERIM_DATA_ROOT,
        help="Directory for shared intermediate files.",
    )

    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=PROCESSED_DATA_ROOT,
        help="Directory for model-specific processed datasets.",
    )

    parser.add_argument(
        "--max-users",
        type=int,
        default=DEFAULT_MAX_USERS,
        help=(
            "Maximum number of users to sample. "
            "Use 0 to process all available users."
        ),
    )

    parser.add_argument(
        "--max-events-per-user",
        type=int,
        default=DEFAULT_MAX_EVENTS_PER_USER,
        help="Maximum number of recent events retained per user.",
    )

    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=500,
        help="Maximum sequence length for model inputs.",
    )

    parser.add_argument(
        "--min-item-interactions",
        type=int,
        default=MIN_ITEM_INTERACTIONS,
        help="Minimum number of interactions required for an item.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help="Random seed for deterministic user sampling.",
    )

    return parser.parse_args()


def find_user_files(raw_dir: Path) -> list[Path]:
    """Find all extracted MLHD+ user history files."""

    if not raw_dir.is_dir():
        raise FileNotFoundError(
            f"MLHD+ raw dataset directory not found: {raw_dir}"
        )

    user_files = sorted(raw_dir.glob("*/*.txt.zst"))

    if not user_files:
        raise FileNotFoundError(
            f"No MLHD+ user histories found in: {raw_dir}. "
            "Run scripts.download_mlhd first."
        )

    return user_files


def sample_user_files(
    user_files: list[Path],
    max_users: int,
    seed: int,
) -> list[Path]:
    """Select a reproducible random sample of user histories."""

    if max_users < 0:
        raise ValueError("--max-users must be zero or greater.")

    if max_users == 0 or max_users >= len(user_files):
        return user_files

    rng = random.Random(seed)

    selected = rng.sample(user_files, max_users)

    return sorted(selected)


def load_user_history(
    user_file: Path,
    max_events: int,
) -> list[dict]:
    """Read one compressed user history.

    Only events with a valid timestamp and recording MBID are retained.
    A bounded deque keeps the most recent events when a limit is specified.
    """

    user_id = user_file.stem.replace(".txt", "")

    events = deque(maxlen=max_events if max_events > 0 else None)

    invalid_records = 0

    decompressor = zstandard.ZstdDecompressor()

    with user_file.open("rb") as compressed:
        with decompressor.stream_reader(compressed) as reader:
            with io.TextIOWrapper(
                reader,
                encoding="utf-8",
            ) as text_file:

                for line in text_file:
                    fields = line.rstrip("\r\n").split("\t")

                    if len(fields) != 4:
                        invalid_records += 1
                        continue

                    timestamp, artist_mbid, release_mbid, recording_mbid = (
                        fields
                    )

                    if not timestamp or not recording_mbid:
                        invalid_records += 1
                        continue

                    try:
                        timestamp = int(timestamp)
                    except ValueError:
                        invalid_records += 1
                        continue

                    events.append(
                        {
                            "user_id": user_id,
                            "item_id": recording_mbid,
                            "timestamp": timestamp,
                        }
                    )

    if invalid_records:
        logger.debug(
            "Skipped %s invalid records for user %s",
            f"{invalid_records:,}",
            user_id,
        )

    return list(events)


def load_mlhd(
    user_files: list[Path],
    max_events_per_user: int,
) -> pd.DataFrame:
    """Load sampled MLHD+ user histories into a DataFrame."""

    records = []

    total_users = len(user_files)
    users_with_valid_events = 0
    invalid_or_short_users = 0
    total_events = 0

    logger.info(
        "Loading %s user histories...",
        f"{total_users:,}",
    )

    for index, user_file in enumerate(user_files, start=1):
        events = load_user_history(
            user_file,
            max_events=max_events_per_user,
        )

        if len(events) < MIN_USER_INTERACTIONS:
            invalid_or_short_users += 1
            continue

        events.sort(key=lambda event: event["timestamp"])

        users_with_valid_events += 1

        for row_id, event in enumerate(events):
            event["_row_id"] = row_id

        records.extend(events)
        total_events += len(events)

        if index % 100 == 0:
            logger.info(
                "Processed %s/%s users | interactions: %s",
                f"{index:,}",
                f"{total_users:,}",
                f"{total_events:,}",
            )

    ratings = pd.DataFrame(records)

    if ratings.empty:
        raise RuntimeError(
            "No valid MLHD+ interactions were loaded."
        )

    logger.info("Selected user histories: %s", f"{total_users:,}")
    logger.info(
        "Users with valid histories: %s",
        f"{users_with_valid_events:,}",
    )
    logger.info(
        "Users excluded for insufficient interactions: %s",
        f"{invalid_or_short_users:,}",
    )
    logger.info("Valid interactions: %s", f"{len(ratings):,}")
    logger.info("Unique users: %s", f"{ratings['user_id'].nunique():,}")
    logger.info("Unique recordings: %s", f"{ratings['item_id'].nunique():,}")

    return ratings


def sort_ratings_chronologically(
    ratings: pd.DataFrame,
) -> pd.DataFrame:
    """Sort listening events chronologically per user.

    The original row order breaks timestamp ties deterministically.
    """

    return ratings.sort_values(
        by=["user_id", "timestamp", "_row_id"],
        kind="mergesort",
    ).reset_index(drop=True)


def build_item_mapping_table(
    item_map: dict[str, int],
) -> pd.DataFrame:
    """Tabulate original recording MBIDs and mapped item IDs."""

    original_ids = list(item_map)

    return pd.DataFrame(
        {
            "original_item_id": original_ids,
            "item_id": [
                item_map[item] for item in original_ids
            ],
        }
    )


def preprocess_pipeline(
    raw_dir: Path = RAW_DIR,
    interim_dir: Path = INTERIM_DATA_ROOT,
    processed_dir: Path = PROCESSED_DATA_ROOT,
    max_users: int = DEFAULT_MAX_USERS,
    max_events_per_user: int = DEFAULT_MAX_EVENTS_PER_USER,
    max_seq_len: int = 500,
    min_item_interactions: int = MIN_ITEM_INTERACTIONS,
    seed: int = RANDOM_SEED,
) -> None:
    """Run the complete MLHD+ preprocessing pipeline."""

    logger.info("Raw data directory: %s", raw_dir)
    logger.info("Interim data directory: %s", interim_dir)
    logger.info("Processed data directory: %s", processed_dir)

    logger.info("Maximum users: %s", max_users or "All")
    logger.info(
        "Maximum events per user: %s",
        max_events_per_user or "All",
    )
    logger.info("Maximum sequence length: %s", max_seq_len)
    logger.info("Minimum item interactions: %s", min_item_interactions)
    logger.info("Random seed: %s", seed)

    if max_seq_len < 3:
        raise ValueError("--max-seq-len must be at least 3.")

    if max_events_per_user < 0:
        raise ValueError(
            "--max-events-per-user must be zero or greater."
        )

    user_files = find_user_files(raw_dir)

    logger.info(
        "Available user histories: %s",
        f"{len(user_files):,}",
    )

    user_files = sample_user_files(
        user_files,
        max_users=max_users,
        seed=seed,
    )

    ratings = load_mlhd(
        user_files,
        max_events_per_user=max_events_per_user,
    )

    ratings = sort_ratings_chronologically(ratings)

    df_split = preprocess_ratings(
        ratings,
        item_column="item_id",
        max_seq_len=max_seq_len,
        min_item_interactions=min_item_interactions,
    )

    item_map = build_item_id_map(df_split)

    item_mapping = build_item_mapping_table(item_map)

    df_split = apply_item_id_map(df_split, item_map)

    write_datasets(
        df_split,
        item_mapping,
        dataset=DATASET,
        mapping_filename="item_id_mapping.csv",
        interim_root=interim_dir,
        processed_root=processed_dir,
        max_seq_len=max_seq_len,
    )

    logger.info("MLHD+ preprocessing completed.")

    logger.info(
        "Users: %s | recordings: %s | mean training sequence length: %.2f",
        f"{len(df_split):,}",
        f"{len(item_map):,}",
        df_split["train_sequence"].apply(len).mean(),
    )


def main() -> None:
    setup_logging()

    args = parse_args()

    preprocess_pipeline(
        raw_dir=args.raw_dir,
        interim_dir=args.interim_dir,
        processed_dir=args.processed_dir,
        max_users=args.max_users,
        max_events_per_user=args.max_events_per_user,
        max_seq_len=args.max_seq_len,
        min_item_interactions=args.min_item_interactions,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
