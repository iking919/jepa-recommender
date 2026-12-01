
"""Preprocess the KuaiRec big matrix for sequential recommendation.

Usage (from the repository root):
    python -m scripts.preprocess_kuairec
    python -m scripts.preprocess_kuairec --max-seq-len 200
    python -m scripts.preprocess_kuairec --all-seq-lens

The item-ID mapping is always built from the 800-length split and reused
for every requested sequence length.

Outputs:
    data/interim/kuairec/seq<N>/
    data/processed/kuairec/seq<N>/bert4rec/
    data/processed/kuairec/seq<N>/jepa/
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.data.preprocessing import (
    MAX_SEQ_LEN,
    MIN_ITEM_INTERACTIONS,
    apply_item_id_map,
    build_item_id_map,
    preprocess_ratings,
    write_datasets,
)
from src.data.tokens import FIRST_ITEM_ID
from src.utils.paths import (
    INTERIM_DATA_ROOT,
    PROCESSED_DATA_ROOT,
    RAW_DATA_ROOT,
)

DATASET = "kuairec"
RAW_DIR = RAW_DATA_ROOT / DATASET
RAW_FILE = RAW_DIR / "big_matrix.csv"

SUPPORTED_SEQ_LENS = (100, 200, 400, 800)
MAPPING_SEQ_LEN = 800
MAPPING_FILENAME = "video_id_mapping.csv"

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess the KuaiRec big matrix."
    )

    parser.add_argument(
        "--raw-file",
        type=Path,
        default=RAW_FILE,
        help="Path to KuaiRec big_matrix.csv.",
    )

    parser.add_argument(
        "--max-seq-len",
        type=int,
        choices=SUPPORTED_SEQ_LENS,
        default=MAX_SEQ_LEN,
        help="Sequence length to preprocess. Defaults to the shared "
             "preprocessing default.",
    )

    parser.add_argument(
        "--all-seq-lens",
        action="store_true",
        help="Preprocess all supported sequence lengths using one shared "
             "800-length item mapping.",
    )

    parser.add_argument(
        "--min-item-interactions",
        type=int,
        default=MIN_ITEM_INTERACTIONS,
        help="Minimum number of interactions required for an item.",
    )

    parser.add_argument(
        "--interim-root",
        type=Path,
        default=INTERIM_DATA_ROOT,
        help="Root directory for intermediate files.",
    )

    parser.add_argument(
        "--processed-root",
        type=Path,
        default=PROCESSED_DATA_ROOT,
        help="Root directory for model-specific processed files.",
    )

    return parser.parse_args()


def load_kuairec(path: Path) -> pd.DataFrame:
    """Load and chronologically sort KuaiRec big-matrix interactions.

    Repeated user-video interactions are intentionally preserved.
    """

    if not path.is_file():
        raise FileNotFoundError(
            f"KuaiRec interaction file not found: {path}\n"
            "Run the downloader first:\n"
            "  python -m scripts.download_kuairec"
        )

    logger.info("Loading KuaiRec interactions from %s", path)

    ratings = pd.read_csv(
        path,
        usecols=["user_id", "video_id", "timestamp"],
        dtype={
            "user_id": "int64",
            "video_id": "int64",
        },
    )

    if ratings.empty:
        raise RuntimeError("KuaiRec big_matrix.csv contains no interactions.")

    if ratings.isna().any().any():
        raise ValueError(
            "KuaiRec interaction data contains missing values in the "
            "required columns."
        )

    ratings["timestamp"] = pd.to_numeric(
        ratings["timestamp"],
        errors="raise",
    )

    if ratings["timestamp"].isna().any():
        raise ValueError("KuaiRec contains missing timestamps.")

    # Stable sorting preserves original file order when timestamps tie.
    ratings = ratings.sort_values(
        ["user_id", "timestamp"],
        kind="mergesort",
    ).reset_index(drop=True)

    logger.info("=" * 65)
    logger.info("RAW KUAIREC DATASET STATISTICS")
    logger.info("=" * 65)

    n_interactions = len(ratings)
    n_users = ratings["user_id"].nunique()
    n_items = ratings["video_id"].nunique()

    # Matrix density must count unique user-video pairs, not repeated plays.
    n_unique_pairs = ratings[
        ["user_id", "video_id"]
    ].drop_duplicates().shape[0]

    n_repeated_events = n_interactions - n_unique_pairs
    density = n_unique_pairs / (n_users * n_items)

    logger.info("Interactions:       %s", f"{n_interactions:,}")
    logger.info("Users:              %s", f"{n_users:,}")
    logger.info("Videos:             %s", f"{n_items:,}")
    logger.info("Unique user-video pairs: %s", f"{n_unique_pairs:,}")
    logger.info("Repeated events:    %s", f"{n_repeated_events:,}")
    logger.info("Matrix density:     %.4f%%", density * 100)

    logger.info("=" * 65)

    return ratings


def build_shared_item_mapping(
    ratings: pd.DataFrame,
    min_item_interactions: int,
) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Build the canonical 800-length split and its item-ID mapping."""

    logger.info(
        "Building canonical item mapping from sequence length %d.",
        MAPPING_SEQ_LEN,
    )

    canonical_split = preprocess_ratings(
        ratings,
        item_column="video_id",
        max_seq_len=MAPPING_SEQ_LEN,
        min_item_interactions=min_item_interactions,
    )

    item_map = build_item_id_map(canonical_split)

    if not item_map:
        raise RuntimeError("The canonical item-ID mapping is empty.")

    mapping = pd.DataFrame(
        sorted(
            item_map.items(),
            key=lambda pair: pair[1],
        ),
        columns=["original_video_id", "mapped_video_id"],
    )

    expected_ids = list(
        range(FIRST_ITEM_ID, FIRST_ITEM_ID + len(item_map))
    )

    actual_ids = mapping["mapped_video_id"].tolist()

    if actual_ids != expected_ids:
        raise RuntimeError(
            "The generated item IDs are not contiguous starting at "
            f"FIRST_ITEM_ID={FIRST_ITEM_ID}."
        )

    if mapping["original_video_id"].duplicated().any():
        raise RuntimeError("The item mapping contains duplicate original IDs.")

    if mapping["mapped_video_id"].duplicated().any():
        raise RuntimeError("The item mapping contains duplicate mapped IDs.")

    logger.info("Canonical mapping created.")
    logger.info("Mapped videos: %s", f"{len(item_map):,}")
    logger.info("First model item ID: %d", FIRST_ITEM_ID)
    logger.info(
        "Vocabulary size: %s",
        f"{len(item_map) + FIRST_ITEM_ID:,}",
    )

    return canonical_split, item_map, mapping


def validate_split_mapping(
    df_split: pd.DataFrame,
    item_map: dict,
    max_seq_len: int,
) -> None:
    """Ensure every item in a split exists in the shared mapping."""

    used_items = set(
        item
        for sequence in df_split["train_sequence"]
        for item in sequence
    )

    used_items.update(df_split["validation_item"])
    used_items.update(df_split["test_item"])

    missing_items = used_items.difference(item_map)

    if missing_items:
        examples = sorted(missing_items)[:10]

        raise RuntimeError(
            f"Sequence length {max_seq_len} contains items missing from "
            f"the canonical 800-length mapping. Examples: {examples}"
        )

    logger.info(
        "Mapping validation passed for sequence length %d.",
        max_seq_len,
    )


def preprocess_one_length(
    ratings: pd.DataFrame,
    max_seq_len: int,
    canonical_split: pd.DataFrame,
    item_map: dict,
    mapping: pd.DataFrame,
    min_item_interactions: int,
    interim_root: Path,
    processed_root: Path,
) -> None:
    """Generate BERT4Rec and JEPA files for one sequence length."""

    logger.info("")
    logger.info("=" * 65)
    logger.info("PREPROCESSING KUAIREC: SEQUENCE LENGTH %d", max_seq_len)
    logger.info("=" * 65)

    if max_seq_len == MAPPING_SEQ_LEN:
        # Reuse the canonical split rather than preprocessing it again.
        df_split = canonical_split.copy()
    else:
        df_split = preprocess_ratings(
            ratings,
            item_column="video_id",
            max_seq_len=max_seq_len,
            min_item_interactions=min_item_interactions,
        )

    validate_split_mapping(
        df_split,
        item_map,
        max_seq_len,
    )

    mapped_split = apply_item_id_map(
        df_split,
        item_map,
    )

    if mapped_split[
        ["validation_item", "test_item"]
    ].isna().any().any():
        raise RuntimeError(
            f"Missing mapped target IDs at sequence length {max_seq_len}."
        )

    write_datasets(
        mapped_split,
        mapping,
        dataset=DATASET,
        mapping_filename=MAPPING_FILENAME,
        interim_root=interim_root,
        processed_root=processed_root,
        max_seq_len=max_seq_len,
    )

    logger.info("Sequence length %d completed.", max_seq_len)


def main() -> int:
    args = parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    sequence_lengths = (
        SUPPORTED_SEQ_LENS
        if args.all_seq_lens
        else (args.max_seq_len,)
    )

    logger.info("=" * 65)
    logger.info("KUAIREC PREPROCESSING")
    logger.info("=" * 65)
    logger.info("Raw file: %s", args.raw_file)
    logger.info("Sequence lengths: %s", sequence_lengths)
    logger.info("Minimum item interactions: %d", args.min_item_interactions)

    try:
        ratings = load_kuairec(args.raw_file)

        canonical_split, item_map, mapping = build_shared_item_mapping(
            ratings,
            min_item_interactions=args.min_item_interactions,
        )

        for max_seq_len in sequence_lengths:
            preprocess_one_length(
                ratings=ratings,
                max_seq_len=max_seq_len,
                canonical_split=canonical_split,
                item_map=item_map,
                mapping=mapping,
                min_item_interactions=args.min_item_interactions,
                interim_root=args.interim_root,
                processed_root=args.processed_root,
            )

    except Exception:
        logger.exception("KuaiRec preprocessing failed.")
        return 1

    logger.info("")
    logger.info("=" * 65)
    logger.info("KUAIREC PREPROCESSING COMPLETE")
    logger.info("=" * 65)

    for max_seq_len in sequence_lengths:
        logger.info(
            "Sequence %d: %s",
            max_seq_len,
            args.processed_root / DATASET / f"seq{max_seq_len}",
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
