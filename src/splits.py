"""Shared video-grouped train, validation, and test splits."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "StereoQueerEval_IT_training.tsv"
SPLIT_DIR = PROJECT_ROOT / "data" / "splits"
ID_COLUMN = "StereoQueerEval_id"
GROUP_COLUMN = "yt_title"
TARGET_COLUMN = "hate_speech"
SPLIT_FILES = {
    "train": "train_ids.txt",
    "validation": "validation_ids.txt",
    "test": "test_ids.txt",
}


def video_group_keys(titles):
    """Normalize titles consistently for grouped splitting and CV."""
    return np.asarray(
        [
            " ".join(("" if pd.isna(title) else str(title)).casefold().split())
            for title in titles
        ],
        dtype=object,
    )


def _read_saved_ids(split_dir):
    paths = {name: split_dir / filename for name, filename in SPLIT_FILES.items()}
    present = {name: path.is_file() for name, path in paths.items()}
    if not any(present.values()):
        return None
    if not all(present.values()):
        raise FileExistsError("Found an incomplete saved split; refusing to overwrite it.")
    return {
        name: path.read_text(encoding="utf-8").splitlines()
        for name, path in paths.items()
    }


def _assert_disjoint_groups(splits):
    group_sets = {
        name: set(video_group_keys(frame[GROUP_COLUMN].to_numpy()))
        for name, frame in splits.items()
    }
    names = tuple(group_sets)
    for left_index, left_name in enumerate(names):
        for right_name in names[left_index + 1 :]:
            if group_sets[left_name] & group_sets[right_name]:
                raise AssertionError(
                    f"Video-title groups overlap between {left_name} and {right_name}."
                )


def _stratified_group_indices(labels, groups, n_splits, seed):
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )
    return next(splitter.split(np.zeros(len(labels)), labels, groups))


def _make_splits(data, seed):
    labels = data[TARGET_COLUMN].astype(str).to_numpy()
    groups = video_group_keys(data[GROUP_COLUMN].to_numpy())
    all_classes = set(np.unique(labels))

    train_validation_indices, test_indices = _stratified_group_indices(
        labels,
        groups,
        n_splits=7,
        seed=seed,
    )
    train_indices, validation_indices = _stratified_group_indices(
        labels[train_validation_indices],
        groups[train_validation_indices],
        n_splits=6,
        seed=seed,
    )
    train_indices = train_validation_indices[train_indices]
    validation_indices = train_validation_indices[validation_indices]

    result = {
        "train": data.iloc[train_indices].copy(),
        "validation": data.iloc[validation_indices].copy(),
        "test": data.iloc[test_indices].copy(),
    }
    for name, frame in result.items():
        if set(frame[TARGET_COLUMN].astype(str).unique()) != all_classes:
            raise ValueError(f"The {name} split does not contain every target class.")
    _assert_disjoint_groups(result)
    return result


def _load_saved_splits(data, saved_ids):
    identifiers = data[ID_COLUMN].astype(str)
    if identifiers.duplicated().any():
        raise ValueError(f"{ID_COLUMN} must be unique to load saved splits.")
    id_to_index = {identifier: index for index, identifier in enumerate(identifiers)}
    split_id_sets = {name: set(values) for name, values in saved_ids.items()}
    if any(
        len(saved_ids[name]) != len(split_id_sets[name])
        for name in saved_ids
    ):
        raise ValueError("A saved split ID list contains duplicate IDs.")
    if sum(map(len, split_id_sets.values())) != len(set.union(*split_id_sets.values())):
        raise ValueError("Saved split ID lists overlap.")
    if set.union(*split_id_sets.values()) != set(identifiers):
        raise ValueError("Saved split IDs do not cover the current labeled dataset.")

    splits = {
        name: data.iloc[[id_to_index[identifier] for identifier in values]].copy()
        for name, values in saved_ids.items()
    }
    _assert_disjoint_groups(splits)
    return splits


def _save_split_ids(splits, split_dir):
    split_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: split_dir / filename for name, filename in SPLIT_FILES.items()}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("Split ID files already exist; refusing to overwrite them.")
    for name, frame in splits.items():
        ids = frame[ID_COLUMN].astype(str).tolist()
        if any("\n" in identifier or "\r" in identifier for identifier in ids):
            raise ValueError(f"{ID_COLUMN} values cannot contain line breaks.")
        paths[name].write_text("\n".join(ids) + "\n", encoding="utf-8")


def _print_split_counts(splits):
    for name, frame in splits.items():
        counts = frame[TARGET_COLUMN].astype(str).value_counts().sort_index().to_dict()
        print(f"{name}: size={len(frame)}; label_counts={counts}")


def create_video_grouped_splits(
    data_path=DATA_PATH,
    split_dir=SPLIT_DIR,
    seed=42,
):
    """Read the Italian TSV and return shared, title-disjoint data splits."""
    data_path = Path(data_path)
    split_dir = Path(split_dir)
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    data = pd.read_csv(data_path, sep="\t", dtype={ID_COLUMN: "string"})
    required = {ID_COLUMN, GROUP_COLUMN, TARGET_COLUMN}
    missing = required.difference(data.columns)
    if missing:
        raise KeyError(f"Dataset is missing required columns: {sorted(missing)}")
    data = data.dropna(subset=[ID_COLUMN, TARGET_COLUMN]).copy()
    data[ID_COLUMN] = data[ID_COLUMN].astype(str)
    if data[ID_COLUMN].duplicated().any():
        raise ValueError(f"{ID_COLUMN} must be unique.")

    saved_ids = _read_saved_ids(split_dir)
    if saved_ids is None:
        splits = _make_splits(data, seed)
        _save_split_ids(splits, split_dir)
    else:
        splits = _load_saved_splits(data, saved_ids)

    _print_split_counts(splits)
    return splits
