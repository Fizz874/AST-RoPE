"""
Generator for the 6-class balanced NSynth dataset with deterministic instrument-level splitting:
1. Pools metadata from all official jg583/NSynth Parquet splits (train + validation + test) via streaming.
2. Deterministically partitions physical instruments (`instrument`) 70% train / 15% valid / 15% test
   per class using greedy balanced group partitioning (zero instrument leakage across splits).
3. Balances all 6 classes 1:1:1:1:1:1 via per-instrument round-robin sampling for maximum instrument diversity.
4. Outputs:
   - nsynth_6class_splits.pt (train, valid, test in MIDI 48-59)
   - nsynth_6class_natural_ood.pt (low_ood MIDI 36-47, high_ood MIDI 60-71 strictly from test instruments)
"""

import os
import time
import argparse
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from huggingface_hub import list_repo_files

TARGET_FAMILIES = {0: "Bass", 4: "Keyboard", 5: "Mallet", 6: "Organ", 7: "Reed", 8: "String"}
CLASS_NAMES = ["Bass", "Keyboard", "Mallet", "Organ", "Reed", "String"]
CLASS_MAP = {0: 0, 4: 1, 5: 2, 6: 3, 7: 4, 8: 5}

TARGET_SAMPLES = 64000  # 4.0s @ 16kHz


def _fix_length(arr: np.ndarray, target_len: int = TARGET_SAMPLES) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if len(arr) < target_len:
        return np.pad(arr, (0, target_len - len(arr)))
    return arr[:target_len]


def get_parquet_data_files(repo_id: str = "jg583/NSynth") -> dict[str, list[str]]:
    """Lists Parquet shard paths in the HF dataset repo (bypasses legacy NSynth.py loading script)."""
    files = list_repo_files(repo_id, repo_type="dataset")
    data_files = {
        "train": sorted(f"hf://datasets/{repo_id}/{f}" for f in files if f.startswith("data/train/") and f.endswith(".parquet")),
        "validation": sorted(
            f"hf://datasets/{repo_id}/{f}"
            for f in files
            if (f.startswith("data/valid/") or f.startswith("data/validation/")) and f.endswith(".parquet")
        ),
        "test": sorted(f"hf://datasets/{repo_id}/{f}" for f in files if f.startswith("data/test/") and f.endswith(".parquet")),
    }
    for split_name, paths in data_files.items():
        if not paths:
            raise FileNotFoundError(f"No .parquet files found for split '{split_name}' in {repo_id}.")
    return data_files


def collect_metadata(data_files: dict[str, list[str]]) -> pd.DataFrame:
    """Pass 1: collects metadata only (no audio loading) across all 3 splits."""
    records = []
    for split_name in ("train", "validation", "test"):
        print(f"  [Metadata] Scanning '{split_name}' split (streaming parquet)...")
        t0 = time.time()
        scanned = 0
        ds = load_dataset("parquet", data_files=data_files, split=split_name, streaming=True)
        ds = ds.select_columns(["instrument_family", "instrument", "pitch"])
        for idx, row in enumerate(ds):
            scanned += 1
            fam = int(row["instrument_family"])
            pitch = int(row["pitch"])
            if fam in CLASS_MAP and 36 <= pitch <= 71:
                records.append((split_name, idx, CLASS_MAP[fam], int(row["instrument"]), pitch))
            if scanned % 25000 == 0:
                print(f"    [{split_name}] scanned {scanned} rows ({time.time() - t0:.1f}s)...")
        print(f"    [{split_name}] done: {scanned} rows in {time.time() - t0:.1f}s")

    df = pd.DataFrame(records, columns=["hf_split", "row_idx", "label", "instrument", "pitch"])
    print(f"  Collected {len(df)} records in MIDI 36-71 across {len(CLASS_NAMES)} classes.")
    return df


def split_instruments_by_class(df: pd.DataFrame, ratios=(0.70, 0.15, 0.15)):
    """
    Deterministically partitions unique instruments (70/15/15 by sample count)
    per class using greedy balanced group partitioning.
    Each physical instrument is assigned to exactly one split (zero leakage).
    """
    id_df = df[(df["pitch"] >= 48) & (df["pitch"] <= 59)]
    split_names = ("train", "valid", "test")
    split_insts = {s: set() for s in split_names}

    for label_idx, cls_name in enumerate(CLASS_NAMES):
        cls_df = id_df[id_df["label"] == label_idx]
        inst_counts = cls_df.groupby("instrument").size()
        if len(inst_counts) < 3:
            raise ValueError(f"Class '{cls_name}' has too few unique instruments ({len(inst_counts)}) for a 3-way split.")

        # Sort deterministically by descending sample count (tie-break by instrument ID)
        sorted_insts = sorted(inst_counts.items(), key=lambda kv: (-int(kv[1]), int(kv[0])))
        total_samples = int(inst_counts.sum())
        targets = {s: r * total_samples for s, r in zip(split_names, ratios)}
        current = {s: 0 for s in split_names}
        cls_sets = {s: set() for s in split_names}

        for inst_id, count in sorted_insts:
            # Assign to the split furthest behind its target percentage
            best_split = max(split_names, key=lambda s: (targets[s] - current[s]) / targets[s])
            cls_sets[best_split].add(int(inst_id))
            current[best_split] += int(count)

        assert cls_sets["train"].isdisjoint(cls_sets["valid"])
        assert cls_sets["train"].isdisjoint(cls_sets["test"])
        assert cls_sets["valid"].isdisjoint(cls_sets["test"])

        for s in split_names:
            split_insts[s] |= cls_sets[s]

        pct = {s: 100.0 * current[s] / total_samples for s in split_names}
        print(
            f"  [{cls_name:<8}] samples: "
            f"train={current['train']:>4} ({pct['train']:4.1f}%, {len(cls_sets['train']):>3} inst.), "
            f"valid={current['valid']:>4} ({pct['valid']:4.1f}%, {len(cls_sets['valid']):>3} inst.), "
            f"test={current['test']:>4} ({pct['test']:4.1f}%, {len(cls_sets['test']):>3} inst.)"
        )

    return split_insts["train"], split_insts["valid"], split_insts["test"]


def _sample_diverse_by_instrument(cls_sub: pd.DataFrame, target_n: int, seed: int) -> pd.DataFrame:
    """
    Selects target_n samples via round-robin across instruments:
    takes 1 sample per instrument per round so rare instruments are preserved in full
    and excess samples are trimmed only from the most abundant instruments.
    """
    rng = np.random.default_rng(seed)
    inst_queues = []
    for inst_id in sorted(cls_sub["instrument"].unique()):
        rows = cls_sub[cls_sub["instrument"] == inst_id].index.to_numpy().copy()
        rng.shuffle(rows)
        inst_queues.append(rows.tolist())

    rng.shuffle(inst_queues)
    chosen_indices = []
    while len(chosen_indices) < target_n:
        progressed = False
        for q in inst_queues:
            if q:
                chosen_indices.append(q.pop())
                progressed = True
                if len(chosen_indices) == target_n:
                    break
        if not progressed:
            break

    return cls_sub.loc[chosen_indices]


def balance_bucket(df_bucket: pd.DataFrame, bucket_name: str, seed: int = 42, max_per_class: int | None = None) -> pd.DataFrame:
    """Balances all classes in a bucket to the smallest class count with maximum instrument diversity."""
    counts = df_bucket["label"].value_counts().sort_index()
    min_count = int(counts.min())
    if max_per_class is not None:
        min_count = min(min_count, max_per_class)

    print(f"  [{bucket_name:<8}] counts before balance: {dict(counts)} -> balanced at {min_count}/class ({min_count * len(CLASS_NAMES)} total)")
    parts = []
    for label_idx in range(len(CLASS_NAMES)):
        cls_sub = df_bucket[df_bucket["label"] == label_idx]
        parts.append(_sample_diverse_by_instrument(cls_sub, target_n=min_count, seed=seed + label_idx))
    return pd.concat(parts, ignore_index=True)


def fetch_audio_for_selected(selected_df: pd.DataFrame, data_files: dict[str, list[str]]):
    """Pass 2: fetches audio only for selected rows and organizes them into 5 target buckets."""
    buckets = {
        name: {"waveforms": [], "labels": [], "pitches": [], "class_names": CLASS_NAMES}
        for name in ("train", "valid", "test", "low_ood", "high_ood")
    }

    for hf_split in ("train", "validation", "test"):
        sub = selected_df[selected_df["hf_split"] == hf_split]
        if sub.empty:
            continue

        needed = {
            int(row.row_idx): (row.bucket, int(row.label), int(row.pitch))
            for row in sub.itertuples(index=False)
        }
        max_idx = max(needed.keys())
        total_scan = max_idx + 1
        print(f"  [Audio] Fetching {len(needed)} selected samples from '{hf_split}' (scanning up to {total_scan} rows)...")

        t0 = time.time()
        collected = 0
        ds = load_dataset("parquet", data_files=data_files, split=hf_split, streaming=True)
        for idx, row in enumerate(ds):
            if idx in needed:
                bucket_name, label, pitch = needed[idx]
                wf = _fix_length(row["audio"]["array"])
                buckets[bucket_name]["waveforms"].append(wf)
                buckets[bucket_name]["labels"].append(label)
                buckets[bucket_name]["pitches"].append(pitch)
                collected += 1
            if (idx + 1) % 25000 == 0 or idx >= max_idx:
                elapsed = time.time() - t0
                pct = 100.0 * (idx + 1) / total_scan
                eta = (elapsed / (idx + 1)) * max(0, total_scan - (idx + 1))
                print(
                    f"    [{hf_split}] {idx + 1}/{total_scan} ({pct:5.1f}%) | "
                    f"collected {collected}/{len(needed)} | elapsed: {elapsed:.1f}s | ETA: {eta / 60:.1f} min"
                )
            if idx >= max_idx:
                break

    return buckets


def create_balanced_group_datasets(
    output_dir: str | None = None,
    max_train_per_class: int | None = None,
    seed: int = 42,
):
    if output_dir is None:
        output_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(output_dir, exist_ok=True)

    print("Step 1/4: Collecting metadata from official jg583/NSynth .parquet shards...")
    data_files = get_parquet_data_files()
    df = collect_metadata(data_files)

    print("\nStep 2/4: Deterministic 70/15/15 instrument split (greedy per class)...")
    train_insts, valid_insts, test_insts = split_instruments_by_class(df)

    id_df = df[(df["pitch"] >= 48) & (df["pitch"] <= 59)]
    train_df = id_df[id_df["instrument"].isin(train_insts)].assign(bucket="train")
    valid_df = id_df[id_df["instrument"].isin(valid_insts)].assign(bucket="valid")
    test_df = id_df[id_df["instrument"].isin(test_insts)].assign(bucket="test")

    # Natural OOD strictly from test instruments (zero leakage from train/valid)
    low_ood_df = df[(df["pitch"] >= 36) & (df["pitch"] <= 47) & df["instrument"].isin(test_insts)].assign(bucket="low_ood")
    high_ood_df = df[(df["pitch"] >= 60) & (df["pitch"] <= 71) & df["instrument"].isin(test_insts)].assign(bucket="high_ood")

    print("\nStep 3/4: Balancing classes to the smallest class count...")
    selected_df = pd.concat([
        balance_bucket(train_df, "train", seed=seed, max_per_class=max_train_per_class),
        balance_bucket(valid_df, "valid", seed=seed),
        balance_bucket(test_df, "test", seed=seed),
        balance_bucket(low_ood_df, "low_ood", seed=seed),
        balance_bucket(high_ood_df, "high_ood", seed=seed),
    ], ignore_index=True)

    print("\nStep 4/4: Fetching audio for selected samples and saving to .pt...")
    buckets = fetch_audio_for_selected(selected_df, data_files)

    splits_path = os.path.join(output_dir, "nsynth_6class_splits.pt")
    torch.save({
        "train": buckets["train"],
        "valid": buckets["valid"],
        "test": buckets["test"],
        "class_names": CLASS_NAMES,
        "midi_range": (48, 59),
    }, splits_path)

    ood_path = os.path.join(output_dir, "nsynth_6class_natural_ood.pt")
    torch.save({
        "low_ood": {**buckets["low_ood"], "midi_range": (36, 47)},
        "high_ood": {**buckets["high_ood"], "midi_range": (60, 71)},
        "class_names": CLASS_NAMES,
    }, ood_path)

    print(f"\n[OK] Saved:\n  - {splits_path}\n  - {ood_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generator for 6-class NSynth dataset (deterministic instrument split)")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--max-train-per-class", type=int, default=None, help="Optional upper cap on training samples per class")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    create_balanced_group_datasets(
        output_dir=args.output_dir,
        max_train_per_class=args.max_train_per_class,
        seed=args.seed,
    )
