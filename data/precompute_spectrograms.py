"""
Prekomputacja Mel-spektrogramów (398, 128) w float16 pod szybki trening na RTX 5060 Ti:
1. Zapisuje gotowe spektrogramy shift=0 dla train, valid, test -> data/nsynth_6class_specs.pt (~1.9 GB)
2. (Opcjonalnie, --include-aug) Generuje 13 wariantów PitchShift (-6..+6 st) dla train
   jako plik numpy .npy (otwierany przez mmap_mode='r' bez obciążania RAM) -> data/nsynth_6class_train_aug_fp16.npy
"""

import os
import sys
import time
import argparse
import numpy as np
import torch
from transformers import ASTFeatureExtractor

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from dataset import (
    MODEL_NAME,
    MAX_LENGTH,
    DEFAULT_DATA_PATH,
    DEFAULT_SPECS_PATH,
    DEFAULT_AUG_MMAP_PATH,
    pitch_shift,
)


def extract_specs_fp16(waveforms, feature_extractor, batch_size=64, desc="split"):
    """Przelicza listę surowych waveformów (64000,) na tensor float16 (N, 398, 128)."""
    n = len(waveforms)
    specs = torch.empty((n, MAX_LENGTH, 128), dtype=torch.float16)
    t0 = time.time()
    for i in range(0, n, batch_size):
        batch_wf = waveforms[i : i + batch_size]
        inputs = feature_extractor(batch_wf, sampling_rate=16000, return_tensors="pt")
        specs[i : i + len(batch_wf)] = inputs["input_values"].to(torch.float16)
        if (i // batch_size) % 20 == 0 or i + batch_size >= n:
            done = min(i + batch_size, n)
            print(f"  [{desc}] {done}/{n} ({time.time() - t0:.1f}s)")
    return specs


def precompute_aug_mmap(waveforms, feature_extractor, output_path, shifts=range(-6, 7)):
    """
    Zapisuje 13 wariantów PitchShift (-6..+6 st) dla train jako plik .npy (float16)
    o kształcie (N, len(shifts), 398, 128), strumieniowo bez ładowania całości do RAM.
    """
    shifts = list(shifts)
    n = len(waveforms)
    shape = (n, len(shifts), MAX_LENGTH, 128)
    print(f"\nGenerowanie augmentacji dla Modelu B: kształt {shape}, float16 -> {output_path}")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    mmap_arr = np.lib.format.open_memmap(output_path, mode="w+", dtype=np.float16, shape=shape)

    t0 = time.time()
    for i, wf in enumerate(waveforms):
        wf_t = torch.tensor(wf, dtype=torch.float32).unsqueeze(0)
        shifted_batch = []
        for s in shifts:
            if s == 0:
                shifted_batch.append(wf)
            else:
                with torch.no_grad():
                    wf_s = pitch_shift(wf_t, sample_rate=16000, n_steps=s).squeeze(0).numpy()
                shifted_batch.append(wf_s)

        inputs = feature_extractor(shifted_batch, sampling_rate=16000, return_tensors="pt")
        mmap_arr[i] = inputs["input_values"].numpy().astype(np.float16)

        if (i + 1) % 200 == 0 or (i + 1) == n:
            elapsed = time.time() - t0
            eta = (elapsed / (i + 1)) * (n - i - 1)
            print(f"  [aug] {i + 1}/{n} | czas: {elapsed:.1f}s | ETA: {eta / 60:.1f} min")

    mmap_arr.flush()
    del mmap_arr
    print(f"[OK] Zapisano augmentacje memmap: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Prekomputacja Mel-spektrogramów float16 dla NSynth")
    parser.add_argument("--data-path", type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument("--specs-out", type=str, default=DEFAULT_SPECS_PATH)
    parser.add_argument("--aug-out", type=str, default=DEFAULT_AUG_MMAP_PATH)
    parser.add_argument("--include-aug", action="store_true", help="Wygeneruj też 13 wariantów PitchShift (-6..+6 st) dla Modelu B")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    print(f"Wczytywanie surowych splitów z: {args.data_path}")
    data = torch.load(args.data_path, weights_only=False)
    feature_extractor = ASTFeatureExtractor.from_pretrained(MODEL_NAME, max_length=MAX_LENGTH)

    out_dict = {"class_names": data["class_names"], "midi_range": data.get("midi_range", (48, 59))}
    for split_name in ("train", "valid", "test"):
        print(f"\nPrekomputacja spektrogramów shift=0 dla '{split_name}'...")
        specs = extract_specs_fp16(
            data[split_name]["waveforms"],
            feature_extractor,
            batch_size=args.batch_size,
            desc=split_name,
        )
        out_dict[split_name] = {
            "specs": specs,
            "labels": data[split_name]["labels"],
        }

    os.makedirs(os.path.dirname(args.specs_out), exist_ok=True)
    torch.save(out_dict, args.specs_out)
    size_mb = os.path.getsize(args.specs_out) / (1024 ** 2)
    print(f"\n[OK] Zapisano spektrogramy shift=0: {args.specs_out} ({size_mb:.1f} MB)")

    if args.include_aug:
        precompute_aug_mmap(data["train"]["waveforms"], feature_extractor, args.aug_out)


if __name__ == "__main__":
    main()
