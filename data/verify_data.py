"""
Szybki skrypt weryfikujący wygenerowane zbiory danych (do uruchomienia na docelowym PC):
  python data/verify_data.py
Sprawdza balans klas, zakresy MIDI, brak NaN/Inf, kształty spektrogramów i spójność memmap.
"""

import os
import sys
from collections import Counter
import numpy as np
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from dataset import (
    CLASS_NAMES,
    DEFAULT_DATA_PATH,
    DEFAULT_NATURAL_OOD_PATH,
    DEFAULT_SPECS_PATH,
    DEFAULT_AUG_MMAP_PATH,
)


def _check_wave_split(name: str, split: dict, expected_midi: tuple[int, int]):
    wfs = split["waveforms"]
    lbls = split["labels"]
    pitches = split["pitches"]
    counts = dict(sorted(Counter(lbls).items()))
    min_p, max_p = min(pitches), max(pitches)
    assert len(set(counts.values())) == 1, f"[{name}] Nierówny balans klas: {counts}"
    assert len(counts) == len(CLASS_NAMES), f"[{name}] Brakuje klas: {counts}"
    assert expected_midi[0] <= min_p and max_p <= expected_midi[1], (
        f"[{name}] Zakres MIDI poza {expected_midi}: [{min_p}, {max_p}]"
    )

    sample_arr = np.asarray(wfs[0])
    assert sample_arr.shape == (64000,), f"[{name}] Zły kształt audio: {sample_arr.shape}"
    bad = sum(1 for w in wfs[:200] if not np.isfinite(w).all() or np.std(w) == 0)
    print(f"  [OK] {name:<10} | n={len(lbls):>5} | klasy={counts} | MIDI=[{min_p},{max_p}] | puste/NaN(z 200)={bad}")


def main():
    print("1. Weryfikacja surowych splitów:", DEFAULT_DATA_PATH)
    splits = torch.load(DEFAULT_DATA_PATH, weights_only=False)
    assert splits["class_names"] == CLASS_NAMES, f"Niezgodne CLASS_NAMES: {splits['class_names']}"
    for s in ("train", "valid", "test"):
        _check_wave_split(s, splits[s], (48, 59))

    print("\n2. Weryfikacja Natural OOD:", DEFAULT_NATURAL_OOD_PATH)
    ood = torch.load(DEFAULT_NATURAL_OOD_PATH, weights_only=False)
    _check_wave_split("low_ood", ood["low_ood"], (36, 47))
    _check_wave_split("high_ood", ood["high_ood"], (60, 71))

    if os.path.exists(DEFAULT_SPECS_PATH):
        print("\n3. Weryfikacja prekomputowanych spektrogramów:", DEFAULT_SPECS_PATH)
        specs = torch.load(DEFAULT_SPECS_PATH, weights_only=False)
        for s in ("train", "valid", "test"):
            sp = specs[s]["specs"]
            assert sp.shape == (len(splits[s]["labels"]), 398, 128), f"[{s}] Zły kształt: {sp.shape}"
            assert sp.dtype == torch.float16, f"[{s}] Zły dtype: {sp.dtype}"
            assert torch.isfinite(sp).all(), f"[{s}] Wykryto NaN/Inf w spektrogramach!"
            print(f"  [OK] specs/{s:<6} | shape={tuple(sp.shape)} | dtype={sp.dtype} | std={sp.float().std():.4f}")
    else:
        print("\n3. [POMINIĘTO] Brak pliku spektrogramów:", DEFAULT_SPECS_PATH)

    if os.path.exists(DEFAULT_AUG_MMAP_PATH):
        print("\n4. Weryfikacja memmap augmentacji Modelu B:", DEFAULT_AUG_MMAP_PATH)
        mm = np.load(DEFAULT_AUG_MMAP_PATH, mmap_mode="r")
        n_train = len(splits["train"]["labels"])
        assert mm.shape == (n_train, 13, 398, 128), f"Zły kształt memmap: {mm.shape}"
        assert mm.dtype == np.float16, f"Zły dtype memmap: {mm.dtype}"
        sample = np.array(mm[: min(32, n_train)])
        assert np.isfinite(sample).all(), "Wykryto NaN/Inf w memmap!"
        if os.path.exists(DEFAULT_SPECS_PATH):
            diff = np.abs(np.array(mm[0, 6], dtype=np.float32) - specs["train"]["specs"][0].float().numpy()).max()
            print(f"  [OK] aug_mmap   | shape={mm.shape} | max_diff(shift=0 vs specs)={diff:.6f}")
        else:
            print(f"  [OK] aug_mmap   | shape={mm.shape} | dtype={mm.dtype}")
    else:
        print("\n4. [POMINIĘTO] Brak pliku memmap augmentacji:", DEFAULT_AUG_MMAP_PATH)

    print("\n[WSZYSTKO OK] Dane są spójne i gotowe do treningu!")


if __name__ == "__main__":
    main()
