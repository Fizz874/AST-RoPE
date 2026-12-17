"""
Uniwersalny punkt wejścia do eksperymentów z Audio Spectrogram Transformer (AST) na zbiorze NSynth.

Przykłady użycia:
  1. Przygotowanie danych (pobranie podzbiorów MIDI 48-59 oraz Natural OOD):
     python main.py --prepare-data

  2. Trening + pełna ewaluacja (Syntetyczny PitchShift OOD oraz Natural OOD):
     python main.py --model A --epochs 5

  3. Sama ewaluacja zapisanego checkpointu:
     python main.py --model A --checkpoint checkpoints/ast_model_a_best.pt --eval-only
"""

import os
import sys
import json
import argparse
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from dataset import (
    CLASS_NAMES,
    DEFAULT_DATA_PATH,
    DEFAULT_NATURAL_OOD_PATH,
    get_dataloaders,
    load_nsynth_data,
    load_natural_ood_data,
)
from model import build_ast_model
from train import run_training
from evaluate import evaluate_on_pitch_shifts, evaluate_natural_ood, plot_comparison


def ensure_data_exists(prepare_flag: bool):
    if prepare_flag or not os.path.exists(DEFAULT_DATA_PATH) or not os.path.exists(DEFAULT_NATURAL_OOD_PATH):
        print("Generowanie 6-klasowych podzbiorów NSynth (GroupShuffleSplit po instrumencie)...")
        sys.path.insert(0, os.path.join(BASE_DIR, "data"))
        from create_subset import create_balanced_group_datasets
        create_balanced_group_datasets(output_dir=os.path.join(BASE_DIR, "data"))


def main():
    parser = argparse.ArgumentParser(description="Trening i ewaluacja modeli AST na zbiorze NSynth")
    parser.add_argument("--prepare-data", action="store_true", help="Pobierz i wygeneruj podzbiory NSynth (.pt)")
    parser.add_argument("--model", type=str, default="A", choices=["A", "B", "C", "C2"], help="Wariant modelu: A (baseline), B (augmentacja), C (2D RoPE), C2 (Log-Freq 2D RoPE)")
    parser.add_argument("--epochs", type=int, default=5, help="Liczba epok treningu")
    parser.add_argument("--batch-size", type=int, default=32, help="Wielkość batcha")
    parser.add_argument("--lr", type=float, default=5e-5, help="Współczynnik uczenia (learning rate)")
    parser.add_argument("--checkpoint", type=str, default=None, help="Ścieżka do zapisanych wag .pt (do ewaluacji)")
    parser.add_argument("--eval-only", action="store_true", help="Pomiń trening i uruchom tylko ewaluację z --checkpoint")
    parser.add_argument("--save-dir", type=str, default=os.path.join(BASE_DIR, "checkpoints"), help="Katalog zapisu wag")
    parser.add_argument("--results-dir", type=str, default=os.path.join(BASE_DIR, "results"), help="Katalog zapisu wyników i wykresów")
    args = parser.parse_args()

    ensure_data_exists(args.prepare_data)
    if args.prepare_data and not args.eval_only and args.epochs == 0:
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_type = args.model.upper()
    use_rope = model_type in ("C", "C2")
    log_freq = (model_type == "C2")

    # 1. Trening lub załadowanie wag
    if args.eval_only:
        if not args.checkpoint or not os.path.exists(args.checkpoint):
            raise FileNotFoundError("W trybie --eval-only podaj istniejącą ścieżkę --checkpoint.")
        model = build_ast_model(num_classes=len(CLASS_NAMES), use_rope=use_rope, log_freq=log_freq, device=device)
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict)
        print(f"Załadowano wagi modelu {model_type} z: {args.checkpoint}")
    else:
        model, best_path = run_training(
            model_type=model_type,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            data_path=DEFAULT_DATA_PATH,
            save_dir=args.save_dir,
        )
        # Ładujemy najlepsze wagi z walidacji do ewaluacji OOD
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])

    # 2. Ewaluacja na wyizolowanym zbiorze testowym (Syntetyczny PitchShift OOD)
    _, _, test_loader, feature_extractor = get_dataloaders(
        data_path=DEFAULT_DATA_PATH,
        batch_size=args.batch_size,
        augment_train_pitch=False,
    )
    if hasattr(test_loader.dataset, "waveforms"):
        test_waveforms = test_loader.dataset.waveforms
        test_labels = test_loader.dataset.labels
    else:
        raw_test = load_nsynth_data(DEFAULT_DATA_PATH)["test"]
        test_waveforms = raw_test["waveforms"]
        test_labels = raw_test["labels"]

    shifts = (-12, -8, -7, -6, -4, -2, 0, 2, 4, 6, 7, 8, 12)
    synth_results = evaluate_on_pitch_shifts(
        model,
        test_waveforms,
        test_labels,
        feature_extractor,
        shifts=shifts,
        device=device,
        batch_size=args.batch_size,
    )

    # 3. Ewaluacja na prawdziwych nagraniach z innych oktaw (Natural OOD)
    natural_ood = load_natural_ood_data(DEFAULT_NATURAL_OOD_PATH)
    natural_results = evaluate_natural_ood(
        model,
        natural_ood,
        feature_extractor,
        device=device,
        batch_size=args.batch_size,
    )

    # 4. Zapis wyników i wykresu
    os.makedirs(args.results_dir, exist_ok=True)
    plot_path = os.path.join(args.results_dir, f"model_{model_type.lower()}_robustness.png")
    json_path = os.path.join(args.results_dir, f"model_{model_type.lower()}_results.json")

    plot_comparison({f"Model {model_type}": synth_results}, output_path=plot_path)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model": model_type,
                "synthetic_pitch_shift": {str(k): v for k, v in synth_results.items()},
                "natural_ood": natural_results,
            },
            f,
            indent=2,
        )
    print(f"Zapisano wyniki JSON do: {json_path}")


if __name__ == "__main__":
    main()
