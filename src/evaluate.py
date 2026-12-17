import os
import json
import argparse
import torch
import torchaudio
import torchaudio.transforms as T
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from transformers import ASTFeatureExtractor

from dataset import get_dataloaders, CLASS_NAMES, DEFAULT_DATA_PATH, load_nsynth_data, pitch_shift
from model import build_ast_model

MODEL_NAME = "MIT/ast-finetuned-audioset-10-10-0.4593"

def evaluate_on_pitch_shifts(
    model, 
    waveforms, 
    labels, 
    feature_extractor, 
    shifts=(-12, -8, -7, -6, -4, -2, 0, 2, 4, 6, 7, 8, 12),
    device="cuda",
    batch_size=8
):
    """
    Ewaluuje odporność modelu na przesunięcia wysokości dźwięku na siatce półtonów.
    """
    model.eval()
    results = {}

    print(f"\n{'Shift (półtony)':>15} | {'Accuracy (%)':>14} | {'Bal. Acc (%)':>14} | {'Macro F1 (%)':>14}")
    print("-" * 67)

    for s in shifts:
        all_preds = []
        all_targets = []

        # Przetwarzanie w batchach
        for i in range(0, len(labels), batch_size):
            batch_waveforms = waveforms[i:i + batch_size]
            batch_labels = labels[i:i + batch_size]

            processed_waveforms = []
            for wf in batch_waveforms:
                if s != 0:
                    with torch.no_grad():
                        wf_t = torch.tensor(wf, dtype=torch.float32).unsqueeze(0)
                        wf_shifted = pitch_shift(wf_t, sample_rate=16000, n_steps=s).squeeze(0).detach().cpu().numpy()
                else:
                    wf_shifted = wf
                processed_waveforms.append(wf_shifted)

            inputs = feature_extractor(
                processed_waveforms, 
                sampling_rate=16000, 
                return_tensors="pt"
            )
            input_values = inputs["input_values"].to(device)

            with torch.no_grad():
                if device == "cuda":
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                        logits = model(input_values).logits
                else:
                    logits = model(input_values).logits

                preds = logits.argmax(dim=-1).detach().cpu().numpy()
                all_preds.extend(preds)
                all_targets.extend(batch_labels)

        acc = accuracy_score(all_targets, all_preds) * 100.0
        bacc = balanced_accuracy_score(all_targets, all_preds) * 100.0
        f1 = f1_score(all_targets, all_preds, average="macro") * 100.0
        results[s] = {"accuracy": acc, "balanced_accuracy": bacc, "macro_f1": f1}

        sign = "+" if s > 0 else ""
        label_str = f"{sign}{s} st"
        print(f"{label_str:>15} | {acc:>13.2f}% | {bacc:>13.2f}% | {f1:>13.2f}%")

    print("-" * 67)
    return results


def evaluate_natural_ood(model, natural_ood_dict, feature_extractor, device="cuda", batch_size=8):
    """
    Ewaluuje model na prawdziwych nagraniach z NSynth:
    - Low OOD: MIDI 36-47 (1 oktawa niżej)
    - High OOD: MIDI 60-71 (1 oktawa wyżej)
    Test w 100% naturalny, bez żadnych algorytmów DSP ani cięcia pasma.
    """
    model.eval()
    results = {}
    print(f"\n{'Zbiór Natural OOD':>26} | {'Zakres MIDI':>13} | {'Accuracy (%)':>14} | {'Bal. Acc (%)':>14} | {'Macro F1 (%)':>14}")
    print("-" * 92)

    splits = [
        ("low_ood", "Natural Low (-1 oktawa)", "MIDI 36-47"),
        ("high_ood", "Natural High (+1 oktawa)", "MIDI 60-71")
    ]

    for split_key, name, midi_str in splits:
        split_data = natural_ood_dict[split_key]
        waveforms = split_data["waveforms"]
        labels = split_data["labels"]

        all_preds, all_targets = [], []
        for i in range(0, len(labels), batch_size):
            batch_waveforms = waveforms[i:i + batch_size]
            batch_labels = labels[i:i + batch_size]

            inputs = feature_extractor(batch_waveforms, sampling_rate=16000, return_tensors="pt")
            input_values = inputs["input_values"].to(device)

            with torch.no_grad():
                if device == "cuda":
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                        logits = model(input_values).logits
                else:
                    logits = model(input_values).logits

                preds = logits.argmax(dim=-1).detach().cpu().numpy()
                all_preds.extend(preds)
                all_targets.extend(batch_labels)

        acc = accuracy_score(all_targets, all_preds) * 100.0
        bacc = balanced_accuracy_score(all_targets, all_preds) * 100.0
        f1 = f1_score(all_targets, all_preds, average="macro") * 100.0
        results[split_key] = {"accuracy": acc, "balanced_accuracy": bacc, "macro_f1": f1}
        print(f"{name:>26} | {midi_str:>13} | {acc:>13.2f}% | {bacc:>13.2f}% | {f1:>13.2f}%")

    print("-" * 92)
    return results


def plot_comparison(results_dict, output_path="results/pitch_shift_robustness.png"):
    """
    Rysuje wykres krzywych degradacji odporności na pitch shift.
    results_dict: dict np. {"Model A (Baseline)": {0: ..., 2: ...}, ...}
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.figure(figsize=(9, 5))

    markers = ['o-', 's--', '^:']
    for idx, (model_name, res) in enumerate(results_dict.items()):
        shifts = sorted(list(res.keys()))
        accs = [res[s]["accuracy"] for s in shifts]
        m = markers[idx % len(markers)]
        plt.plot(shifts, accs, m, linewidth=2, label=model_name)

    plt.axvline(0, color='gray', linestyle=':', alpha=0.7)
    plt.title("Odporność modeli AST na transpozycję wysokości dźwięku (Pitch Shift)", fontsize=13)
    plt.xlabel("Przesunięcie wysokości dźwięku (półtony)", fontsize=11)
    plt.ylabel("Accuracy (%)", fontsize=11)
    plt.xticks(shifts)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"Zapisano wykres do: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ewaluacja OOD odporności na pitch-shift")
    parser.add_argument("--checkpoint", type=str, required=True, help="Ścieżka do zapisanego checkpointu .pt")
    parser.add_argument("--model_type", type=str, default="A", choices=["A", "B", "C", "C2"], help="Wariant modelu")
    parser.add_argument("--data_path", type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output_json", type=str, default="results/eval_results.json")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Pobieramy dokładnie ten sam wyizolowany zbiór testowy, co w treningu
    _, _, test_loader, feature_extractor = get_dataloaders(
        data_path=args.data_path,
        augment_train_pitch=False
    )
    if hasattr(test_loader.dataset, "waveforms"):
        test_waveforms = test_loader.dataset.waveforms
        test_labels = test_loader.dataset.labels
    else:
        raw_test = load_nsynth_data(args.data_path)["test"]
        test_waveforms = raw_test["waveforms"]
        test_labels = raw_test["labels"]

    model_type = args.model_type.upper()
    use_rope = model_type in ("C", "C2")
    log_freq = (model_type == "C2")
    model = build_ast_model(num_classes=len(CLASS_NAMES), use_rope=use_rope, log_freq=log_freq, device=device)
    
    # Ładowanie wag
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)

    res = evaluate_on_pitch_shifts(model, test_waveforms, test_labels, feature_extractor, device=device)

    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in res.items()}, f, indent=2)
    print(f"Wyniki zapisano do {args.output_json}")
