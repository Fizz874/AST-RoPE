import os
import json
import argparse
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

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
    batch_size=8,
):
    """
    Evaluates pitch-shift robustness across a grid of semitone shifts.
    """
    model.eval()
    results = {}

    print(f"\n{'Shift (semitones)':>17} | {'Accuracy (%)':>14} | {'Bal. Acc (%)':>14} | {'Macro F1 (%)':>14}")
    print("-" * 69)

    for s in shifts:
        all_preds = []
        all_targets = []

        for i in range(0, len(labels), batch_size):
            batch_waveforms = waveforms[i : i + batch_size]
            batch_labels = labels[i : i + batch_size]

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
                return_tensors="pt",
            )
            input_values = inputs["input_values"].to(device)

            with torch.no_grad():
                if device == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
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
        print(f"{label_str:>17} | {acc:>13.2f}% | {bacc:>13.2f}% | {f1:>13.2f}%")

    print("-" * 69)
    return results


def evaluate_natural_ood(model, natural_ood_dict, feature_extractor, device="cuda", batch_size=8):
    """
    Evaluates the model on real NSynth recordings from adjacent octaves:
    - Low OOD: MIDI 36-47 (-1 octave)
    - High OOD: MIDI 60-71 (+1 octave)
    100% natural pitch generalization test with zero DSP artifacts.
    """
    model.eval()
    results = {}
    print(f"\n{'Natural OOD Split':>26} | {'MIDI Range':>13} | {'Accuracy (%)':>14} | {'Bal. Acc (%)':>14} | {'Macro F1 (%)':>14}")
    print("-" * 92)

    splits = [
        ("low_ood", "Natural Low (-1 octave)", "MIDI 36-47"),
        ("high_ood", "Natural High (+1 octave)", "MIDI 60-71"),
    ]

    for split_key, name, midi_str in splits:
        split_data = natural_ood_dict[split_key]
        waveforms = split_data["waveforms"]
        labels = split_data["labels"]

        all_preds, all_targets = [], []
        for i in range(0, len(labels), batch_size):
            batch_waveforms = waveforms[i : i + batch_size]
            batch_labels = labels[i : i + batch_size]

            inputs = feature_extractor(batch_waveforms, sampling_rate=16000, return_tensors="pt")
            input_values = inputs["input_values"].to(device)

            with torch.no_grad():
                if device == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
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
    Plots pitch-shift robustness degradation curves.
    results_dict: dict e.g. {"Model A (Baseline)": {0: ..., 2: ...}, ...}
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.figure(figsize=(9, 5))

    markers = ["o-", "s--", "^:", "d-."]
    for idx, (model_name, res) in enumerate(results_dict.items()):
        shifts = sorted(list(res.keys()))
        accs = [res[s]["accuracy"] for s in shifts]
        m = markers[idx % len(markers)]
        plt.plot(shifts, accs, m, linewidth=2, label=model_name)

    plt.axvline(0, color="gray", linestyle=":", alpha=0.7)
    plt.title("AST Model Robustness to Pitch Shift", fontsize=13)
    plt.xlabel("Pitch Shift (semitones)", fontsize=11)
    plt.ylabel("Accuracy (%)", fontsize=11)
    plt.xticks(shifts)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"Saved plot to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pitch-shift OOD evaluation for AST models")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to saved .pt checkpoint")
    parser.add_argument("--model_type", type=str, default="A", choices=["A", "B", "C", "C2", "D"], help="Model variant")
    parser.add_argument("--rope-base", type=float, default=10000.0, help="RoPE frequency base")
    parser.add_argument("--data_path", type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output_json", type=str, default="results/eval_results.json")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load the exact same held-out test set used during training
    _, _, test_loader, feature_extractor = get_dataloaders(
        data_path=args.data_path,
        augment_train_pitch=False,
    )
    if hasattr(test_loader.dataset, "waveforms"):
        test_waveforms = test_loader.dataset.waveforms
        test_labels = test_loader.dataset.labels
    else:
        raw_test = load_nsynth_data(args.data_path)["test"]
        test_waveforms = raw_test["waveforms"]
        test_labels = raw_test["labels"]

    model_type = args.model_type.upper()
    use_rope = model_type in ("C", "C2", "D")
    log_freq = model_type in ("C2", "D")
    model = build_ast_model(
        num_classes=len(CLASS_NAMES),
        use_rope=use_rope,
        log_freq=log_freq,
        rope_base=args.rope_base,
        device=device,
    )

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)

    res = evaluate_on_pitch_shifts(model, test_waveforms, test_labels, feature_extractor, device=device)

    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in res.items()}, f, indent=2)
    print(f"Saved results to {args.output_json}")
