import os
import time
import argparse
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

from dataset import get_dataloaders, CLASS_NAMES
from model import build_ast_model


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    all_preds, all_targets = [], []

    for batch_x, batch_y in loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        optimizer.zero_grad()

        if device == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outputs = model(batch_x)
                loss = criterion(outputs.logits, batch_y)
        else:
            outputs = model(batch_x)
            loss = criterion(outputs.logits, batch_y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(batch_y)
        preds = outputs.logits.argmax(dim=-1).detach().cpu().numpy()
        all_preds.extend(preds)
        all_targets.extend(batch_y.detach().cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_targets, all_preds) * 100.0
    macro_f1 = f1_score(all_targets, all_preds, average="macro") * 100.0
    return avg_loss, acc, macro_f1


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []

    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            if device == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    outputs = model(batch_x)
                    loss = criterion(outputs.logits, batch_y)
            else:
                outputs = model(batch_x)
                loss = criterion(outputs.logits, batch_y)

            total_loss += loss.item() * len(batch_y)
            preds = outputs.logits.argmax(dim=-1).detach().cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(batch_y.detach().cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_targets, all_preds) * 100.0
    macro_f1 = f1_score(all_targets, all_preds, average="macro") * 100.0
    return avg_loss, acc, macro_f1


def run_training(
    model_type="A",
    epochs=5,
    batch_size=32,
    lr=5e-5,
    rope_base=10000.0,
    cosine_lr=False,
    tag=None,
    data_path=None,
    save_dir="checkpoints",
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("\n" + "=" * 70)
    print(f" AST Training | Variant: Model {model_type.upper()} | Device: {device.upper()}")
    print("=" * 70)

    use_rope = model_type.upper() in ("C", "C2", "D")
    log_freq = model_type.upper() in ("C2", "D")
    augment_pitch = model_type.upper() in ("B", "D")

    print(
        f"  Config: RoPE={use_rope} (log_freq={log_freq}, base={rope_base}), "
        f"PitchShift Augmentation={augment_pitch}, CosineLR={cosine_lr}"
    )

    kwargs = {"batch_size": batch_size, "augment_train_pitch": augment_pitch}
    if data_path:
        kwargs["data_path"] = data_path

    train_loader, val_loader, test_loader, _ = get_dataloaders(**kwargs)
    print(f"  Dataset splits: Train={len(train_loader.dataset)}, Val={len(val_loader.dataset)}, Test={len(test_loader.dataset)}")

    model = build_ast_model(
        num_classes=len(CLASS_NAMES),
        use_rope=use_rope,
        log_freq=log_freq,
        rope_base=rope_base,
        device=device,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss()

    scheduler = None
    if cosine_lr and epochs > 1:
        warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=1)
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs - 1, eta_min=1e-6)
        scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[1])

    os.makedirs(save_dir, exist_ok=True)
    best_val_f1 = -1.0
    suffix = f"_{tag}" if tag else ""
    best_model_path = os.path.join(save_dir, f"ast_model_{model_type.lower()}{suffix}_best.pt")

    print("\n" + "-" * 75)
    print(f"{'Epoch':^7} | {'Train Loss':^11} | {'Train Acc':^10} | {'Val Loss':^10} | {'Val Acc':^9} | {'Val F1':^9} | {'Time':^7}")
    print("-" * 75)

    start_total = time.time()
    for ep in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc, tr_f1 = train_one_epoch(model, train_loader, optimizer, criterion, device)
        vl_loss, vl_acc, vl_f1 = evaluate(model, val_loader, criterion, device)
        if scheduler is not None:
            scheduler.step()
        dur = time.time() - t0

        print(f"{ep:^7} | {tr_loss:^11.4f} | {tr_acc:^9.1f}% | {vl_loss:^10.4f} | {vl_acc:^8.1f}% | {vl_f1:^8.1f}% | {dur:^6.1f}s")

        if vl_f1 > best_val_f1:
            best_val_f1 = vl_f1
            torch.save({
                "model_state_dict": model.state_dict(),
                "model_type": model_type,
                "val_acc": vl_acc,
                "val_f1": vl_f1,
                "epoch": ep,
            }, best_model_path)

    print("-" * 75)
    print(f"Training completed in {time.time() - start_total:.1f} s. Best checkpoint saved to: {best_model_path}")

    # Load best validation weights before final in-distribution test
    if os.path.exists(best_model_path):
        ckpt = torch.load(best_model_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])

    # Evaluate on held-out test set (shift = 0)
    test_loss, test_acc, test_f1 = evaluate(model, test_loader, criterion, device)
    print("\nTest set results (shift = 0):")
    print(f"  Accuracy: {test_acc:.2f}% | Macro F1: {test_f1:.2f}% | Loss: {test_loss:.4f}\n")
    return model, best_model_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train AST models for the AST-RoPE project")
    parser.add_argument(
        "--model",
        type=str,
        default="A",
        choices=["A", "B", "C", "C2", "D"],
        help="Model variant: A (baseline), B (baseline+aug), C (2D RoPE), C2 (Log-Freq 2D RoPE), D (Log-Freq 2D RoPE + aug)",
    )
    parser.add_argument("--epochs", type=int, default=5, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=5e-5, help="Learning rate")
    parser.add_argument("--rope-base", type=float, default=10000.0, help="RoPE frequency base (e.g. 100.0 or 10000.0)")
    parser.add_argument("--cosine-lr", action="store_true", help="Enable 1-epoch linear warmup + CosineAnnealingLR")
    parser.add_argument("--tag", type=str, default=None, help="Optional suffix for checkpoint filename")
    parser.add_argument("--save_dir", type=str, default="checkpoints", help="Checkpoint output directory")
    args = parser.parse_args()

    run_training(
        model_type=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        rope_base=args.rope_base,
        cosine_lr=args.cosine_lr,
        tag=args.tag,
        save_dir=args.save_dir,
    )
