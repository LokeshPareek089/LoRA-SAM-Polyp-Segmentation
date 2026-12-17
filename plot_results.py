"""
Plotting Script for Kvasir-SEG LoRA-SAM Training Logs
Reads checkpoints/training_log.csv and generates publication-quality IEEE figures:
1. loss_curve.png (Training vs. Validation Loss)
2. dice_curve.png (Validation Dice Score Progression)
3. generalization_gap.png (Generalization Gap: Val Loss - Train Loss)
4. loss_dice_combined.png (Side-by-side Loss and Dice curves)
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

def generate_plots(csv_path="checkpoints/training_log.csv", output_dir="checkpoints"):
    if not os.path.exists(csv_path):
        # Check current directory
        if os.path.exists("training_log.csv"):
            csv_path = "training_log.csv"
        else:
            raise FileNotFoundError(f"Cannot find training log at {csv_path}")

    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(csv_path)

    epochs = df["Epoch"]
    train_loss = df["Train_Loss"]
    val_loss = df["Val_Loss"]
    val_dice = df["Val_Dice"]
    loss_gap = val_loss - train_loss

    # Find key milestone points
    min_val_loss_idx = val_loss.idxmin()
    min_val_loss_epoch = epochs.iloc[min_val_loss_idx]
    min_val_loss_val = val_loss.iloc[min_val_loss_idx]

    max_val_dice_idx = val_dice.idxmax()
    max_val_dice_epoch = epochs.iloc[max_val_dice_idx]
    max_val_dice_val = val_dice.iloc[max_val_dice_idx]

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.titlesize": 12,
        "figure.dpi": 300,
        "savefig.dpi": 300
    })

    # 1. Training vs Validation Loss Curve (Single Column)
    plt.figure(figsize=(4.0, 3.2))
    plt.plot(epochs, train_loss, color="#1f77b4", linestyle="-", linewidth=1.8, label="Train Loss")
    plt.plot(epochs, val_loss, color="#ff7f0e", linestyle="--", linewidth=1.8, label="Val Loss")
    plt.axvline(x=min_val_loss_epoch, color="#7f7f7f", linestyle=":", linewidth=1.2)
    plt.scatter([min_val_loss_epoch], [min_val_loss_val], color="#d62728", s=35, zorder=5)
    plt.annotate(
        f"Min Val Loss: {min_val_loss_val:.4f}\n(Epoch {min_val_loss_epoch})",
        xy=(min_val_loss_epoch, min_val_loss_val),
        xytext=(min_val_loss_epoch + 6, min_val_loss_val + 0.10),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.0),
        fontsize=8.5,
        fontweight="bold",
        color="#d62728"
    )
    plt.xlabel("Epoch")
    plt.ylabel("BCE + Dice Loss")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="upper right")
    plt.tight_layout()
    p1 = os.path.join(output_dir, "loss_curve.png")
    plt.savefig(p1, bbox_inches="tight")
    plt.close()
    print(f"Saved: {p1}")

    # 2. Validation Dice Score Progression (Single Column)
    plt.figure(figsize=(4.0, 3.2))
    plt.plot(epochs, val_dice, color="#2ca02c", linestyle="-", linewidth=2.0, label="Validation Dice")
    plt.axvline(x=max_val_dice_epoch, color="#7f7f7f", linestyle=":", linewidth=1.2)
    plt.scatter([max_val_dice_epoch], [max_val_dice_val], color="#d62728", s=40, zorder=5)
    plt.annotate(
        f"Peak Dice: {max_val_dice_val:.4f}\n(Epoch {max_val_dice_epoch})",
        xy=(max_val_dice_epoch, max_val_dice_val),
        xytext=(max_val_dice_epoch - 42, max_val_dice_val - 0.08),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.0),
        fontsize=8.5,
        fontweight="bold",
        color="#d62728"
    )
    plt.axhline(y=0.80, color="#8c564b", linestyle="--", linewidth=0.8, alpha=0.7)
    plt.text(2, 0.805, "Dice = 0.80 (Ep 6)", fontsize=7.5, color="#8c564b")
    plt.xlabel("Epoch")
    plt.ylabel("Validation Dice Score")
    plt.ylim(0.60, 0.92)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right")
    plt.tight_layout()
    p2 = os.path.join(output_dir, "dice_curve.png")
    plt.savefig(p2, bbox_inches="tight")
    plt.close()
    print(f"Saved: {p2}")

    # 3. Generalization Gap (Single Column)
    plt.figure(figsize=(4.0, 3.2))
    plt.plot(epochs, loss_gap, color="#9467bd", linestyle="-", linewidth=1.8, label="Val Loss - Train Loss")
    plt.scatter([min_val_loss_epoch], [loss_gap.iloc[min_val_loss_idx]], color="#ff7f0e", s=35, zorder=5)
    plt.scatter([max_val_dice_epoch], [loss_gap.iloc[max_val_dice_idx]], color="#2ca02c", s=35, zorder=5)
    plt.annotate(
        f"Ep 39: +{loss_gap.iloc[min_val_loss_idx]:.4f}",
        xy=(min_val_loss_epoch, loss_gap.iloc[min_val_loss_idx]),
        xytext=(min_val_loss_epoch - 30, loss_gap.iloc[min_val_loss_idx] + 0.07),
        arrowprops=dict(arrowstyle="->", color="#ff7f0e", lw=1.0),
        fontsize=8,
        color="#d95f02"
    )
    plt.annotate(
        f"Ep 100: +{loss_gap.iloc[-1]:.4f}",
        xy=(100, loss_gap.iloc[-1]),
        xytext=(60, loss_gap.iloc[-1] - 0.08),
        arrowprops=dict(arrowstyle="->", color="#9467bd", lw=1.0),
        fontsize=8,
        color="#7570b3"
    )
    plt.xlabel("Epoch")
    plt.ylabel("Loss Gap (Val - Train)")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="upper left")
    plt.tight_layout()
    p3 = os.path.join(output_dir, "generalization_gap.png")
    plt.savefig(p3, bbox_inches="tight")
    plt.close()
    print(f"Saved: {p3}")

    # 4. Double-Column Combined Plot
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharex=True)
    axes[0].plot(epochs, train_loss, color="#1f77b4", linestyle="-", linewidth=1.6, label="Train Loss")
    axes[0].plot(epochs, val_loss, color="#ff7f0e", linestyle="--", linewidth=1.6, label="Val Loss")
    axes[0].scatter([min_val_loss_epoch], [min_val_loss_val], color="#d62728", s=30, zorder=5)
    axes[0].annotate(f"Min: {min_val_loss_val:.4f}\n(Ep {min_val_loss_epoch})",
                     xy=(min_val_loss_epoch, min_val_loss_val),
                     xytext=(min_val_loss_epoch + 5, min_val_loss_val + 0.12),
                     arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.8),
                     fontsize=8, color="#d62728")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE + Dice Loss")
    axes[0].set_title("(a) Loss Progression")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(loc="upper right")

    axes[1].plot(epochs, val_dice, color="#2ca02c", linestyle="-", linewidth=1.8, label="Val Dice")
    axes[1].scatter([max_val_dice_epoch], [max_val_dice_val], color="#d62728", s=30, zorder=5)
    axes[1].annotate(f"Peak: {max_val_dice_val:.4f}\n(Ep {max_val_dice_epoch})",
                     xy=(max_val_dice_epoch, max_val_dice_val),
                     xytext=(max_val_dice_epoch - 38, max_val_dice_val - 0.08),
                     arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.8),
                     fontsize=8, color="#d62728")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Dice")
    axes[1].set_title("(b) Dice Progression")
    axes[1].set_ylim(0.60, 0.92)
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(loc="lower right")

    plt.tight_layout()
    p4 = os.path.join(output_dir, "loss_dice_combined.png")
    plt.savefig(p4, bbox_inches="tight")
    plt.close()
    print(f"Saved: {p4}")

if __name__ == "__main__":
    generate_plots()
