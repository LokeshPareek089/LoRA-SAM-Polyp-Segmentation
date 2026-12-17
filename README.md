# Prompt-Free Medical Image Segmentation: LoRA-Adapted SAM on Kvasir-SEG

Parameter-efficient adaptation of the **Segment Anything Model (SAM ViT-Base)** for automatic gastrointestinal **polyp segmentation**, with no manual point or box prompts at inference.

Course project for **CSD361 – Introduction to Machine Learning**, Shiv Nadar University.

**Result: 87.86% validation Dice** (peak, epoch 95) on Kvasir-SEG, trained under a hard 50% GPU memory cap.

## Method

- **Backbone:** `facebook/sam-vit-base`, fully frozen to keep the representations learned on SA-1B.
- **LoRA:** rank `r=8`, `alpha=16` (scaling 2), dropout 0.1, injected into the `qkv` attention projections of the ViT image encoder.
- **Prompt-free decoding:** the lightweight mask decoder is unfrozen and the prompt encoder stays frozen. Only `pixel_values` are passed in (`multimask_output=False`), so the decoder outputs a single polyp mask logit map of shape `(B, 1, 256, 256)`.
- **Loss:** `BCE + soft Dice` to handle the foreground/background imbalance (polyps often cover a small part of the frame).
- **Training:** AdamW (lr `1e-4`, weight decay `1e-2`), FP16 mixed precision, batch size 2 with 4-step gradient accumulation (effective batch 8), 100 epochs.
- **Hardware caps:** 50% GPU VRAM (`set_per_process_memory_fraction(0.5)`), 50% CPU threads, `num_workers=0`.

## Dataset

[Kvasir-SEG](https://datasets.simula.no/kvasir-seg/): 1,000 colonoscopy images with binary masks.
Split: 800 train / 200 validation, fixed seed (`seed=42`).

Download it and place it like this:

```
Kvasir-SEG/
├── images/   (1000 .jpg files)
└── masks/    (1000 .jpg files)
```

## Results

| Milestone | Epoch | Train loss | Val loss | Val Dice |
|---|---|---|---|---|
| Initial | 1 | 0.9960 | 0.7226 | 0.6467 |
| Dice > 0.80 | 6 | 0.3669 | 0.3931 | 0.8076 |
| Dice > 0.85 | 23 | 0.1612 | 0.3346 | 0.8547 |
| Min val loss | 39 | 0.1200 | 0.3101 | 0.8652 |
| Dice > 0.87 | 54 | 0.0868 | 0.3428 | 0.8703 |
| **Peak Dice** | **95** | 0.0602 | 0.3523 | **0.8786** |
| Final | 100 | 0.0551 | 0.3671 | 0.8753 |

Validation Dice improved by about 23 percentage points over training. Validation loss bottomed out at epoch 39 and then drifted upward (BCE overconfidence on ambiguous boundary pixels), while thresholded Dice kept improving slightly. The checkpoint is therefore selected by **Dice**, since it directly measures segmentation overlap.

### Figures

<!-- Replace with your actual file names -->
![Loss curves](figures/loss_curve.png)
![Validation Dice](figures/val_dice.png)
![Generalization gap](figures/generalization_gap.png)

## Environment

Tested with Python 3.10, PyTorch 2.6.0 (CUDA 12.4 build) on Windows with CUDA 12.8 drivers, plus Hugging Face `transformers` and `peft`.

## How to run

```bash
pip install -r requirements.txt

# Put Kvasir-SEG in ./Kvasir-SEG (see above), then:
python train_kvasir_lora.py
```

Outputs go to `./checkpoints/`: `training_log.csv`, `latest_checkpoint.pth` and `best_model.pth` (best validation Dice). A CUDA GPU is expected (mixed precision and the memory cap use CUDA).

To regenerate the figures from the log:

```bash
python plot_results.py
```

## Pretrained weights

`best_model.pth` (~360 MB) is too large for GitHub.
Download: **[add your Hugging Face / Google Drive link here]**

To load it, rebuild the model with `build_lora_sam()` from `train_kvasir_lora.py`, then call `model.load_state_dict(torch.load("best_model.pth"))`.

## Limitations

- Single 800/200 split; no separate held-out test set and no external dataset (e.g., CVC-ClinicDB). Reported numbers are **validation Dice**.
- Fixed learning rate and no data augmentation, which contribute to mid-run variance and the post-epoch-39 loss drift.
- Only Dice was tracked during training. IoU, Hausdorff distance and qualitative overlays need offline inference on `best_model.pth`.
- Shared-hardware caps ruled out LoRA rank ablations and larger hyperparameter searches.

## Future work

1. Cosine LR decay and endoscopic augmentations (flips, rotations, illumination jitter).
2. Cross-dataset evaluation on CVC-ClinicDB and ETIS-LaribPolypDB.
3. LoRA rank ablation (`r ∈ {4, 8, 16}`) with baselines such as decoder-only fine-tuning and U-Net.
4. Report IoU, Hausdorff distance and mask overlays.

## Authors

Lokesh Pareek and Atulya Utkarsh, Shiv Nadar University.

Full write-up: see `Group_21_Final_report.pdf`.

## References

SAM (Kirillov et al.), LoRA (Hu et al.), Kvasir-SEG (Jha et al.). See the project report for the full list.
