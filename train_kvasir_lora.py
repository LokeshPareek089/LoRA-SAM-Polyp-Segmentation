import os
import glob
import csv
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from PIL import Image
import numpy as np
from tqdm import tqdm
from transformers import SamModel, SamProcessor
from peft import LoraConfig, get_peft_model

# 1. HARD 50% HARDWARE CAPS (CPU, GPU VRAM, & SYSTEM RAM)
# Cap CPU threads to half of standard logical cores (adjust if needed)
max_cpu_threads = max(1, (os.cpu_count() or 8) // 2)
torch.set_num_threads(max_cpu_threads)

if torch.cuda.is_available():
    # Force PyTorch to use at most 50% of total GPU VRAM
    torch.cuda.set_per_process_memory_fraction(0.5, device=0)
    torch.cuda.empty_cache()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. KVASIR-SEG 2D RGB DATASET
class KvasirSEGDataset(Dataset):
    def __init__(self, image_paths, mask_paths, processor):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.processor = processor

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        mask = Image.open(self.mask_paths[idx]).convert("L")
        
        # SAM native decoder output resolution is 256x256
        mask = mask.resize((256, 256), Image.NEAREST)
        mask_np = (np.array(mask) > 127).astype(np.float32)

        inputs = self.processor(image, return_tensors="pt")
        pixel_values = inputs["pixel_values"].squeeze(0)

        return pixel_values, torch.tensor(mask_np).unsqueeze(0)

# 3. COMBINED BCE + DICE LOSS & METRIC
class BCEDiceLoss(nn.Module):
    def __init__(self, smooth=1e-5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.smooth = smooth

    def forward(self, pred_logits, targets):
        bce = self.bce(pred_logits, targets)
        probs = torch.sigmoid(pred_logits)
        num = 2.0 * (probs * targets).sum(dim=(2, 3)) + self.smooth
        den = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3)) + self.smooth
        dice_loss = 1.0 - (num / den).mean()
        return bce + dice_loss

def compute_dice_score(pred_logits, targets, smooth=1e-5):
    preds = (torch.sigmoid(pred_logits) > 0.5).float()
    num = 2.0 * (preds * targets).sum(dim=(2, 3)) + smooth
    den = preds.sum(dim=(2, 3)) + targets.sum(dim=(2, 3)) + smooth
    return (num / den).mean().item()

# 4. MODEL & LORA INJECTION
def build_lora_sam():
    model = SamModel.from_pretrained("facebook/sam-vit-base")
    
    # Freeze entire model first
    for param in model.parameters():
        param.requires_grad = False

    # Inject LoRA into the ViT Vision Encoder attention projections
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["qkv"],
        lora_dropout=0.1,
        bias="none"
    )
    model.vision_encoder = get_peft_model(model.vision_encoder, lora_config)

    # Unfreeze Mask Decoder so it adapts to prompt-free polyp segmentation
    for param in model.mask_decoder.parameters():
        param.requires_grad = True

    return model

# 5. MAIN EXECUTION LOOP
if __name__ == "__main__":
    DATA_DIR = "./Kvasir-SEG"
    SAVE_DIR = "./checkpoints"
    os.makedirs(SAVE_DIR, exist_ok=True)

    image_paths = sorted(glob.glob(os.path.join(DATA_DIR, "images", "*.jpg")))
    mask_paths = sorted(glob.glob(os.path.join(DATA_DIR, "masks", "*.jpg")))
    assert len(image_paths) == 1000, f"Expected 1000 images, found {len(image_paths)}. Check path!"

    processor = SamProcessor.from_pretrained("facebook/sam-vit-base")
    full_dataset = KvasirSEGDataset(image_paths, mask_paths, processor)

    # 800 Train / 200 Validation split
    train_set, val_set = random_split(
        full_dataset, [800, 200], generator=torch.Generator().manual_seed(42)
    )

    # System RAM Capping: num_workers=0 and pin_memory=False keeps RAM minimal
    train_loader = DataLoader(train_set, batch_size=2, shuffle=True, num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_set, batch_size=2, shuffle=False, num_workers=0, pin_memory=False)

    model = build_lora_sam().to(device)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4, weight_decay=1e-2)
    criterion = BCEDiceLoss()
    scaler = torch.cuda.amp.GradScaler()

    best_dice = 0.0
    EPOCHS = 100
    ACCUM_STEPS = 4  # Effective batch size = 2 * 4 = 8

    log_file = os.path.join(SAVE_DIR, "training_log.csv")
    with open(log_file, mode="w", newline="") as f:
        csv.writer(f).writerow(["Epoch", "Train_Loss", "Val_Loss", "Val_Dice"])

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        optimizer.zero_grad()

        for step, (images, masks) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")):
            images, masks = images.to(device), masks.to(device)

            with torch.cuda.amp.autocast():
                # Prompt-free forward pass: no points or boxes supplied
                outputs = model(pixel_values=images, multimask_output=False)
                pred_masks = outputs.pred_masks.squeeze(1) # Shape: (B, 1, 256, 256)
                loss = criterion(pred_masks, masks) / ACCUM_STEPS

            scaler.scale(loss).backward()
            train_loss += loss.item() * ACCUM_STEPS

            if (step + 1) % ACCUM_STEPS == 0 or (step + 1) == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

        # Validation Pass
        model.eval()
        val_loss, val_dice = 0.0, 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                with torch.cuda.amp.autocast():
                    outputs = model(pixel_values=images, multimask_output=False)
                    pred_masks = outputs.pred_masks.squeeze(1)
                    val_loss += criterion(pred_masks, masks).item()
                    val_dice += compute_dice_score(pred_masks, masks)

        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        avg_val_dice = val_dice / len(val_loader)

        print(f"Epoch {epoch} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Dice: {avg_val_dice:.4f}")

        # Log to CSV for easy plotting in your IEEE report
        with open(log_file, mode="a", newline="") as f:
            csv.writer(f).writerow([epoch, avg_train_loss, avg_val_loss, avg_val_dice])

        # Always save latest & best checkpoints safely
        torch.save(model.state_dict(), os.path.join(SAVE_DIR, "latest_checkpoint.pth"))
        if avg_val_dice > best_dice:
            best_dice = avg_val_dice
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, "best_model.pth"))
