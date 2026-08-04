# train.py  (corrected version)
import os, argparse, random
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset_video import list_videos, VideoDataset
from model_resnext_lstm import ResNeXt50_LSTM

def build_items(real_dir, fake_dir):
    items = []
    for p in list_videos(real_dir):
        items.append((str(p), 0))
    for p in list_videos(fake_dir):
        items.append((str(p), 1))
    random.shuffle(items)
    return items

def split_items(items, val_ratio=0.2):
    n = len(items)
    n_val = int(n * val_ratio)
    return items[n_val:], items[:n_val]   # train, val sets

def acc(logits, labels):
    preds = (torch.sigmoid(logits) >= 0.5).long()
    return (preds == labels).float().mean().item()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--real_videos', required=True)
    ap.add_argument('--fake_videos', required=True)
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--batch', type=int, default=1)
    ap.add_argument('--frames', type=int, default=8)
    ap.add_argument('--size', type=int, default=160)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--val_split', type=float, default=0.2)
    ap.add_argument('--out', default='checkpoints/resnext_lstm.pt')
    ap.add_argument('--freeze_backbone', action='store_true')
    ap.add_argument('--num_workers', type=int, default=0)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    items = build_items(args.real_videos, args.fake_videos)
    train_items, val_items = split_items(items, args.val_split)

    train_ds = VideoDataset(train_items, T=args.frames, size=args.size, train=True)
    val_ds   = VideoDataset(val_items,   T=args.frames, size=args.size, train=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.num_workers)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch, shuffle=False, num_workers=args.num_workers)

    model = ResNeXt50_LSTM()
    if args.freeze_backbone:
        for p in model.backbone.parameters():
            p.requires_grad = False
    model.to(device)

    loss_fn = nn.BCEWithLogitsLoss()
    optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    best_val = 0.0
    for epoch in range(1, args.epochs+1):
        model.train()
        for clips, labels, _ in tqdm(train_loader, desc=f"Train Epoch {epoch}"):
            clips = clips.to(device)
            labels = labels.float().to(device)
            logits = model(clips)
            loss = loss_fn(logits, labels)
            optim.zero_grad()
            loss.backward()
            optim.step()

        # Validation
        model.eval()
        val_acc = 0
        n = 0
        with torch.no_grad():
            for clips, labels, _ in val_loader:
                clips = clips.to(device)
                labels = labels.float().to(device)
                logits = model(clips)
                val_acc += acc(logits, labels)
                n += 1
        val_acc /= max(n, 1)
        print(f"Epoch {epoch}  Validation Accuracy: {val_acc:.4f}")

        if val_acc > best_val:
            best_val = val_acc
            torch.save({'model': model.state_dict()}, args.out)
            print(f"[SAVE] Best Model Updated at val_acc={val_acc:.4f}")

if __name__ == "__main__":
    main()
