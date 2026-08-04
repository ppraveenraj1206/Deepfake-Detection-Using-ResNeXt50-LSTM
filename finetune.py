import argparse, os, math, random, torch, sys
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
from model_resnext_lstm import ResNeXt50_LSTM
from dataset_video import VideoDataset

torch.backends.cudnn.benchmark = True

# ------------------ FOCAL LOSS ------------------
class FocalLoss(torch.nn.Module):
    def __init__(self, gamma=2.0, alpha=0.5, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction
        self.bce = torch.nn.BCEWithLogitsLoss(reduction='none')
    def forward(self, logits, targets):
        bce = self.bce(logits, targets)
        p = torch.sigmoid(logits).clamp(1e-6, 1-1e-6)
        pt = torch.where(targets == 1, p, 1 - p)
        at = torch.where(
            targets == 1,
            torch.tensor(self.alpha, device=logits.device),
            torch.tensor(1 - self.alpha, device=logits.device)
        )
        loss = at * (1 - pt).pow(self.gamma) * bce
        return loss.mean()

# ------------------ UTILS ------------------
def seed_everything(seed=42):
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def accuracy_from_logits(logits, targets):
    preds = (torch.sigmoid(logits) >= 0.5).float()
    return (preds == targets).float().mean().item()

def save_ckpt(path, epoch, model, optimizer, scheduler, scaler, best_acc, args_dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        'epoch': epoch,
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict() if optimizer is not None else None,
        'scheduler': scheduler.state_dict() if scheduler is not None else None,
        'scaler': scaler.state_dict() if scaler is not None else None,
        'best_acc': best_acc,
        'args': args_dict
    }, path)
    print(f"[CKPT] saved -> {path}")

def load_ckpt(path, model, optimizer=None, scheduler=None, scaler=None, device='cpu'):
    ck = torch.load(path, map_location=device)
    st = ck.get('model', ck)
    model.load_state_dict(st, strict=False)
    start_epoch = ck.get('epoch', 0) + 1
    best_acc = ck.get('best_acc', -1.0)
    if optimizer is not None and ck.get('optimizer') is not None:
        try: optimizer.load_state_dict(ck['optimizer'])
        except Exception as e: print(f"[CKPT] optimizer mismatch (ignored): {e}")
    if scheduler is not None and ck.get('scheduler') is not None:
        try: scheduler.load_state_dict(ck['scheduler'])
        except Exception as e: print(f"[CKPT] scheduler mismatch (ignored): {e}")
    if scaler is not None and ck.get('scaler') is not None:
        try: scaler.load_state_dict(ck['scaler'])
        except Exception as e: print(f"[CKPT] scaler mismatch (ignored): {e}")
    print(f"[CKPT] loaded '{path}' (resume at epoch {start_epoch}, best_acc={best_acc:.4f})")
    return start_epoch, best_acc

# ------------------ ONE EPOCH ------------------
def run_epoch(loader, model, criterion, optimizer=None, scaler=None, train=True):
    device = next(model.parameters()).device
    model.train(train)
    total_loss, total_acc, n = 0.0, 0.0, 0
    it = tqdm(loader, desc=("train" if train else "val"))
    for clips, labels in it:
        clips = clips.to(device, non_blocking=True)   # (B,T,C,H,W)
        labels = labels.float().to(device, non_blocking=True)

        if train and optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None and torch.cuda.is_available():
                with torch.amp.autocast('cuda'):
                    logits = model(clips); loss = criterion(logits, labels)
                scaler.scale(loss).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer); scaler.update()
            else:
                logits = model(clips); loss = criterion(logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
        else:
            with torch.no_grad():
                logits = model(clips); loss = criterion(logits, labels)

        acc = accuracy_from_logits(logits.detach(), labels)
        bs = labels.size(0)
        total_loss += loss.item() * bs
        total_acc += acc * bs
        n += bs
        it.set_postfix(loss=f"{total_loss/max(1,n):.4f}", acc=f"{total_acc/max(1,n):.4f}")
    return total_loss / max(1,n), total_acc / max(1,n)

# ------------------ MAIN ------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--real_videos', required=True)
    ap.add_argument('--fake_videos', required=True)
    ap.add_argument('--resume', default='', help='checkpoint to resume from (optional)')
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--batch', type=int, default=1)
    ap.add_argument('--frames', type=int, default=24)
    ap.add_argument('--size', type=int, default=160)
    ap.add_argument('--val_split', type=float, default=0.2)
    ap.add_argument('--num_workers', type=int, default=0)
    ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--out', type=str, default='checkpoints/resnext_lstm_ft24_ep10.pt')  # best-by-val
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    seed_everything(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_cuda = torch.cuda.is_available()

    # Dataset & loaders
    full = VideoDataset(args.real_videos, args.fake_videos,
                        seq_len=args.frames, size=args.size, train=True)
    val_len = int(len(full) * args.val_split)
    train_len = len(full) - val_len
    train_ds, val_ds = random_split(full, [train_len, val_len],
                                    generator=torch.Generator().manual_seed(args.seed))

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=args.num_workers, pin_memory=use_cuda)
    val_loader   = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                              num_workers=args.num_workers, pin_memory=use_cuda)

    # Model / loss / optim / amp / schedule
    model = ResNeXt50_LSTM().to(device)
    criterion = FocalLoss(gamma=2.0, alpha=0.5)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.lr, betas=(0.9,0.999), weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda', enabled=use_cuda)

    # Cosine LR with warmup (batch-wise)
    total_steps = max(1, len(train_loader) * args.epochs)
    warmup_steps = max(100, int(0.05 * total_steps))
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Resume (if given)
    start_epoch, best_acc = 1, -1.0
    if args.resume:
        if os.path.exists(args.resume):
            try:
                start_epoch, best_acc = load_ckpt(args.resume, model, optimizer, scheduler, scaler, device)
            except Exception as e:
                print(f"[CKPT] Could not load full state: {e}\nFalling back to model-only load.")
                ck = torch.load(args.resume, map_location=device)
                st = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
                model.load_state_dict(st, strict=False)
        else:
            print(f"[CKPT] Resume file not found: {args.resume}  -> starting fresh")

    # Naming for checkpoints
    base = os.path.splitext(args.out)[0]
    ckpt_last = base + "_last.pt"          # updated every epoch
    ckpt_best = args.out                   # best-by-val-acc
    ckpt_interrupt = base + "_interrupt.pt"

    patience = 3
    no_improve = 0

    try:
        for epoch in range(start_epoch, args.epochs + 1):
            print(f"FT Epoch {epoch}/{args.epochs} [train]")
            model.train()
            total_loss, total_acc, n = 0.0, 0.0, 0
            it = tqdm(train_loader, desc=f"FT Epoch {epoch}/{args.epochs} [train]")
            for clips, labels in it:
                clips = clips.to(device, non_blocking=True)
                labels = labels.float().to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)

                if use_cuda:
                    with torch.amp.autocast('cuda'):
                        logits = model(clips); loss = criterion(logits, labels)
                    scaler.scale(loss).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer); scaler.update()
                else:
                    logits = model(clips); loss = criterion(logits, labels)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

                scheduler.step()

                acc = accuracy_from_logits(logits.detach(), labels)
                bs = labels.size(0)
                total_loss += loss.item() * bs
                total_acc += acc * bs
                n += bs
                it.set_postfix(loss=f"{total_loss/max(1,n):.4f}", acc=f"{total_acc/max(1,n):.4f}")

            print(f"FT Epoch {epoch}/{args.epochs} [val]")
            val_loss, val_acc = run_epoch(val_loader, model, criterion, train=False)

            # Save "last" every epoch (full state)
            save_ckpt(ckpt_last, epoch, model, optimizer, scheduler, scaler, best_acc, vars(args))

            # Save "best" on improvement
            if val_acc > best_acc:
                best_acc = val_acc
                save_ckpt(ckpt_best, epoch, model, optimizer, scheduler, scaler, best_acc, vars(args))
                print(f"[BEST] val_acc improved to {val_acc:.4f}")
                no_improve = 0
            else:
                no_improve += 1
                print(f"[NO IMPROVE] {no_improve}/{patience} (best={best_acc:.4f})")
                if no_improve >= patience:
                    print("[EARLY STOP] no improvement")
                    break

    except KeyboardInterrupt:
        print("\n[INTERRUPT] Saving emergency checkpoint...")
        save_ckpt(ckpt_interrupt, epoch if 'epoch' in locals() else 0,
                  model, optimizer, scheduler, scaler, best_acc, vars(args))
        print("[INTERRUPT] Done. Resume later with --resume", ckpt_interrupt)
        sys.exit(0)

if __name__ == "__main__":
    main()
