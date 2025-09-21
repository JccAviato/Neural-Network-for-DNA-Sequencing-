# src/train.py
import os, argparse, torch, torch.nn as nn, torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
from .dataset import make_loader
from .model import Basecaller, NUM_CLASSES

BLANK = 4

def ctc_loss_fn(log_probs, targets, input_lengths, target_lengths):
    targets_list = []
    for i in range(targets.size(0)):
        L = target_lengths[i].item()
        targets_list.append(targets[i, :L])
    flat_targets = torch.cat(targets_list, dim=0)
    return nn.CTCLoss(blank=BLANK, zero_infinity=True)(
        log_probs, flat_targets, input_lengths, target_lengths
    )

def greedy_ctc_decode(log_probs):  # (T,C)
    ids = log_probs.argmax(-1).tolist()
    out, prev = [], None
    MAP = ['A','C','G','T']
    for p in ids:
        if p != BLANK and p != prev:
            out.append(MAP[p])
        prev = p
    return ''.join(out)

def accuracy_ctc(log_probs, targets, target_lengths):
    T,B,_ = log_probs.shape
    acc = 0.0
    MAP = ['A','C','G','T']
    for b in range(B):
        pred = greedy_ctc_decode(log_probs[:,b,:])
        true = ''.join([MAP[targets[b,i].item()] for i in range(target_lengths[b])])
        acc += float(pred == true)
    return acc / B

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', type=str, default='data')
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--num_workers', type=int, default=0)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--weight_decay', type=float, default=0.01)
    ap.add_argument('--amp', action='store_true')
    ap.add_argument('--compile', action='store_true')
    ap.add_argument('--grad_accum', type=int, default=1)
    ap.add_argument('--save_dir', type=str, default='checkpoints')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_loader = make_loader(f"{args.data_root}/signals", f"{args.data_root}/labels",
                               batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = make_loader(f"{args.data_root}/signals", f"{args.data_root}/labels",
                               batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = Basecaller().to(device)
    if args.compile:
        try: model = torch.compile(model)
        except Exception: pass

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1,args.epochs))
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    best = float('inf'); step = 0
    os.makedirs(args.save_dir, exist_ok=True)

    for epoch in range(1, args.epochs+1):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", ncols=100)
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for i,(x_pad, y_pad, x_lens, y_lens, names) in enumerate(pbar):
            x_pad = x_pad.to(device, non_blocking=True)
            y_pad = y_pad.to(device, non_blocking=True)
            x_lens = x_lens.to(device); y_lens = y_lens.to(device)

            with torch.cuda.amp.autocast(enabled=args.amp):
                logp, in_lens = model(x_pad, x_lens)
                loss = ctc_loss_fn(logp, y_pad, in_lens, y_lens) / args.grad_accum

            if args.amp:
                loss.backward()
                if (i+1) % args.grad_accum == 0:
                    optimizer.step(); optimizer.zero_grad(set_to_none=True); step += 1
            else:
                loss.backward()
                if (i+1) % args.grad_accum == 0:
                    optimizer.step(); optimizer.zero_grad(set_to_none=True); step += 1

            total += loss.item()*args.grad_accum
            pbar.set_postfix(loss=f"{(total/(i+1)):.4f}")

        scheduler.step()

        # quick val
        model.eval()
        with torch.no_grad():
            vlosses, vaccs = [], []
            for x_pad, y_pad, x_lens, y_lens, names in val_loader:
                x_pad = x_pad.to(device)
                y_pad = y_pad.to(device)
                x_lens = x_lens.to(device)
                y_lens = y_lens.to(device)
                logp, in_lens = model(x_pad, x_lens)
                vloss = ctc_loss_fn(logp, y_pad, in_lens, y_lens).item()
                vlosses.append(vloss)
                vaccs.append(accuracy_ctc(logp, y_pad, y_lens))
            vmean = sum(vlosses)/len(vlosses)
            amean = sum(vaccs)/len(vaccs)
            print(f"Val loss: {vmean:.4f} | exact‑match acc: {amean*100:.2f}%")
            if vmean < best:
                best = vmean
                torch.save({'model': model.state_dict(), 'epoch': epoch, 'val_loss': vmean, 'val_acc': amean},
                           os.path.join(args.save_dir, "best.pt"))
                print("Saved best.pt")

if __name__ == '__main__':
    main()