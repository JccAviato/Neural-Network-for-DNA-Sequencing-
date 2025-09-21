# src/infer.py
import os, argparse, numpy as np, torch
from .model import Basecaller

BLANK = 4
MAP = ['A','C','G','T']

def greedy_ctc_decode(log_probs):  # (T,C)
    ids = log_probs.argmax(-1).tolist()
    out, prev = [], None
    for p in ids:
        if p != BLANK and p != prev:
            out.append(MAP[p])
        prev = p
    return ''.join(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', type=str, required=True)
    ap.add_argument('--signal', type=str, default=None)
    ap.add_argument('--signals_dir', type=str, default=None)
    ap.add_argument('--labels_dir', type=str, default=None)
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Basecaller().to(device).eval()
    ckpt = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ckpt['model'])

    def _decode_file(path):
        x = np.load(path).astype('float32')
        xt = torch.from_numpy(x)[None,None,:].to(device)
        with torch.no_grad():
            logp, in_lens = model(xt, torch.tensor([x.shape[0]], device=device))
            seq = greedy_ctc_decode(logp[:,0,:].cpu())
        out_path = path.replace(".npy", ".pred.txt")
        with open(out_path, "w") as f:
            f.write(seq+"\n")
        return seq, out_path

    if args.signal:
        seq, outp = _decode_file(args.signal)
        print(f"Predicted: {seq}\n→ wrote {outp}")
    elif args.signals_dir:
        files = sorted([os.path.join(args.signals_dir, f) for f in os.listdir(args.signals_dir) if f.endswith('.npy')])
        correct = 0; total = 0
        for p in files:
            seq, outp = _decode_file(p)
            print(f"{os.path.basename(p)}: {seq}")
            if args.labels_dir:
                base = os.path.splitext(os.path.basename(p))[0]
                labp = os.path.join(args.labels_dir, base + ".txt")
                if os.path.exists(labp):
                    with open(labp) as f: true = f.read().strip()
                    if seq == true: correct += 1
                    total += 1
        if total>0:
            print(f"Exact‑match accuracy: {correct}/{total} = {100.0*correct/total:.2f}%")
    else:
        raise SystemExit("Provide --signal or --signals_dir.")

if __name__ == '__main__':
    main()