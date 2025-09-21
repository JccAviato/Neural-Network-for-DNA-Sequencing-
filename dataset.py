# src/dataset.py
import os, glob, numpy as np, torch
from torch.utils.data import Dataset, DataLoader

NUC_TO_ID = {'A':0,'C':1,'G':2,'T':3}

def encode_seq(s: str):
    return torch.tensor([NUC_TO_ID[c] for c in s.strip()], dtype=torch.long)

class SignalLabelDataset(Dataset):
    # Expects matched basenames:
    #   signals_dir/*.npy  -> float32 arrays (T,)
    #   labels_dir/*.txt   -> strings of A/C/G/T
    def __init__(self, signals_dir, labels_dir):
        self.signals_dir = signals_dir
        self.labels_dir = labels_dir
        self.paths = sorted(glob.glob(os.path.join(signals_dir, "*.npy")))
        if len(self.paths) == 0:
            raise RuntimeError(f"No .npy in {signals_dir}")

    def __len__(self): return len(self.paths)

    def __getitem__(self, idx):
        sig_path = self.paths[idx]
        base = os.path.splitext(os.path.basename(sig_path))[0]
        lab_path = os.path.join(self.labels_dir, base + ".txt")
        x = np.load(sig_path).astype(np.float32)  # (T,)
        with open(lab_path, "r") as f:
            s = f.read().strip()
        y = encode_seq(s)  # (L,)
        x = torch.from_numpy(x)[None, :]  # (1, T)
        return x, y, base

def _pad_and_pack(batch):
    xs, ys, names = zip(*batch)
    T = [t.shape[-1] for t in xs]
    L = [l.shape[0] for l in ys]
    max_T = max(T); max_L = max(L)
    x_pad = torch.zeros(len(xs), 1, max_T, dtype=xs[0].dtype)
    y_pad = torch.full((len(xs), max_L), fill_value=-1, dtype=torch.long)
    for i,(x,y) in enumerate(zip(xs,ys)):
        x_pad[i, :, :x.shape[-1]] = x
        y_pad[i, :y.shape[0]] = y
    x_lens = torch.tensor(T, dtype=torch.long)
    y_lens = torch.tensor(L, dtype=torch.long)
    return x_pad, y_pad, x_lens, y_lens, list(names)

def make_loader(signals_dir, labels_dir, batch_size=8, shuffle=True, num_workers=0):
    ds = SignalLabelDataset(signals_dir, labels_dir)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      collate_fn=_pad_and_pack, pin_memory=True)