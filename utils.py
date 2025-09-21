# src/utils.py
import torch
from contextlib import contextmanager

NUC_TO_ID = {'A':0,'C':1,'G':2,'T':3}
ID_TO_NUC = {v:k for k,v in NUC_TO_ID.items()}
BLANK = 4
NUM_CLASSES = 5  # A,C,G,T,blank

def encode_seq(s: str):
    return torch.tensor([NUC_TO_ID[c] for c in s.strip()], dtype=torch.long)

def greedy_ctc_decode(log_probs):  # (T, C) log-probs
    pred_ids = log_probs.argmax(-1).tolist()
    out = []
    prev = None
    for p in pred_ids:
        if p != BLANK and p != prev:
            out.append(p)
        prev = p
    return ''.join([ID_TO_NUC[i] for i in out])

def num_params(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)