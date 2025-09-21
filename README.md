# dna_basecaller (PyTorch)

A compact basecalling neural network that turns raw 1D electrical signals into DNA bases (A/C/G/T) using a CNN + BiLSTM + CTC architecture.

## Quickstart

### 0) Install deps
```
pip install -r requirements.txt
```

### 1) Make a small synthetic dataset
```
python -m src.synthetic_data --out_dir data --num_reads 2000 --min_bases 80 --max_bases 160
```

### 2) Train
```
python -m src.train --data_root data --epochs 5 --batch_size 16 --lr 3e-4 --amp --save_dir checkpoints
```

### 3) Inference
```
python -m src.infer --ckpt checkpoints/best.pt --signal data/signals/sample_0000.npy
```

See README for details.