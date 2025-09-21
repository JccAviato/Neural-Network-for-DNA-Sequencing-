# src/synthetic_data.py
import os, argparse, numpy as np, random

NUCS = ['A','C','G','T']
MEAN_CURRENT = {'A':60.0, 'C':70.0, 'G':80.0, 'T':90.0}
DWELL_RANGE = (6, 12)

def rand_seq(n): return ''.join(random.choice(NUCS) for _ in range(n))

def seq_to_signal(seq, noise_std=3.0, drift=0.002):
    sig = []
    bias = 0.0
    for ch in seq:
        dwell = random.randint(*DWELL_RANGE)
        mu = MEAN_CURRENT[ch]
        bias += np.random.randn()*drift
        vals = np.random.normal(loc=mu + bias, scale=noise_std, size=dwell).astype('float32')
        sig.append(vals)
    return np.concatenate(sig).astype('float32')

def write_pair(out_dir, name, signal, seq):
    os.makedirs(f"{out_dir}/signals", exist_ok=True)
    os.makedirs(f"{out_dir}/labels", exist_ok=True)
    np.save(f"{out_dir}/signals/{name}.npy", signal)
    with open(f"{out_dir}/labels/{name}.txt", "w") as f:
        f.write(seq+"\n")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out_dir', type=str, default='data')
    ap.add_argument('--num_reads', type=int, default=1000)
    ap.add_argument('--min_bases', type=int, default=100)
    ap.add_argument('--max_bases', type=int, default=200)
    ap.add_argument('--noise_std', type=float, default=3.0)
    args = ap.parse_args()

    for i in range(args.num_reads):
        L = random.randint(args.min_bases, args.max_bases)
        seq = rand_seq(L)
        sig = seq_to_signal(seq, noise_std=args.noise_std)
        name = f"sample_{i:04d}"
        write_pair(args.out_dir, name, sig, seq)
    print(f"Wrote {args.num_reads} pairs to {args.out_dir}/signals & {args.out_dir}/labels")

if __name__ == '__main__':
    main()