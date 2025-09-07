# rl/plot_tb.py
import argparse, os, glob, csv
import numpy as np
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing import event_accumulator

def load_scalar(logdir, tag="rollout/ep_rew_mean"):
    ea = event_accumulator.EventAccumulator(logdir)
    ea.Reload()
    scal = ea.Scalars(tag)
    steps = np.array([s.step for s in scal], dtype=float)
    values = np.array([s.value for s in scal], dtype=float)
    return steps, values

def ema(y, alpha=0.9):
    if y.size == 0: return y
    out = np.empty_like(y)
    out[0] = y[0]
    for i in range(1, len(y)):
        out[i] = alpha * out[i-1] + (1 - alpha) * y[i]
    return out

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="runs/training", help="Folder that contains run subfolders")
    p.add_argument("--tag", default="rollout/ep_rew_mean")
    p.add_argument("--run-glob", default="**/tb", help="Pattern to find TB dirs (recursive)")
    p.add_argument("--out", default="results/figures/ep_rew_mean.png")
    p.add_argument("--csv", default="results/figures/ep_rew_mean.csv")
    p.add_argument("--smooth", type=float, default=0.9, help="EMA smoothing [0..1], 0=off")
    args = p.parse_args()

    tb_dirs = sorted(glob.glob(os.path.join(args.root, args.run_glob), recursive=True))
    tb_dirs = [d for d in tb_dirs if os.path.isdir(d)]
    if not tb_dirs:
        raise SystemExit(f"No TB dirs found under: {os.path.join(args.root, args.run_glob)}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    os.makedirs(os.path.dirname(args.csv), exist_ok=True)

    plt.figure(figsize=(8, 4.5), dpi=150)
    all_rows = [("run","step","value_smooth","value_raw")]

    for tb in tb_dirs:
        run_name = tb.split(os.sep)[-2]  # e.g., ppo_scaled
        try:
            steps, vals = load_scalar(tb, args.tag)
        except Exception as e:
            print(f"Skipping {tb}: {e}")
            continue
        vals_s = ema(vals, args.smooth) if args.smooth > 0 else vals
        plt.plot(steps, vals_s, label=run_name)
        for s, v, vs in zip(steps, vals, vals_s):
            all_rows.append((run_name, int(s), vs, v))

    plt.xlabel("Timesteps")
    plt.ylabel("Average episode reward")
    plt.title("PPO training – ep_rew_mean")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(args.out, dpi=300)
    print(f"Saved figure: {args.out}")

    with open(args.csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerows(all_rows)
    print(f"Saved CSV: {args.csv}")

if __name__ == "__main__":
    main()
