# rl/plot_tb.py
import argparse, os, glob, csv, sys
import numpy as np
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing import event_accumulator

def find_event_dirs(root, pattern="**"):
    candidates = sorted(glob.glob(os.path.join(root, pattern), recursive=True))
    dirs = set()
    for c in candidates:
        d = c if os.path.isdir(c) else os.path.dirname(c)
        if glob.glob(os.path.join(d, "events.out.tfevents.*")):
            dirs.add(d)
    return sorted(dirs)

def load_scalar(logdir, tag):
    ea = event_accumulator.EventAccumulator(logdir)
    ea.Reload()
    if tag not in ea.Tags().get("scalars", []):
        raise RuntimeError(f"Tag '{tag}' not found in {logdir}")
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

def save_plot(steps_vals, title, ylabel, out_path, use_smooth=False, alpha=0.9):
    plt.figure(figsize=(8, 4.5), dpi=150)
    for run_label, (steps, vals) in steps_vals.items():
        y = ema(vals, alpha) if use_smooth else vals
        plt.plot(steps, y, label=run_label)
    plt.xlabel("Timesteps")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="runs/training")
    p.add_argument("--run-glob", default="**/tb/**", help="recursive glob under --root")
    p.add_argument("--tag", default="rollout/ep_rew_mean")
    p.add_argument("--out-prefix", default="results/figures/ep_rew_mean")
    p.add_argument("--smooth-alpha", type=float, default=0.9)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    event_dirs = find_event_dirs(args.root, args.run_glob)
    if not event_dirs:
        sys.exit(f"No TensorBoard event files under: {os.path.join(args.root, args.run_glob)}")

    os.makedirs(os.path.dirname(args.out_prefix), exist_ok=True)

    steps_vals = {}
    rows = [("run","logdir","step","value_raw")]
    for d in event_dirs:
        run_label = d.replace("\\","/").split("/")[-2]  # e.g., ppo_scaled
        try:
            steps, vals = load_scalar(d, args.tag)
        except Exception as e:
            if args.verbose: print(f"[skip] {d}: {e}")
            continue
        steps_vals[run_label] = (steps, vals)
        for s, v in zip(steps, vals):
            rows.append((run_label, d, int(s), v))
        if args.verbose: print(f"[ok] {run_label}: {len(vals)} points")

    if not steps_vals:
        sys.exit("Found event files but no matching tag values.")

    # Save plots
    save_plot(steps_vals, "PPO training – ep_rew_mean (raw)",
              "Average episode reward", args.out_prefix + "_raw.png", use_smooth=False)
    save_plot(steps_vals, "PPO training – ep_rew_mean (EMA α={})".format(args.smooth_alpha),
              "Average episode reward", args.out_prefix + "_smooth.png",
              use_smooth=True, alpha=args.smooth_alpha)

    # Save CSV
    csv_path = args.out_prefix + ".csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    print(f"Saved: {args.out_prefix}_raw.png, {args.out_prefix}_smooth.png, {csv_path}")

if __name__ == "__main__":
    main()
