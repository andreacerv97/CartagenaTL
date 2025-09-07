# rl/plot_tb_metrics.py
import argparse, os, glob, csv, sys
import numpy as np
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing import event_accumulator

DEFAULT_TAGS = [
    "rollout/ep_rew_mean",
    "rollout/ep_len_mean",
    "train/value_loss",
    "train/policy_gradient_loss",
    "train/entropy_loss",
    "train/approx_kl",
    "train/clip_fraction",
    "train/explained_variance",
]

def find_event_dirs(root, pattern="**"):
    cand = sorted(glob.glob(os.path.join(root, pattern), recursive=True))
    dirs = set()
    for c in cand:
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

def plot_and_save(steps_vals, title, ylabel, out_path, smooth_alpha=None):
    plt.figure(figsize=(8, 4.5), dpi=150)
    for run_label, (steps, vals) in steps_vals.items():
        if smooth_alpha is None:
            y = vals
            label = run_label
        else:
            y = ema(vals, smooth_alpha)
            label = f"{run_label}"
        plt.plot(steps, y, label=label)
    plt.xlabel("Timesteps")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

def safe_name(tag):
    return tag.replace("/", "_")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/training")
    ap.add_argument("--run-glob", default="**/tb/**")
    ap.add_argument("--tags", nargs="*", default=DEFAULT_TAGS, help="TensorBoard scalar tags to export")
    ap.add_argument("--out-dir", default="results/figures")
    ap.add_argument("--smooth-alpha", type=float, default=0.9)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    event_dirs = find_event_dirs(args.root, args.run_glob)
    if not event_dirs:
        sys.exit(f"No TensorBoard event files under: {os.path.join(args.root, args.run_glob)}")

    for tag in args.tags:
        steps_vals = {}
        rows = [("run","logdir","step","value_raw")]
        for d in event_dirs:
            run_label = d.replace("\\","/").split("/")[-2]
            try:
                steps, vals = load_scalar(d, tag)
            except Exception as e:
                if args.verbose: print(f"[skip {tag}] {d}: {e}")
                continue
            steps_vals[run_label] = (steps, vals)
            for s, v in zip(steps, vals):
                rows.append((run_label, d, int(s), v))

        if not steps_vals:
            if args.verbose: print(f"[warn] No data for tag '{tag}'")
            continue

        base = os.path.join(args.out_dir, safe_name(tag))
        # RAW plot
        plot_and_save(steps_vals, f"{tag} (raw)", tag, base + "_raw.png", smooth_alpha=None)
        # SMOOTH plot
        plot_and_save(steps_vals, f"{tag} (EMA α={args.smooth_alpha})",
                      tag, base + "_smooth.png", smooth_alpha=args.smooth_alpha)
        # CSV
        with open(base + ".csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)

        print(f"[ok] {tag} → {base}_raw.png, {base}_smooth.png, {base}.csv")

if __name__ == "__main__":
    main()
