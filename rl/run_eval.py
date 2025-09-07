# rl/run_eval.py
from __future__ import annotations
import os
import argparse
import subprocess
from pathlib import Path
import tempfile
import yaml

import numpy as np

try:
    from stable_baselines3 import PPO
except Exception:
    PPO = None  # only required for --mode ppo

from rl.make_env import make_env

# ---------- Utilities ----------

def hms_to_s(hms: str) -> int:
    """HH:MM:SS -> seconds (int)"""
    h, m, s = map(int, hms.split(":"))
    return h * 3600 + m * 60 + s

def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p

def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def write_yaml(obj: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False)

def get_traci(env):
    cand = [
        getattr(getattr(env, "unwrapped", env), "sumo", None),
        getattr(env, "sumo", None),
        getattr(env, "_sumo", None),
    ]
    for c in cand:
        if c is not None:
            return c
    return None

# ---------- Webster (pure SUMO) ----------

def run_webster(
    sumocfg_path: str,
    out_root: Path,
    begin_s: int | None,
    end_s: int | None,
    gui: bool,
):
    """
    Runs SUMO/SUMO-GUI on the given .sumocfg (your Webster baseline).
    Adds begin/end overrides if provided and writes standard XML outputs.
    """
    ensure_dir(out_root)
    # Choose binary
    sumo_bin = os.environ.get("SUMO_BINARY")
    if not sumo_bin:
        sumo_bin = "sumo-gui" if gui else "sumo"

    # Output files
    tripinfo = out_root / "tripinfo.xml"
    summary  = out_root / "summary.xml"
    queue    = out_root / "queue.xml"

    # Build command
    cmd = [
        sumo_bin,
        "-c", sumocfg_path,
        "--tripinfo-output", str(tripinfo),
        "--summary-output", str(summary),
        "--queue-output", str(queue),
        "--no-step-log", "true",
        "--duration-log.disable", "true",
    ]
    if begin_s is not None:
        cmd += ["--begin", str(begin_s)]
    if end_s is not None:
        cmd += ["--end", str(end_s)]

    print("[webster] launching:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print("✅ Webster run finished.")
    print("   Outputs:")
    print("   -", tripinfo)
    print("   -", summary)
    print("   -", queue)

# ---------- PPO (SUMO-RL) with collector ----------

def run_ppo(
    cfg_path: str,
    model_path: str,
    out_root: Path,
    begin_s: int,
    duration_s: int,
    gui: bool,
    collect_csv: bool = True,
):
    """
    Runs PPO-controlled evaluation window using your wrappers and TraCI collector.
    Produces network_timeseries.csv (and can be extended to vehicles.csv).
    """
    if PPO is None:
        raise SystemExit("stable-baselines3 not available. Install it to run --mode ppo.")

    ensure_dir(out_root)

    # Optionally force GUI by cloning YAML
    cfg_to_use = cfg_path
    if gui:
        cfg = load_yaml(cfg_path)
        cfg.setdefault("misc", {})["use_gui"] = True
        tmp_dir = tempfile.mkdtemp(prefix="sumo_gui_cfg_")
        tmp_cfg = os.path.join(tmp_dir, "env_gui.yaml")
        write_yaml(cfg, tmp_cfg)
        cfg_to_use = tmp_cfg
        print(f"[ppo] Forcing GUI via temp config: {cfg_to_use}")

    # Build eval env
    env = make_env(
        cfg_to_use,
        for_training=False,
        full_day=False,
        begin_override=begin_s,
        duration_override=duration_s,
    )

    # Load PPO policy
    model = PPO.load(model_path, device="cpu")

    # Start simulation
    obs, info = env.reset()
    conn = get_traci(env)
    if conn is None:
        env.close()
        raise SystemExit("Could not access TraCI connection from env.")

    # CSV
    net_csv = out_root / "network_timeseries.csv"
    if collect_csv:
        with open(net_csv, "w", encoding="utf-8") as f:
            f.write("time,active_veh,total_queue,mean_speed\n")

    # Time helpers
    t0 = int(conn.simulation.getTime())
    t_end = t0 + duration_s
    def now() -> int: return int(conn.simulation.getTime())

    # Loop
    while now() < t_end:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, _ = env.step(action)

        if collect_csv:
            t = now()
            try:
                active = len(conn.vehicle.getIDList())
            except Exception:
                active = 0
            try:
                q = 0
                for e in conn.edge.getIDList():
                    q += conn.edge.getLastStepHaltingNumber(e)
            except Exception:
                q = 0
            try:
                v = float(conn.simulation.getMeanSpeed())
            except Exception:
                v = 0.0
            with open(net_csv, "a", encoding="utf-8") as f:
                f.write(f"{t},{active},{q},{v:.4f}\n")

        if term or trunc:
            break

    env.close()
    print("✅ PPO eval finished.")
    if collect_csv:
        print("   -", net_csv)

# ---------- CLI ----------

def main():
    ap = argparse.ArgumentParser(
        description="Unified evaluator: choose interval/full-day, GUI, and model (webster or ppo)."
    )
    ap.add_argument("--mode", choices=["webster", "ppo"], required=True,
                    help="Which controller to run SUMO with.")
    ap.add_argument("--run-tag", default="eval_run",
                    help="Folder name under runs/eval/ for outputs.")

    # Time window
    ap.add_argument("--full-day", action="store_true",
                    help="Run 24 hours (0..86400). Overrides --begin/--end.")
    ap.add_argument("--begin", default=None,
                    help="Begin time (HH:MM:SS). Ignored with --full-day.")
    ap.add_argument("--end", default=None,
                    help="End time (HH:MM:SS). Ignored with --full-day.")

    # GUI
    gui_group = ap.add_mutually_exclusive_group()
    gui_group.add_argument("--gui", action="store_true", help="Run with sumo-gui.")
    gui_group.add_argument("--no-gui", action="store_true", help="Run headless (sumo).")

    # Paths
    ap.add_argument("--config", default="rl/env_config.yaml",
                    help="YAML config used by RL env (and to discover files if needed).")
    ap.add_argument("--sumocfg", default="sumo/webster24h.sumocfg",
                    help="[webster] Path to .sumocfg for the baseline.")
    ap.add_argument("--model", default="",
                    help="[ppo] Path to PPO .zip (required for --mode ppo).")

    args = ap.parse_args()

    # GUI toggle
    gui = True if args.gui else False
    if not args.gui and not args.no_gui:
        # default to headless unless explicitly requested
        gui = False

    # Time resolution
    if args.full_day:
        begin_s, end_s = 0, 86_400
    else:
        if not args.begin or not args.end:
            raise SystemExit("Provide --begin and --end as HH:MM:SS, or use --full-day.")
        begin_s = hms_to_s(args.begin)
        end_s   = hms_to_s(args.end)
        if not (0 <= begin_s < end_s):
            raise SystemExit("Invalid time window: ensure 0 <= begin < end.")
    duration_s = end_s - begin_s

    out_root = ensure_dir(Path("runs") / "eval" / args.run_tag)

    if args.mode == "webster":
        run_webster(
            sumocfg_path=args.sumocfg,
            out_root=out_root,
            begin_s=begin_s if not args.full_day else None,  # let full-day be config default if any
            end_s=end_s if not args.full_day else None,
            gui=gui,
        )

    elif args.mode == "ppo":
        if not args.model:
            raise SystemExit("--model is required for --mode ppo")
        run_ppo(
            cfg_path=args.config,
            model_path=args.model,
            out_root=out_root,
            begin_s=begin_s,
            duration_s=duration_s,
            gui=gui,
        )

if __name__ == "__main__":
    main()
