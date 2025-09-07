# rl/eval_ppo_collect.py
from __future__ import annotations
import os, re, glob, argparse, csv
from pathlib import Path
import yaml

try:
    import gymnasium as gym  # noqa
except Exception:
    import gym as gym  # type: ignore

from stable_baselines3 import PPO
from rl.make_env import make_env  # uses your training-compatible env/wrappers


def read_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def resolve_model_path(p: str) -> str:
    p = Path(p)
    if p.is_file():
        return str(p)
    if p.suffix.lower() != ".zip":
        z = p.with_suffix(p.suffix + ".zip")
        if z.is_file():
            return str(z)
    if p.is_dir():
        zips = sorted(glob.glob(str(p / "*.zip")))
        if len(zips) == 1:
            return zips[0]
    parent = p if p.is_dir() else p.parent
    avail = "\n  - " + "\n  - ".join(sorted(glob.glob(str(parent / "*.zip"))))
    raise FileNotFoundError(f"Model not found from '{p}'. Available near {parent}:{avail}")

def infer_run_name(model_path: str) -> str:
    name = Path(model_path).name.lower()
    if "best_model" in name:
        return "ppo_best"
    m = re.search(r"_(\d+)_steps(?:\.zip)?$", name)
    return f"ppo_{m.group(1)}" if m else "ppo_eval"

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def get_conn(env):
    """
    Return the SUMO TraCI connection used by SUMO-RL.
    Works across minor version differences.
    """
    cand = [
        getattr(getattr(env, "unwrapped", env), "sumo", None),
        getattr(env, "sumo", None),
        getattr(env, "_sumo", None),
    ]
    for c in cand:
        if c is not None:
            return c
    return None



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="rl/env_config.yaml")
    ap.add_argument("--model", required=True)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--out-root", default="runs/eval")
    ap.add_argument("--full-day", action="store_true")
    ap.add_argument("--begin", type=int, default=None)
    ap.add_argument("--seconds", type=int, default=None)
    ap.add_argument("--minutes", type=int, default=None)
    ap.add_argument("--route-file", default=None)
    args = ap.parse_args()

    cfg = read_yaml(args.config)
    sumo = cfg["sumo"]
    episode = cfg.get("episode", {})
    step_length = int(sumo.get("step_length", 1))

    # timing (we still set a nominal window for the env, but we’ll reconstruct arrivals)
    if args.full_day:
        begin_time, num_seconds = 0, 86_400
    else:
        begin_time = int(args.begin if args.begin is not None else episode.get("begin_time", 0))
        if args.seconds is not None:
            num_seconds = int(args.seconds)
        elif args.minutes is not None:
            num_seconds = int(args.minutes) * 60
        else:
            num_seconds = int(episode.get("num_seconds", 3600))

    # outputs
    model_path = resolve_model_path(args.model)
    run_name = args.run_name or infer_run_name(model_path)
    outdir = os.path.join(args.out_root, run_name + "_collect")
    ensure_dir(outdir)
    veh_csv = os.path.join(outdir, "vehicles.csv")
    net_csv = os.path.join(outdir, "network_timeseries.csv")

    # env (for evaluation)
    env = make_env(
        args.config,
        for_training=False,
        full_day=args.full_day,
        begin_override=begin_time,
        duration_override=num_seconds,
    )

    # load policy
    model = PPO.load(model_path)

    # IMPORTANT: reset first -> starts SUMO and creates the TraCI handle
    obs, info = env.reset()

    # now retrieve the connection
    conn = get_conn(env)
    if conn is None:
        raise SystemExit("Could not access SUMO TraCI connection after reset().")

    last_t = conn.simulation.getTime()

    # per-vehicle state we maintain
    present_prev = set(conn.vehicle.getIDList())
    depart_time = {vid: last_t for vid in present_prev}  # if any vehicles already exist
    wait = {vid: 0.0 for vid in present_prev}
    was_stopped = {vid: False for vid in present_prev}
    stops = {vid: 0 for vid in present_prev}

    finished_rows = []
    net_rows = []

    done = False
    truncated = False

    while not (done or truncated):
        # policy action at decision point
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)

        # SUMO time after the internal multi-steps
        t = conn.simulation.getTime()
        dt = max(0.0, t - last_t)  # seconds advanced inside SUMO between our samplings

        # current active vehicles
        present_now = set(conn.vehicle.getIDList())

        # reconstruct departed/arrived between samples
        appeared = present_now - present_prev
        disappeared = present_prev - present_now

        # estimate depart times for newly appeared as t - dt (best we can without per-step sampling)
        for vid in appeared:
            depart_time[vid] = t - dt
            wait[vid] = 0.0
            was_stopped[vid] = False
            stops[vid] = 0

        # per-vehicle wait & stop counting for those present now
        # (batch speeds; avoid repeated TraCI calls)
        # If fleet is large, you can sample a subset or vectorize, but this is fine for evaluation.
        for vid in present_now:
            try:
                speed = conn.vehicle.getSpeed(vid)
            except Exception:
                # if the vehicle disappeared within this sampling instant, skip
                continue
            stopped = speed < 0.1
            if stopped and dt > 0:
                wait[vid] = wait.get(vid, 0.0) + dt
            if stopped and not was_stopped.get(vid, False):
                stops[vid] = stops.get(vid, 0) + 1
            was_stopped[vid] = stopped

        # finalize arrivals (disappeared)
        for vid in disappeared:
            d = depart_time.pop(vid, None)
            w = wait.pop(vid, 0.0)
            s = stops.pop(vid, 0)
            was_stopped.pop(vid, None)
            if d is not None:
                finished_rows.append({
                    "veh_id": vid,
                    "depart_s": d,
                    "arrival_s": t,
                    "travel_time_s": t - d,
                    "acc_wait_s": w,
                    "stops": s,
                })

        # network snapshot at this sampling instant
        # note: these are exact for the current sim time t
        n_active = len(present_now)
        # simple queue proxy: count stopped vehicles now
        # (exact: query edges halting, but per-veh is ok)
        halted = 0
        speed_sum = 0.0
        for vid in present_now:
            try:
                sp = conn.vehicle.getSpeed(vid)
            except Exception:
                continue
            speed_sum += sp
            if sp < 0.1:
                halted += 1
        mean_speed = (speed_sum / n_active) if n_active else 0.0

        net_rows.append({
            "time": t,
            "active_veh": n_active,
            "total_queue": halted,
            "mean_speed": mean_speed,
        })

        # update memory
        present_prev = present_now
        last_t = t

    # close env/SUMO
    env.close()

    # write CSVs
    with open(veh_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["veh_id","depart_s","arrival_s","travel_time_s","acc_wait_s","stops"])
        w.writeheader()
        w.writerows(finished_rows)

    with open(net_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["time","active_veh","total_queue","mean_speed"])
        w.writeheader()
        w.writerows(net_rows)

    print("✅ Evaluation complete (collector, reconstructed events). Files written:")
    print(" -", veh_csv)
    print(" -", net_csv)


if __name__ == "__main__":
    main()
