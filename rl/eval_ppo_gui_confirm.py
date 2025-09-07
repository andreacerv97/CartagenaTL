from __future__ import annotations
import argparse, yaml
from pathlib import Path
from stable_baselines3 import PPO
from rl.make_env import make_env

def hms_to_s(hms: str) -> int:
    h, m, s = map(int, hms.split(":"))
    return h * 3600 + m * 60 + s

def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def get_traci(env):
    cand = [
        getattr(getattr(env, "unwrapped", env), "sumo", None),
        getattr(env, "sumo", None),
        getattr(env, "_sumo", None),
    ]
    return next((c for c in cand if c is not None), None)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="rl/env_config.yaml")
    ap.add_argument("--model", required=True)
    ap.add_argument("--t_warm", default="12:50:00")
    ap.add_argument("--t_start", default="13:00:00")
    ap.add_argument("--t_end",   default="14:00:00")
    ap.add_argument("--run_tag", default="ppo_gui_confirm")
    args = ap.parse_args()

    out_root = Path("runs/eval") / args.run_tag
    out_root.mkdir(parents=True, exist_ok=True)
    csv_path = out_root / "network_timeseries_1300_1400.csv"

    t_warm = hms_to_s(args.t_warm)
    t_start = hms_to_s(args.t_start)
    t_end   = hms_to_s(args.t_end)

    # Force GUI
    cfg = load_yaml(args.config)
    cfg.setdefault("misc", {})["use_gui"] = True
    tmp_cfg = out_root / "env_gui.yaml"
    with open(tmp_cfg, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)

    env = make_env(
        str(tmp_cfg),
        for_training=False,
        begin_override=t_warm,
        duration_override=(t_end - t_warm),
    )
    model = PPO.load(args.model, device="cpu")

    obs, info = env.reset()
    conn = get_traci(env)

    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("t,active_veh,total_queue,mean_speed\n")

    def sim_time(): return int(conn.simulation.getTime())

    # Warm-up to 13:00
    while sim_time() < t_start:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, _ = env.step(action)
        if term or trunc:
            break

    # Record 13:00–14:00
    while sim_time() < t_end:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, _ = env.step(action)
        t = sim_time()
        active = len(conn.vehicle.getIDList())
        queue = sum(conn.edge.getLastStepHaltingNumber(e) for e in conn.edge.getIDList())
        speed = conn.simulation.getMeanSpeed()
        with open(csv_path, "a", encoding="utf-8") as f:
            f.write(f"{t},{active},{queue},{speed:.4f}\n")
        if term or trunc:
            break

    env.close()
    print(f"✅ Interval CSV written: {csv_path}")

if __name__ == "__main__":
    main()
