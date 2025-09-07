# rl/eval_unified.py
from __future__ import annotations
import os, argparse, subprocess, csv, statistics as stats
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import xml.etree.ElementTree as ET
import tempfile
import yaml

# SB3 is only needed for PPO mode
try:
    from stable_baselines3 import PPO
except Exception:
    PPO = None

from rl.make_env import make_env


# --------------------
# Utilities
# --------------------

def hms_to_s(hms: str) -> int:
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
    for c in [getattr(getattr(env, "unwrapped", env), "sumo", None),
              getattr(env, "sumo", None),
              getattr(env, "_sumo", None)]:
        if c is not None: return c
    return None


# --------------------
# TraCI helpers (PPO)  — ROBUST PATCH
# --------------------

def _get_phases_for_program(conn, tls_id: str, program_id: str):
    """
    Return the list of phases for a specific program_id of a TLS.
    If the program_id isn't found, return an empty list (caller decides what to do).
    """
    try:
        defs = conn.trafficlight.getCompleteRedYellowGreenDefinition(tls_id)
        for d in defs:
            if getattr(d, "programID", None) == program_id:
                return d.getPhases()
    except Exception:
        pass
    return []

def _ensure_program(conn, tls_id: str, target: str = "0"):
    """
    Make sure the TLS is currently running the 'target' program.
    """
    try:
        if conn.trafficlight.getProgram(tls_id) != target:
            conn.trafficlight.setProgram(tls_id, target)
    except Exception:
        pass

def force_program0(conn) -> None:
    """Put every TLS on program '0' if available; otherwise leave as-is."""
    for tid in conn.trafficlight.getIDList():
        _ensure_program(conn, tid, "0")

def manual_switch_all(conn) -> None:
    """
    Advance every TLS exactly one phase, but ONLY on program '0', and ONLY if that program
    has more than one phase. This avoids errors like:
      'The phase index 1 is not in the allowed range [0,0]'.
    """
    for tid in conn.trafficlight.getIDList():
        try:
            # 1) Ensure we are on program '0' right now (avoid transient 'online' program)
            _ensure_program(conn, tid, "0")

            # 2) Fetch phase list for program '0'
            phases = _get_phases_for_program(conn, tid, "0")
            if len(phases) <= 1:
                # Nothing to switch (defensive: skip single-phase programs)
                continue

            # 3) Advance phase within that phase list
            p = conn.trafficlight.getPhase(tid)
            next_p = (p + 1) % len(phases)
            conn.trafficlight.setPhase(tid, next_p)
        except Exception:
            # If a TLS is in a transient state this tick, we just skip; next tick will retry.
            pass


# --------------------
# KPI helpers (shared)
# --------------------

def write_csv(path: Path, header: List[str], rows: List[Dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)

def compute_kpis_from_vehicles_and_net(
    vehicles_csv: Optional[Path],
    net_csv: Optional[Path],
) -> Dict[str, float]:
    """
    Compute unified KPIs:
      - throughput (#finished trips)
      - travel_time_s mean/median
      - acc_wait_s mean/median
      - stops mean
      - queue_mean, queue_p95, queue_max
      - mean_speed_mean
    """
    kt: Dict[str, float] = {}
    # per-trip stats
    trips = []
    if vehicles_csv and vehicles_csv.exists():
        with open(vehicles_csv, "r", encoding="utf-8") as f:
            r = csv.DictReader(f)
            for row in r:
                try:
                    trips.append({
                        "travel_time_s": float(row.get("travel_time_s", "nan")),
                        "acc_wait_s": float(row.get("acc_wait_s", "nan")),
                        "stops": float(row.get("stops", "nan")),
                    })
                except Exception:
                    pass

    kt["throughput"] = float(len(trips)) if trips else 0.0
    if trips:
        tt = [t["travel_time_s"] for t in trips if t["travel_time_s"] == t["travel_time_s"]]
        wt = [t["acc_wait_s"] for t in trips if t["acc_wait_s"] == t["acc_wait_s"]]
        sp = [t["stops"] for t in trips if t["stops"] == t["stops"]]
        if tt:
            kt["travel_time_mean"] = float(stats.fmean(tt))
            kt["travel_time_median"] = float(stats.median(tt))
        if wt:
            kt["waiting_time_mean"] = float(stats.fmean(wt))
            kt["waiting_time_median"] = float(stats.median(wt))
        if sp:
            kt["stops_mean"] = float(stats.fmean(sp))

    # network time series stats
    qs, vs = [], []
    if net_csv and net_csv.exists():
        with open(net_csv, "r", encoding="utf-8") as f:
            r = csv.DictReader(f)
            for row in r:
                try:
                    qs.append(float(row.get("total_queue", "nan")))
                    vs.append(float(row.get("mean_speed", "nan")))
                except Exception:
                    pass
    qs = [q for q in qs if q == q]
    vs = [v for v in vs if v == v]

    if qs:
        qs_sorted = sorted(qs)
        kt["queue_mean"] = float(stats.fmean(qs))
        kt["queue_p95"] = float(qs_sorted[max(0, int(0.95 * (len(qs_sorted)-1)))])
        kt["queue_max"] = float(max(qs))
    if vs:
        kt["mean_speed_mean"] = float(stats.fmean(vs))

    return kt


# --------------------
# Webster (pure SUMO)
# --------------------

def run_webster(
    sumocfg_path: str,
    out_root: Path,
    begin_s: Optional[int],
    end_s: Optional[int],
    gui: bool,
    compute_kpis: bool,
) -> Tuple[Optional[Path], Optional[Path], Optional[Path], Optional[Path]]:
    """
    Run a fixed-time Webster scenario using SUMO/SUMO-GUI, dump XML, convert to CSV, compute KPIs.
    Returns (tripinfo_xml, summary_xml, queue_xml, kpis_csv).
    """
    ensure_dir(out_root)
    sumo_bin = os.environ.get("SUMO_BINARY") or ("sumo-gui" if gui else "sumo")

    tripinfo = out_root / "tripinfo.xml"
    summary  = out_root / "summary.xml"
    queue    = out_root / "queue.xml"

    cmd = [
        sumo_bin,
        "-c", sumocfg_path,
        "--tripinfo-output", str(tripinfo),
        "--summary-output",  str(summary),
        "--queue-output",    str(queue),
        "--no-step-log", "true",
        "--duration-log.disable", "true",
    ]
    if begin_s is not None:
        cmd += ["--begin", str(begin_s)]
    if end_s is not None:
        cmd += ["--end", str(end_s)]

    print("[webster] launching:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print("[webster] ✅ finished.")

    # Convert tripinfo.xml -> vehicles.csv (veh_id, depart_s, arrival_s, travel_time_s, acc_wait_s, stops)
    veh_csv = out_root / "vehicles.csv"
    try:
        rows = []
        for ev in ET.parse(tripinfo).getroot().iter("tripinfo"):
            rows.append({
                "veh_id": ev.get("id", ""),
                "depart_s": ev.get("depart", ""),
                "arrival_s": ev.get("arrival", ""),
                "travel_time_s": ev.get("duration", ""),
                "acc_wait_s": ev.get("waitingTime", ev.get("timeLoss", "0")),  # fallback
                "stops": ev.get("departDelay", "0"),  # tripinfo has no stops; keep 0 unless you output it elsewhere
            })
        write_csv(veh_csv, ["veh_id","depart_s","arrival_s","travel_time_s","acc_wait_s","stops"], rows)
    except Exception as e:
        print("[webster] tripinfo->CSV skipped:", e)
        veh_csv = None

    # Convert summary.xml + queue.xml -> network_timeseries.csv (time, active_veh, total_queue, mean_speed)
    net_csv = out_root / "network_timeseries.csv"
    try:
        # Build time->queue from queue.xml (sum halting over edges per timestep)
        t2queue: Dict[str, float] = {}
        try:
            for step in ET.parse(queue).getroot().iter("timestep"):
                t = step.get("time")
                qsum = 0.0
                for edge in step:
                    q = edge.get("halted") or edge.get("halting") or edge.get("waiting") or "0"
                    try: qsum += float(q)
                    except: pass
                t2queue[t] = qsum
        except Exception:
            pass

        rows = []
        root = ET.parse(summary).getroot()
        for step in root.iter("step"):
            t = step.get("time")
            active = step.get("running") or step.get("vehicles") or "0"
            mean_speed = step.get("speed") or step.get("meanSpeed") or "0"
            q = t2queue.get(t, "")
            rows.append({"time": t, "active_veh": active, "total_queue": q, "mean_speed": mean_speed})
        write_csv(net_csv, ["time","active_veh","total_queue","mean_speed"], rows)
    except Exception as e:
        print("[webster] summary/queue->CSV skipped:", e)
        net_csv = None

    kpis_csv = None
    if compute_kpis:
        kpis = compute_kpis_from_vehicles_and_net(veh_csv, net_csv)
        kpis_csv = out_root / "kpis.csv"
        write_csv(kpis_csv, list(kpis.keys()), [kpis])

    return (tripinfo, summary, queue, kpis_csv)


# --------------------
# PPO (SUMO-RL + TraCI)
# --------------------

def run_ppo(
    cfg_path: str,
    model_path: str,
    out_root: Path,
    begin_s: int,
    end_s: int,
    gui: bool,
    manual_control: bool,
    compute_kpis: bool,
) -> Tuple[Path, Path, Optional[Path]]:
    """
    PPO-controlled evaluation with reliable TraCI switching.
    Writes vehicles.csv + network_timeseries.csv and optional kpis.csv.
    Returns (vehicles_csv, net_csv, kpis_csv).
    """
    if PPO is None:
        raise SystemExit("stable-baselines3 not available. Install it to run --mode ppo.")

    ensure_dir(out_root)

    # Force GUI via a temp config if requested
    cfg_to_use = cfg_path
    if gui:
        cfg = load_yaml(cfg_path)
        cfg.setdefault("misc", {})["use_gui"] = True
        tmp_dir = tempfile.mkdtemp(prefix="sumo_gui_cfg_")
        tmp_cfg = os.path.join(tmp_dir, "env_gui.yaml")
        write_yaml(cfg, tmp_cfg)
        cfg_to_use = tmp_cfg

    env = make_env(
        cfg_to_use,
        for_training=False,
        full_day=False,
        begin_override=begin_s,
        duration_override=(end_s - begin_s),
    )
    model = PPO.load(model_path, device="cpu")

    obs, info = env.reset()
    conn = get_traci(env)
    if conn is None:
        env.close()
        raise SystemExit("Could not access TraCI connection from env.")

    # Important: force program "0" so we don't sit in 'online'
    force_program0(conn)

    veh_csv = out_root / "vehicles.csv"
    net_csv = out_root / "network_timeseries.csv"
    with open(veh_csv, "w", newline="", encoding="utf-8") as f:
        wv = csv.DictWriter(f, fieldnames=["veh_id","depart_s","arrival_s","travel_time_s","acc_wait_s","stops"])
        wv.writeheader()
    with open(net_csv, "w", newline="", encoding="utf-8") as f:
        wn = csv.DictWriter(f, fieldnames=["time","active_veh","total_queue","mean_speed"])
        wn.writeheader()

    # Per-vehicle reconstruction
    last_t = int(conn.simulation.getTime())
    present_prev = set(conn.vehicle.getIDList())
    depart_time = {vid: last_t for vid in present_prev}
    wait = {vid: 0.0 for vid in present_prev}
    was_stopped = {vid: False for vid in present_prev}
    stops = {vid: 0 for vid in present_prev}

    done = False
    truncated = False

    while not (done or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)

        # Apply manual phase switch when our wrapper signals it
        if manual_control and info.get("internal_action") == 1:
            manual_switch_all(conn)

        t = int(conn.simulation.getTime())
        dt = max(0, t - last_t)

        # Update per-vehicle states
        present_now = set(conn.vehicle.getIDList())
        appeared = present_now - present_prev
        disappeared = present_prev - present_now

        for vid in appeared:
            depart_time[vid] = t - dt
            wait[vid] = 0.0
            was_stopped[vid] = False
            stops[vid] = 0

        for vid in present_now:
            try:
                sp = conn.vehicle.getSpeed(vid)
            except Exception:
                continue
            stopped = sp < 0.1
            if stopped and dt > 0:
                wait[vid] = wait.get(vid, 0.0) + dt
            if stopped and not was_stopped.get(vid, False):
                stops[vid] = stops.get(vid, 0) + 1
            was_stopped[vid] = stopped

        # finalize arrivals
        if disappeared:
            with open(veh_csv, "a", newline="", encoding="utf-8") as f:
                wv = csv.DictWriter(f, fieldnames=["veh_id","depart_s","arrival_s","travel_time_s","acc_wait_s","stops"])
                for vid in disappeared:
                    d = depart_time.pop(vid, None)
                    w = wait.pop(vid, 0.0)
                    s = stops.pop(vid, 0)
                    was_stopped.pop(vid, None)
                    if d is not None:
                        wv.writerow({
                            "veh_id": vid,
                            "depart_s": d,
                            "arrival_s": t,
                            "travel_time_s": t - d,
                            "acc_wait_s": w,
                            "stops": s,
                        })

        # network snapshot
        n_active = len(present_now)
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

        with open(net_csv, "a", newline="", encoding="utf-8") as f:
            wn = csv.DictWriter(f, fieldnames=["time","active_veh","total_queue","mean_speed"])
            wn.writerow({"time": t, "active_veh": n_active, "total_queue": halted, "mean_speed": mean_speed})

        present_prev = present_now
        last_t = t

    env.close()
    print("[ppo] ✅ finished.")
    kpis_csv = None
    if compute_kpis:
        kpis = compute_kpis_from_vehicles_and_net(veh_csv, net_csv)
        kpis_csv = out_root / "kpis.csv"
        write_csv(kpis_csv, list(kpis.keys()), [kpis])

    return (veh_csv, net_csv, kpis_csv)


# --------------------
# CLI
# --------------------

def main():
    ap = argparse.ArgumentParser(
        description="Unified evaluator: Webster or PPO; choose interval/full-day; GUI/headless; TraCI control; CSVs + KPIs."
    )
    ap.add_argument("--mode", choices=["webster", "ppo"], required=True, help="Controller to run.")
    ap.add_argument("--run-tag", default="eval_run", help="Folder under runs/eval/ for outputs.")

    # Time window
    ap.add_argument("--full-day", action="store_true", help="Run 24 hours (0..86400).")
    ap.add_argument("--begin", default=None, help="Begin time HH:MM:SS (ignored with --full-day).")
    ap.add_argument("--end", default=None, help="End time HH:MM:SS (ignored with --full-day).")

    # GUI
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--gui", action="store_true", help="Run with SUMO-GUI.")
    g.add_argument("--no-gui", action="store_true", help="Run headless (sumo).")

    # Paths
    ap.add_argument("--sumocfg", default="sumo/webster24h.sumocfg", help="[webster] Path to .sumocfg.")
    ap.add_argument("--config", default="rl/env_config.yaml", help="[ppo] YAML for SUMO-RL env.")
    ap.add_argument("--model", default="", help="[ppo] Path to PPO .zip.")

    # PPO TraCI control
    ap.add_argument("--manual-control", action="store_true",
                    help="[ppo] Use TraCI manual phase switches when wrapper requests a switch.")

    # KPIs
    ap.add_argument("--kpis", action="store_true", help="Compute and save KPIs to kpis.csv.")

    args = ap.parse_args()

    # Resolve GUI default (headless by default)
    gui = True if args.gui else False
    if not args.gui and not args.no_gui:
        gui = False

    # Resolve times
    if args.full_day:
        begin_s, end_s = 0, 86_400
    else:
        if not args.begin or not args.end:
            raise SystemExit("Provide --begin and --end as HH:MM:SS, or use --full-day.")
        begin_s = hms_to_s(args.begin)
        end_s   = hms_to_s(args.end)
        if not (0 <= begin_s < end_s):
            raise SystemExit("Invalid time window: ensure 0 <= begin < end.")

    out_root = ensure_dir(Path("runs") / "eval" / args.run_tag)

    if args.mode == "webster":
        run_webster(
            sumocfg_path=args.sumocfg,
            out_root=out_root,
            begin_s=(None if args.full_day else begin_s),
            end_s=(None if args.full_day else end_s),
            gui=gui,
            compute_kpis=args.kpis,
        )
    else:
        if not args.model:
            raise SystemExit("--model is required for --mode ppo")
        run_ppo(
            cfg_path=args.config,
            model_path=args.model,
            out_root=out_root,
            begin_s=begin_s,
            end_s=end_s,
            gui=gui,
            manual_control=True if args.manual_control else True,  # default ON for safety
            compute_kpis=args.kpis,
        )

if __name__ == "__main__":
    main()
