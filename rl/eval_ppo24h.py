from __future__ import annotations
import os, re, glob, argparse, inspect
from pathlib import Path
import yaml

try:
    import gymnasium as gym  # noqa
except Exception:
    import gym as gym  # type: ignore

from stable_baselines3 import PPO
from sumo_rl.environment.env import SumoEnvironment
from rl.wrappers import DurationSchedulerForBinary, DiscretizeBoxAction


# ---------- helpers ----------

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

def build_output_flags(outdir: str) -> list[str]:
    os.makedirs(outdir, exist_ok=True)
    # use ABSOLUTE paths to avoid CWD issues
    outdir_abs = os.path.abspath(outdir)
    return [
        "--tripinfo-output", os.path.join(outdir_abs, "tripinfo.xml"),
        "--summary-output",  os.path.join(outdir_abs, "summary.xml"),
        "--queue-output",    os.path.join(outdir_abs, "queue.xml"),
        "--queue-output.period", "120",
        "--no-step-log", "true",
        "--no-warnings", "true",
    ]

def filter_ctor_kwargs(ctor, **kwargs) -> dict:
    sig = inspect.signature(ctor)
    allowed = set(sig.parameters.keys())
    return {k: v for k, v in kwargs.items() if k in allowed}

def inject_flags_before_reset(env, flags: list[str]) -> bool:
    """
    Inject flags into the SUMO command that the environment will execute on reset().
    Works across older SUMO-RL builds by trying several known attachment points.
    Returns True if we believe the injection succeeded.
    """
    base = getattr(env, "unwrapped", env)
    injected = False

    # A) Direct command list (most common)
    for attr in ("sumo_cmd", "_sumo_cmd"):
        cmd = getattr(base, attr, None)
        if isinstance(cmd, list):
            cmd.extend(flags)
            setattr(base, attr, cmd)
            injected = True

    # B) Helper methods exposed by some builds
    for attr in ("add_extra_cli", "add_sumo_cmd", "set_additional_args"):
        fn = getattr(base, attr, None)
        if callable(fn):
            try:
                fn(flags)
                injected = True
            except Exception:
                pass

    # C) As a last resort, stash on a known name some builds read later
    if not injected:
        try:
            setattr(base, "sumo_params", list(flags))
            injected = True
        except Exception:
            pass

    return injected


# ---------- env builder ----------

def build_env(net_file: str, route_file: str, step_len: int, min_green: int, yellow_time: int,
              begin_time: int, num_seconds: int, use_gui: bool) -> SumoEnvironment:
    desired = dict(
        net_file=net_file,
        route_file=route_file,
        use_gui=use_gui,
        begin_time=begin_time,
        num_seconds=num_seconds,
        min_green=min_green,
        yellow_time=yellow_time,
        delta_time=step_len,
        single_agent=True,
        # DO NOT pass seed or sumo_params here (older builds reject them)
    )
    ctor_kwargs = filter_ctor_kwargs(SumoEnvironment.__init__, **desired)
    print("[eval] ctor kwargs:", ctor_kwargs)
    env = SumoEnvironment(**ctor_kwargs)

    # Wrap actions exactly like training
    if isinstance(env.action_space, gym.spaces.Discrete) and env.action_space.n == 2:
        print("[eval] wrapping: DurationSchedulerForBinary aligned to delta_time")
        durations = list(range(int(max(10, min_green)), 60 + 1, int(max(1, step_len))))
        env = DurationSchedulerForBinary(env, durations_s=[float(d) for d in durations], delta_time=step_len)
        setattr(env, "_durations", [float(d) for d in durations])
    elif isinstance(env.action_space, gym.spaces.Box):
        print("[eval] wrapping: DiscretizeBoxAction (10..60, step 2.5)")
        env = DiscretizeBoxAction(env, 10.0, 60.0, step=2.5)
    else:
        raise TypeError(f"Unsupported base action space: {env.action_space}")

    return env


# ---------- rollout ----------

def run_episode(env: SumoEnvironment, model: PPO) -> None:
    # we inject flags BEFORE reset, so SUMO launches with them
    obs, info = env.reset()

    # print the exact command for verification
    base = getattr(env, "unwrapped", env)
    cmd = getattr(base, "sumo_cmd", None) or getattr(base, "_sumo_cmd", None)
    if cmd:
        print("[eval] SUMO command:\n ", " ".join(str(x) for x in cmd))

    done = False
    truncated = False
    steps = 0
    while not (done or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)
        steps += 1
    env.close()
    print(f"[eval] rollout finished in {steps} decisions.")


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="rl/env_config.yaml")
    ap.add_argument("--model", required=True)
    ap.add_argument("--route-file", default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--out-root", default="runs/eval")
    ap.add_argument("--full-day", action="store_true")
    ap.add_argument("--begin", type=int, default=None)
    ap.add_argument("--seconds", type=int, default=None)
    ap.add_argument("--minutes", type=int, default=None)
    ap.add_argument("--use-gui", action="store_true")
    args = ap.parse_args()

    cfg = read_yaml(args.config)
    sumo = cfg["sumo"]
    rl = cfg.get("rl", {})
    episode = cfg.get("episode", {})

    net_file = sumo["net_file"]
    route_file = args.route_file or sumo["route_file"]
    step_length = int(sumo.get("step_length", 5))
    min_green = int(rl.get("min_green", 10))
    yellow_time = int(rl.get("yellow_time", 3))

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

    model_path = resolve_model_path(args.model)
    run_name = args.run_name or infer_run_name(model_path)
    outdir = os.path.join(args.out_root, run_name)
    flags = build_output_flags(outdir)

    # 1) Build env WITHOUT extra flags in ctor
    env = build_env(
        net_file=net_file,
        route_file=route_file,
        step_len=step_length,
        min_green=min_green,
        yellow_time=yellow_time,
        begin_time=begin_time,
        num_seconds=num_seconds,
        use_gui=bool(args.use_gui or sumo.get("use_gui", False)),
    )
    # 2) Inject flags directly onto the command used by reset()
    ok = inject_flags_before_reset(env, flags)
    if not ok:
        print("[eval][warn] Could not inject output flags pre-reset; outputs may not be produced.")

    # 3) Load model and run
    model = PPO.load(model_path)
    run_episode(env, model)

    # 4) Verify files exist
    trip = os.path.join(outdir, "tripinfo.xml")
    summ = os.path.join(outdir, "summary.xml")
    queu = os.path.join(outdir, "queue.xml")
    missing = [p for p in (trip, summ, queu) if not os.path.isfile(p)]
    if missing:
        raise SystemExit(
            "❌ Output XML not found where expected:\n  " + "\n  ".join(missing) +
            "\n> Check the printed SUMO command above — it MUST contain "
            "--tripinfo-output/--summary-output/--queue-output pointing to this run's folder.\n"
            "> If it does not, paste that command here and we will adapt the injector."
        )

    print("✅ Evaluation complete. Files written:")
    print(" -", trip)
    print(" -", summ)
    print(" -", queu)


if __name__ == "__main__":
    main()

