# rl/phase_probe.py
from __future__ import annotations
from rl.make_env import make_env  # package import; run with: python -m rl.phase_probe

TLS_ID = "maristas"   # change to one of your busy TLS ids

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

def main():
    # 13:00–13:05 window (you can adjust later)
    begin = 13*3600
    dur   = 5*60

    env = make_env("rl/env_config.yaml", for_training=False,
                   full_day=False, begin_override=begin, duration_override=dur)
    obs, info = env.reset()

    conn = get_traci(env)
    assert conn is not None, "No TraCI handle after reset()."

    # Print the active program and current phase at this TLS
    print("TLS:", TLS_ID)
    print("Active program at reset:", conn.trafficlight.getProgram(TLS_ID))
    print("Initial phase:", conn.trafficlight.getPhase(TLS_ID))

    # The wrapped action is a duration index. We alternate 10s / 15s so the wrapper will send
    # many KEEP (0) followed by one SWITCH (1) internally on each cycle.
    for step_i in range(40):
        a = step_i % 2   # alternate between two duration choices
        obs, r, term, trunc, info = env.step(a)

        t = int(conn.simulation.getTime())
        phase = conn.trafficlight.getPhase(TLS_ID)
        print(f"t={t:5d}s | chosen_duration_idx={a} | internal_action={info.get('internal_action')} | phase={phase}")
        if term or trunc:
            break

    env.close()

if __name__ == "__main__":
    main()
