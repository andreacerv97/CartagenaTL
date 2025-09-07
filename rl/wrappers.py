# rl/wrappers.py
from __future__ import annotations

try:
    import gymnasium as gym
except Exception:  # fallback if gymnasium not present
    import gym as gym  # type: ignore

import numpy as np


class DiscretizeBoxAction(gym.ActionWrapper):
    """
    Map a scalar Box([min,max]) action to Discrete choices with fixed step.
    Resulting action space is Discrete(n) with values {min, min+step, ..., max}.
    """
    def __init__(self, env: gym.Env, min_val: float, max_val: float, step: float):
        super().__init__(env)
        if not isinstance(env.action_space, gym.spaces.Box):
            raise TypeError(
                "DiscretizeBoxAction needs an underlying Box action space. "
                f"Got: {type(env.action_space)}"
            )
        if env.action_space.shape not in [(1,), ()]:
            raise ValueError(
                "Expected scalar Box action (shape (1,) or ()). "
                f"Got shape: {env.action_space.shape}"
            )
        self._vals = np.round(np.arange(min_val, max_val + 1e-9, step), 2)
        self.action_space = gym.spaces.Discrete(len(self._vals))

    def action(self, act_idx: int):
        # Map discrete index to scalar value and clip to original bounds.
        val = np.array([self._vals[int(act_idx)]], dtype=np.float32)
        low, high = self.env.action_space.low, self.env.action_space.high
        return np.clip(val, low, high)


class WarmupMaskingWrapper(gym.Wrapper):
    """
    Masks rewards during the first `warmup_seconds` of each episode.
    Adds info['in_warmup'] flag. Assumes env steps advance by `delta_time` seconds.
    """
    def __init__(self, env: gym.Env, warmup_seconds: int, delta_time: int = 1):
        super().__init__(env)
        self.warmup_seconds = int(warmup_seconds)
        self.delta_time = int(delta_time)
        self._elapsed = 0

    def reset(self, **kwargs):
        self._elapsed = 0
        obs, info = self.env.reset(**kwargs)
        info = dict(info or {})
        info["in_warmup"] = True if self.warmup_seconds > 0 else False
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._elapsed += self.delta_time
        info = dict(info or {})
        in_warm = self._elapsed <= self.warmup_seconds
        info["in_warmup"] = in_warm
        if in_warm:
            reward = 0.0
        return obs, reward, terminated, truncated, info


# ---- Reward mixer (scaled) ---------------------------------
class RewardMixer(gym.Wrapper):
    """
    Replace the env reward with: r = - scale * (alpha * Q + beta * W)

    Q, W are read from the env's info dict if available; otherwise we fall back
    to the original reward and just scale it. This keeps things robust across
    SUMO-RL versions.
    """
    def __init__(self, env: gym.Env, alpha: float = 1.0, beta: float = 1.0, scale: float = 1.0):
        super().__init__(env)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.scale = float(scale)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # Try to get totals from info (common SUMO-RL keys vary, so we check several)
        q_keys = ("total_queue", "queue", "system_total_queue", "sum_queue")
        w_keys = ("total_waiting", "waiting", "system_total_waiting", "sum_wait")

        Q = None
        W = None
        for k in q_keys:
            if k in info and info[k] is not None:
                Q = float(info[k])
                break
        for k in w_keys:
            if k in info and info[k] is not None:
                W = float(info[k])
                break

        if Q is not None and W is not None:
            mixed = -(self.alpha * Q + self.beta * W)
            reward = self.scale * mixed
        else:
            # Fallback: just scale the env reward (still reduces magnitude)
            reward = self.scale * float(reward)

        return obs, reward, terminated, truncated, info


# --- Append to rl/wrappers.py ---

class DurationSchedulerForBinary(gym.ActionWrapper):
    """
    Expose Discrete(K) durations to the agent while controlling an underlying
    Discrete(2) env (0=keep, 1=switch). Each chosen duration is enforced by
    sending 'keep' for (duration/delta_time - 1) steps and 'switch' on the last.

    Assumptions:
      - Underlying env action_space is Discrete(2) with 0=keep, 1=switch.
      - delta_time is the env decision interval in seconds.
      - durations are multiples of delta_time (we validate this).
    """
    def __init__(self, env: gym.Env, durations_s: list[float], delta_time: int):
        super().__init__(env)
        if not isinstance(env.action_space, gym.spaces.Discrete) or env.action_space.n != 2:
            raise TypeError(f"DurationSchedulerForBinary requires Discrete(2) env; got {env.action_space!r}")
        self.delta_time = int(delta_time)
        self._durations = [float(d) for d in durations_s]
        # Validate durations are multiples of delta_time and >= 2*delta_time (so we have at least one keep before a switch)
        for d in self._durations:
            if abs((d / self.delta_time) - round(d / self.delta_time)) > 1e-6:
                raise ValueError(f"Duration {d}s is not a multiple of delta_time={self.delta_time}s")
            if (d / self.delta_time) < 2:
                raise ValueError(f"Duration {d}s too short for binary scheduling with delta_time={self.delta_time}s")
        self._dur_steps = [int(round(d / self.delta_time)) for d in self._durations]

        # External action space is now "choose duration index"
        self.action_space = gym.spaces.Discrete(len(self._durations))

        # Internal scheduler state
        self._remaining_steps = None   # steps left in the current green
        self._awaiting_new_duration = True  # after a switch, next external action will set duration
        self._current_dur_idx = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        # Initialize so that the very first step will accept the agent's action as duration
        self._remaining_steps = None
        self._awaiting_new_duration = True
        self._current_dur_idx = None
        info = dict(info or {})
        info["scheduled_duration_s"] = None
        info["internal_action"] = None
        return obs, info

    def step(self, ext_action_idx: int):
        # If we just switched (or at episode start), accept a new duration choice
        if self._awaiting_new_duration:
            self._current_dur_idx = int(ext_action_idx)
            self._remaining_steps = self._dur_steps[self._current_dur_idx]
            self._awaiting_new_duration = False

        # Decide internal binary action based on remaining steps
        if self._remaining_steps is None or self._remaining_steps > 1:
            internal_action = 0  # keep
            if self._remaining_steps is not None:
                self._remaining_steps -= 1
        else:
            internal_action = 1  # switch now
            # After switching, the next external action (next step) will set the new duration
            self._awaiting_new_duration = True

        obs, reward, terminated, truncated, info = self.env.step(internal_action)

        # Enrich info for debugging/analysis
        info = dict(info or {})
        if self._current_dur_idx is not None:
            info["scheduled_duration_s"] = self._durations[self._current_dur_idx]
        info["internal_action"] = internal_action  # 0=keep, 1=switch

        return obs, reward, terminated, truncated, info

# ------------------------------
# Self-test: run `python -m rl.wrappers`
# ------------------------------
if __name__ == "__main__":
    class _DummyEnv(gym.Env):
        """Minimal env to test wrappers."""
        metadata = {"render.modes": []}
        def __init__(self):
            super().__init__()
            self.action_space = gym.spaces.Box(
                low=np.array([10.0], dtype=np.float32),
                high=np.array([60.0], dtype=np.float32),
                shape=(1,),
                dtype=np.float32,
            )
            self.observation_space = gym.spaces.Box(
                low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32
            )
            self.t = 0

        def reset(self, *, seed=None, options=None):
            self.t = 0
            return np.zeros(3, dtype=np.float32), {}

        def step(self, action):
            # Fake queue/waiting that grow with time to test RewardMixer
            self.t += 1
            info = {
                "queue_total": 5 + self.t,               # e.g., vehicles
                "waiting_time_total": 2.0 * self.t,      # e.g., seconds
            }
            obs = np.array([self.t, 0.0, 0.0], dtype=np.float32)
            reward = -1.0  # will be overridden by RewardMixer
            terminated = self.t >= 8
            truncated = False
            return obs, reward, terminated, truncated, info

    env: gym.Env = _DummyEnv()
    env = RewardMixer(env, alpha=1.0, beta=1.0)
    env = WarmupMaskingWrapper(env, warmup_seconds=3, delta_time=1)
    env = DiscretizeBoxAction(env, min_val=10.0, max_val=60.0, step=2.5)

    print("Observation space:", env.observation_space)
    print("Action space:", env.action_space, "(discrete values hidden in env._vals)")
    print("First 5 discrete durations:", getattr(env, "_vals", None)[:5])

    obs, info = env.reset()
    done = False
    while not done:
        a = env.action_space.sample()
        obs, r, term, trunc, info = env.step(a)
        done = term or trunc
        print({
            "chosen_idx": int(a),
            "duration_s": float(getattr(env, "_vals")[int(a)]),
            "reward": float(r),
            "in_warmup": bool(info.get("in_warmup")),
        })
    env.close()
    print("✅ wrappers self-test completed.")
