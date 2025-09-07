# rl/train_ppo.py
from __future__ import annotations
import os
import argparse
from datetime import datetime

try:
    import gymnasium as gym
except Exception:
    import gym as gym  # type: ignore

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback

from rl.make_env import make_env


def make_vec_env(cfg_path: str):
    """
    Builds a single-process vectorized environment for SB3.

    Why:
      - SB3 expects a VecEnv (even for one env).
      - Monitor wraps the env to log episode stats (ep length, ep reward).
    """
    def _thunk():
        env = make_env(cfg_path, for_training=True)  # warm-up masking ON
        return Monitor(env)  # collects 'ep_rew_mean' etc.
    return DummyVecEnv([_thunk])


def build_model(vec_env, log_dir: str):
    """
    Instantiates PPO with robust defaults for discrete actions.

    Key hyperparams (brief):
      - learning_rate:       step size for policy/critic updates.
      - n_steps:             rollout length before each update (2048 ~= 34 mins sim time if step=1s;
                             with your delta_time=5, env steps are less frequent—still fine).
      - batch_size/n_epochs: minibatch size and number of passes per update.
      - clip_range:          PPO clipping (stability).
      - ent_coef:            exploration (slightly > 0 encourages non-greedy actions).
    """
    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        n_steps=2048,
        batch_size=256,
        n_epochs=10,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=1,
        tensorboard_log=os.path.join(log_dir, "tb"),
    )
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="rl/env_config.yaml",
                        help="Path to YAML with net/route and training settings.")
    parser.add_argument("--timesteps", type=int, default=250_000,
                        help="Total SB3 env steps to learn.")
    parser.add_argument("--run-name", default=datetime.now().strftime("%Y%m%d_%H%M%S"),
                        help="Folder name under runs/training/.")
    parser.add_argument("--save-freq", type=int, default=50_000,
                        help="Checkpoint every N steps.")
    parser.add_argument("--resume", type=str, default="",
                        help="Optional: path to an existing .zip model to continue training.")
    args = parser.parse_args()

    out_dir = os.path.join("runs", "training", args.run_name)
    os.makedirs(out_dir, exist_ok=True)

    # 1) Build environment (single-agent controlling all TLS, with warm-up masking)
    vec_env = make_vec_env(args.config)

    # 2) Create or load the PPO model
    if args.resume:
        print(f"➡️  Resuming from: {args.resume}")
        model = PPO.load(args.resume, env=vec_env)
        # ensure tensorboard path is set for continued logs
        model.tensorboard_log = os.path.join(out_dir, "tb")
    else:
        model = build_model(vec_env, out_dir)

    # 3) Periodic checkpointing (saves model to disk every save_freq steps)
    ckpt_cb = CheckpointCallback(
        save_freq=args.save_freq,
        save_path=out_dir,
        name_prefix="ppo_cartagena",
        save_replay_buffer=False,
        save_vecnormalize=False,
    )

    # 4) Learn for the requested number of timesteps
    model.learn(total_timesteps=args.timesteps, callback=[ckpt_cb])

    # 5) Save final/best model (for eval)
    final_path = os.path.join(out_dir, "best_model.zip")
    model.save(final_path)
    print("✅ Training finished. Model saved to:", final_path)
    print("   TensorBoard logs:", os.path.join(out_dir, "tb"))

    vec_env.close()


if __name__ == "__main__":
    main()
