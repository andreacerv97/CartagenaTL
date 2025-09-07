# quick_test_env.py  (optional)
from rl.make_env import make_env

env = make_env("rl/env_config.yaml", vectorized=False)
obs, info = env.reset()
print("Obs sample:", type(obs), "info:", info)
a = env.action_space.sample()
print("Sample action index:", a)
obs, reward, done, trunc, info = env.step(a)
print("Step OK. Reward:", reward)
env.close()
