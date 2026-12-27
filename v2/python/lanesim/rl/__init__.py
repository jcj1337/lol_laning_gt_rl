"""The trainer for lanesim.VecEnv: recurrent PPO with shared-policy self-play.

Four units of time are kept apart in every name, log line and JSON key:

- a simulation tick is 1/30 s of game time;
- an environment step is one `env.step` call for one game (`decision_interval` ticks);
- an agent transition is one seat's observation, action and reward from one environment
  step. A self-play game makes two per step, a game against a scripted controller one;
- game time is ticks / 30, in seconds.

This file imports nothing, so `lanesim.rl.random_policy` works where PyTorch is absent.
"""
