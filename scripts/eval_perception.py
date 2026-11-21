import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from box import Box
from tqdm import tqdm

from config.loader import _build_behavior
from environment import Env, MovementDim
from .run_utils import load_run, save_config_snapshot
from . import eval_models
from .eval_models import init_agent, choose_action
from .eval_baselines import ALL_BASELINES

CONDITIONS = {
    "clean": {},
    "miss_p10": {"miss": 0.10},
    "miss_p25": {"miss": 0.25},
    "miss_p50": {"miss": 0.50},
    "burst_p10": {"miss": 0.10, "burst_s": 1.0},
    "burst_p25": {"miss": 0.25, "burst_s": 1.0},
    "burst_p50": {"miss": 0.50, "burst_s": 1.0},
    "pos_2m": {"pos_sigma_m": 2.0},
    "pos_5m": {"pos_sigma_m": 5.0},
    "pos_10m": {"pos_sigma_m": 10.0},
    "vel_1ms": {"vel_sigma_ms": 1.0},
    "vel_2ms": {"vel_sigma_ms": 2.0},
    "vel_4ms": {"vel_sigma_ms": 4.0},
    "vel_none": {"vel_drop": True},
}
NOISE_SEED_OFFSET = 1_000_003


class PerceptionNoise:
    def __init__(self, env, predict=False, **modifiers):
        self.env = env
        self.predict = predict

        space = env.config.model.space
        self.drone_count = env.drone_count
        self.animal_count = env.animal_count
        self.animal_feats = int(space.animal_features)
        self.animal_start = int(space.drone_features) + (self.drone_count - 1) * int(space.get("other_drone_features", 0))
        self.animal_max_speed = float(env.config.animal.init.max_speed)
        self.max_steps = int(env.config.max_episode_steps)
        self.grace = int(env.config.track_loss_grace)

        self.empty_row = np.zeros(self.animal_feats, dtype=np.float32)
        self.empty_row[1] = 1.0
        self.configure(**modifiers)

    def configure(self, miss=0.0, burst_s=None, pos_sigma_m=0.0, vel_sigma_ms=0.0, vel_drop=False):
        self.miss = miss
        self.pos_sigma_m = pos_sigma_m
        self.vel_sigma_ms = vel_sigma_ms
        self.vel_drop = vel_drop
        if burst_s:
            self.recover = 1.0 / max(burst_s / float(self.env.config.dt), 1.0)
            self.drop = miss * self.recover / max(1.0 - miss, 1e-8)
        else:
            self.recover = None
            self.drop = miss

    def __getattr__(self, name):
        return getattr(self.env, name)

    def start_episode(self, seed):
        self.rng = np.random.default_rng(int(seed) + NOISE_SEED_OFFSET)

    def reset(self, seed=None):
        obs, info = self.env.reset(seed=seed)
        self.start_episode(seed)
        self.missing = self.rng.random((self.drone_count, self.animal_count)) < self.miss
        self.steps = 0
        self.unseen_steps = 0
        self.estimate = [[None] * self.animal_count for _ in range(self.drone_count)]
        return self.perturb(obs), info

    def step(self, actions):
        obs, reward, terminated, truncated, info = self.env.step(actions)
        self.steps += 1
        seen = np.any(self.animal_rows(obs)[:, :, 0] > 0.5)
        self.unseen_steps = 0 if seen else self.unseen_steps + 1
        return self.perturb(obs), reward, terminated, truncated, info

    def target_lost(self):
        return self.steps < self.max_steps and self.unseen_steps >= self.grace

    def animal_rows(self, obs):
        block = obs[:, self.animal_start:self.animal_start + self.animal_count * self.animal_feats]
        return block.reshape(self.drone_count, self.animal_count, self.animal_feats)

    def noisy_geometry(self):
        geometry = self.env._compute_geometry()
        offsets = self.rng.normal(0.0, self.pos_sigma_m, size=(self.drone_count, self.animal_count, 3))
        for d in range(self.drone_count):
            for a in range(self.animal_count):
                rel_vec = geometry[d][a]["rel_vec"] - offsets[d, a]
                distance = np.linalg.norm(rel_vec)
                geometry[d][a] = {
                    "rel_vec": rel_vec,
                    "distance": distance,
                    "dir_unit": rel_vec / distance if distance > 1e-8 else np.zeros(3, dtype=np.float32),
                }
        return geometry

    def update_missing(self):
        draws = self.rng.random((self.drone_count, self.animal_count))
        if self.recover is None:
            self.missing = draws < self.miss
        else:
            self.missing = np.where(self.missing, draws >= self.recover, draws < self.drop)
        return self.missing

    def perturb(self, obs):
        if self.pos_sigma_m > 0.0:
            obs = self.env._build_observations(self.noisy_geometry())
        obs = np.array(obs, dtype=np.float32, copy=True)
        rows = self.animal_rows(obs)
        visible = rows[:, :, 0] > 0.5

        if self.vel_sigma_ms > 0.0:
            noise = self.rng.normal(0.0, self.vel_sigma_ms / self.animal_max_speed, size=(self.drone_count, self.animal_count, 3))
            rows[:, :, 4:7] += np.where(visible[:, :, None], noise, 0.0)
        if self.vel_drop:
            rows[visible, 4:7] = 0.0
        if self.miss > 0.0:
            rows[self.update_missing() & visible] = self.empty_row

        if self.predict:
            self.fill_predictions(obs, rows)
        obs[:, self.animal_start:self.animal_start + self.animal_count * self.animal_feats] = rows.reshape(self.drone_count, -1)
        return obs

    def camera(self, obs, d):
        x = obs[d, :3].astype(np.float64)
        x = x / (np.linalg.norm(x) + 1e-8)
        y = np.cross([0.0, 0.0, 1.0], x)
        y = y / (np.linalg.norm(y) + 1e-8)
        z = np.cross(x, y)
        return x, y, z / (np.linalg.norm(z) + 1e-8)

    def fill_predictions(self, obs, rows):
        dt = float(self.env.config.dt)
        for d, drone in enumerate(self.env.drones):
            x, y, z = self.camera(obs, d)
            v_max, h_max = np.deg2rad(drone.ver_angle / 2), np.deg2rad(drone.hor_angle / 2)
            drone_vel = drone.vel_dir.to_numpy() * drone.vel_speed
            for a in range(self.animal_count):
                row = rows[d, a]
                if row[0] > 0.5:
                    v_angle, h_angle = row[2] * v_max, row[3] * h_max
                    unit = np.array([1.0, np.tan(h_angle), np.tan(v_angle)])
                    unit /= np.linalg.norm(unit)
                    rel = row[1] * drone.view_range * (unit[0] * x + unit[1] * y + unit[2] * z)
                    vel = self.animal_max_speed * (row[4] * x + row[5] * y + row[6] * z)
                    self.estimate[d][a] = [rel, vel, row[7]]
                    continue
                if self.estimate[d][a] is None:
                    continue
                rel, vel, target = self.estimate[d][a]
                rel = rel + (vel - drone_vel) * dt
                self.estimate[d][a][0] = rel
                distance = np.linalg.norm(rel)
                unit = rel / max(distance, 1e-8)
                cx, cy, cz = unit @ x, unit @ y, unit @ z
                v_angle, h_angle = np.arctan2(cz, cx), np.arctan2(cy, cx)
                if cx > 0 and abs(v_angle) <= v_max and abs(h_angle) <= h_max and distance <= drone.view_range:
                    scaled = vel / self.animal_max_speed
                    rows[d, a] = [1.0, distance / drone.view_range, v_angle / (v_max + 1e-8), h_angle / (h_max + 1e-8), scaled @ x, scaled @ y, scaled @ z, target]


def run_episode(env, seed, agent=None, agent_type=None, baseline=None):
    obs, _ = env.reset(seed=seed)
    if baseline is not None and hasattr(baseline, "reset"):
        baseline.reset()

    terminated = truncated = False
    ep_reward = 0.0
    while not (terminated or truncated):
        if agent is not None:
            with torch.no_grad():
                action = choose_action(agent, obs, agent_type)
        else:
            action = baseline.act(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        ep_reward += float(reward)

    return {
        "seed": seed,
        "reward": ep_reward / env.max_steps,
        "steps": env.steps,
        "target_lost": int(env.target_lost()),
        **env.get_behavior_stats(),
        **env.get_reward_stats(),
    }


def run_prefix(env, config, seeds, prefix_baseline):
    baseline = ALL_BASELINES[prefix_baseline](env.config)
    action_type = env.config.model.space.action_type
    env.config.model.space.action_type = "rel"
    for seed in tqdm(seeds, desc=f"prefix {prefix_baseline}"):
        eval_models.run_episode(env=env, config=config, seed=seed, baseline=baseline)
    env.config.model.space.action_type = action_type
    env.reset_episode_id()


def evaluate(config, conditions, seeds, agent=None, agent_type=None, baseline_name=None, prefix_baseline=None, predict=False):
    base_env = Env(config)
    if prefix_baseline is not None:
        run_prefix(base_env, config, seeds, prefix_baseline)
    if baseline_name is not None:
        base_env.config.model.space.action_type = "rel"

    frames = []
    for condition in conditions:
        env = copy.deepcopy(base_env)
        baseline = ALL_BASELINES[baseline_name](env.config) if baseline_name is not None else None
        noisy_env = PerceptionNoise(env, predict=predict, **CONDITIONS[condition])
        label = baseline_name or agent_type
        episodes = [
            run_episode(noisy_env, seed, agent=agent, agent_type=agent_type, baseline=baseline)
            for seed in tqdm(seeds, desc=f"{label} {condition}")
        ]
        frame = pd.DataFrame(episodes)
        frame.insert(0, "condition", condition)
        frame.insert(0, "method", label)
        frames.append(frame)
        print(f">>> {label} {condition}: reward {frame.reward.mean():.3f} ± {frame.reward.std(ddof=1):.3f}, target loss {100 * frame.target_lost.mean():.0f}%")
    return pd.concat(frames, ignore_index=True)


def load_snapshot(eval_dir, run_dir):
    with open(Path(eval_dir) / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    with open(Path(cfg["behavior_cfg"]) / "behaviors.yaml") as f:
        behaviors = yaml.safe_load(f)
    cfg["animal"]["init"]["movement_dim"] = MovementDim[cfg["animal"]["init"]["movement_dim"]]
    behavior_name = cfg["animal"]["init"]["behavior"]
    cfg["animal"]["init"]["behavior"] = _build_behavior(behavior_name, behaviors[behavior_name])
    cfg["run_dir"] = str(run_dir)
    return cfg


def main(args):
    cfg, run_dir = load_run(args.run)
    if args.config_from is not None:
        cfg = load_snapshot(args.config_from, run_dir)
    config = Box(cfg)
    if "alpha" not in config and "D_R_scale" in config:
        config.alpha = config.D_R_scale

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config_snapshot(config.to_dict(), out_dir)
    seeds = [args.start_seed + i for i in range(args.num_episodes)]

    if args.baseline is not None:
        episodes = evaluate(Box(config.to_dict()), args.conditions, seeds, baseline_name=args.baseline)
        name = args.baseline
    else:
        agent, agent_type = init_agent(config, Path(run_dir), args.weights)
        episodes = evaluate(Box(config.to_dict()), args.conditions, seeds, agent=agent, agent_type=agent_type, prefix_baseline=args.prefix_baseline, predict=args.predict)
        name = agent_type

    episodes.insert(0, "run", Path(run_dir).name)
    episodes.to_csv(out_dir / f"{name}_episodes.csv", index=False)
    print(f"EVAL_DIR::{out_dir}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--baseline", default=None)
    parser.add_argument("--config-from", default=None)
    parser.add_argument("--prefix-baseline", default=None)
    parser.add_argument("--weights", default="best")
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    parser.add_argument("--num-episodes", type=int, default=100)
    parser.add_argument("--start-seed", type=int, default=42)
    parser.add_argument("--predict", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    main(args)
