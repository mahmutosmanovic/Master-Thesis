import argparse
from itertools import combinations

import numpy as np
import pandas as pd

from environment import Env
from . import train_agent
from .run_utils import create_run_dir, save_config_snapshot
from .eval_perception import CONDITIONS, NOISE_SEED_OFFSET, PerceptionNoise, load_snapshot

MODIFIER_LEVELS = {
    "miss": ["miss_p10", "miss_p25", "miss_p50"],
    "burst": ["burst_p10", "burst_p25", "burst_p50"],
    "pos": ["pos_2m", "pos_5m", "pos_10m"],
    "vel": ["vel_1ms", "vel_2ms", "vel_4ms", "vel_none"],
}
EXCLUDED_PAIRS = [{"miss", "burst"}]
SIZES = [0, 1, 2]


class RandomPerceptionNoise(PerceptionNoise):
    def __init__(self, env, seed, levels=None):
        super().__init__(env)
        self.rng = np.random.default_rng(seed + NOISE_SEED_OFFSET)
        self.levels = levels
        pairs = [pair for pair in combinations(MODIFIER_LEVELS, 2) if set(pair) not in EXCLUDED_PAIRS]
        self.combos_by_size = {0: [()], 1: [(name,) for name in MODIFIER_LEVELS], 2: pairs}
        self.history = []

    def start_episode(self, seed):
        if self.levels:
            levels = [self.levels[int(self.rng.integers(len(self.levels)))]]
        else:
            combos = self.combos_by_size[SIZES[int(self.rng.integers(len(SIZES)))]]
            combo = combos[int(self.rng.integers(len(combos)))]
            levels = [MODIFIER_LEVELS[name][int(self.rng.integers(len(MODIFIER_LEVELS[name])))] for name in combo]
        modifiers = {}
        for level in levels:
            modifiers.update(CONDITIONS[level])
        self.configure(**modifiers)
        self.history.append("+".join(levels) or "clean")


def main(args):
    cfg = load_snapshot(args.config_from, None)
    cfg["seed"] = args.seed
    if args.levels:
        cfg["_config_name"] = f"{cfg['_config_name']}__perception_{'_'.join(args.levels)}"
        cfg["perception_training"] = {"levels": list(args.levels)}
    else:
        cfg["_config_name"] = f"{cfg['_config_name']}__perception"
        cfg["perception_training"] = {"modifier_levels": dict(MODIFIER_LEVELS), "excluded_pairs": [sorted(pair) for pair in EXCLUDED_PAIRS], "sizes": SIZES}
    if args.total_timesteps is not None:
        cfg["model"]["sampling"]["total_timesteps"] = args.total_timesteps

    run_dir = create_run_dir(cfg, args.seed)
    save_config_snapshot(cfg, run_dir)
    cfg["run_dir"] = str(run_dir)

    noisy_envs = []

    def make_env(config):
        noisy_envs.append(RandomPerceptionNoise(Env(config), args.seed, args.levels))
        return noisy_envs[-1]

    train_agent.args = argparse.Namespace(schedule_spawn=False, randomize_dr_scale=False, save_every=None)
    train_agent.Env = make_env
    try:
        train_agent.main(cfg, agent_type=cfg["agent_type"], use_wandb=False, device=args.device)
    finally:
        pd.DataFrame({"modifiers": noisy_envs[0].history}).to_csv(run_dir / "perception_modifiers.csv", index_label="episode")
    print(f"RUN_DIR::{run_dir.name}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--config-from", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--levels", nargs="+", default=None, choices=list(CONDITIONS))
    args = parser.parse_args()

    main(args)
