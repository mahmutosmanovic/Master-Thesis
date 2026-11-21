import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from box import Box
from tqdm import tqdm

from environment import Env
from config.loader import _build_behavior
from .run_utils import load_run, save_config_snapshot
from .eval_models import (
    BASELINES,
    EPISODE_LOG_FIELDS,
    STEP_LOG_FIELDS,
    init_logger,
    run_episode,
    write_log_row,
)
from .baselines import WildWing, WildWingYaw, Kline2024, Kline2024Yaw, Bennitt2019, Duporge2021, MPCObservation, MPCOracle, CineWild

ALL_BASELINES = {
    **BASELINES,
    "wildwing": WildWing,
    "wildwing_yaw": WildWingYaw,
    "kline2024": Kline2024,
    "kline2024_yaw": Kline2024Yaw,
    "bennitt2019": Bennitt2019,
    "duporge2021": Duporge2021,
    "mpc_observation": MPCObservation,
    "mpc_oracle": MPCOracle,
    "cinewild": CineWild,
}


def replay_config(config, behavior_cfg):
    with open(Path(behavior_cfg) / "behaviors.yaml") as f:
        behaviors = yaml.safe_load(f)
    config.behavior_cfg = behavior_cfg
    config.animal.init.behavior = _build_behavior("REPLAY_CFG", behaviors["REPLAY_CFG"])
    return config


def evaluate_baseline(config, name, seeds, out_dir, step_logs):
    env = Env(config)
    env.enable_step_logging = True
    env.config.model.space.action_type = "rel"
    baseline = ALL_BASELINES[name](env.config)
    if hasattr(baseline, "bind"):
        baseline.bind(env)
    policy_name = type(baseline).__name__

    env.reset_episode_id()
    ep_file, ep_writer = init_logger(out_dir / f"{policy_name}_ep.csv", EPISODE_LOG_FIELDS)
    step_file, step_writer = init_logger(out_dir / f"{policy_name}.csv", STEP_LOG_FIELDS) if step_logs else (None, None)

    try:
        for seed in tqdm(seeds, desc=policy_name):
            if hasattr(baseline, "reset"):
                baseline.reset()
            reward = run_episode(env=env, config=config, seed=seed, baseline=baseline, step_writer=step_writer)
            write_log_row(ep_writer, {
                "episode": env.episode,
                "reward": reward,
                **env.get_behavior_stats(),
                **env.get_reward_stats(),
            }, EPISODE_LOG_FIELDS)
    finally:
        ep_file.close()
        if step_file is not None:
            step_file.close()

    episodes = pd.read_csv(out_dir / f"{policy_name}_ep.csv")
    return {
        "baseline": name,
        "policy": policy_name,
        "n": len(episodes),
        **{f"{col}_mean": float(episodes[col].mean()) for col in ("reward", "r_dist", "p_disturbance", "calm_frac", "avoid_frac", "flee_frac")},
        **{f"{col}_std": float(episodes[col].std(ddof=0)) for col in ("reward", "r_dist", "p_disturbance")},
    }


def main(args):
    cfg, run_dir = load_run(args.run)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    config = Box(cfg)
    if "alpha" not in config and "D_R_scale" in config:
        config.alpha = config.D_R_scale
    if args.behavior_cfg is not None:
        config = replay_config(config, args.behavior_cfg)
    save_config_snapshot(config.to_dict(), out_dir)

    seeds = [args.start_seed + i for i in range(args.num_episodes)]
    rows = []
    for name in args.baselines:
        row = evaluate_baseline(Box(config.to_dict()), name, seeds, out_dir, args.step_logs)
        row.update({"run": Path(run_dir).name, "behavior_cfg": args.behavior_cfg or ""})
        rows.append(row)
        print(f">>> {name}: reward {row['reward_mean']:.3f} ± {row['reward_std']:.3f}")

    pd.DataFrame(rows).to_csv(out_dir / "baseline_summary.csv", index=False)
    print(f"EVAL_DIR::{out_dir}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--baselines", nargs="+", default=list(ALL_BASELINES))
    parser.add_argument("--behavior-cfg", default=None)
    parser.add_argument("--num-episodes", type=int, default=100)
    parser.add_argument("--start-seed", type=int, default=42)
    parser.add_argument("--out", required=True)
    parser.add_argument("--step-logs", action="store_true")
    args = parser.parse_args()

    main(args)
