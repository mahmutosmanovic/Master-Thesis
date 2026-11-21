import argparse

from config import load_config

from . import train_agent
from .frozen_init import FrozenInitAgent
from .run_utils import create_run_dir, save_config_snapshot


def main(args):
    cfg = load_config(args.config)
    cfg["seed"] = args.seed
    cfg["agent_type"] = "mappo"

    run_dir = create_run_dir(cfg, args.seed)
    save_config_snapshot(cfg, run_dir)
    cfg["run_dir"] = str(run_dir)

    train_agent.MAPPOAgent = FrozenInitAgent
    train_agent.args = argparse.Namespace(schedule_spawn=False, randomize_dr_scale=False, save_every=None, resume=None)
    train_agent.main(cfg, agent_type="mappo", use_wandb=False, device=args.device)
    print(f"RUN_DIR::{run_dir.name}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    main(args)
