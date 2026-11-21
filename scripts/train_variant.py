import argparse

from . import train_agent
from .run_utils import create_run_dir, save_config_snapshot
from .eval_perception import load_snapshot


def parse_overrides(pairs):
    overrides = {}
    for pair in pairs:
        key, value = pair.split("=", 1)
        overrides[key] = float(value)
    return overrides


def main(args):
    cfg = load_snapshot(args.config_from, None)
    overrides = parse_overrides(args.set)
    for key, value in overrides.items():
        if key not in cfg:
            raise KeyError(f"{key} is not a top-level config key")
        cfg[key] = value
    cfg["seed"] = args.seed
    tag = "_".join(f"{key}{value:g}" for key, value in overrides.items()) or "control"
    cfg["_config_name"] = f"{cfg['_config_name']}__{tag}"
    cfg["variant_overrides"] = overrides
    if args.total_timesteps is not None:
        cfg["model"]["sampling"]["total_timesteps"] = args.total_timesteps

    run_dir = create_run_dir(cfg, args.seed)
    save_config_snapshot(cfg, run_dir)
    cfg["run_dir"] = str(run_dir)

    train_agent.args = argparse.Namespace(schedule_spawn=False, randomize_dr_scale=False, save_every=None)
    train_agent.main(cfg, agent_type=cfg["agent_type"], use_wandb=False, device=args.device)
    print(f"RUN_DIR::{run_dir.name}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--config-from", required=True)
    parser.add_argument("--set", nargs="*", default=[])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--total-timesteps", type=int, default=None)
    args = parser.parse_args()

    main(args)
