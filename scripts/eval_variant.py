import argparse
import sys

from . import eval_models
from .eval_perception import load_snapshot


def scored_under(reference_eval, load_run):
    def load_reference_run(run_name):
        cfg, run_dir = load_run(run_name)
        reference = load_snapshot(reference_eval, run_dir)
        for key in cfg.get("variant_overrides", {}):
            cfg[key] = reference[key]
        cfg["_config_name"] = f"{cfg['_config_name']}__scored_reference"
        return cfg, run_dir
    return load_reference_run


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--score-under", required=True)
    args, rest = parser.parse_known_args()

    eval_models.load_run = scored_under(args.score_under, eval_models.load_run)
    sys.argv = [sys.argv[0], *rest]
    eval_models.main()
