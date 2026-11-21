import argparse
import sys

import numpy as np
from box import Box

from . import eval_models


class IndependentAgent:
    def __init__(self, single_agent, config):
        space = config.model.space
        self.single_agent = single_agent
        self.drone_features = int(space.drone_features)
        self.animal_features = int(space.animal_features)
        self.n_drones = int(sum(drone.count for drone in config.drone.values()))
        self.n_animals = int(config.animal.env.count)
        self.animal_offset = self.drone_features + int(space.other_drone_features) * (self.n_drones - 1)

    def own_view(self, obs):
        views = []
        for d, drone_obs in enumerate(np.asarray(obs, dtype=np.float32)):
            target = self.animal_offset + self.animal_features * (d % self.n_animals)
            views.append(np.concatenate([drone_obs[:self.drone_features], drone_obs[target:target + self.animal_features]]))
        return np.stack(views)

    def choose_actions(self, obs, deterministic=True):
        actions = [self.single_agent.choose_actions(view[None, :], deterministic=deterministic)[0][0] for view in self.own_view(obs)]
        return np.stack(actions), None, None


def independent_agent(single_run, init_agent):
    def init_independent_agent(config, run_dir, weight_type="last"):
        single_cfg, single_dir = eval_models.load_run(single_run)
        single_agent, _ = init_agent(Box(single_cfg), single_dir, weight_type)
        return IndependentAgent(single_agent, config), "mappo"
    return init_independent_agent


def renamed(load_run):
    def load_independent_run(run_name):
        cfg, run_dir = load_run(run_name)
        cfg["_config_name"] = f"{cfg['_config_name']}__independent"
        return cfg, run_dir
    return load_independent_run


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--single-run", required=True)
    args, rest = parser.parse_known_args()

    eval_models.init_agent = independent_agent(args.single_run, eval_models.init_agent)
    eval_models.load_run = renamed(eval_models.load_run)
    sys.argv = [sys.argv[0], *rest]
    eval_models.main()
