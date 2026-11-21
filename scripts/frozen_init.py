from pathlib import Path

import torch as T
import torch.nn as nn
import torch.optim as optim

from model import MAPPOAgent
from model.mappo import ActorNetwork


def single_actor_state(single_run):
    checkpoint = T.load(Path("runs") / single_run / "mappo_last.pt", map_location="cpu")
    return checkpoint["actor_state_dict"]


class FrozenInitActor(nn.Module):
    def __init__(self, n_actions, drone_features, animal_features, n_animals, local_obs_dim, single_state, alpha, chkpt_dir, device, fc_dims=256):
        super().__init__()
        self.chkpt_dir = chkpt_dir
        self.drone_features = drone_features
        self.animal_features = animal_features
        self.n_animals = n_animals
        self.animal_offset = local_obs_dim - animal_features * n_animals

        self.single = ActorNetwork(n_actions=n_actions, input_dims=drone_features + animal_features, alpha=alpha, chkpt_dir=chkpt_dir, device=device)
        self.single.load_state_dict(single_state)
        self.single.log_std.requires_grad_(False)

        self.coop = nn.Sequential(
            nn.Linear(local_obs_dim, fc_dims),
            nn.LeakyReLU(),
            nn.Linear(fc_dims, fc_dims),
            nn.LeakyReLU(),
            nn.Linear(fc_dims, n_actions),
        )
        nn.init.zeros_(self.coop[-1].weight)
        nn.init.zeros_(self.coop[-1].bias)

        self.optimizer = optim.Adam([
            {"params": self.coop.parameters()},
            {"params": self.single_weights()},
        ], lr=alpha)

        self.device = T.device(device)
        self.to(self.device)

    def single_weights(self):
        return [*self.single.net.parameters(), *self.single.mu.parameters()]

    def set_single_trainable(self, trainable):
        for param in self.single_weights():
            param.requires_grad_(trainable)

    def own_view(self, state):
        animals = state[:, self.animal_offset:].reshape(-1, self.n_animals, self.animal_features)
        is_target = (animals[:, :, -1:] > 0.5).float()
        return T.cat([state[:, :self.drone_features], (animals * is_target).sum(dim=1)], dim=1)

    def forward(self, state):
        mu = self.single.mu(self.single.net(self.own_view(state))) + self.coop(state)
        std = self.single.log_std.exp().expand_as(mu)
        return mu, std


class FrozenInitAgent(MAPPOAgent):
    def __init__(self, config, device="cpu"):
        super().__init__(config, device)
        settings = config.frozen_init
        self.freeze_steps = int(settings.freeze_steps)
        self.single_lr_scale = float(settings.single_lr_scale)
        self.actor = FrozenInitActor(
            n_actions=self.act_dim,
            drone_features=int(config.model.space.drone_features),
            animal_features=int(config.model.space.animal_features),
            n_animals=int(config.animal.env.count),
            local_obs_dim=self.local_obs_dim,
            single_state=single_actor_state(settings.single_run),
            alpha=self.optim_hpt.actor_lr,
            chkpt_dir=config.run_dir,
            device=device,
        )
        self.actor.set_single_trainable(False)

    def update_learning_rates(self):
        self.actor.set_single_trainable(self.train_step >= self.freeze_steps)
        new_actor_lr, new_critic_lr = super().update_learning_rates()
        self.actor.optimizer.param_groups[1]["lr"] = new_actor_lr * self.single_lr_scale
        return new_actor_lr, new_critic_lr
