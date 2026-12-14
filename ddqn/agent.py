"""Dueling Double DQN with factorized noisy exploration."""

import math
import random
from collections import deque

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class NoisyLinear(nn.Module):
    """An affine map with independent input and output noise factors."""

    def __init__(self, in_features, out_features, std_init=0.5):
        super().__init__()
        shape = (out_features, in_features)
        self.weight_mu = nn.Parameter(torch.empty(shape))
        self.weight_sigma = nn.Parameter(torch.empty(shape))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))
        self.register_buffer("weight_epsilon", torch.empty(shape))
        self.register_buffer("bias_epsilon", torch.empty(out_features))

        bound = 1 / math.sqrt(in_features)
        for mean in (self.weight_mu, self.bias_mu):
            nn.init.uniform_(mean, -bound, bound)
        for scale in (self.weight_sigma, self.bias_sigma):
            nn.init.constant_(scale, std_init * bound)
        self.reset_noise()

    def reset_noise(self):
        def factor(n):
            x = torch.randn(n, device=self.weight_mu.device)
            return x.sign() * x.abs().sqrt()

        eps_in = factor(self.weight_mu.size(1))
        eps_out = factor(self.weight_mu.size(0))
        self.weight_epsilon.copy_(torch.outer(eps_out, eps_in))
        self.bias_epsilon.copy_(eps_out)

    def forward(self, x):
        if not self.training:
            return F.linear(x, self.weight_mu, self.bias_mu)
        return F.linear(
            x,
            self.weight_mu + self.weight_sigma * self.weight_epsilon,
            self.bias_mu + self.bias_sigma * self.bias_epsilon,
        )


class DuelingDDQN(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(state_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
        )
        self.value_stream = nn.Sequential(
            NoisyLinear(256, 128), nn.ReLU(), NoisyLinear(128, 1)
        )
        self.adv_stream = nn.Sequential(
            NoisyLinear(256, 128), nn.ReLU(), NoisyLinear(128, action_dim)
        )

    def forward(self, state):
        features = self.feature(state)
        value = self.value_stream(features)
        advantage = self.adv_stream(features)
        return value + (advantage - advantage.mean(dim=1, keepdim=True))

    def reset_noise(self):
        for module in self.modules():
            if isinstance(module, NoisyLinear):
                module.reset_noise()


@torch.no_grad()
def double_q_target(online, target, next_states, rewards, done, gamma):
    """Choose the next action online and evaluate it with the target network."""
    actions = online(next_states).argmax(dim=1, keepdim=True)
    next_values = target(next_states).gather(1, actions)
    return rewards + gamma * next_values.masked_fill(done, 0)


class DQNAgent:
    def __init__(
        self, state_dim, action_dim, device="cpu", batch_size=256, updates_per_step=2
    ):
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.updates_per_step = updates_per_step
        self.q_net = DuelingDDQN(state_dim, action_dim).to(self.device)
        self.target_net = DuelingDDQN(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval().requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=1e-4)
        self.memory = deque(maxlen=200_000)
        self.gamma = 0.99
        self.tau = 0.005

    @torch.no_grad()
    def act(self, state, explore=True):
        self.q_net.train(explore)
        if explore:
            self.q_net.reset_noise()
        x = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        q = self.q_net(x.unsqueeze(0))
        if not torch.isfinite(q).all():
            raise FloatingPointError("Non-finite action values")
        return int(q.argmax(dim=1).item())

    def replay(self):
        if len(self.memory) < self.batch_size:
            return None

        losses = []
        for _ in range(self.updates_per_step):
            batch = random.sample(self.memory, self.batch_size)
            states, actions, rewards, next_states, done = zip(*batch)
            s = torch.as_tensor(np.stack(states), device=self.device)
            ns = torch.as_tensor(np.stack(next_states), device=self.device)
            a = torch.tensor(actions, device=self.device).view(-1, 1)
            r = torch.tensor(rewards, dtype=torch.float32, device=self.device).view(
                -1, 1
            )
            terminal = torch.tensor(done, dtype=torch.bool, device=self.device).view(
                -1, 1
            )

            self.q_net.train()
            self.q_net.reset_noise()
            target = double_q_target(
                self.q_net, self.target_net, ns, r, terminal, self.gamma
            )
            self.q_net.reset_noise()
            current = self.q_net(s).gather(1, a)
            loss = F.mse_loss(current, target)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite replay loss")
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(
                self.q_net.parameters(), 1.0, error_if_nonfinite=True
            )
            self.optimizer.step()

            with torch.no_grad():
                for slow, fast in zip(
                    self.target_net.parameters(), self.q_net.parameters()
                ):
                    slow.lerp_(fast, self.tau)
            losses.append(loss.item())
        return sum(losses) / len(losses)
