"""Time-major rollouts for supervised learning and clipped PPO with GAE."""

from collections import defaultdict, deque

import torch
from torch import nn
from torch.distributions import Normal


def advantages(rewards, values, done, bootstrap, gamma=0.99, lam=0.95):
    result = torch.empty_like(rewards)
    carry = torch.zeros_like(bootstrap)
    for i in reversed(range(len(rewards))):
        discount = gamma * (~done[i])
        delta = rewards[i] + discount * bootstrap - values[i]
        carry = delta + discount * lam * carry
        result[i] = carry
        bootstrap = values[i]
    return result


def log_prob(dist, sample, mask):
    return (dist.log_prob(sample) * mask).sum(-1)


class Trainer:
    def __init__(self, env, net, teachers, config):
        self.env, self.net, self.teachers, self.cfg = env, net, teachers, config
        self.optim = torch.optim.Adam(net.parameters(), lr=config.lr)
        self.hidden = net.initial_state(env.n)
        self.replay = deque(maxlen=config.replay)
        self.just_reset = torch.ones(env.n, dtype=torch.bool, device=env.device)

    @torch.no_grad()
    def collect(self, stage, beta):
        env, net, cfg = self.env, self.net, self.cfg
        rows = defaultdict(list)
        initial = self.hidden
        ppo = stage == "ppo"
        supervised = not ppo or beta > 0
        for _ in range(cfg.horizon):
            x = env.observe()
            mean, value, self.hidden = net.predict(x, self.hidden)
            mask = (
                env.active[env.mode]
                if net.teacher
                else torch.ones_like(mean, dtype=torch.bool)
            )
            rows["x"].append(x)
            rows["reset"].append(self.just_reset)
            rows["mask"].append(mask)
            if supervised:
                label = self.teachers(x) if self.teachers else env.reference
                rows["label"].append(label / net.unit)
            if ppo:
                dist = Normal(mean, cfg.std, validate_args=False)
                sample = dist.sample()
                rows["sample"].append(sample)
                rows["logp"].append(log_prob(dist, sample, mask))
                rows["value"].append(value)
                action = net.absolute(sample, x)
            elif stage == "bc":
                action = label
            else:
                mix = torch.rand(env.n, 1, device=env.device) < beta
                action = torch.where(mix, label, net.absolute(mean, x))
            reward, done = env.step(action)
            rows["reward"].append(reward)
            rows["done"].append(done)
            self.hidden = self.hidden.masked_fill(done[:, None], 0.0)
            self.just_reset = done
            env.reset(done)
        data = {key: torch.stack(items) for key, items in rows.items()}
        data["h"] = initial
        if ppo:
            _, bootstrap, _ = net.predict(env.observe(), self.hidden)
            a = advantages(data["reward"], data["value"], data["done"], bootstrap)
            data["returns"] = a + data["value"]
            data["adv"] = (a - a.mean()) / (a.std(unbiased=False) + 1e-8)
        return data

    def update(self, data, stage, beta):
        """Shuffle worlds, never time. Gradients stop at resets and rollout boundaries."""
        cfg = self.cfg
        losses = []
        for ids in torch.randperm(self.env.n, device=self.env.device).split(cfg.batch):
            h = data["h"][ids]
            means, values = [], []
            for x, reset in zip(data["x"][:, ids], data["reset"][:, ids]):
                y, v, h = self.net.predict(x, h.masked_fill(reset[:, None], 0.0))
                means.append(y)
                values.append(v)
            mean = torch.stack(means)
            mask = data["mask"][:, ids]
            imitation = 0.0
            if "label" in data:
                error = (mean - data["label"][:, ids]).square()
                imitation = (error * mask).sum() / mask.sum().clamp_min(1)
            if stage == "ppo":
                dist = Normal(mean, cfg.std, validate_args=False)
                lp = log_prob(dist, data["sample"][:, ids], mask)
                ratio = (lp - data["logp"][:, ids]).exp()
                adv = data["adv"][:, ids]
                surrogate = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
                critic = (torch.stack(values) - data["returns"][:, ids]).square().mean()
                loss = -surrogate.mean() + 0.5 * critic + beta * imitation
            else:
                loss = imitation
            self.optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(
                self.net.parameters(), 1.0, error_if_nonfinite=True
            )
            self.optim.step()
            losses.append(loss.detach())
        return torch.stack(losses).mean()

    def iteration(self, stage, progress):
        beta = 0.0
        if stage == "dagger":
            beta = (1 - progress) * 0.5
        elif stage == "ppo" and (
            self.teachers or self.env.task in ("transform", "reverse")
        ):
            beta = self.cfg.imitation * max(0.0, 1 - 1.25 * progress)
        data = self.collect(stage, beta)
        if stage != "ppo":
            self.replay.append(data)
        else:
            self.replay.clear()
        losses = []
        for epoch in range(self.cfg.epochs):
            batch = data
            if stage == "dagger" and epoch:
                batch = self.replay[torch.randint(len(self.replay), (1,)).item()]
            losses.append(self.update(batch, stage, beta))
        return {
            "stage": stage,
            "beta": beta,
            "loss": torch.stack(losses).mean().item(),
            "reward": data["reward"].mean().item(),
            "resets": data["done"].sum().item(),
        }
