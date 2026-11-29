"""Seasonal Transformer with Gaussian uncertainty for task savings."""
import numpy as np
import torch
from torch import nn


LOOKBACK = 28 * 24 + 25


class SeasonalTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        width = 24
        self.recent = nn.Linear(6, width)
        self.daily = nn.Linear(20, width)
        self.context = nn.Linear(4, width)
        self.position = nn.Parameter(torch.zeros(15, width))
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(width, 4, 48, .1, "gelu", batch_first=True, norm_first=True),
            num_layers=2, norm=nn.LayerNorm(width), enable_nested_tensor=False,
        )
        self.point = nn.Sequential(nn.Linear(width, 24), nn.GELU(), nn.Linear(24, 6))
        self.scale = nn.Linear(width, 6)
        nn.init.normal_(self.position, std=.02)

    def encode(self, recent, daily, clock):
        tokens = torch.cat((self.context(clock)[:, None], self.recent(recent), self.daily(daily)), dim=1)
        return self.encoder(tokens + self.position)[:, 0]

    def loss(self, recent, daily, clock, target):
        state = self.encode(recent, daily, clock)
        error = target - self.point(state)
        log_std = self.scale(state).clamp(-3., 2.)
        return gaussian_loss(error, log_std) + .5 * error.square().mean()

    def scenarios(self, recent, daily, clock, noise):
        state = self.encode(recent, daily, clock)
        point = self.point(state)
        std = self.scale(state).clamp(-3., 2.).exp()
        deviations = std[:, None] * noise
        return point[:, None] + deviations - deviations.mean(dim=1, keepdim=True)


def gaussian_loss(error, log_std):
    return (.5 * (error * (-log_std).exp()).square() + log_std).mean()


def model_inputs(history, times):
    """Features available by the issue time, with scale estimated per sample."""
    times = np.asarray(times)
    scale = np.maximum(history[:, -168:].std(axis=1), 1.e-8)
    relative = (history - history[:, -24:].mean(axis=1, keepdims=True)) / scale[:, None]
    recent = relative[:, -24:].reshape(-1, 4, 6)
    days = np.arange(1, 29)
    offsets = LOOKBACK + 1 - 24 * days
    past = relative[:, offsets[:, None] + np.arange(-25, -1)].reshape(-1, 28, 6, 4).mean(axis=3)
    observed = relative[:, offsets[:, None] + np.arange(8)]
    day_of_week = ((times.astype("datetime64[D]").astype(int) + 3) % 7)
    previous_weekday = (day_of_week[:, None] - days) % 7
    angle = previous_weekday * 2 * np.pi / 7
    calendar = np.stack((np.sin(angle), np.cos(angle), previous_weekday >= 5,
                         previous_weekday == day_of_week[:, None],
                         np.broadcast_to(days / 28, angle.shape),
                         np.broadcast_to((days % 7) == 0, angle.shape)), axis=-1)
    daily = np.concatenate((past, observed, calendar), axis=-1)
    older_weeks = daily[:, 7:].reshape(-1, 3, 7, daily.shape[-1]).mean(axis=2)
    daily = np.concatenate((daily[:, :7], older_weeks), axis=1)
    hour = (times.astype("datetime64[h]").astype(int) % 24) * 2 * np.pi / 24
    week = day_of_week * 2 * np.pi / 7
    clock = np.column_stack((np.sin(hour), np.cos(hour), np.sin(week), np.cos(week)))
    return tuple(torch.from_numpy(value.astype(np.float32)) for value in (recent, daily, clock)), scale
