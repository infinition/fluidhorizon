"""Common visual encoder, action-conditioned predictors and temporal abstraction."""

import sys

import torch
from torch import nn
from torch.nn import functional as F

from .env import ROOT

VARIANTS = ("pde", "full", "v1", "vit", "nodiff")
C = 192
SIDE = 4


def sigreg(z, projections=64):
    """Epps-Pulley statistic across independent episodes per time slice."""
    z = z.flatten(2)
    w = F.normalize(torch.randn(z.size(-1), projections, device=z.device), dim=0)
    t = torch.linspace(0, 3, 17, device=z.device)
    phi = (-t.square() / 2).exp()
    x = (z @ w).unsqueeze(-1) * t
    err = (x.cos().mean(0) - phi).square() + x.sin().mean(0).square()
    return z.shape[0] * torch.trapezoid(err * phi, dx=3 / 16).mean()


def vicreg(z):
    x = z.flatten(0, 1).mean((-1, -2))
    x = x - x.mean(0)
    cov = x.T @ x / (len(x) - 1)
    return (
        F.relu(1 - (cov.diag() + 1e-4).sqrt()).mean()
        + 0.04 * (cov - torch.diag(cov.diag())).square().sum() / C
    )


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = [3, 32, 64, 128, 256, 256, C]
        for i, (a, b) in enumerate(zip(channels, channels[1:])):
            layers.extend(
                [
                    nn.Conv2d(a, b, 3, 2 if i < 4 else 1, 1),
                    nn.GroupNorm(8, b),
                    nn.SiLU(),
                ]
            )
        self.base = nn.Sequential(*layers[:-3])
        self.top = nn.Sequential(*layers[-3:], nn.Conv2d(C, C, 1))

    def forward(self, x):
        h = self.base(x.float() / 127.5 - 1)
        return self.top(h), h


def field():
    sys.path.insert(0, str(ROOT / "work/field"))
    from fluidworld.core.belief_field import BeliefField
    from fluidworld.core.bio_mechanisms import HebbianDiffusion

    class IndependentHebbian(HebbianDiffusion):
        def update_and_modulate(self, u, diff):
            with torch.no_grad():
                corr = (u * F.avg_pool2d(u, 3, 1, 1)).clamp_min(0)
                self.trace = (
                    self.trace * self.hebbian_decay + self.hebbian_lr * corr
                ).clamp(0, self.hebbian_max)
            return diff * (1 + self.hebbian_gain * self.trace)

    f = BeliefField(C, spatial_hw=SIDE, n_evolve_steps=1, dilations=[1, 2])
    f.hebbian = IndependentHebbian(C, spatial_hw=SIDE)
    # We predict in encoder coordinates, bypassing upstream read/write adapters.
    for name in ("gate_proj", "value_proj", "read_proj", "log_decay", "norm"):
        delattr(f, name)
    return f


class Predictor(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.film = nn.Sequential(nn.Linear(6, C), nn.SiLU(), nn.Linear(C, C * 2))
        if kind in ("full", "v1"):
            self.core = field()
        elif kind == "vit":
            self.pos = nn.Parameter(torch.randn(1, SIDE**2, C) * 0.02)
            self.core = nn.TransformerEncoderLayer(
                C,
                6,
                1024,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
        else:
            self.core = nn.Sequential(nn.Linear(C, 1344), nn.SiLU(), nn.Linear(1344, C))
            self.diffusion = nn.Parameter(torch.zeros(C))
        self.gate = nn.Linear(C, C)
        self.norm = nn.RMSNorm(C)

    def start(self, z):
        if self.kind in ("full", "v1"):
            self.core.init_state(len(z), z.device, z.dtype)
            for x in (self.core.titans._M, self.core.titans._M_keys):
                x.zero_()
            self.core.hebbian.trace = 0

    def forward(self, z, a):
        x = z.permute(0, 2, 3, 1)
        gain, bias = self.film(a).chunk(2, -1)
        u = self.norm(x) * (1 + gain[:, None, None]) + bias[:, None, None]
        if self.kind == "vit":
            tokens = u.flatten(1, 2) + self.pos
            delta = (self.core(tokens) - tokens).reshape_as(u)
        elif self.kind in ("full", "v1"):
            y = u.permute(0, 3, 1, 2)
            delta = (self.core.evolve(y, a) - y).permute(0, 2, 3, 1) * 5
        else:
            delta = self.core(u)
            if self.kind != "nodiff":
                pad = F.pad(z, (1, 1, 1, 1), mode="replicate")
                lap = (
                    pad[:, :, 1:-1, :-2]
                    + pad[:, :, 1:-1, 2:]
                    + pad[:, :, :-2, 1:-1]
                    + pad[:, :, 2:, 1:-1]
                    - 4 * z
                )
                delta = delta + 0.4 * self.diffusion.sigmoid() * lap.permute(0, 2, 3, 1)
        return (x + 0.35 * self.gate(u).sigmoid() * delta).permute(0, 3, 1, 2)


class World(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.enc = Encoder()
        self.pred = Predictor(kind)
        self.deep = nn.Conv2d(C, 256, 1)
        self.inverse = nn.Sequential(
            nn.Linear(C * 4, 128), nn.SiLU(), nn.Linear(128, 6)
        )
        # Learned command abstraction. Preserve command order within each chunk.
        self.skill = nn.Sequential(nn.Linear(30, 128), nn.SiLU(), nn.Linear(128, 48))
        self.long_skill = nn.Sequential(
            nn.Linear(60, 128), nn.SiLU(), nn.Linear(128, 48)
        )
        self.jump = nn.Sequential(nn.Linear(C + 48, 384), nn.SiLU(), nn.Linear(384, C))

    def rollout(self, z, a):
        self.pred.start(z)
        seq = []
        for cmd in a.unbind(1):
            z = self.pred(z, cmd)
            seq.append(z)
        return torch.stack(seq, 1)

    def coarse(self, z):
        return F.avg_pool2d(z, 2)

    def macro(self, s, commands):
        embed = {5: self.skill, 10: self.long_skill}[commands.size(1)]
        k = embed(commands.flatten(1))[:, :, None, None].expand(-1, -1, 2, 2)
        return s + self.jump(torch.cat((s, k), 1).movedim(1, -1)).movedim(-1, 1)

    def loss(self, rgb, a, teacher=None, motion=0.0, anchor=0.0):
        b, t = a.shape[:2]
        frames = rgb.flatten(0, 1)
        z, h = self.enc(frames)
        z = z.unflatten(0, (b, t + 1))
        if teacher is None:
            target = z
            reg = sigreg(z)
        else:
            with torch.no_grad():
                target, h = teacher(frames)
                target = target.unflatten(0, (b, t + 1))
            reg = vicreg(z)
        pred = self.rollout(z[:, 0], a)
        main = F.mse_loss(pred, target[:, 1:])
        deep = F.mse_loss(
            self.deep(pred.flatten(0, 1)),
            h.unflatten(0, (b, t + 1))[:, 1:].flatten(0, 1),
        )
        # Train an inverse model on visual change only, never on joint state.
        d = self.coarse(z[:, -1] - z[:, 0]).flatten(1)
        inv = F.mse_loss(self.inverse(d), a.mean(1))
        s = self.coarse(z[:, 0])
        coarse = 0
        for i in range(0, t, 5):
            s = self.macro(s, a[:, i : i + 5])
            coarse = coarse + F.mse_loss(s, self.coarse(target[:, i + 5]))
        coarse = coarse / (t // 5)
        if t == 10:
            direct = self.macro(self.coarse(z[:, 0]), a)
            coarse = 0.5 * (coarse + F.mse_loss(direct, self.coarse(target[:, -1])))
        if motion:
            # Remove time-invariant scenery and match *changes* across episodes.
            # The diagonal identifies which movement belongs to each prediction.
            y = target[:, -1] - target[:, 0]
            idx = torch.arange(b, device=z.device)

            def match(x, ref):
                scores = F.normalize(x.flatten(1)) @ F.normalize(ref.flatten(1)).T
                return F.cross_entropy(scores / 0.12, idx)

            change = pred[:, -1] - z[:, 0]
            aux = match(change, y)
            aux = aux + match(s - self.coarse(z[:, 0]), self.coarse(y))
            if t == 10:
                aux = aux + match(direct - self.coarse(z[:, 0]), self.coarse(y))
            main = main + motion * aux / (2 + int(t == 10))
        if anchor:
            # Patchwise context target. No masks or simulator labels.
            small = F.avg_pool2d(frames.float() / 255, 4)
            ref = F.pixel_unshuffle(small, 4).unflatten(0, (b, t + 1))
            mean = ref.mean((0, 1), keepdim=True)
            scale = ((ref - mean).square().mean((0, 1), keepdim=True) + 0.0025).sqrt()
            ref = ((ref - mean) / scale).clamp(-4, 4)
            main = (
                main
                + anchor
                * (
                    F.mse_loss(z[:, :, :48], ref)
                    + F.mse_loss(pred[:, :, :48], ref[:, 1:])
                )
                * 0.5
            )
        return main + 0.12 * deep + 0.25 * inv + 0.5 * coarse + 0.1 * reg
