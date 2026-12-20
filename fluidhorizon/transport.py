"""Find a scalar, visually identifiable effect of an ordered command path."""

from itertools import permutations

import numpy as np
import torch
from scipy.linalg import eigh
from scipy.ndimage import gaussian_filter

from .env import ROOT, SCALE
from .train import load


def signature(a):
    """First increment and signed areas of a polygonal command path."""
    prefix = np.cumsum(a, 0) - a
    s = prefix.T @ a
    return np.sum(a, 0), 0.5 * (s - s.T)


def compose(left, right):
    x, u = left
    y, v = right
    cross = np.outer(x, y)
    return x + y, u + v + 0.5 * (cross - cross.T)


DISTINCT = tuple(np.array(list(permutations(range(6), 3))).T)


def third(a):
    """Integrate X_i dX_j (X_end - X)_k exactly on linear segments."""
    mid = a.cumsum(0) - 0.5 * a
    after = a.sum(0) - mid

    def products(x, y, z):
        return ((x[:, :, None] * y[:, None, :]).reshape(len(x), 36).T @ z).reshape(
            6, 6, 6
        )

    return products(mid, a, after) - products(a, a, a) / 12


def sketch(tape, kind):
    a = tape.astype(float) * SCALE
    d, area = signature(a)
    if kind == "third":
        return np.round(np.r_[d, area[np.triu_indices(6, 1)], third(a)[DISTINCT]], 6)
    if kind == "rule":
        # Hand-coded controller knowledge. A closure after lowering the
        # wrist toggles carrying. This does not read simulator contacts.
        q = a.cumsum(0)
        down = np.abs(q[:, 3]) > 0.20
        grip = q[:, 5] < -0.15
        changes = np.diff(grip.astype(int), prepend=0)
        state = np.cumsum(changes * down)
        return np.array([a[:, 0] @ state])
    if kind == "area":
        return np.round(np.r_[d, area[np.triu_indices(6, 1)]], 6)
    if kind == "sum":
        return np.round(d, 6)
    if kind.startswith("trim"):
        return sketch(tape[np.any(np.abs(a) > 1e-7, 1)], "clock" + kind[4:])
    if kind.startswith("clock"):
        return np.round(
            np.concatenate([part.sum(0) for part in np.array_split(a, int(kind[5:]))]),
            6,
        )
    raise ValueError(kind)


def tapes(row):
    return np.split(row["actions"], row["lengths"].cumsum()[:-1])


def training(folder):
    starts, ends, bank = [], [], []
    for p in sorted(folder.glob("*.npz")):
        with np.load(p) as data:
            moves = tapes(data)
            bank.extend(moves)
            starts.extend([data["x"]] * len(moves))
            ends.extend(data["y"])
    return np.stack(starts), np.stack(ends), bank


def moments(weight):
    # Centroid of change, independent of the total visible area.
    y, x = np.indices(weight.shape[-2:])
    return np.column_stack([(weight * u).sum((1, 2)) for u in (x, y)]) / weight.sum(
        (1, 2)
    )[:, None].clip(1e-10)


class Vision:
    def __init__(self, mode):
        self.mode = mode
        if mode in ("fluid", "stem", "random"):
            self.model, _ = load(ROOT / "work/cube-pde.pt")
            if mode == "random":
                from .models import Encoder

                torch.manual_seed(553)
                self.model.enc = Encoder().to("mps").eval()

    @torch.no_grad()
    def features(self, images, fitting):
        out = []
        if fitting:
            self.stats = []
        for i, batch in enumerate(images):
            x = batch.astype(float) / 255
            if fitting:
                self.stats.append([np.median(x, axis=0)])
            stats = self.stats[i]
            if self.mode == "rgb":
                f = x.reshape(len(x), -1)
            elif self.mode in ("stem", "random"):
                data = torch.from_numpy(batch).permute(0, 3, 1, 2).to("mps")
                h = self.model.enc.base[:3](data.float() / 127.5 - 1)
                f = (
                    torch.nn.functional.avg_pool2d(h, 4)
                    .flatten(1)
                    .cpu()
                    .numpy()
                    .astype(float)
                )
            elif self.mode == "fluid":
                data = torch.from_numpy(batch).permute(0, 3, 1, 2).to("mps")
                f = self.model.enc(data)[0].flatten(1).cpu().numpy().astype(float)
            elif self.mode == "red":
                # Strong reference using knowledge of target appearance.
                f = moments((x[..., 0] - x[..., 1:].max(-1)).clip(0) ** 2)
            elif self.mode == "residual":
                f = moments(np.square(x - stats[0]).sum(-1))
            elif self.mode == "blur":
                f = gaussian_filter(x, (0, 2, 2, 0)).reshape(len(x), -1)
            else:
                raise ValueError(self.mode)
            if fitting:
                stats.extend([f.mean(0), np.sqrt(np.var(f, axis=0).sum()).clip(1e-10)])
            out.append((f - stats[1]) / stats[2])
        return np.concatenate(out, axis=1)


class Transport:
    """h_end(image) - h_start(image) = beta @ path.

    Select the action projection with highest between-view agreement. The
    visual regressor is additive, so its score has separate start/end terms.
    No joint states, grasp events, pose or reach labels are needed.
    """

    def __init__(self, features, bank, kind):
        self.kind = kind
        a = np.stack([sketch(t, kind) for t in bank])
        self.mean = a.mean(0)
        a -= self.mean
        k = features @ features.T
        # Discard numerically constant or collinear command directions.
        u, s, vh = np.linalg.svd(a, full_matrices=False)
        keep = s > s.max() * 0.001
        if not keep.any():
            # No variation in this descriptor. All candidates tie.
            self.effect = np.zeros(a.shape[1])
            self.readout = np.zeros(features.shape[1])
            self.scale, self.agreement = 1., 0.
            return
        u = u[:, keep]
        beta = vh[keep].T / s[keep]
        strength = 0.001 * np.trace(k) / len(k)
        solve = np.linalg.solve(k + strength * np.eye(len(k)), u)
        # Equivalent to maximizing the Rayleigh quotient on action coordinates.
        value, direction = eigh(u.T @ (k @ solve))
        w = direction[:, -1]
        self.agreement = float(value[-1])
        self.effect = beta @ w
        self.readout = features.T @ (solve @ w)
        self.scale = np.std(a @ self.effect)

    def cost(self, features, candidates):
        expected = features @ self.readout
        observed = (
            np.stack([sketch(t, self.kind) for t in candidates]) - self.mean
        ) @ self.effect
        return np.abs(expected[:, None] - observed[None, :]) / self.scale
