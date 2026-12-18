"""Frozen readouts. Train only on encoded frames from disjoint episodes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .train import load, sample, windows


def metrics(yhat, y):
    output = {}
    for name, s in (
        ("joints", slice(0, 6)),
        ("tip", slice(6, 9)),
        ("target", slice(9, 12)),
    ):
        err = yhat[:, s] - y[:, s]
        output[name] = round(
            float(1 - err.square().sum() / (y[:, s] - y[:, s].mean(0)).square().sum()),
            4,
        )
        if name != "joints":
            output[name + "_mm"] = round(float(err.norm(dim=1).mean() * 1000), 2)
    return output


def fit(x, y):
    mu, sy = y.mean(0), y.std(0).clamp_min(0.001)
    center = x.mean(0)
    scale = x.std().clamp_min(1e-5)
    x = (x - center) / scale
    target = (y - mu) / sy
    kernel = x @ x.T
    weights = x.T @ torch.linalg.solve(
        kernel + 0.01 * kernel.diag().mean() * torch.eye(len(x)), target
    )
    net = nn.Sequential(nn.Linear(x.size(1), 128), nn.SiLU(), nn.Linear(128, 12))
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    for _ in range(160):
        pick = torch.randint(len(x), (128,))
        loss = (net(x[pick]) - target[pick]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    def probe(z, truth):
        v = (z.flatten(1).cpu() - center) / scale
        return dict(
            linear=metrics((v @ weights) * sy + mu, truth),
            mlp=metrics(net(v) * sy + mu, truth),
        )

    return probe


def evaluate(path, device):
    torch.manual_seed(99)
    torch.set_num_threads(4)
    model, meta = load(path, device)
    rng = np.random.default_rng(591)
    train = list(windows("train", meta["episodes"], 10, True, meta.get("offset", 0)))
    test = list(windows("test", meta["episodes"], 10, True, meta.get("offset", 0)))
    features, labels = [], []
    with torch.no_grad():
        for _ in range(10):
            x, _, y = sample(train, rng, min(96, len(train)), 10)
            features.append(model.enc(x[:, 0].to(device))[0].cpu().flatten(1))
            labels.append(torch.tensor(y[:, 0]))
    probe = fit(torch.cat(features), torch.cat(labels))
    x, a, y = sample(test, rng, len(test), 10)
    y = torch.from_numpy(y)
    a = a.to(device).requires_grad_()
    z = model.enc(x[:, 0].to(device))[0].detach()
    pred = model.rollout(z, a)
    direction = torch.randn_like(z)
    grad = torch.autograd.grad((pred[:, -1] * direction).flatten(1).mean(1).sum(), a)[0]
    out = dict(
        meta=meta, n=len(test), action_grad=float(grad.flatten(1).norm(dim=1).mean())
    )
    with torch.no_grad():
        wrong = model.rollout(z, a.roll(1, 0))
        out["initial"] = probe(z, y[:, 0])
        for h in (1, 5, 10):
            future = model.enc(x[:, h].to(device))[0]
            r = pred[:, h - 1].detach()
            out[str(h)] = dict(
                pred=probe(r, y[:, h]),
                copy=probe(z, y[:, h]),
                observed=probe(future, y[:, h]),
                shuffled=probe(wrong[:, h - 1], y[:, h]),
                latent_std=float(r.std(0).mean()),
                paired_win=float(
                    (
                        (r - future).square().flatten(1).mean(1)
                        < (wrong[:, h - 1] - future).square().flatten(1).mean(1)
                    )
                    .float()
                    .mean()
                ),
            )
        s = model.coarse(z)
        jump = model.macro(s, a)
        composed = model.macro(model.macro(s, a[:, :5]), a[:, 5:])
        goal = model.coarse(future)

        def err(v):
            return (v - goal).square().flatten(1).mean(1)

        defect = (composed - jump).square().flatten(1).mean(1)
        out["coarse10"] = dict(
            direct=float(err(jump).mean()),
            composed=float(err(composed).mean()),
            copy=float(err(s).mean()),
            disagreement_error_r=float(
                np.corrcoef(defect.cpu().numpy(), err(jump).cpu().numpy())[0, 1]
            ),
        )
    path.with_suffix(".json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    print(path, out["10"]["pred"], out["10"]["paired_win"], out["coarse10"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--device", default="mps")
    args = p.parse_args()
    for path in args.paths:
        evaluate(path, args.device)
