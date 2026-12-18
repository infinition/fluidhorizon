"""Measure policy-relevant error by replaying identical action forks in MuJoCo."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from scipy.stats import rankdata

from .env import Arm
from .train import load


def forks(env, seed, n, horizon):
    rng = np.random.default_rng(seed + 80000)
    obs, _ = env.reset(seed=seed)
    # Candidate commands are sampled without access to the target or state.
    a = rng.uniform(-1, 1, (n, horizon // 5, 6)).astype("f")
    a = np.repeat(a, 5, axis=1)
    orig = env.data
    costs = []
    try:
        for tape in a:
            env.data = mj.MjData(env.model)
            mj.mj_copyData(env.data, env.model, orig)
            env.steps = 0
            for cmd in tape:
                env.advance(cmd)
            costs.append(env.distance * 1000)
    finally:
        env.data = orig
    return np.stack([obs["rgb"], obs["goal"]]), a, np.array(costs)


@torch.no_grad()
def score(model, batch, device):
    b = len(batch)
    frames, a, truth = map(np.stack, zip(*batch))
    n = a.shape[1]
    x = torch.from_numpy(frames).flatten(0, 1).permute(0, 3, 1, 2).to(device)
    z, g = model.enc(x)[0].unflatten(0, (b, 2)).unbind(1)
    z = z.repeat_interleave(n, 0)
    commands = torch.from_numpy(a).flatten(0, 1).to(device)
    out = {}
    for stride in (1, 5, 10):
        if stride == 1:
            end = model.rollout(z, commands)[:, -1]
            goal = g
        else:
            end = model.coarse(z)
            for block in commands.split(stride, 1):
                end = model.macro(end, block)
            goal = model.coarse(g)
        out[stride] = (
            (end - goal.repeat_interleave(n, 0))
            .square()
            .flatten(1)
            .mean(1)
            .reshape(b, n)
            .cpu()
            .numpy()
        )
    return out, truth


def run(paths, count, n, device, out):
    models = {p.stem: load(p, device)[0] for p in paths}
    rows = []
    for task in ("reach", "detour"):
        env = Arm(task)
        try:
            for start in range(0, count, 8):
                seeds = range(50000 + start, 50000 + min(start + 8, count))
                batch = [forks(env, seed, n, 30) for seed in seeds]
                for name, model in models.items():
                    costs, truth = score(model, batch, device)
                    for stride, scores in costs.items():
                        for seed, pred, y in zip(seeds, scores, truth):
                            j = np.argmin(pred)
                            rho = np.corrcoef(rankdata(pred), rankdata(y))[0, 1]
                            rows.append(
                                dict(
                                    task=task,
                                    seed=seed,
                                    model=name,
                                    stride=stride,
                                    rho=float(rho),
                                    regret_mm=float(y[j] - y.min()),
                                    random_mm=float(y.mean() - y.min()),
                                    percentile=float((rankdata(y)[j] - 1) / (n - 1)),
                                    n=n,
                                )
                            )
        finally:
            env.close()
        print(task, len(rows), flush=True)
    out.write_text(json.dumps(rows, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--device", default="mps")
    p.add_argument("--out", type=Path, default=Path("work/forks.json"))
    args = p.parse_args()
    run(args.paths, args.count, args.n, args.device, args.out)
