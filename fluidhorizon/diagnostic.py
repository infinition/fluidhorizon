"""Measure sensitivity to a visual intervention independently of pose."""

import json

import mujoco as mj
import numpy as np
import torch

from .env import ROOT, Arm
from .train import load, sample, windows


def effective_rank(z):
    x = z.double() - z.double().mean(0)
    p = torch.linalg.eigvalsh(x @ x.T).clamp_min(0)
    if p.sum() == 0:
        return 0.0
    p = p[p > 0] / p.sum()
    return float((-(p * p.log()).sum()).exp())


def pairs(n=128):
    env = Arm()
    frames = []
    try:
        for i in range(n):
            env.reset(seed=90000 + i)
            y = abs(env.data.mocap_pos[0, 1])
            for side in (-1, 1):
                env.data.mocap_pos[0, 1] = side * y
                mj.mj_forward(env.model, env.data)
                frames.append(env.render().copy())
    finally:
        env.close()
    return torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)


def sensitivity(z):
    x = z.view(-1, 2, z.size(1)).double()
    ratio = (x[:, 1] - x[:, 0]).norm(dim=1).mean() / (x - x.roll(1, 0)).norm(
        dim=2
    ).mean().clamp_min(1e-10)
    train = x[: len(x) // 2].flatten(0, 1)
    center = train.mean(0)
    train = train - center
    gram = train @ train.T
    weights = train.T @ torch.linalg.solve(
        gram + 0.01 * gram.diag().mean().clamp_min(1e-9) * torch.eye(len(train)),
        torch.tensor([-1.0, 1.0], dtype=torch.double).repeat(len(train) // 2),
    )
    score = (x[len(x) // 2 :] - center) @ weights
    return float(ratio), float(
        (
            (score[:, 1] > score[:, 0]).double() + 0.5 * (score[:, 1] == score[:, 0])
        ).mean()
    )


@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    data = list(windows("test", 1080, 10))
    x = sample(data, np.random.default_rng(591), len(data), 10)[0][:, 0]
    px = pairs()
    rows = []
    for group in ("motion", "anchor"):
        for seed in (17, 29, 43):
            path = (
                ROOT
                / "work"
                / f"{group}{'' if group == 'motion' and seed == 17 else seed}-pde.pt"
            )
            model, _ = load(path, "cpu")
            d = json.loads(path.with_suffix(".json").read_text())["10"]
            z = model.enc(x)[0].flatten(1)
            ratio, accuracy = sensitivity(model.enc(px)[0].flatten(1))
            rows.append(
                dict(
                    group=group,
                    seed=seed,
                    rank=effective_rank(z),
                    ratio=ratio,
                    accuracy=accuracy,
                    paired=d["paired_win"],
                    tip=d["pred"]["mlp"]["tip_mm"],
                    target=d["pred"]["mlp"]["target_mm"],
                )
            )
            print(json.dumps(rows[-1]))
    (ROOT / "docs/results/diagnostic.json").write_text(
        json.dumps(rows, indent=2) + "\n"
    )


if __name__ == "__main__":
    run()
