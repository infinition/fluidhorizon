import argparse
import copy
import json
from time import perf_counter

import numpy as np
import torch

from .collect import DATA
from .env import ROOT
from .i18n import tr
from .models import VARIANTS, World


def windows(split, episodes, length, include_state=False, offset=0):
    for i in range(offset, offset + episodes):
        if (i % 11 in (3, 7)) != (split == "test"):
            continue
        with np.load(DATA / f"{i:06}.npz") as f:
            if len(f["a"]) >= length:
                yield (f["rgb"], f["a"], f["state"] if include_state else None)


def sample(data, rng, n, t):
    rgb, act, y = [], [], []
    for idx in rng.choice(len(data), n, replace=False):
        x, a, s = data[idx]
        start = rng.integers(0, len(a) - t + 1)
        rgb.append(x[start : start + t + 1])
        act.append(a[start : start + t])
        if s is not None:
            y.append(s[start : start + t + 1])
    return (
        torch.from_numpy(np.stack(rgb)).permute(0, 1, 4, 2, 3),
        torch.from_numpy(np.stack(act)),
        np.asarray(y),
    )


def train(args, data, kind):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = args.device
    model = World(kind).to(device)
    if args.init:
        model.load_state_dict(
            torch.load(args.init, map_location="cpu", weights_only=True)["weights"]
        )
    teacher = copy.deepcopy(model.enc).requires_grad_(False) if kind == "v1" else None
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    name = ROOT / "work" / f"{args.run}-{kind}"
    start = perf_counter()
    meta = dict(
        vars(args), kind=kind, params=sum(p.numel() for p in model.parameters())
    )
    print(json.dumps(meta), flush=True)
    for i in range(1, args.steps + 1):
        rgb, a, _ = sample(data, rng, args.batch, args.horizon)
        opt.zero_grad(set_to_none=True)
        loss = model.loss(
            rgb.to(device), a.to(device), teacher, args.motion, args.anchor
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if teacher:
            with torch.no_grad():
                for tgt, src in zip(teacher.parameters(), model.enc.parameters()):
                    tgt.lerp_(src, 0.01)
        if i == 1 or i % 10 == 0 or i == args.steps:
            value = loss.item()
            if not np.isfinite(value):
                raise FloatingPointError(value)
            print(
                tr("train", i),
                kind,
                round(value, 5),
                round(perf_counter() - start, 2),
                flush=True,
            )
    meta.update(loss=value, seconds=perf_counter() - start)
    temp = name.with_suffix(".partial")
    torch.save(dict(meta=meta, weights=model.state_dict()), temp)
    temp.replace(name.with_suffix(".pt"))


def load(path, device="mps"):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = World(ckpt["meta"]["kind"])
    model.load_state_dict(ckpt["weights"])
    return model.to(device).eval(), ckpt["meta"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    p.add_argument("--episodes", type=int, default=1080)
    p.add_argument("--anchor", type=float, default=0.0)
    p.add_argument("--motion", type=float, default=0.0)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--init")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--horizon", type=int, choices=[5, 10], default=10)
    p.add_argument("--device", choices=["mps", "cpu"], default="mps")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--run", default="pilot")
    args = p.parse_args()
    data = list(windows("train", args.episodes, args.horizon, offset=args.offset))
    for kind in args.models:
        train(args, data, kind)
