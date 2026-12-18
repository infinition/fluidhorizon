"""Restrict high-level choices to feasible commands from a demo library."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .cube import Cube, script
from .imitation import run
from .train import load


@torch.no_grad()
def benchmark(path, out):
    out.mkdir(exist_ok=True, parents=True)
    env = Cube("place")
    model, _ = load(path)
    capture = env.render

    def initial(seed):
        env.render = capture
        obs, _ = env.reset(seed=seed)
        env.render = lambda *_: obs["rgb"]
        return obs

    def encode(images):
        x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).to("mps")
        return model.enc(x)[0]

    rows = []
    try:
        demos = []
        for i in range(32):
            obs = initial(30000 + i)
            a, info = run(env, script(env))
            if info["success"]:
                demos.append((obs["goal"], a))
        keys = encode([g for g, _ in demos])
        # Fill short traces with hold commands to a common simulated deadline.
        t = max(len(a) for _, a in demos)
        t = ((t + 9) // 10) * 10
        actions = torch.tensor(
            np.stack([np.pad(a, ((0, t - len(a)), (0, 0))) for _, a in demos]),
            dtype=torch.float32,
            device="mps",
        )
        for seed in range(40000, 40032):
            obs = initial(seed)
            z, g = encode([obs["rgb"], obs["goal"]]).split(1)
            candidates = {"encoder": (keys - g).square().flatten(1).mean(1)}
            for stride in (5, 10):
                end = model.coarse(z).expand(len(demos), -1, -1, -1)
                for chunk in actions.split(stride, 1):
                    end = model.macro(end, chunk)
                candidates[f"macro{stride}"] = (
                    (end - model.coarse(g)).square().flatten(1).mean(1)
                )
            for mode, cost in candidates.items():
                initial(seed)
                j = int(cost.argmin().item())
                a, info = run(env, demos[j][1])
                info.update(seed=seed, mode=mode, index=j, model=path.stem)
                rows.append(info)
                np.savez(
                    out / f"{mode}-{seed}.npz",
                    a=a,
                    task="place",
                    seed=seed,
                    label=f"{path.stem} / {mode}",
                )
    finally:
        env.close()
    (out / "options.json").write_text(json.dumps(rows, indent=2) + "\n")
    for mode in ("encoder", "macro5", "macro10"):
        print(
            path, mode, sum(x["success"] for x in rows if x["mode"] == mode), flush=True
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    args = p.parse_args()
    for path in args.paths:
        benchmark(path, Path("work") / f"options-{path.stem}")
