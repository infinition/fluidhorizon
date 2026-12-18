"""Held-out option selection with matched scene subtraction."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
import torch.nn.functional as F

from .cube import Cube, point, script
from .imitation import run
from .train import load


@torch.no_grad()
def benchmark(path, out, count):
    out.mkdir(exist_ok=True, parents=True)
    env = Cube()
    model, _ = load(path)
    capture = env.render
    rows = []

    def initial(seed):
        env.render = capture
        obs, _ = env.reset(seed=seed)
        env.render = lambda *_: obs["rgb"]
        return np.stack((obs["rgb"], obs["goal"]))

    def embed(x):
        frames = torch.from_numpy(x).flatten(0, 1).permute(0, 3, 1, 2).to("mps")
        z = model.enc(frames)[0].flatten(1).unflatten(0, (len(x), 2))
        return {
            "latent": z[:, 1],
            "change": F.normalize(z[:, 1] - z[:, 0]),
            "rgb": frames.float().flatten(1).unflatten(0, (len(x), 2))[:, 1],
        }

    try:
        refs = []
        for i in range(32):
            pair = initial(30000 + i)
            a, info = run(env, script(env))
            if info["success"]:
                refs.append((pair, a, env.pan))
        keys = embed(np.stack([x for x, _, _ in refs]))
        # Paired goal intervention. Neither physical coordinates nor training
        # labels are passed to the image encoders or the ranking function.
        for seed in range(70000, 70000 + count):
            pair = initial(seed)
            ref = env.reference
            xy = point(env.rad, -env.pan)
            ref.qpos[6:8] = xy
            for data in (ref, env.data):
                data.mocap_pos[0, :2] = xy
                mj.mj_forward(env.model, data)
            mirror = np.stack((capture(), capture(ref)))
            queries = embed(np.stack([pair, mirror]))
            for mode, q in queries.items():
                cost = (keys[mode][None] - q[:, None]).square().mean(2)
                j, k = cost.argmin(1).tolist()
                initial(seed)
                a, info = run(env, refs[j][1])
                info.update(
                    seed=seed,
                    mode=mode,
                    index=j,
                    mirror_index=k,
                    swap=bool(refs[j][2] * refs[k][2] < 0),
                    both=bool(refs[j][2] * env.pan > 0 and refs[k][2] * env.pan < 0),
                )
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
    (out / "change.json").write_text(json.dumps(rows, indent=2) + "\n")
    for mode in keys:
        samples = [i for i in rows if i["mode"] == mode]
        print(
            mode,
            len(samples),
            sum(i["success"] for i in samples),
            sum(i["both"] for i in samples),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--out", type=Path, default=Path("work/change"))
    args = p.parse_args()
    benchmark(args.path, args.out, args.count)
