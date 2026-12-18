"""Intervene on goal direction while keeping the arm and cube fixed."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from .cube import Cube, point, script
from .imitation import run
from .train import load


@torch.no_grad()
def diagnose(path, output):
    env = Cube()
    model, _ = load(path)
    capture = env.render
    refs = []
    try:
        for i in range(32):
            env.render = capture
            obs, _ = env.reset(seed=30000 + i)
            env.render = lambda *_: obs["rgb"]
            a, info = run(env, script(env))
            if info["success"]:
                refs.append((obs["goal"], a, env.pan))
        env.render = capture
        t = ((max(len(a) for _, a, _ in refs) + 9) // 10) * 10
        tape = torch.tensor(
            np.stack([np.pad(a, ((0, t - len(a)), (0, 0))) for _, a, _ in refs]),
            device="mps",
            dtype=torch.float32,
        )

        def encode(x):
            return model.enc(torch.from_numpy(x).permute(0, 3, 1, 2).to("mps"))[0]

        library = np.stack([g for g, _, _ in refs])
        keys = encode(library)
        rows = []
        for seed in range(40000, 40032):
            obs, _ = env.reset(seed=seed)
            ref = env.reference
            # reset() calls ik(), then configures the same goal image on ref.
            xy = point(env.rad, -env.pan)
            ref.qpos[6:8] = xy
            for data in (ref, env.data):
                data.mocap_pos[0, :2] = xy
                mj.mj_forward(env.model, data)
            start, goal = (
                np.stack((obs["rgb"], env.render())),
                np.stack((obs["goal"], env.render(ref))),
            )
            z, g = encode(start), encode(goal)

            def cost(u, v):
                return (u - v[:, None]).square().flatten(2).mean(2)

            candidates = {
                "pixel": torch.tensor(
                    ((library[None].astype(float) - goal[:, None]) ** 2).mean((2, 3, 4))
                ),
                "encoder": cost(keys[None], g),
            }
            for stride in (5, 10):
                end = model.coarse(z).repeat_interleave(len(refs), 0)
                for chunk in tape.split(stride, 1):
                    end = model.macro(end, chunk.repeat(2, 1, 1))
                candidates[f"macro{stride}"] = cost(
                    end.unflatten(0, (2, len(refs))), model.coarse(g)
                )
            for mode, c in candidates.items():
                scores = c.cpu().numpy()
                best = scores.argmin(1)
                dirs = [refs[j][2] for j in best]
                rows.append(
                    dict(
                        seed=seed,
                        mode=mode,
                        swap=bool(dirs[0] * dirs[1] < 0),
                        both=bool(dirs[0] * env.pan > 0 and dirs[1] * env.pan < 0),
                        correct=int(dirs[0] * env.pan > 0) + int(dirs[1] * env.pan < 0),
                        score_correlation=float(np.corrcoef(scores)[0, 1]),
                    )
                )
    finally:
        env.close()
    output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    for mode in candidates:
        subset = [r for r in rows if r["mode"] == mode]
        print(
            mode,
            sum(r["swap"] for r in subset),
            sum(r["both"] for r in subset),
            sum(r["correct"] for r in subset),
            np.mean([r["score_correlation"] for r in subset]),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--out", type=Path, default=Path("work/mirror.json"))
    args = p.parse_args()
    diagnose(args.path, args.out)
