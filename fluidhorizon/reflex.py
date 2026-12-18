"""Transfer the validation and fallback protocol to whole manipulation skills."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np
import torch
import torch.nn.functional as F

from .cube import Cube, point, script
from .imitation import run
from .train import load


def threshold(rows):
    # Evaluate complete tie groups: a deployed >= threshold cannot split one.
    for tau in sorted({r["confidence"] for r in rows}):
        region = [r for r in rows if r["confidence"] >= tau]
        if (
            len(region) >= max(50, 0.2 * len(rows))
            and np.mean([r["held"] for r in region]) >= 0.985
        ):
            return tau
    return None


def rollout(env, a):
    for cmd in a:
        _, _, done, _, _ = env.step(cmd)
        if done:
            return True, True
    for _ in range(20):
        _, _, done, _, _ = env.step(np.zeros(6))
        if done:
            return False, True
    return False, False


@torch.no_grad()
def experiment(path, out):
    model, _ = load(path)
    env = Cube()
    capture = env.render
    blank = np.zeros((64, 64, 3), np.uint8)
    env.render = lambda *_: blank

    def initial(seed, shift):
        env.reset(seed=seed)
        if shift:
            env.pan += np.sign(env.pan) * 0.30
            xy = point(env.rad, env.pan)
            env.reference.qpos[6:8] = xy
            for d in (env.data, env.reference):
                d.mocap_pos[0, :2] = xy
                mj.mj_forward(env.model, d)
        return np.stack((capture(), capture(env.reference)))

    def key(x, mode):
        if mode == "rgb":
            return x[:, 1].astype("f").reshape(len(x), -1) / 255
        batch = torch.from_numpy(x).flatten(0, 1).permute(0, 3, 1, 2).to("mps")
        z = model.enc(batch)[0].flatten(1).unflatten(0, (len(x), 2))
        return F.normalize(z[:, 1] - z[:, 0]).cpu().numpy()

    refs = []
    rows = []
    limits = {}
    try:
        for i in range(32):
            pair = initial(30000 + i, False)
            a, info = run(env, script(env))
            if info["success"]:
                refs.append((pair, a))
        bank = {
            mode: key(np.stack([x for x, _ in refs]), mode)
            for mode in ("change", "rgb")
        }
        for split, start, n in (
            ("cal", 80000, 128),
            ("test", 81000, 96),
            ("shift", 82000, 48),
        ):
            for seed in range(start, start + n):
                pair = initial(seed, split == "shift")
                # Snapshot before moving. Each alternative begins at the same state.
                original = env.data
                start_time = perf_counter()
                next(script(env))
                teacher_ms = (perf_counter() - start_time) * 1000
                env.data = mj.MjData(env.model)
                mj.mj_copyData(env.data, env.model, original)
                _, expert = run(env, script(env))
                for mode, keys in bank.items():
                    env.data = mj.MjData(env.model)
                    mj.mj_copyData(env.data, env.model, original)
                    env.steps = env.dwell = 0
                    env.lifted = False
                    t = perf_counter()
                    dist = ((keys - key(pair[None], mode)) ** 2).mean(1)
                    j = int(dist.argmin())
                    ms = (perf_counter() - t) * 1000
                    ok, held = rollout(env, refs[j][1])
                    conf = -float(dist[j])
                    accepted = (
                        split != "cal"
                        and limits[mode] is not None
                        and conf >= limits[mode]
                    )
                    rows.append(
                        dict(
                            seed=seed,
                            split=split,
                            mode=mode,
                            index=j,
                            confidence=conf,
                            immediate=ok,
                            held=held,
                            accepted=accepted,
                            teacher=expert["success"],
                            success=held if accepted else expert["success"],
                            selection_ms=ms,
                            teacher_first_ms=teacher_ms,
                        )
                    )
                env.data = original
            for mode in bank:
                r = [x for x in rows if x["split"] == split and x["mode"] == mode]
                if split == "cal":
                    limits[mode] = threshold(r)
                print(
                    split,
                    mode,
                    n,
                    limits[mode],
                    sum(x["immediate"] for x in r),
                    sum(x["held"] for x in r),
                    sum(x["accepted"] for x in r),
                    sum(x["accepted"] and not x["held"] for x in r),
                    sum(x["success"] for x in r),
                    flush=True,
                )
    finally:
        env.close()
    out.write_text(
        json.dumps(dict(limits=limits, rows=rows), indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--out", type=Path, default=Path("work/reflex.json"))
    args = p.parse_args()
    experiment(args.path, args.out)
