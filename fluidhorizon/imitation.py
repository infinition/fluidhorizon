"""One-shot retrieval of a demonstrated trajectory from a desired RGB frame."""

import argparse
import json
from pathlib import Path

import numpy as np

from .cube import Cube, script


def run(env, actions):
    seq = []
    max_z = 0.0
    for a in actions:
        _, _, done, stop, info = env.step(a)
        seq.append(a.copy())
        max_z = max(max_z, info["height"])
        if done or stop:
            break
    return np.stack(seq), dict(
        success=done, peak_mm=max_z * 1000, final_mm=info["distance"] * 1000
    )


def benchmark(output, task, train=32, test=32):
    output.mkdir(exist_ok=True, parents=True)
    env = Cube(task)
    bank = []
    rows = []
    # Blind execution after the first image. Skip unused camera frames.
    capture = env.render

    def initial(seed):
        env.render = capture
        obs, _ = env.reset(seed=seed)
        env.render = lambda *_: obs["rgb"]
        return obs["goal"].astype("f")

    try:
        for i in range(train):
            goal = initial(30000 + i)
            a, info = run(env, script(env))
            if info["success"]:
                bank.append((goal, a))
        if not bank:
            raise RuntimeError(task)
        keys = np.stack([g for g, _ in bank])
        for i in range(test):
            seed = 40000 + i
            for mode in ("fixed", "nearest"):
                goal = initial(seed)
                j = (
                    np.argmin(((keys - goal) ** 2).mean((1, 2, 3)))
                    if mode == "nearest"
                    else 0
                )
                a, info = run(env, bank[j][1])
                info.update(
                    task=task, mode=mode, seed=seed, bank_size=len(bank), index=int(j)
                )
                rows.append(info)
                np.savez(
                    output / f"{task}-{mode}-{seed}.npz",
                    a=a,
                    task=task,
                    seed=seed,
                    label=f"kNN / {mode}",
                )
    finally:
        env.close()
    (output / f"{task}.json").write_text(json.dumps(rows, indent=2) + "\n")
    for mode in ("fixed", "nearest"):
        print(
            task,
            mode,
            len(bank),
            sum(r["success"] for r in rows if r["mode"] == mode),
            test,
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("work/imitation"))
    p.add_argument("--tasks", nargs="+", default=["place", "push"])
    args = p.parse_args()
    for task in args.tasks:
        benchmark(args.out, task)
