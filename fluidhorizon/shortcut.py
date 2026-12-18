"""Can a visual model prefer clearance when a barrier invalidates a shortcut?"""

import argparse
import json
from pathlib import Path

import numpy as np

from .env import SCALE, Arm
from .forks import score
from .train import load


def alternatives(env):
    # Both plans receive identical privileged endpoints. The ranker only sees
    # the two RGB images and proposed commands. No controller is being tested.
    q = env.data.ctrl.copy()
    goal = env.goals[0]
    high = goal.copy()
    high[1:4] = [-0.6, 0.6, -0.26]
    lift = high.copy()
    lift[0] = q[0]
    tapes = []
    for via in (False, True):
        ctrl = q.copy()
        seq = []
        for t in range(50):
            target = goal
            if via and t < 35:
                target = lift if t < 12 else high
            a = np.clip((target - ctrl) / SCALE, -1, 1)
            ctrl += a * SCALE
            seq.append(a)
        tapes.append(seq)
    return np.asarray(tapes, dtype="f")


def collect(env, seed):
    obs, _ = env.reset(seed=seed)
    tapes = alternatives(env)
    costs = []
    for tape in tapes:
        env.reset(seed=seed)
        for cmd in tape:
            env.advance(cmd)
        costs.append(env.distance * 1000)
    return np.stack((obs["rgb"], obs["goal"])), tapes, np.array(costs)


def run(paths, count, out):
    sims = [Arm(task) for task in ("reach", "detour")]
    try:
        cases = [[collect(env, 60000 + i) for i in range(count)] for env in sims]
    finally:
        for env in sims:
            env.close()
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(*cases))
    rows = []
    for path in paths:
        m, _ = load(path)
        scores = [score(m, batch, "mps") for batch in cases]
        for stride in (1, 5, 10):
            for i in range(count):
                row = dict(seed=i + 60000, model=path.stem, stride=stride)
                for key, (pred, y) in zip(("open", "wall"), scores):
                    row[key + "_mm"] = y[i].tolist()
                    row[key + "_delta"] = float(pred[stride][i, 0] - pred[stride][i, 1])
                rows.append(row)
    out.write_text(json.dumps(rows, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--out", type=Path, default=Path("work/shortcut.json"))
    args = p.parse_args()
    run(args.paths, args.count, args.out)
