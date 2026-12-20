"""Paired transfers with false closures at clearance."""

import argparse

import mujoco as mj
import numpy as np

from .effects import OUT, Bench, blend
from .env import SCALE


def loop(env, turn, grasp, profile):
    home = env.high.copy()
    targets = [home[None]]

    def add(q, n):
        targets.append(blend(targets[-1][-1], q, n))

    down = env.low.copy() if grasp else home.copy()
    add(down, 22 + profile)
    shut = down.copy()
    shut[5] = 0.14
    add(shut, 15 + profile)
    up = home.copy()
    up[5] = 0.14
    add(up, 23 + profile)
    up[0] = turn
    add(up, [24, 26, 30, 37, 42][profile])
    shut[0] = turn
    add(shut, 23 + profile)
    down[0] = turn
    add(down, 15 + profile)
    final = home.copy()
    final[0] = turn
    add(final, 22 + profile)
    return (np.diff(np.concatenate(targets), axis=0) / SCALE).astype("f")


def plan(env, real, fake, first, profile):
    # Each excursion returns while open. Its net increment vanishes.
    moves = []
    for grasp in [first, not first]:
        turn = real if grasp else fake
        moves.append(loop(env, turn, grasp, profile))
        q = np.zeros(6)
        q[0] = turn
        back = blend(q, q * 0, 24 + 4 * profile)
        moves.append(
            (np.diff(np.concatenate([q[None], back]), axis=0) / SCALE).astype("f")
        )
    tape = np.concatenate(moves)
    assert abs(tape).max() < 1.00001
    return tape


def generate(part):
    path = OUT / part
    path.mkdir(parents=True, exist_ok=True)
    env = Bench()
    try:
        if part == "learn":
            starts = np.linspace(-0.97, 0.97, 37)
            arms = [
                (0.16, -0.16),
                (-0.16, 0.16),
                (0, 0),
                (0.16, 0),
                (0, 0.16),
                (-0.16, 0),
                (0, -0.16),
            ]
        else:
            starts = np.random.default_rng(65819).uniform(-0.36, 0.36, 32)
            arms = [(u, -u) for u in (-0.72, -0.48, -0.24, 0, 0.24, 0.48, 0.72)]
        for i, x in enumerate(starts):
            file = path / f"{i:04d}.npz"
            if file.exists():
                continue
            rgb = env.start_at(x)
            init = mj.MjData(env.model)
            mj.mj_copyData(init, env.model, env.data)
            results = []
            for j, (real, fake) in enumerate(arms):
                mj.mj_copyData(env.data, env.model, init)
                env.steps = 0
                rng = np.random.default_rng(i * 100 + j + 177)
                first = bool(i % 2) if part == "decoy" else bool(rng.integers(2))
                profile = 3 + (i // 2) % 2 if part == "decoy" else int(rng.integers(3))
                tape = plan(env, real, fake, first, profile)
                frame, pos, ok, q = env.execute(tape)
                results.append((frame, pos, ok, q, tape))
            y, p, ok, q, actions = zip(*results)
            np.savez(
                file,
                x=rgb,
                y=y,
                xyz=p,
                ok=ok,
                arm=q,
                start=x,
                effects=arms,
                lengths=[len(a) for a in actions],
                actions=np.concatenate(actions),
            )
            if i % 4 == 0:
                print(part, i, sum(ok), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["learn", "decoy"])
    generate(p.parse_args().part)
