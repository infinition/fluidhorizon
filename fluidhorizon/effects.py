"""Interventions with matched arm endpoints. All distances in SI units."""

import argparse

import mujoco as mj
import numpy as np

from .cube import Cube, point
from .env import ROOT, SCALE

OUT = ROOT / "work/effects"
R = 0.218
PARK = -1.28


def blend(a, b, n):
    t = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, n + 1) / n)
    return a + (b - a) * t[:, None]


class Bench(Cube):
    def __init__(self, size=64):
        super().__init__(limit=600, size=size)
        self.high = self.ik(R - 0.019, 0.072, 0, 0.46)
        self.low = self.ik(R - 0.019, 0.011, 0, 0.46)

    def start_at(self, start):
        d = self.data
        mj.mj_resetData(self.model, d)
        d.qpos[:6] = d.ctrl[:] = self.high
        d.qpos[0] = d.ctrl[0] = start
        d.qpos[6:9] = [*point(R, start), 0.016]
        d.qpos[9:13] = [np.cos(start / 2), 0, 0, -np.sin(start / 2)]
        d.mocap_pos[0] = [0, 0, -1]
        mj.mj_forward(self.model, d)
        self.steps = 0
        return self.render()

    def photo(self, angle):
        d = self.reference
        mj.mj_resetData(self.model, d)
        d.qpos[:6] = d.ctrl[:] = self.high
        d.qpos[0] = d.ctrl[0] = PARK
        d.qpos[6:9] = [*point(R, angle), 0.016]
        d.mocap_pos[0] = [0, 0, -1]
        mj.mj_forward(self.model, d)
        return self.render(d)

    def tape(self, carry, empty, pattern=0):
        # A family of controllers. The learner sees the concatenated commands only.
        high = self.high.copy()
        low = self.low.copy()
        closed = low.copy()
        closed[5] = 0.14
        up = high.copy()
        up[5] = 0.14
        # The two rotations can each have either sign.
        spans = [
            (22, 15, 23, 24, 23, 15, 22, 24),
            (24, 17, 25, 30, 26, 16, 24, 30),
            (23, 16, 24, 26, 24, 16, 23, 26),
            (24, 18, 24, 48, 25, 17, 24, 48),
            (23, 16, 24, 36, 26, 15, 22, 36),
        ][pattern]
        dest = [
            low,
            closed,
            up,
            up.copy(),
            closed.copy(),
            low.copy(),
            high.copy(),
            high.copy(),
        ]
        for x in dest[3:7]:
            x[0] = carry
        dest[7][0] = carry + empty
        targets = [high[None]]
        for k, (b, n) in enumerate(zip(dest, spans)):
            targets.append(blend(targets[-1][-1], b, n))
            if (pattern == 3 and k in (0, 2, 4, 6)) or (pattern == 4 and k in (2, 6)):
                targets.append(
                    np.repeat(
                        b[None],
                        (25, 4, 35, 7)[k // 2]
                        if pattern == 3
                        else (0, 35, 0, 45)[k // 2],
                        axis=0,
                    )
                )
        tape = np.diff(np.concatenate(targets), axis=0) / SCALE
        assert np.abs(tape).max() < 1.00001
        return tape.astype("f")

    def execute(self, tape, film=None):
        d = self.data
        peak = 0.0
        for a in tape:
            self.advance(a)
            if self.touch:
                peak = max(peak, d.qpos[8])
            if film is not None:
                film(self)
        # Standardize the camera view with a physical retreat. The learning
        # algorithm never sees its commands. The cube remains a free body.
        q = d.ctrl.copy()
        end = self.high.copy()
        end[0] = PARK
        for u in blend(q, end, 64):
            self.advance((u - d.ctrl) / SCALE)
            if film is not None:
                film(self)
        for _ in range(10):
            self.advance(np.zeros(6))
        stable = (
            d.qpos[8] < 0.021 and np.linalg.norm(d.qvel[6:9]) < 0.04 and not self.touch
        )
        return (
            self.render(),
            d.qpos[6:9].copy(),
            bool(peak > 0.055 and stable),
            d.qpos[:6].copy(),
        )


def generate(env, starts, arms, patterns, path):
    path.mkdir(exist_ok=True, parents=True)
    for i, x in enumerate(starts):
        outfile = path / f"{i:04d}.npz"
        if outfile.exists():
            continue
        rgb = env.start_at(x)
        init = mj.MjData(env.model)
        mj.mj_copyData(init, env.model, env.data)
        results = []
        for j, (carry, empty) in enumerate(arms):
            mj.mj_copyData(env.data, env.model, init)
            env.steps = 0
            a = env.tape(carry, empty, patterns[i, j])
            if path.name == "delay":
                # Empty sweep at clearance, with the jaw open throughout.
                q = np.zeros(6)
                visit = q.copy()
                visit[0] = (-1) ** (i // 2) * (0.48 + 0.08 * (i % 3))
                loop = (
                    np.diff(
                        np.concatenate(
                            [q[None], blend(q, visit, 66), blend(visit, q, 66)]
                        ),
                        axis=0,
                    )
                    / SCALE
                )
                a = np.concatenate((loop, a) if i % 2 else (a, loop)).astype("f")
            frame, pos, ok, q = env.execute(a)
            results.append((frame, pos, ok, q, a))
        y, p, ok, q, actions = zip(*results)
        np.savez(
            outfile,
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
        if i % 5 == 0:
            print(path.name, i, len(starts), sum(ok), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=["dev", "train", "test", "delay"])
    args = parser.parse_args()
    env = Bench()
    try:
        if args.part == "train":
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
            patterns = np.random.default_rng(9071).integers(
                0, 3, size=(len(starts), len(arms))
            )
        elif args.part == "dev":
            starts = np.array([-0.61, 0.0, 0.61])
            arms = [
                (0.32, -0.32),
                (-0.32, 0.32),
                (0.64, -0.64),
                (-0.64, 0.64),
                (0, 0),
                (0.88, -0.88),
                (-0.88, 0.88),
            ]
            patterns = np.array([[3] * len(arms), [4] * len(arms), [0] * len(arms)])
        else:
            starts = (
                np.random.default_rng(93172).uniform(-0.36, 0.36, 48)
                if args.part == "test"
                else np.random.default_rng(18509).uniform(-0.36, 0.36, 32)
            )
            arms = [
                (u, -u) for u in [-0.84, -0.63, -0.42, -0.21, 0, 0.21, 0.42, 0.63, 0.84]
            ]
            patterns = np.repeat(
                (3 + np.arange(len(starts)) % 2)[:, None], len(arms), 1
            )
        generate(env, starts, arms, patterns, OUT / args.part)
    finally:
        env.close()


if __name__ == "__main__":
    main()
