"""Role-based lift, transfer and release on a crossed placement grid."""

import json

import mujoco as mj
import numpy as np
import torch

from .cube import Cube, point, script
from .env import ROOT
from .train import load


class Crossed(Cube):
    def pair(self, start, end):
        d, r = self.data, self.reference
        for data in (d, r):
            mj.mj_resetData(self.model, data)
        self.rad = 0.218
        self.start = self.ik(self.rad - 0.019, 0.072, 0, 0.46)
        self.pan = end - start
        self.steps = self.dwell = 0
        self.lifted = False
        d.qpos[:6] = d.ctrl[:] = self.start
        d.qpos[0] = d.ctrl[0] = start
        d.qpos[6:9] = [*point(self.rad, start), 0.016]
        d.qpos[9:13] = [np.cos(start / 2), 0, 0, -np.sin(start / 2)]
        d.mocap_pos[0] = [0, 0, -1]
        r.qpos[:6] = self.start
        r.mocap_pos[0] = [*point(self.rad, end), 0.0005]
        r.qpos[6:9] = [*point(self.rad, end), 0.016]
        for data in (d, r):
            mj.mj_forward(self.model, data)
        images = np.stack((self.render(), self.render(r)))
        d.mocap_pos[:] = r.mocap_pos
        mj.mj_forward(self.model, d)
        self.goal = images[1]
        return images

    def execute(self, angle):
        # The template runs in a local joint frame centered at pickup.
        self.pan = angle
        original = self.data
        origin = original.ctrl[0]
        self.data = mj.MjData(self.model)
        self.data.ctrl[:] = self.start
        tape = []
        from .env import SCALE

        for cmd in script(self):
            self.data.ctrl[:] += cmd * SCALE
            tape.append(cmd)
        self.data = original
        assert abs(self.data.ctrl[0] - origin) < 1e-10
        capture = self.render
        self.render = lambda *_: self.goal
        try:
            for a in tape:
                _, _, done, stop, info = self.step(a)
                if done or stop:
                    break
        finally:
            self.render = capture
        return bool(done), info["distance"] * 1000


def grid(env, angles):
    pairs = []
    for start in angles:
        for end in angles:
            images = env.pair(start, end)
            state = mj.MjData(env.model)
            mj.mj_copyData(state, env.model, env.data)
            ok, _ = env.execute(end - start)
            pairs.append((images, state, end - start, ok))
    x = np.stack([r[0] for r in pairs]).reshape(len(angles), len(angles), 2, 64, 64, 3)
    assert (x[:, :, 0] == x[:, :1, 0]).all() and (x[:, :, 1] == x[:1, :, 1]).all()
    assert len({frame.tobytes() for frame in x[:, 0, 0]}) == len(angles)
    assert len({frame.tobytes() for frame in x[0, :, 1]}) == len(angles)
    assert (
        np.ptp(np.array([r[2] for r in pairs]).reshape(len(angles), -1), axis=1) > 0.6
    ).all()
    return pairs


@torch.no_grad()
def main():
    model, _ = load(ROOT / "work/cube-pde.pt")
    env = Crossed()
    rows = []
    try:
        train = [p for p in grid(env, [-0.5, -0.3, -0.1, 0.1, 0.3, 0.5]) if p[3]]
        test = grid(env, [-0.4, -0.2, 0.0, 0.2, 0.4])
        print(len(train), sum(p[3] for p in test), flush=True)
        images = np.stack([p[0] for p in train + test])
        latent = (
            model.enc(
                torch.from_numpy(images).flatten(0, 1).permute(0, 3, 1, 2).to("mps")
            )[0]
            .cpu()
            .numpy()
        )
        for name, x in (("latent", latent), ("rgb", images)):
            x = x.reshape(len(images), 2, -1).astype(float)
            for mode, s in (("state", [0]), ("goal", [1]), ("both", [0, 1])):
                flat = x[:, s].reshape(len(x), -1)
                flat -= flat[: len(train)].mean(0)
                k = flat @ flat[: len(train)].T
                gram = k[: len(train)]
                alpha = np.linalg.solve(
                    gram + 0.001 * gram.diagonal().mean() * np.eye(len(train)),
                    [p[2] for p in train],
                )
                pred = (k[len(train) :] @ alpha).clip(-1, 1)
                for i, ((_, d, y, teacher), a) in enumerate(zip(test, pred)):
                    env.data = mj.MjData(env.model)
                    mj.mj_copyData(env.data, env.model, d)
                    env.steps = env.dwell = 0
                    env.lifted = False
                    ok, mm = env.execute(a)
                    rows.append(
                        dict(
                            mode=mode,
                            features=name,
                            scene=i,
                            teacher=teacher,
                            success=ok,
                            angle_error=abs(a - y),
                            final_mm=mm,
                        )
                    )
                print(
                    name,
                    mode,
                    sum(r["success"] for r in rows[-len(test) :]),
                    np.mean([r["angle_error"] for r in rows[-len(test) :]]),
                    flush=True,
                )
    finally:
        env.close()
    (ROOT / "work/crossed.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
