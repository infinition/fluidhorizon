"""Manipulation with a free rigid body and a non-colliding goal pad."""

import gymnasium as gym
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares

from .env import SCALE, SCENE, Arm

BOX = """
    <body name="target" mocap="true">
      <geom type="cylinder" size=".042 .0006" rgba=".1 .93 .72 1" contype="0" conaffinity="0"/>
    </body>
    <body name="cube" pos=".218 0 .016">
      <freejoint/>
      <geom name="block" type="box" size=".016 .016 .016" rgba=".99 .12 .24 1" mass=".035" priority="1" friction="1.0 .005 .0001" solref=".004 1" condim="4"/>
    </body>
"""
AXIS = 0.0388353


def point(radius, pan):
    return [AXIS + (radius - AXIS) * np.cos(pan), -(radius - AXIS) * np.sin(pan)]


class Cube(Arm):
    scene = (
        SCENE[: SCENE.index('    <body name="target"')]
        + BOX
        + SCENE[SCENE.index("    {wall}") :]
    )
    scene = scene.replace(
        'integrator="implicitfast"',
        'integrator="implicitfast" cone="elliptic" impratio="50"',
    )
    tasks = ("push", "place")

    def __init__(self, task="place", limit=180, size=64):
        super().__init__(task, limit, size)

    def ik(self, radius, height, pan, jaw):
        d = self.reference

        def residual(q):
            d.qpos[:6] = [0, *q, np.pi / 2 - sum(q), -0.0487, jaw]
            mj.mj_forward(self.model, d)
            return d.site("gripperframe").xpos[[0, 2]] - [radius, height]

        res = least_squares(residual, [-0.1, 0.5], gtol=1e-10)
        residual(res.x)
        q = d.qpos[:6].copy()
        q[0] = pan
        return q

    @property
    def distance(self):
        return float(np.linalg.norm(self.data.qpos[6:8] - self.data.mocap_pos[0, :2]))

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        d, r = self.data, self.reference
        for data in (d, r):
            mj.mj_resetData(self.model, data)
        self.rad = self.np_random.uniform(0.211, 0.224)
        self.pan = self.np_random.choice([-1, 1]) * self.np_random.uniform(0.48, 0.68)
        self.start = self.ik(self.rad - 0.019, 0.072, 0, 0.46)
        d.qpos[:6] = d.ctrl[:] = self.start
        d.qpos[6:9] = [self.rad, 0, 0.016]
        d.mocap_pos[0] = [*point(self.rad, self.pan), 0.0005]
        r.mocap_pos[:] = d.mocap_pos
        r.qpos[:6] = self.start
        r.qpos[6:9] = [*d.mocap_pos[0, :2], 0.016]
        for data in (d, r):
            mj.mj_forward(self.model, data)
        self.goal = self.render(r)
        self.steps = self.dwell = 0
        self.lifted = False
        return self.observe()

    def observe(self):
        d = self.data
        obs = {"rgb": self.render(), "goal": self.goal.copy()}
        info = dict(
            state=np.r_[d.qpos[:6], self.tip, d.qpos[6:9]].astype("f"),
            distance=self.distance,
            success=self.dwell >= 6,
            contact=self.touch,
            lifted=self.lifted,
            height=float(d.qpos[8]),
        )
        return obs, info

    @property
    def touch(self):
        g = self.model.geom("block").id
        return any(
            g in c.geom and self.model.geom("table").id not in c.geom
            for c in self.data.contact
        )

    def step(self, action):
        self.advance(action)
        self.lifted |= bool(self.data.qpos[8] > 0.055 and self.touch)
        stable = (
            self.data.qpos[8] < 0.021
            and np.linalg.norm(self.data.qvel[6:9]) < 0.04
            and not self.touch
        )
        ok = self.distance < 0.026 and stable and (self.task == "push" or self.lifted)
        self.dwell = self.dwell + 1 if ok else 0
        obs, info = self.observe()
        return obs, -self.distance, info["success"], self.steps >= self.limit, info


def script(env):
    """Privileged reference controller used only for simulation checks and demos."""
    r, p = env.rad, env.pan
    if env.task == "place":
        keyframes = [
            (22, r - 0.019, 0.011, 0, 0.46),
            (15, r - 0.019, 0.011, 0, 0.14),
            (23, r - 0.019, 0.072, 0, 0.14),
            (28, r - 0.019, 0.072, p, 0.14),
            (23, r - 0.019, 0.012, p, 0.14),
            (12, r - 0.019, 0.012, p, 0.48),
            (20, r - 0.019, 0.072, p, 0.48),
        ]
    else:
        start = -np.sign(p) * 0.28
        end = p - np.sign(p) * 0.13
        keyframes = [
            (14, r - 0.009, 0.072, start, 0),
            (24, r - 0.009, 0.012, start, 0),
            (45, r - 0.009, 0.012, end, 0),
            (12, r - 0.009, 0.012, end - 0.18 * np.sign(p), 0),
            (20, r - 0.009, 0.072, end - 0.18 * np.sign(p), 0),
        ]
    prev = env.start
    for steps, *params in keyframes:
        target = env.ik(*params)
        for t in range(1, steps + 1):
            q = prev + (target - prev) * (0.5 - 0.5 * np.cos(np.pi * t / steps))
            yield np.clip((q - env.data.ctrl) / SCALE, -1, 1)
        prev = target
    for _ in range(20):
        yield np.zeros(6)
