"""SO-101 follower. Observations contain only images. Positions are in SI units."""

from pathlib import Path

import gymnasium as gym
import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "work/so101/so101_new_calib.xml"
SCALE = np.array([0.085, 0.065, 0.065, 0.075, 0.10, 0.08])
SCENE = """
<mujoco model="FluidHorizon">
  <include file="{model}"/>
  <compiler meshdir="{modeldir}" angle="radian"/>
  <option timestep="0.002" integrator="implicitfast"/>
  <visual>
    <global offwidth="768" offheight="768" azimuth="120" elevation="-28"/>
    <quality offsamples="0" shadowsize="1024"/>
    <headlight diffuse=".5 .5 .5" ambient=".36 .36 .38" specular=".2 .2 .2"/>
  </visual>
  <asset>
    <texture type="2d" name="grid" builtin="checker" rgb1=".17 .24 .31" rgb2=".19 .27 .34" width="128" height="128"/>
    <material name="desk" texture="grid" texrepeat="5 5" texuniform="true"/>
  </asset>
  <worldbody>
    <light pos=".2 -.4 1" dir="0 .3 -1" directional="true" diffuse=".6 .6 .6"/>
    <camera name="rgb" pos=".72 -.39 .57" xyaxes=".58 .815 0 -.456 .325 .832" fovy="46"/>
    <geom name="table" type="plane" size="1 1 .01" material="desk"/>
    <body name="target" mocap="true" pos=".26 0 .11">
      <geom type="box" size=".018 .018 .018" rgba=".99 .10 .27 .9" contype="0" conaffinity="0"/>
    </body>
    {wall}
  </worldbody>
</mujoco>
"""
WALL = '<geom name="wall" type="box" pos=".28 0 .081" size=".115 .012 .081" rgba=".12 .67 .76 1"/>'


def pose(rng, pan=None):
    lift = rng.uniform(-0.95, -0.18)
    return np.array(
        [
            rng.uniform(-0.85, 0.85) if pan is None else pan,
            lift,
            -lift,
            rng.uniform(0.56, 1.05),
            rng.uniform(-0.55, 0.55),
            rng.uniform(0.1, 0.6),
        ]
    )


class Arm(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 25}
    render_mode = "rgb_array"

    scene = SCENE
    tasks = ("reach", "relay", "detour")

    def __init__(self, task="reach", limit=100, size=64):
        if task not in self.tasks:
            raise ValueError(task)
        self.task, self.limit, self.size = task, limit, size
        self.model = mj.MjModel.from_xml_string(
            self.scene.format(
                model=MODEL,
                modeldir=MODEL.parent / "assets",
                wall=WALL if task == "detour" else "",
            )
        )
        self.data = mj.MjData(self.model)
        self.reference = mj.MjData(self.model)
        self.renderer = None
        self.options = mj.MjvOption()
        self.options.geomgroup[3] = 0
        self.options.sitegroup[3] = 0
        self.options.flags[mj.mjtVisFlag.mjVIS_TRANSPARENT] = 0
        self.action_space = gym.spaces.Box(-1.0, 1.0, (6,), np.float32)
        self.observation_space = gym.spaces.Dict(
            {
                k: gym.spaces.Box(0, 255, (size, size, 3), np.uint8)
                for k in ("rgb", "goal")
            }
        )

    def render(self, data=None):
        if self.renderer is None:
            self.renderer = mj.Renderer(self.model, self.size, self.size)
            self.renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = self.size > 128
        self.renderer.update_scene(
            self.data if data is None else data, camera="rgb", scene_option=self.options
        )
        return self.renderer.render()

    def close(self):
        if self.renderer:
            self.renderer.close()
            self.renderer = None

    @property
    def tip(self):
        return self.data.site("gripperframe").xpos.copy()

    @property
    def distance(self):
        return float(np.linalg.norm(self.tip - self.data.mocap_pos[0]))

    def _goal(self):
        r = self.reference
        mj.mj_resetData(self.model, r)
        r.qpos[:] = r.ctrl[:] = self.goals[self.stage]
        mj.mj_forward(self.model, r)
        self.data.mocap_pos[0] = r.mocap_pos[0] = r.site("gripperframe").xpos
        mj.mj_forward(self.model, r)
        mj.mj_forward(self.model, self.data)
        self.goal = self.render(r)

    def observe(self):
        obs = {"rgb": self.render(), "goal": self.goal.copy()}
        info = dict(
            state=np.r_[self.data.qpos, self.tip, self.data.mocap_pos[0]].astype("f"),
            distance=self.distance,
            stage=self.stage,
            success=self.stage == len(self.goals),
            contact=bool(self.data.ncon),
        )
        return obs, info

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        mj.mj_resetData(self.model, self.data)
        sign = rng.choice([-1, 1])
        q = pose(rng, sign * rng.uniform(0.45, 0.82))
        self.data.qpos[:] = self.data.ctrl[:] = q
        self.goals = [
            pose(rng, (-1) ** (i + 1) * sign * rng.uniform(0.45, 0.82))
            for i in range(3 if self.task == "relay" else 1)
        ]
        self.stage = self.steps = self.dwell = 0
        self._goal()
        return self.observe()

    def advance(self, action):
        a = np.asarray(action, dtype=float)
        if a.shape != (6,) or not np.isfinite(a).all():
            raise ValueError(repr(a))
        self.data.ctrl[:] = np.clip(
            self.data.ctrl + SCALE * a.clip(-1, 1), *self.model.actuator_ctrlrange.T
        )
        mj.mj_step(self.model, self.data, nstep=20)
        mj.mj_forward(self.model, self.data)
        self.steps += 1

    def step(self, action):
        self.advance(action)
        reward = -self.distance
        self.dwell = self.dwell + 1 if self.distance < 0.035 else 0
        if self.dwell == 3:
            self.stage += 1
            self.dwell = 0
            reward += 1.0
            if self.stage < len(self.goals):
                self._goal()
        obs, info = self.observe()
        return obs, reward, info["success"], self.steps >= self.limit, info
