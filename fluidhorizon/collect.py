"""One file per episode. Never splice trajectories across resets."""

import argparse
import os

import numpy as np

from .cube import Cube, script
from .env import ROOT, SCALE, Arm, pose
from .i18n import tr

DATA = ROOT / "work/data"


def waypoint(env, step):
    q = env.goals[env.stage].copy()
    if env.task == "detour" and step < 35:
        q[1:4] = [-0.6, 0.6, -0.26]
        if step < 12:
            q[0] = env.data.ctrl[0]
    return np.clip((q - env.data.ctrl) / SCALE, -1, 1)


def collect(count, offset=0, manipulation=False):
    DATA.mkdir(parents=True, exist_ok=True)
    envs = (
        {k: Cube(k) for k in Cube.tasks}
        if manipulation
        else {k: Arm(k, limit=64) for k in ("reach", "detour")}
    )
    total = 0
    try:
        for i in range(offset, offset + count):
            path = DATA / f"{i:06}.npz"
            if path.exists():
                with np.load(path) as old:
                    if str(old["task"]) not in envs:
                        raise ValueError(path)
                    total += len(old["a"])
                continue
            rng = np.random.default_rng(i + 200000)
            env = (
                envs[Cube.tasks[i % 2]]
                if manipulation
                else envs["detour" if i % 3 == 0 else "reach"]
            )
            obs, info = env.reset(seed=i)
            frames, states, contacts, actions, ctrl = (
                [obs["rgb"]],
                [info["state"]],
                [info["contact"]],
                [],
                [env.data.ctrl.copy()],
            )
            mode = i % 5
            demo = script(env) if manipulation else None
            for t in range(env.limit):
                if manipulation:
                    command = next(demo, None)
                    if command is None:
                        break
                    a = command
                elif mode == 0:
                    if t % 6 == 0:
                        action = rng.uniform(-1, 1, 6)
                    a = action
                elif mode < 4 and t < 38:
                    if t % 13 == 0:
                        ref = pose(rng)
                        ref[3] = rng.uniform(-0.35, 1.1)
                    a = (ref - env.data.ctrl) / SCALE
                else:
                    a = waypoint(env, t if mode == 4 else t - 38)
                a = (
                    (
                        a
                        + rng.normal(
                            0,
                            (0, 0.012, 0.06, 0.12, 0.25)[mode]
                            if manipulation
                            else 0.15,
                            6,
                        )
                    )
                    .clip(-1, 1)
                    .astype("f")
                )
                obs, _, done, stop, info = env.step(a)
                actions.append(a)
                ctrl.append(env.data.ctrl.copy())
                frames.append(obs["rgb"])
                states.append(info["state"])
                contacts.append(info["contact"])
                if done or stop:
                    break
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez(
                    f,
                    rgb=frames,
                    a=actions,
                    state=states,
                    contact=contacts,
                    ctrl=ctrl,
                    task=env.task,
                    seed=i,
                    success=done,
                )
            os.replace(tmp, path)
            total += len(actions)
            if i % 50 == 0:
                print(tr("collect", total), flush=True)
        print(tr("collect", total))
    finally:
        for env in envs.values():
            env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=1080)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--manipulation", action="store_true")
    args = p.parse_args()
    collect(args.count, args.offset, args.manipulation)
