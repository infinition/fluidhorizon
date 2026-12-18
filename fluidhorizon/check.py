import json
from time import perf_counter

import mujoco
import numpy as np
import torch
from PIL import Image

from .env import ROOT, SCALE, Arm


def main():
    env = Arm()
    try:
        obs, info = env.reset(seed=42)
        start = obs["rgb"]
        assert env.observation_space.contains(obs) and start.std() > 10
        assert torch.backends.mps.is_available()
        net = torch.nn.Conv2d(3, 16, 3).to("mps")
        net(
            torch.tensor(start, device="mps").permute(2, 0, 1).float() / 255
        ).square().mean().backward()
        assert net.weight.grad.norm().item() > 0
        t = perf_counter()
        for i in range(100):
            obs, _, done, _, end = env.step((env.goals[0] - env.data.ctrl) / SCALE)
            if done:
                break
        assert done and info["distance"] > 0.1 and end["distance"] < 0.035
        print(
            json.dumps(
                dict(
                    torch=torch.__version__,
                    mujoco=mujoco.__version__,
                    mps=True,
                    fps=(i + 1) / (perf_counter() - t),
                    steps=i + 1,
                    start_m=info["distance"],
                    end_m=end["distance"],
                )
            )
        )
        Image.fromarray(np.concatenate([start, obs["rgb"], obs["goal"]], axis=1)).save(
            ROOT / "work/check.png"
        )
    finally:
        env.close()
    env = Arm(size=640)
    try:
        obs, _ = env.reset(seed=42)
        Image.fromarray(obs["rgb"]).save(ROOT / "docs/screenshots/reach.png")
    finally:
        env.close()


if __name__ == "__main__":
    main()
