import numpy as np

from fluidhorizon.cube import Cube, script


def test_free_cube_and_release():
    env = Cube()
    try:
        env.reset(seed=42)
        assert env.model.nq == 13 and env.model.neq == 0
        for action in script(env):
            _, _, done, _, info = env.step(action)
            if done:
                break
        assert done and info["lifted"] and not env.touch and info["height"] < 0.021
        env.reset(seed=42)
        for _ in range(10):
            _, _, done, _, info = env.step(np.zeros(6))
        assert not done and not info["lifted"]
    finally:
        env.close()
