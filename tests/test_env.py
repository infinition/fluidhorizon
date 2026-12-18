import json

import numpy as np

from fluidhorizon.env import ROOT, SCALE, Arm


def test_locales():
    en, fr = [
        json.loads((ROOT / f"fluidhorizon/locales/{lang}.json").read_text())
        for lang in ("en", "fr")
    ]
    assert en.keys() == fr.keys()


def test_reach():
    env = Arm()
    try:
        first, _ = env.reset(seed=7)
        second, _ = env.reset(seed=7)
        assert np.array_equal(first["rgb"], second["rgb"])
        assert env.observation_space.contains(first)
        for _ in range(50):
            _, _, done, _, info = env.step((env.goals[0] - env.data.ctrl) / SCALE)
            if done:
                break
        assert done and info["distance"] < 0.035
        assert abs(env.steps * 0.04 - env.data.time) < 1e-8
    finally:
        env.close()


def test_barrier_changes_feasibility():
    from fluidhorizon.shortcut import collect

    cases = []
    for task in ("reach", "detour"):
        env = Arm(task)
        try:
            cases.append(collect(env, 60000))
        finally:
            env.close()
    assert np.array_equal(cases[0][1], cases[1][1])
    assert max(cases[0][2]) < 35
    assert cases[1][2][0] > 35 > cases[1][2][1]
