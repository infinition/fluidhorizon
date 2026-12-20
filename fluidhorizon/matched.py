"""Held-out action selection. The simulator states only enter the scorer."""

import argparse
import csv

import numpy as np

from .effects import OUT, Bench
from .transport import Transport, Vision, tapes, training

METHODS = ("sum", "clock2", "trim2", "clock10", "trim10", "area")
VIEWS = ("fluid", "stem", "random", "rgb", "red", "residual", "blur")
OFFSETS = np.array([-0.84, -0.63, -0.42, -0.21, 0.21, 0.42, 0.63, 0.84])


def offsets(dataset):
    return (
        np.array([-0.72, -0.48, -0.24, 0.24, 0.48, 0.72])
        if dataset == "decoy"
        else OFFSETS
    )


def read_cases(dataset):
    n = {"test": 48, "delay": 32, "decoy": 32}[dataset]
    env = Bench()
    cases = []
    rng = np.random.default_rng(5500)
    try:
        for i in range(n):
            with np.load(OUT / dataset / f"{i:04d}.npz") as r:
                goal = r["start"] + offsets(dataset)
                idx = rng.permutation(len(r["y"]))
                moves = tapes(r)
                assert np.ptp(r["arm"], axis=0).max() < 1e-5
                cases.append(
                    dict(
                        start=r["x"],
                        goal=np.stack([env.photo(g) for g in goal]),
                        moves=[moves[j] for j in idx],
                        order=idx,
                        angle=goal,
                        xyz=r["xyz"][idx],
                        stable=r["ok"][idx],
                    )
                )
    finally:
        env.close()
    return cases


def score(case):
    from .cube import point
    from .effects import R as radius

    target = np.array([point(radius, x) for x in case["angle"]])
    distance = np.linalg.norm(case["xyz"][None, :, :2] - target[:, None], axis=-1)
    return (distance < 0.026) & case["stable"][None, :], distance


def evaluate(dataset):
    x, y, a = training(OUT / ("learn" if dataset == "decoy" else "train"))
    cases = read_cases(dataset)
    start = np.repeat(
        np.stack([c["start"] for c in cases]), len(offsets(dataset)), axis=0
    )
    goal = np.concatenate([c["goal"] for c in cases])
    outcomes = [score(c) for c in cases]
    print(dataset, "feasible", np.mean([s.any(1) for s, _ in outcomes]), flush=True)
    records = []
    for mode in VIEWS:
        vision = Vision(mode)
        train = vision.features((x, y), True)
        encoded = vision.features((start, goal), False).reshape(
            len(cases), len(offsets(dataset)), -1
        )
        for method in METHODS + ("third", "rule") if dataset == "decoy" else METHODS:
            model = Transport(train, a, method)
            rows = []
            for i, (query, case, (ok, dist)) in enumerate(
                zip(encoded, cases, outcomes)
            ):
                costs = model.cost(query, case["moves"])
                choices = costs.argmin(1)
                for j, u in enumerate(offsets(dataset)):
                    k = choices[j]
                    rows.append(
                        dict(
                            split=dataset,
                            view=mode,
                            method=method,
                            scene=i,
                            delta=u,
                            outside=bool(abs(case["angle"][j]) > 0.97),
                            pred=int(case["order"][k]),
                            mm=round(float(dist[j, k] * 1000), 4),
                            success=bool(ok[j, k]),
                            oracle=bool(ok[j].any()),
                            gap=float(np.sort(costs[j])[1] - costs[j, k]),
                        )
                    )
            records.extend(rows)
            print(
                mode,
                method,
                round(model.agreement, 4),
                sum(r["success"] for r in rows),
                sum(r["success"] and abs(r["delta"]) > 0.6 for r in rows),
                flush=True,
            )
    with (OUT / f"{dataset}.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["test", "delay", "decoy"])
    evaluate(p.parse_args().dataset)
