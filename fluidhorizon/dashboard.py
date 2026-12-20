"""Export actual MuJoCo transforms and conditional forecasts for the native viewer."""

import argparse
import base64
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .cube import Cube, point
from .effects import OUT, PARK, Bench, R, blend
from .env import ROOT, SCALE
from .train import load, sample, windows
from .transport import tapes
from .view import reference, scene

WORK = ROOT / "work"
DASH = WORK / "dashboard"
RESULTS = ROOT / "docs/results"


def write(dest, obj):
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False))
    tmp.replace(dest)


def binary(x):
    return base64.b64encode(x.tobytes()).decode()


def meshes(model):
    items = []
    for i in range(model.nmesh):
        a, b = model.mesh_vertadr[i], model.mesh_faceadr[i]
        v = model.mesh_vert[a : a + model.mesh_vertnum[i]]
        f = model.mesh_face[b : b + model.mesh_facenum[i]]
        p, q, r = v[f].transpose(1, 0, 2)
        n = np.zeros_like(v)
        cross = np.cross(q - p, r - p)
        for col in f.T:
            np.add.at(n, col, cross)
        n /= np.linalg.norm(n, axis=1, keepdims=True).clip(1e-12)
        items.append(
            dict(
                v=binary(v),
                f=binary(f),
                n=binary(n),
                motor=model.mesh(i).name.startswith("sts"),
            )
        )
    write(DASH / "meshes.json", items)


def readout(m, meta):
    data = list(windows("train", meta["episodes"], 10, True, meta.get("offset", 0)))
    rng = np.random.default_rng(1284)
    reps, labels = [], []
    for _ in range(max(6, 384 // min(len(data), 80))):
        x, _, y = sample(data, rng, min(len(data), 80), 10)
        reps.append(m.enc(x[:, 0])[0].flatten(1))
        labels.append(torch.tensor(y[:, 0, 6:9]))
    x, y = torch.cat(reps), torch.cat(labels)
    center = x.mean(0)
    x = x - center
    k = x @ x.T
    weights = x.T @ torch.linalg.solve(
        k + 0.01 * k.diag().mean() * torch.eye(len(x)), y - y.mean(0)
    )
    return lambda v: (v - center) @ weights + y.mean(0)


@torch.inference_mode()
def forecast(ckpt, images, a, frames):
    m, meta = load(ckpt, "cpu")
    z = m.enc(torch.from_numpy(np.stack(images[:-1])).permute(0, 3, 1, 2))[0]
    cmd = (
        torch.tensor(np.pad(a, ((0, 9), (0, 0))), dtype=torch.float32)
        .unfold(0, 10, 1)
        .transpose(1, 2)
    )
    if m.kind == "pde":
        pred = m.pred
        x = z.permute(0, 2, 3, 1)
        gain, bias = pred.film(cmd[:, 0]).chunk(2, -1)
        u = pred.norm(x) * (1 + gain[:, None, None]) + bias[:, None, None]
        reaction = 0.35 * pred.gate(u).sigmoid() * pred.core(u)
        diffusion = (pred(z, cmd[:, 0]) - z).movedim(1, -1) - reaction
        for key, t in [("reaction", reaction), ("diffusion", diffusion)]:
            for frame, row in zip(frames, t.square().mean(-1).sqrt().flatten(1)):
                frame[key] = row.tolist()
    fit = readout(m, meta)
    for start in range(0, len(a), 48):
        ix = slice(start, start + 48)
        rollout = m.rollout(z[ix], cmd[ix])
        future = fit(rollout.flatten(2)).numpy()
        for i, v in enumerate(future, start):
            frames[i]["future"] = v[: len(a) - i].round(6).tolist()


def export(dest, trace=None, task="place", seed=70002, ckpt=None):
    splits = []
    if trace:
        with np.load(trace) as f:
            if "splits" in f:
                splits = f["splits"].tolist()
            task, seed, a = str(f["task"]), int(f["seed"]), f["a"]
    bench = task == "decoy"
    env = Bench() if bench else scene(task, 64, 600)
    try:
        if not trace and not bench:
            a = reference(env, seed)
        if bench:
            with np.load(OUT / "decoy/0000.npz") as row:
                start = float(row["start"])
                a = tapes(row)[6]
            env.start_at(start)
            goal = [*point(R, start + 0.72), 0.0005]
            last = env.high.copy()
            last[0] = start
            end = env.high.copy()
            end[0] = PARK
            retreat = np.diff(np.vstack([last, blend(last, end, 64)]), axis=0) / SCALE
            a = np.vstack([a, retreat, np.zeros((10, 6))])
            env.goal = env.photo(start + 0.72)
            env.lifted = False
            env.dwell = 0
        else:
            env.reset(seed=seed)
        m, d = env.model, env.data
        ids = np.where((m.geom_group == 2) & (m.geom_dataid >= 0))[0]
        frames, images = [], []
        is_cube = isinstance(env, Cube)

        def transform(i):
            return np.r_[d.geom_xpos[i], d.geom_xmat[i]].round(7).tolist()

        for t in range(len(a) + 1):
            if t:
                _, _, _, _, info = env.step(a[t - 1])
            else:
                _, info = env.observe()
            if not bench:
                goal = d.mocap_pos[0].copy().tolist()
            dist = np.linalg.norm(d.qpos[6:8] - goal[:2]) if bench else info["distance"]
            if ckpt:
                images.append(env.render().copy())
            f = dict(
                parts=[transform(i) for i in ids],
                tip=env.tip.tolist(),
                goal=goal,
                distance=1000 * float(dist),
                contact=bool(info["contact"]),
                jaw=float(d.qpos[5]),
                stage=int(info.get("stage", 0)),
            )
            if t // 5 < len(splits):
                f["splits"] = splits[t // 5]
            if is_cube:
                f["cube"] = transform(m.geom("block").id)
            frames.append(f)
        success = (
            bool(info["success"])
            if not bench
            else bool(
                dist < 0.026
                and env.lifted
                and not env.touch
                and d.qpos[8] < 0.021
                and np.linalg.norm(d.qvel[6:9]) < 0.04
            )
        )
        if ckpt:
            forecast(ckpt, images, a, frames)
        write(
            dest,
            dict(
                task=task,
                seed=seed,
                ids=m.geom_dataid[ids].tolist(),
                frames=frames,
                success=success,
                model=ckpt.stem if ckpt else None,
            ),
        )
    finally:
        env.close()


def stats():
    out = []
    for case in ("decoy", "delay", "test"):
        with (RESULTS / f"{case}.csv").open() as f:
            rows = list(csv.DictReader(f))
        for view, method in dict.fromkeys((r["view"], r["method"]) for r in rows):
            selected = [r for r in rows if r["view"] == view and r["method"] == method]
            out.append(
                dict(
                    suite=case,
                    view=view,
                    method=method,
                    wins=sum(r["success"] == "True" for r in selected),
                    total=len(selected),
                    error=np.mean([float(r["mm"]) for r in selected]),
                )
            )
    for source in ("control", "reflex", "change"):
        with (RESULTS / f"{source}.csv").open() as f:
            rows = list(csv.DictReader(f))
        for suite in {
            "control": ["confirm"],
            "reflex": ["test", "shift"],
            "change": ["change"],
        }[source]:
            selected = [
                r for r in rows if r.get("suite", r.get("split", "change")) == suite
            ]
            for method in dict.fromkeys(r.get("model", r["mode"]) for r in selected):
                group = [r for r in selected if r.get("model", r["mode"]) == method]
                out.append(
                    dict(
                        suite=source + "." + suite,
                        view="all",
                        method=method,
                        wins=sum(
                            r["success" if source != "reflex" else "held"] == "True"
                            for r in group
                        ),
                        total=len(group),
                        error=sum(r.get("accepted") == "False" for r in group),
                    )
                )
    write(DASH / "scores.json", out)
    write(
        DASH / "diagnostic.json", json.loads((RESULTS / "diagnostic.json").read_text())
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--geometry", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    DASH.mkdir(exist_ok=True)
    if args.trace:
        if not args.name or not args.name.replace("-", "").isalnum():
            raise ValueError(args.name)
        export(DASH / f"{args.name}.json", args.trace, ckpt=args.model)
        return
    meshes(Cube().model)
    stats()
    if args.geometry:
        return
    for mode in ("change", "latent"):
        export(
            DASH / f"{mode}.json",
            WORK / f"change/{mode}-70002.npz",
            ckpt=WORK / "cube-pde.pt",
        )
    export(
        DASH / "short.json",
        WORK / "confirm/motion-pde-short-reach-clean-21008.npz",
        ckpt=WORK / "motion-pde.pt",
    )
    export(DASH / "decoy.json", task="decoy", seed=65819)
    export(DASH / "teacher.json")


if __name__ == "__main__":
    main()
