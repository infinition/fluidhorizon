"""Image-only planning. Every trace can be fed back into the viewer."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .train import load
from .view import scene

MODES = ("flat", "fixed", "split", "adaptive", "randomsplit", "short")
NOISE = ("clean", "black", "noise", "occlusion")


def corrupt(rgb, kind, t, rng):
    if kind == "black" and t % 15 in (5, 6, 7):
        return np.zeros_like(rgb)
    if kind == "noise":
        return np.clip(rgb.astype(float) + rng.normal(0, 55, rgb.shape), 0, 255).astype(
            "uint8"
        )
    if kind == "occlusion":
        rgb = rgb.copy()
        # Detect the red marker in RGB without querying simulator positions.
        red = (rgb[:, :, 0] > 150) & (rgb[:, :, 1] < 80)
        y, x = np.argwhere(red).mean(0).astype(int) if red.any() else (32, 32)
        rgb[max(0, y - 8) : y + 8, max(0, x - 8) : x + 8] = 0
    return rgb


def mse(x, y):
    return (x - y).square().flatten(1).mean(1)


class CEM:
    def __init__(self, model, mode="adaptive", population=64, rounds=3, seed=0):
        self.model = model
        self.mode = mode
        self.n = population
        self.rounds = rounds
        self.device = next(model.parameters()).device
        self.rng = torch.Generator().manual_seed(seed)
        self.split_rng = torch.Generator().manual_seed(seed + 1)
        self.splits = []

    def high(self, z, g, a):
        m = self.model
        if self.mode in ("flat", "short"):
            return mse(m.rollout(z, a)[:, -1], g), None
        masks = []
        s = m.coarse(z)
        subgoal = m.macro(s, a[:, :5])
        for chunk in a.split(10, dim=1):
            direct = m.macro(s, chunk)
            if self.mode == "fixed":
                s = direct
                continue
            mid = m.macro(s, chunk[:, :5])
            composed = m.macro(mid, chunk[:, 5:])
            if self.mode == "split":
                s = composed
                continue
            # Same number of decompositions, different choices. Evaluate both
            # paths explicitly to measure reliability before optimizing speed.
            defect = mse(direct, composed)
            if self.mode == "randomsplit":
                defect = torch.rand(self.n, generator=self.split_rng).to(self.device)
            idx = defect.topk(self.n // 2).indices
            mask = torch.zeros_like(defect).scatter_(0, idx, 1.0)
            masks.append(mask)
            s = torch.where(mask[:, None, None, None].bool(), composed, direct)
        self.masks = masks
        return mse(s, m.coarse(g)), subgoal

    @torch.no_grad()
    def __call__(self, obs):
        inp = (
            torch.from_numpy(np.stack([obs["rgb"], obs["goal"]]))
            .permute(0, 3, 1, 2)
            .to(self.device)
        )
        z, g = self.model.enc(inp)[0].split(1)
        z = z.expand(self.n, -1, -1, -1)
        horizon = 2 if self.mode == "short" else 6
        mean = torch.zeros(horizon, 6, device=self.device)
        std = torch.ones_like(mean)
        for _ in range(self.rounds):
            eps = torch.randn(self.n, horizon, 6, generator=self.rng).to(self.device)
            u = (mean + eps * std).clamp(-1, 1)
            a = u.repeat_interleave(5, dim=1)
            cost, goals = self.high(z, g, a)
            idx = cost.topk(self.n // 8, largest=False).indices
            elite = u[idx]
            mean, std = elite.mean(0), elite.std(0).clamp_min(0.12)
        if goals is None:
            return mean[0].cpu().numpy()
        if self.masks:
            self.splits.append(torch.stack(self.masks, 1)[idx].mean(0).cpu().tolist())
        # Refine the first chunk against a high-level subgoal, then replan.
        goal = goals[idx].mean(0, keepdim=True)
        local = (
            mean[0] + 0.32 * torch.randn(self.n, 6, generator=self.rng).to(self.device)
        ).clamp(-1, 1)
        end = self.model.rollout(z, local[:, None].expand(-1, 5, -1))[:, -1]
        scores = mse(self.model.coarse(end), goal)
        return (
            local[scores.topk(self.n // 8, largest=False).indices].mean(0).cpu().numpy()
        )


def episode(env, policy, seed, noise, repeat=5):
    obs, info = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    actions, distances, times = [], [info["distance"]], []
    contacts = 0
    for t in range(env.limit):
        obs["rgb"] = corrupt(obs["rgb"], noise, t, rng)
        if t % repeat == 0:
            start = perf_counter()
            a = np.asarray(policy(obs), dtype="f")
            times.append((perf_counter() - start) * 1000)
        obs, _, done, stop, info = env.step(a)
        contacts += int(info["contact"])
        actions.append(a)
        distances.append(info["distance"])
        if done or stop:
            break
    return np.stack(actions), dict(
        seed=seed,
        task=env.task,
        noise=noise,
        success=done,
        steps=len(actions),
        closest_mm=min(distances) * 1000,
        final_mm=distances[-1] * 1000,
        contacts=contacts,
        median_plan_ms=float(np.median(times)),
        decisions=len(times),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--tasks", nargs="+", default=["reach", "detour"])
    p.add_argument(
        "--modes", nargs="+", choices=MODES, default=["flat", "fixed", "adaptive"]
    )
    p.add_argument("--noise", nargs="+", choices=NOISE, default=["clean"])
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=20000)
    p.add_argument("--limit", type=int, default=80)
    p.add_argument("--population", type=int, default=64)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--device", default="mps")
    p.add_argument("--out", type=Path, default=Path("work/control"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for task in args.tasks:
        env = scene(task, 64, args.limit)
        try:
            for path in args.paths:
                model, meta = load(path, args.device)
                if meta["horizon"] < 10 and set(args.modes) - {
                    "short",
                    "flat",
                    "split",
                }:
                    raise ValueError(meta["horizon"])
                for mode in args.modes:
                    for noise in args.noise:
                        for seed in range(args.seed, args.seed + args.episodes):
                            policy = CEM(
                                model, mode, args.population, args.rounds, seed
                            )
                            a, row = episode(env, policy, seed, noise)
                            row.update(
                                model=path.stem,
                                mode=mode,
                                population=args.population,
                                rounds=args.rounds,
                                limit=args.limit,
                            )
                            name = f"{path.stem}-{mode}-{task}-{noise}-{seed}"
                            np.savez(
                                args.out / (name + ".npz"),
                                a=a,
                                splits=np.array(policy.splits),
                                task=task,
                                seed=seed,
                                label=f"{meta['kind']} / {mode}",
                            )
                            (args.out / (name + ".json")).write_text(
                                json.dumps(row, indent=2) + "\n"
                            )
                            print(json.dumps(row), flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
