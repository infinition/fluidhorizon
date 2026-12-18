"""Re-score saved placement traces at a common deadline after release."""

import json

import numpy as np

from .cube import Cube
from .env import ROOT


def main():
    work = ROOT / "work"
    env = Cube()
    blank = np.zeros((64, 64, 3), np.uint8)
    env.render = lambda *_: blank
    rows = []
    try:
        for folder in ("change", "options-cube-pde", "options-motion-pde", "imitation"):
            pattern = "place-*.npz" if folder == "imitation" else "*.npz"
            for path in sorted((work / folder).glob(pattern)):
                with np.load(path) as trace:
                    seed = int(trace["seed"])
                    actions = trace["a"]
                env.reset(seed=seed)
                mode = path.stem.split("-")[-2]
                for a in actions:
                    _, _, done, _, info = env.step(a)
                    if done:
                        break
                immediate = done
                wait = 0
                while not done and wait < 20:
                    _, _, done, _, info = env.step(np.zeros(6))
                    wait += 1
                rows.append(
                    dict(
                        folder=folder,
                        seed=seed,
                        mode=mode,
                        immediate=immediate,
                        held=done,
                        extra=wait,
                        final_mm=info["distance"] * 1000,
                    )
                )
            for m in sorted(set(r["mode"] for r in rows if r["folder"] == folder)):
                subset = [r for r in rows if r["folder"] == folder and r["mode"] == m]
                print(
                    folder,
                    m,
                    len(subset),
                    sum(r["immediate"] for r in subset),
                    sum(r["held"] for r in subset),
                    flush=True,
                )
    finally:
        env.close()
    (work / "settle.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
