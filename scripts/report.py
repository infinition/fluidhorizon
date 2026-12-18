"""Bundle per-episode data without serializing model weights or personal paths."""

import csv
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
w = root / "work"
out = root / "docs/results"
out.mkdir(exist_ok=True, parents=True)


def read(p):
    return json.loads(p.read_text())


def table(name, rows):
    with (out / f"{name}.csv").open("w") as f:
        writer = csv.DictWriter(
            f,
            lineterminator="\n",
            fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    probes = {
        p.stem: read(p)
        for g in ("pilot*.json", "motion*.json")
        for p in sorted(w.glob(g))
    }
    (out / "probes.json").write_text(
        json.dumps(probes, indent=2, allow_nan=False) + "\n"
    )
    table(
        "control",
        [
            dict(suite=k, **read(p))
            for k in ("stress", "hierarchy", "confirm", "cube-control")
            for p in sorted((w / k).glob("*.json"))
        ],
    )
    table(
        "imitation", read(w / "imitation/place.json") + read(w / "imitation/push.json")
    )
    table(
        "options",
        [r for p in sorted(w.glob("options-*/options.json")) for r in read(p)],
    )
    table("reflex", read(w / "reflex.json")["rows"])
    table("settle", read(w / "settle.json"))
    table("crossed", read(w / "crossed.json"))
    table("mirror", read(w / "mirror.json"))
    table("change", read(w / "change/change.json"))
    table("shortcut", read(w / "shortcut.json"))
    forks = read(w / "forks.json")
    if not any(r["model"] == "motion-vit" for r in forks):
        forks += read(w / "forks-vit.json")
    table("forks", forks)


if __name__ == "__main__":
    main()
