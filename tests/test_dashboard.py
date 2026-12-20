import json
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_languages():
    fr, en = [
        json.loads((ROOT / "locales" / f"{lang}.json").read_text())
        for lang in ("fr", "en")
    ]
    assert fr.keys() == en.keys()
    assert all(v.strip() for v in [*fr.values(), *en.values()])


def test_playback():
    demos = {
        p.stem: json.loads(p.read_text())
        for p in (ROOT / "docs/replays").glob("*.json")
    }
    assert demos["change"]["success"] and not demos["latent"]["success"]
    assert (
        demos["change"]["frames"][0]["parts"] == demos["latent"]["frames"][0]["parts"]
    )
    assert len(demos["change"]["frames"]) == len(demos["latent"]["frames"])
    assert demos["adaptive"]["frames"][0]["splits"]
    for row in demos.values():
        for i, frame in enumerate(row["frames"]):
            assert len(frame["parts"]) == len(row["ids"])
            if row["model"] and i < len(row["frames"]) - 1:
                assert len(frame["future"]) == min(10, len(row["frames"]) - 1 - i)
                assert len(frame["reaction"]) == len(frame["diffusion"]) == 16
