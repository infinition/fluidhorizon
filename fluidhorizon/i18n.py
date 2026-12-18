import os
import json
from pathlib import Path

language = os.getenv("FH_LANG", os.getenv("LANG", "en"))[:2]
if language not in {"fr", "en"}:
    language = "en"
strings = json.loads(
    (Path(__file__).parent / "locales" / f"{language}.json").read_text()
)


def tr(key, n=0):
    return strings[key].format(
        n=f"{n:,}".replace(",", " " if language == "fr" else ",")
    )
