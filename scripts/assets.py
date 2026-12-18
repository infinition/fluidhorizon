"""Fetch the original follower model and verify its pinned mesh set."""

import json
import subprocess
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

REV = "141aea7bcac2744d92998e30268c413202a56f96"
BASE = f"https://raw.githubusercontent.com/TheRobotStudio/SO-ARM100/{REV}/Simulation/SO101/"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "work" / "so101"
LOCK = ROOT / "scripts" / "so101.json"
XML = "so101_new_calib.xml"


def fetch(name):
    target = OUT / name
    target.parent.mkdir(parents=True, exist_ok=True)
    data = subprocess.check_output(["curl", "--retry", "3", "-fsSL", BASE + name])
    digest = sha256(data).hexdigest()
    if LOCK.exists() and digest != json.loads(LOCK.read_text())[name]:
        raise ValueError(name)
    target.write_bytes(data)
    return name, digest


if __name__ == "__main__":
    hashes = dict([fetch(XML)])
    meshes = [
        "assets/" + node.attrib["file"] for node in ET.parse(OUT / XML).iter("mesh")
    ]
    with ThreadPoolExecutor(5) as pool:
        hashes.update(pool.map(fetch, meshes))
    if not LOCK.exists():
        LOCK.write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n")
