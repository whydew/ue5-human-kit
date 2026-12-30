"""Tells human.py, which has no numpy, what a person file says. blender -b --factory-startup -P said.py -- <person file> <to.json>

All kinds: packs (what to download) and body_is (what the body and the clothes are made from). With a head or a skin from Sketchfab: source. An open head: open, with its hair and eyes.
A MetaHuman: preset, grooms (Epic's by slot; None empties it) and person (the file itself with its gaps filled: what the scripts in Unreal read).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import person

path, to = sys.argv[sys.argv.index("--") + 1:]
try:
    _, spec = person.load(path)
except person.Wrong as e:
    raise SystemExit(f"STOP: {e}")
APART = ("head", "source", "preset", "grooms", "person", "accessories", "face", "marks", "eyes", "complexion", "hair", "pictures")
out = {k: spec[k] for k in ("source", "preset", "grooms", "person") if k in spec}
with open(to, "w", encoding="utf-8") as f:
    if "face" in spec:
        out["open"] = {k: spec[k] for k in ("face", "eyes", "complexion", "hair")}
        out["pictures"] = spec["pictures"]
    json.dump(dict(out, packs=person.packs(spec), body_is={k: v for k, v in spec.items() if k not in APART}), f, indent=1)
