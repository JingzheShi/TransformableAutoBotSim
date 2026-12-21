"""Compare landmarks in the reference image plane after two-point alignment."""

import argparse
import json
from pathlib import Path


def compare(view):
    a, b = view["anchors"]
    ref = {key: complex(*value) for key, value in view["reference"].items()}
    baseline = ref[b] - ref[a]
    if not baseline:
        raise ValueError("Reference anchors must be distinct")
    for version, points in view["models"].items():
        p = {key: complex(*value) for key, value in points.items()}
        if p[a] == p[b]:
            raise ValueError(f"{version} has coincident anchors")
        scale = baseline / (p[b] - p[a])
        for name, r in ref.items():
            if name in (a, b):
                continue
            # A missing or occluded point must not appear to have zero error.
            if name not in p:
                yield {"view": view["view"], "version": version, "point": name, "missing": True}
                continue
            delta = ((p[name] - p[a]) * scale + ref[a] - r) * 100 / abs(baseline)
            yield {
                "view": view["view"],
                "version": version,
                "point": name,
                "dx_pct": round(delta.real, 2),
                "dy_pct": round(delta.imag, 2),
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    data = json.loads(parser.parse_args().observations.read_text(encoding="utf-8"))
    for view in data:
        for row in compare(view):
            print(json.dumps(row, ensure_ascii=False))
