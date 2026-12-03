#!/usr/bin/env python3
"""Build a compact traffic + bird list from scene centerlines, merged into life.json."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

PATH, ROAD, ROAD_MAJOR, HIGHWAY = 33, 36, 37, 38
EARTH_RADIUS = 6371008.8
RAD = math.pi / 180
GEO = dict(lon0=114.0683, lat0=22.5455, betaDeg=0.0, k=2.0)


def to_geo(x, y, geo=GEO):
    k, lon0, lat0, beta = geo["k"], geo["lon0"], geo["lat0"], geo["betaDeg"]
    sin, cos = math.sin(beta * RAD), math.cos(beta * RAD)
    m_per_lon = RAD * EARTH_RADIUS * math.cos(lat0 * RAD)
    m_per_lat = RAD * EARTH_RADIUS
    s = x / k
    d = (2 * y) / k
    p = (s - d) / 2
    q = (s + d) / 2
    east = p * sin + q * cos
    north = p * cos - q * sin
    return lon0 + east / m_per_lon, lat0 + north / m_per_lat


def ground_len(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    d = np.diff(pts, axis=0)
    return float(np.hypot(d[:, 0], d[:, 1] * 2).sum())


def rdp(pts: np.ndarray, eps: float) -> np.ndarray:
    if len(pts) <= 2:
        return pts
    keep = np.zeros(len(pts), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        a, b = stack.pop()
        seg = pts[b] - pts[a]
        lab = math.hypot(seg[0], seg[1])
        if lab < 1e-9:
            dist = np.hypot(*(pts[a + 1 : b] - pts[a]).T) if b - a > 1 else np.array([])
        else:
            # perpendicular distance in map px
            rel = pts[a + 1 : b] - pts[a]
            dist = np.abs(rel[:, 0] * seg[1] - rel[:, 1] * seg[0]) / lab
        if len(dist) == 0:
            continue
        i = int(np.argmax(dist))
        if dist[i] > eps:
            mid = a + 1 + i
            keep[mid] = True
            stack.append((a, mid))
            stack.append((mid, b))
    return pts[keep]


def load_lines(scene_dir: Path, kinds: set[int]):
    kind = np.fromfile(scene_dir / "lines.kind.bin", dtype=np.uint8)
    vs = np.fromfile(scene_dir / "lines.vertStart.bin", dtype=np.uint32)
    xy = np.fromfile(scene_dir / "lines.xy.bin", dtype=np.float32).reshape(-1, 2)
    out = []
    for i, k in enumerate(kind):
        if int(k) not in kinds:
            continue
        pts = xy[int(vs[i]) : int(vs[i + 1])]
        if len(pts) >= 2:
            out.append(pts.copy())
    return out


def stitch(polylines: list[np.ndarray], join: float = 14.0) -> list[np.ndarray]:
    """Greedy endpoint join of polylines within `join` map px."""
    if not polylines:
        return []
    used = [False] * len(polylines)
    # grid of endpoints: (which line, "start"|"end")
    cell = join
    buckets: dict[tuple[int, int], list[tuple[int, str]]] = defaultdict(list)

    def key(pt):
        return (int(math.floor(pt[0] / cell)), int(math.floor(pt[1] / cell)))

    def add(i, which, pt):
        buckets[key(pt)].append((i, which))

    def remove(i, which, pt):
        k = key(pt)
        buckets[k] = [p for p in buckets[k] if p != (i, which)]

    starts = [p[0].copy() for p in polylines]
    ends = [p[-1].copy() for p in polylines]
    for i, p in enumerate(polylines):
        add(i, "s", starts[i])
        add(i, "e", ends[i])

    def nearby(pt):
        kx, ky = key(pt)
        found = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                found.extend(buckets.get((kx + dx, ky + dy), []))
        return found

    # extend each unused seed as far as possible
    routes = []
    for i, pts in enumerate(polylines):
        if used[i]:
            continue
        used[i] = True
        remove(i, "s", starts[i])
        remove(i, "e", ends[i])
        chain = list(map(tuple, pts))
        # extend tail
        growing = True
        while growing:
            growing = False
            tail = np.array(chain[-1])
            best = None
            best_d = join
            for j, which in nearby(tail):
                if used[j]:
                    continue
                cand = ends[j] if which == "e" else starts[j]
                d = math.hypot(cand[0] - tail[0], cand[1] - tail[1])
                if d < best_d:
                    best_d, best = d, (j, which)
            if best is None:
                break
            j, which = best
            used[j] = True
            remove(j, "s", starts[j])
            remove(j, "e", ends[j])
            extra = polylines[j]
            if which == "e":
                extra = extra[::-1]
            chain.extend(map(tuple, extra[1:] if best_d < 1 else extra))
            growing = True
        # extend head
        growing = True
        while growing:
            growing = False
            head = np.array(chain[0])
            best = None
            best_d = join
            for j, which in nearby(head):
                if used[j]:
                    continue
                cand = ends[j] if which == "e" else starts[j]
                d = math.hypot(cand[0] - head[0], cand[1] - head[1])
                if d < best_d:
                    best_d, best = d, (j, which)
            if best is None:
                break
            j, which = best
            used[j] = True
            remove(j, "s", starts[j])
            remove(j, "e", ends[j])
            extra = polylines[j]
            if which == "s":
                extra = extra[::-1]
            prefix = extra[:-1] if best_d < 1 else extra
            chain = list(map(tuple, prefix)) + chain
            growing = True
        routes.append(np.array(chain, dtype=np.float64))
    return routes


def path_lonlat(pts: np.ndarray, eps: float | None = None) -> list[float]:
    if eps is None:
        length = ground_len(pts)
        eps = 8.0 if length < 1600 else 16.0
    simple = rdp(pts, eps)
    out = []
    for x, y in simple:
        lon, lat = to_geo(float(x), float(y))
        out.extend((round(lon, 5), round(lat, 5)))
    return out


# default Civic Center view at 1280×800, scale 0.85, centred on the geo origin
CIVIC_HW = 1280 / 2 / 0.85
CIVIC_HH = 800 / 2 / 0.85
CIVIC_BOX = (-CIVIC_HW - 80, -CIVIC_HH - 80, CIVIC_HW + 80, CIVIC_HH + 80)


def pick(routes: list[np.ndarray], min_len: float, cap: int) -> list[np.ndarray]:
    scored = [(ground_len(r), r) for r in routes]
    scored = [p for p in scored if p[0] >= min_len]
    scored.sort(key=lambda p: -p[0])
    return [r for _, r in scored[:cap]]


def _in_box(pt: np.ndarray, box=CIVIC_BOX) -> bool:
    return box[0] <= float(pt[0]) <= box[2] and box[1] <= float(pt[1]) <= box[3]


def _edge_point(inside: np.ndarray, outside: np.ndarray, box=CIVIC_BOX) -> np.ndarray:
    lo, hi = 0.0, 1.0
    for _ in range(24):
        mid = (lo + hi) / 2
        p = inside + mid * (outside - inside)
        if _in_box(p, box):
            lo = mid
        else:
            hi = mid
    return inside + lo * (outside - inside)


def clip_to_box(pts: np.ndarray, box=CIVIC_BOX) -> list[np.ndarray]:
    """Pieces of a polyline that stay in the start view, cut at the box edge."""
    if len(pts) < 2:
        return []
    pieces: list[np.ndarray] = []
    cur: list[np.ndarray] = []
    prev = pts[0]
    prev_in = _in_box(prev, box)
    if prev_in:
        cur.append(prev)
    for pt in pts[1:]:
        now = _in_box(pt, box)
        if prev_in and now:
            cur.append(pt)
        elif prev_in and not now:
            cur.append(_edge_point(prev, pt, box))
            if len(cur) >= 2:
                pieces.append(np.vstack(cur))
            cur = []
        elif (not prev_in) and now:
            cur = [_edge_point(pt, prev, box), pt]
        prev, prev_in = pt, now
    if len(cur) >= 2:
        pieces.append(np.vstack(cur))
    return pieces


def civic_clips(routes: list[np.ndarray], min_len: float, cap: int) -> list[np.ndarray]:
    """Short downtown pieces so movers spend their time in the start view."""
    clips: list[np.ndarray] = []
    for r in routes:
        clips.extend(clip_to_box(r))
    return pick(clips, min_len, cap)


def birds() -> list[dict]:
    """A few short looping flyovers, sparse, not tied to roads."""
    # [lon, lat, alt, ...] around parks and open ground
    arcs = [
        # civic / lianhua
        [114.063, 22.553, 55, 114.068, 22.556, 70, 114.074, 22.553, 55, 114.070, 22.548, 45, 114.063, 22.553, 55],
        [114.055, 22.547, 40, 114.060, 22.550, 60, 114.066, 22.548, 50, 114.061, 22.544, 40, 114.055, 22.547, 40],
        # houhai / nanshan
        [113.936, 22.516, 45, 113.944, 22.520, 65, 113.952, 22.518, 50, 113.945, 22.513, 40, 113.936, 22.516, 45],
        [113.968, 22.536, 50, 113.976, 22.540, 70, 113.984, 22.537, 55, 113.976, 22.532, 45, 113.968, 22.536, 50],
        # shekou / bay
        [113.918, 22.486, 40, 113.926, 22.490, 60, 113.934, 22.488, 45, 113.926, 22.483, 35, 113.918, 22.486, 40],
        [113.988, 22.515, 35, 113.996, 22.518, 55, 114.004, 22.516, 40, 113.996, 22.512, 30, 113.988, 22.515, 35],
        # luohu / east
        [114.118, 22.548, 50, 114.126, 22.552, 70, 114.134, 22.549, 55, 114.126, 22.544, 45, 114.118, 22.548, 50],
        [114.100, 22.534, 45, 114.108, 22.538, 65, 114.116, 22.535, 50, 114.108, 22.530, 40, 114.100, 22.534, 45],
        # bao'an west
        [113.890, 22.560, 50, 113.898, 22.564, 70, 113.906, 22.561, 55, 113.898, 22.556, 45, 113.890, 22.560, 50],
        # central park belt
        [114.040, 22.540, 45, 114.048, 22.544, 65, 114.056, 22.541, 50, 114.048, 22.536, 40, 114.040, 22.540, 45],
        [114.078, 22.558, 40, 114.086, 22.561, 60, 114.094, 22.558, 45, 114.086, 22.553, 35, 114.078, 22.558, 40],
        [113.952, 22.548, 40, 113.960, 22.552, 60, 113.968, 22.549, 45, 113.960, 22.544, 35, 113.952, 22.548, 40],
        # civic green belt, slightly offset so the start view sees more than one
        [114.070, 22.551, 50, 114.076, 22.548, 65, 114.072, 22.543, 50, 114.066, 22.546, 40, 114.070, 22.551, 50],
        [114.061, 22.541, 45, 114.067, 22.538, 60, 114.063, 22.533, 45, 114.057, 22.536, 35, 114.061, 22.541, 45],
        # lianhuashan
        [114.058, 22.558, 50, 114.065, 22.562, 70, 114.072, 22.558, 55, 114.065, 22.553, 40, 114.058, 22.558, 50],
        # futian mangrove / houhai east
        [114.020, 22.516, 40, 114.028, 22.520, 60, 114.036, 22.517, 45, 114.028, 22.512, 35, 114.020, 22.516, 40],
        # window of the world / overseas chinese town
        [113.974, 22.534, 45, 113.982, 22.538, 65, 113.990, 22.535, 50, 113.982, 22.530, 40, 113.974, 22.534, 45],
        # donghu / luohu park
        [114.140, 22.556, 50, 114.148, 22.560, 70, 114.156, 22.557, 55, 114.148, 22.552, 45, 114.140, 22.556, 50],
        # shenzhen bay park
        [113.998, 22.500, 35, 114.006, 22.504, 55, 114.014, 22.501, 40, 114.006, 22.496, 30, 113.998, 22.500, 35],
        # bao'an coastline
        [113.870, 22.570, 45, 113.878, 22.574, 65, 113.886, 22.571, 50, 113.878, 22.566, 40, 113.870, 22.570, 45],
        # university town / xili
        [113.968, 22.590, 50, 113.976, 22.594, 70, 113.984, 22.591, 55, 113.976, 22.586, 45, 113.968, 22.590, 50],
        # buji / east
        [114.130, 22.570, 45, 114.138, 22.574, 65, 114.146, 22.571, 50, 114.138, 22.566, 40, 114.130, 22.570, 45],
        # chegongmiao
        [114.030, 22.538, 45, 114.038, 22.542, 60, 114.034, 22.536, 50, 114.026, 22.533, 40, 114.030, 22.538, 45],
        # talent park / houhai
        [113.944, 22.510, 40, 113.952, 22.514, 60, 113.960, 22.511, 45, 113.952, 22.506, 35, 113.944, 22.510, 40],
    ]
    out = []
    for i, path in enumerate(arcs):
        out.append(
            {
                "path": path,
                "loop": True,
                "speed": 9 + (i % 4),
            }
        )
    return out



def flights() -> list[dict]:
    """A few tour helicopters and two planes on approach — sparse, citywide."""
    return [
        {
            "kind": "helicopter",
            "loop": True,
            "speed": 40,
            "path": [114.068, 22.545, 240, 114.058, 22.538, 260, 114.052, 22.536, 280, 114.058, 22.548, 250, 114.068, 22.545, 240],
        },
        {
            "kind": "plane",
            "loop": False,
            "speed": 70,
            "pause": 50,
            "path": [114.08, 22.542, 1100, 114.05, 22.548, 1000, 114.01, 22.554, 900, 113.97, 22.560, 800, 113.93, 22.566, 720],
        },
        {
            "kind": "helicopter",
            "loop": True,
            "speed": 38,
            "path": [113.936, 22.516, 220, 113.950, 22.522, 250, 113.962, 22.516, 230, 113.950, 22.508, 200, 113.936, 22.516, 220],
        },
        {
            "kind": "helicopter",
            "loop": True,
            "speed": 42,
            "path": [114.118, 22.548, 250, 114.132, 22.554, 270, 114.142, 22.546, 240, 114.130, 22.538, 220, 114.118, 22.548, 250],
        },
        {
            "kind": "helicopter",
            "loop": True,
            "speed": 36,
            "path": [113.918, 22.486, 200, 113.932, 22.492, 230, 113.944, 22.486, 210, 113.932, 22.478, 190, 113.918, 22.486, 200],
        },
        {
            "kind": "plane",
            "loop": False,
            "speed": 75,
            "pause": 70,
            "path": [113.86, 22.64, 1200, 113.95, 22.60, 1000, 114.04, 22.56, 800, 114.12, 22.54, 650, 114.20, 22.53, 520],
        },
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=Path, required=True)
    ap.add_argument("--life", type=Path, required=True, help="existing life.json to merge")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    raw_highways = load_lines(args.scene, {HIGHWAY})
    raw_majors = load_lines(args.scene, {ROAD_MAJOR})
    raw_streets = load_lines(args.scene, {ROAD})
    raw_paths = load_lines(args.scene, {PATH})
    highways = stitch(raw_highways)
    majors = stitch(raw_majors)
    streets = stitch(raw_streets)
    paths = stitch(raw_paths)
    print(
        f"stitched highway={len(highways)} major={len(majors)} road={len(streets)} path={len(paths)}",
        flush=True,
    )

    # Citywide long routes, plus unstitched downtown clips so the default
    # Civic Center view has a dense grid of cars, buses and bikes in sight.
    car_routes = (
        civic_clips(raw_highways + raw_majors + raw_streets, 80, 100)
        + pick(highways, 900, 120)
        + pick(majors, 1400, 200)
    )
    bus_routes = (
        civic_clips(raw_highways + raw_majors + raw_streets, 200, 20)
        + pick(highways, 2500, 20)
        + pick(majors, 3000, 16)
    )
    bike_routes = (
        civic_clips(raw_streets + raw_paths, 60, 70)
        + pick(streets, 1200, 140)
        + pick(paths, 900, 60)
    )
    print(
        f"kept car={len(car_routes)} bus={len(bus_routes)} bike={len(bike_routes)}",
        flush=True,
    )

    traffic = []
    for r in car_routes:
        path = path_lonlat(r)
        if len(path) >= 4:
            traffic.append({"kind": "car", "path": path})
    for r in bus_routes:
        path = path_lonlat(r)
        if len(path) >= 4:
            traffic.append({"kind": "bus", "path": path})
    for r in bike_routes:
        path = path_lonlat(r)
        if len(path) >= 4:
            traffic.append({"kind": "bike", "path": path})

    base = json.loads(args.life.read_text())
    out = {
        "ferries": base.get("ferries", []),
        "flights": flights(),
        "traffic": traffic,
        "birds": birds(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, separators=(",", ":")))
    size = args.out.stat().st_size
    print(f"wrote {args.out} ({size} bytes, {len(traffic)} traffic routes, {len(out['birds'])} birds)")


if __name__ == "__main__":
    main()
