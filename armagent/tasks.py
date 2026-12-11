"""Nine tabletop instructions, each with a random starting layout per seed and a success check on the final scene."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .sim import HALF, WORKSPACE, ZONE_HALF

BLOCKS = ["red_block", "green_block", "blue_block"]
ZONES = ["red_zone", "green_zone", "blue_zone"]


@dataclass
class Task:
    name: str
    instruction: str
    check: Callable  # (start: dict name->xyz, end: list[dict]) -> bool
    tower_start: bool = False


def _xy(e):
    return np.array([e["x"], e["y"]])


def _by(end):
    return {e["name"]: e for e in end}


def _on(a, b):
    return np.linalg.norm(_xy(a) - _xy(b)) < 0.03 and 0.04 < a["z"] - b["z"] < 0.06


def _on_table(e):
    return e["z"] < HALF + 0.008


def _in(e, zone_xy):
    return abs(e["x"] - zone_xy[0]) <= ZONE_HALF and abs(e["y"] - zone_xy[1]) <= ZONE_HALF


def _unmoved(e, start_xyz):
    return np.linalg.norm(_xy(e) - np.asarray(start_xyz[:2])) < 0.02


def make_tasks(zones: dict) -> list[Task]:
    def tower(end):
        s = sorted(end, key=lambda e: e["z"])
        return _on_table(s[0]) and all(_on(s[i + 1], s[i]) for i in range(len(s) - 1))

    def farthest_to_red(start, end):
        far = max(start, key=lambda n: np.linalg.norm(start[n][:2]))
        b = _by(end)
        return _in(b[far], zones["red_zone"]) and all(_unmoved(b[n], start[n]) for n in start if n != far)

    def row(end):
        b = _by(end)
        r, g, bl = b["red_block"], b["green_block"], b["blue_block"]
        ys = [r["y"], g["y"], bl["y"]]
        gaps = [ys[0] - ys[1], ys[1] - ys[2]]
        return (all(map(_on_table, end)) and max(r["x"], g["x"], bl["x"]) - min(r["x"], g["x"], bl["x"]) < 0.03
                and all(0.07 <= gp <= 0.13 for gp in gaps))

    def swap(start, end):
        b = _by(end)
        return (np.linalg.norm(_xy(b["red_block"]) - start["blue_block"][:2]) < 0.03
                and np.linalg.norm(_xy(b["blue_block"]) - start["red_block"][:2]) < 0.03)

    def ordered_tower_in_blue(end):
        b = _by(end)
        return (_on_table(b["blue_block"]) and _in(b["blue_block"], zones["blue_zone"])
                and _on(b["green_block"], b["blue_block"]) and _on(b["red_block"], b["green_block"]))

    return [
        Task("red_on_blue", "Put the red block on top of the blue block.",
             lambda s, e: _on(_by(e)["red_block"], _by(e)["blue_block"])),
        Task("tower", "Stack all the blocks into a single tower.", lambda s, e: tower(e)),
        Task("all_in_green", "Put every block inside the green zone.",
             lambda s, e: all(_in(x, zones["green_zone"]) for x in e)),
        Task("match_zones", "Put each block in the zone that has the same color as the block.",
             lambda s, e: all(_in(x, zones[x["name"].replace("block", "zone")]) for x in e)),
        Task("row", "Line the blocks up on the table in one straight row from left to right: red, green, blue, "
                    "about 10 cm apart.", lambda s, e: row(e)),
        Task("farthest_to_red", "Move the block that is farthest from the robot's base into the red zone, and "
                                "leave the other blocks where they are.", farthest_to_red),
        Task("swap", "Swap the positions of the red block and the blue block.", swap),
        Task("unstack", "Take the tower apart so that every block sits directly on the table.",
             lambda s, e: all(map(_on_table, e)), tower_start=True),
        Task("ordered_tower", "Build a tower inside the blue zone with the blue block at the bottom, the green "
                              "block in the middle and the red block on top.", lambda s, e: ordered_tower_in_blue(e)),
    ]


def layout(seed: int, tower_start: bool = False):
    """Random non-overlapping block and zone positions inside the workspace."""
    rng = random.Random(seed)
    (x0, x1), (y0, y1) = WORKSPACE["x"], WORKSPACE["y"]
    placed: list = []

    def free_spot(min_d):
        for _ in range(1000):
            p = (round(rng.uniform(x0 + 0.03, x1 - 0.03), 3), round(rng.uniform(y0 + 0.03, y1 - 0.03), 3))
            if all(np.hypot(p[0] - q[0], p[1] - q[1]) >= min_d for q in placed):
                placed.append(p)
                return p
        raise RuntimeError("no free spot")

    zones = {z: free_spot(0.2) for z in ZONES}
    blocks = {}
    if tower_start:
        x, y = free_spot(0.12)
        order = rng.sample(BLOCKS, 3)
        for i, b in enumerate(order):
            blocks[b] = (x, y, HALF + i * 2 * HALF + 0.001)
    else:
        for b in BLOCKS:
            x, y = free_spot(0.12)
            blocks[b] = (x, y, HALF)
    return blocks, zones
