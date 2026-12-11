"""Tabletop scene: a Franka Panda arm (MuJoCo Menagerie model) and colored blocks with real contact physics.

The arm follows joint paths from an inverse-kinematics solver. A held block moves rigidly with the hand
(a suction-style grasp), and released blocks fall and settle under physics, so a careless placement topples.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from pathlib import Path

import mujoco
import numpy as np

MENAGERIE = "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/main/franka_emika_panda/"
API = "https://api.github.com/repos/google-deepmind/mujoco_menagerie/contents/franka_emika_panda/assets"
DATA = Path(__file__).resolve().parent.parent / "data" / "franka_emika_panda"

HALF = 0.025                 # blocks are 5 cm cubes
TCP_OFFSET = 0.1034          # hand origin to fingertip centre, along the hand's z axis
WORKSPACE = {"x": (0.30, 0.70), "y": (-0.35, 0.35)}
ZONE_HALF = 0.08             # zones are 16 cm squares
COLORS = {"red": "1 .15 .15 1", "green": ".15 .8 .2 1", "blue": ".2 .35 1 1", "yellow": "1 .85 .1 1"}
HOME = np.array([0, -0.3, 0, -2.2, 0, 1.9, 0.785])


class ActionError(RuntimeError):
    """A robot command that cannot be carried out (unreachable, blocked, outside the table)."""


def fetch_model() -> Path:
    """Download the Panda MJCF and meshes once (Apache-2.0, MuJoCo Menagerie)."""
    if (DATA / "panda_nokey.xml").exists():
        return DATA
    (DATA / "assets").mkdir(parents=True, exist_ok=True)
    xml = urllib.request.urlopen(MENAGERIE + "panda.xml").read().decode()
    # drop the keyframe: it only fits the arm alone, not the arm plus our blocks
    (DATA / "panda_nokey.xml").write_text(re.sub(r"<keyframe>.*?</keyframe>", "", xml, flags=re.S))
    req = urllib.request.Request(API, headers={"User-Agent": "robot-arm-coding-agent"})
    for f in json.loads(urllib.request.urlopen(req).read()):
        (DATA / "assets" / f["name"]).write_bytes(urllib.request.urlopen(f["download_url"]).read())
    return DATA


def scene_xml(blocks: dict, zones: dict) -> str:
    geoms = []
    for name, (x, y) in zones.items():
        c = COLORS[name.split("_")[0]].rsplit(" ", 1)[0] + " .35"
        geoms.append(f'<geom name="{name}" type="box" size="{ZONE_HALF} {ZONE_HALF} .0005" pos="{x} {y} .0005" '
                     f'rgba="{c}" contype="0" conaffinity="0"/>')
    bodies = []
    for name, (x, y, z) in blocks.items():
        bodies.append(f'<body name="{name}" pos="{x} {y} {z}"><freejoint/>'
                      f'<geom type="box" size="{HALF} {HALF} {HALF}" mass=".05" friction="1.2 .02 .001" '
                      f'rgba="{COLORS[name.split("_")[0]]}"/></body>')
    return f"""<mujoco model="tabletop">
  <include file="panda_nokey.xml"/>
  <option timestep="0.002" integrator="implicitfast"/>
  <worldbody>
    <light pos="0.5 0 1.5" dir="0 0 -1"/>
    <geom name="table" type="plane" size="1 1 .05" rgba=".75 .7 .65 1"/>
    {''.join(geoms)}
    {''.join(bodies)}
  </worldbody>
</mujoco>"""


class TableTop:
    def __init__(self, blocks: dict, zones: dict):
        d = fetch_model()
        path = d / f"_scene_{os.getpid()}.xml"
        path.write_text(scene_xml(blocks, zones))
        self.m = mujoco.MjModel.from_xml_path(str(path))
        self.d = mujoco.MjData(self.m)
        self.blocks = list(blocks)
        self.zones = dict(zones)
        self.arm_q = [self.m.joint(f"joint{i}").qposadr[0] for i in range(1, 8)]
        self.finger_q = [self.m.joint(f"finger_joint{i}").qposadr[0] for i in (1, 2)]
        self.hand = self.m.body("hand").id
        self.held: str | None = None
        self.held_offset = np.zeros(3)
        self.actions = 0
        self.d.qpos[self.arm_q] = HOME
        self.d.qpos[self.finger_q] = 0.04
        mujoco.mj_forward(self.m, self.d)
        self.settle(300)

    # ---------- low level ----------
    def tcp(self, d=None) -> np.ndarray:
        d = d or self.d
        R = d.xmat[self.hand].reshape(3, 3)
        return d.xpos[self.hand] + R[:, 2] * TCP_OFFSET

    def block_pos(self, name: str) -> np.ndarray:
        return self.d.xpos[self.m.body(name).id].copy()

    def _free_adr(self, name):
        return self.m.joint(self.m.body(name).jntadr[0]).qposadr[0], self.m.body(name).dofadr[0]

    def _step(self, q_arm):
        self.d.qpos[self.arm_q] = q_arm
        self.d.qvel[[self.m.joint(f"joint{i}").dofadr[0] for i in range(1, 8)]] = 0
        self.d.ctrl[:7] = q_arm
        if self.held:
            qa, va = self._free_adr(self.held)
            mujoco.mj_kinematics(self.m, self.d)
            self.d.qpos[qa:qa + 3] = self.tcp() + self.held_offset
            self.d.qvel[va:va + 6] = 0
        mujoco.mj_step(self.m, self.d)

    def settle(self, steps=250):
        q = self.d.qpos[self.arm_q].copy()
        for _ in range(steps):
            self._step(q)

    def ik(self, target: np.ndarray, iters: int = 200) -> np.ndarray:
        """Damped least squares, fingertips at target and gripper pointing down. Starts from the current pose
        and, if that gets stuck in an awkward configuration, once more from the home pose."""
        try:
            return self._ik(target, self.d.qpos[self.arm_q], iters)
        except ActionError:
            return self._ik(target, HOME, iters)

    def _ik(self, target, q_start, iters):
        d = mujoco.MjData(self.m)
        d.qpos[:] = self.d.qpos
        d.qpos[self.arm_q] = q_start
        want = np.zeros(4)
        mujoco.mju_mat2Quat(want, np.diag([1.0, -1.0, -1.0]).flatten())
        jacp, jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        cols = [self.m.joint(f"joint{i}").dofadr[0] for i in range(1, 8)]
        lo, hi = self.m.jnt_range[[self.m.joint(f"joint{i}").id for i in range(1, 8)]].T
        for _ in range(iters):
            mujoco.mj_kinematics(self.m, d)
            mujoco.mj_comPos(self.m, d)
            pos_err = target - self.tcp(d)
            have, neg, qerr, rot_err = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(3)
            mujoco.mju_mat2Quat(have, d.xmat[self.hand])
            mujoco.mju_negQuat(neg, have)
            mujoco.mju_mulQuat(qerr, want, neg)
            mujoco.mju_quat2Vel(rot_err, qerr, 1.0)
            err = np.concatenate([pos_err, 0.5 * rot_err])
            if np.linalg.norm(pos_err) < 1e-3 and np.linalg.norm(rot_err) < 1e-2:
                break
            mujoco.mj_jac(self.m, d, jacp, jacr, self.tcp(d), self.hand)
            J = np.vstack([jacp[:, cols], jacr[:, cols]])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
            d.qpos[self.arm_q] = np.clip(d.qpos[self.arm_q] + dq, lo, hi)
        mujoco.mj_kinematics(self.m, d)
        if np.linalg.norm(target - self.tcp(d)) > 0.01:
            raise ActionError(f"position {np.round(target, 3).tolist()} is out of the arm's reach")
        return d.qpos[self.arm_q].copy()

    def move_to(self, target, steps: int = 150):
        q0, q1 = self.d.qpos[self.arm_q].copy(), self.ik(np.asarray(target, float))
        for s in np.linspace(0, 1, steps):
            self._step(q0 + (q1 - q0) * (3 * s * s - 2 * s ** 3))  # smooth start and stop

    # ---------- the API the generated code calls ----------
    def _count(self):
        self.actions += 1
        if self.actions > 40:
            raise ActionError("too many robot actions (limit 40)")

    def _check_xy(self, x, y):
        if not (WORKSPACE["x"][0] <= x <= WORKSPACE["x"][1] and WORKSPACE["y"][0] <= y <= WORKSPACE["y"][1]):
            raise ActionError(f"({x:.2f}, {y:.2f}) is outside the workspace {WORKSPACE}")

    def pick(self, name: str):
        self._count()
        if name not in self.blocks:
            raise ActionError(f"no object named {name!r}; objects are {self.blocks}")
        if self.held:
            raise ActionError(f"already holding {self.held}; place it first")
        p = self.block_pos(name)
        for other in self.blocks:
            q = self.block_pos(other)
            if other != name and np.linalg.norm(q[:2] - p[:2]) < 0.04 and q[2] > p[2] + 0.02:
                raise ActionError(f"cannot pick {name}: {other} is on top of it")
        self.move_to(p + [0, 0, 0.15])
        self.move_to(p + [0, 0, HALF])
        self.held, self.held_offset = name, p - self.tcp()
        self.move_to(p + [0, 0, 0.20])

    def place(self, x: float, y: float):
        self._count()
        if not self.held:
            raise ActionError("not holding anything; call pick first")
        self._check_xy(x, y)
        support = 0.0  # top of whatever is already under (x, y)
        for other in self.blocks:
            q = self.block_pos(other)
            if other != self.held and np.linalg.norm(q[:2] - [x, y]) < 2 * HALF * 1.2:
                support = max(support, q[2] + HALF)
        self.move_to([x, y, support + 0.20])
        self.move_to([x, y, support + 2 * HALF + 0.004 - self.held_offset[2] - HALF])
        self.held = None
        self.settle(150)
        self.move_to([x, y, support + 0.20], steps=80)

    def place_on(self, name: str):
        p = self.block_pos(name)
        self.place(float(p[0]), float(p[1]))

    # ---------- scene description (what a perception system would report) ----------
    def describe(self) -> list[dict]:
        out = []
        for b in self.blocks:
            p = self.block_pos(b)
            under = [o for o in self.blocks if o != b and np.linalg.norm(self.block_pos(o)[:2] - p[:2]) < 0.035
                     and 0.035 < p[2] - self.block_pos(o)[2] < 0.065]
            zone = [z for z, (zx, zy) in self.zones.items() if abs(p[0] - zx) <= ZONE_HALF and abs(p[1] - zy) <= ZONE_HALF]
            out.append({"name": b, "x": round(float(p[0]), 3), "y": round(float(p[1]), 3), "z": round(float(p[2]), 3),
                        "on_top_of": under[0] if under else "table" if p[2] < HALF + 0.01 else "unknown",
                        "in_zone": zone[0] if zone else None})
        return out
