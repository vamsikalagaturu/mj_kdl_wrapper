"""What the examples share: the Gen3 scene parts, KDL conversions, the joint-space pick-place
plan and the --gui / exit code handling; Python counterpart of src/examples/common.hpp."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import PyKDL as kdl

import mj_kdl_wrapper as mjk

HOME = [0.0, 0.2618, 3.1416, -2.2689, 0.0, 0.9599, 1.5708]
SURFACE_Z = 0.70  # [m] tabletop
CUBE_HS = 0.02
# Cube x, y [m] in the arm's base frame.
PICK = (0.40, 0.00)
PLACE = (0.40, 0.24)
GRIPPER_CLOSED = 0.82  # [rad] top of the 2F-85's ctrlrange (its driver joint stops at 0.8)
# Acceleration gains of rnea_torque(): qddot = Kp e - Kd qdot [1/s^2], [1/s].
RNEA_KP = [100.0, 200.0, 100.0, 200.0, 100.0, 200.0, 100.0]
RNEA_KD = [20.0, 28.0, 20.0, 28.0, 20.0, 28.0, 20.0]


class ResetRequested(Exception):
    """Raised after a reset in the viewer, to restart the sequence."""


@dataclass(frozen=True)
class Phase:
    name: str
    target: list[float]
    duration: float
    timeout: float
    settle_tol: float
    gripper: float


def gui_requested() -> bool:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gui", action="store_true")
    return parser.parse_args().gui


def verdict(ok: bool, goal: str) -> int:
    """The headless self-check's line and exit code."""
    print(f"{'PASS' if ok else 'FAIL'}: {goal}")
    return 0 if ok else 1


def until_not_reset(sequence: Callable[[], bool]) -> bool:
    """Runs the sequence, again from its start after each ResetRequested."""
    while True:
        try:
            return sequence()
        except ResetRequested:
            continue


def scene(robots: list[mjk.RobotSpec], objects: Sequence[mjk.SceneObject] = ()) -> mjk.SceneSpec:
    spec = mjk.SceneSpec()
    spec.timestep = 0.001
    spec.gravity = (0.0, 0.0, -9.81)
    spec.use_stage = True
    spec.robots = robots
    spec.objects = list(objects)
    return spec


def table(z: float = SURFACE_Z) -> mjk.SceneObject:
    obj = mjk.SceneObject()
    obj.name = "table"
    obj.mjcf_path = str(mjk.ASSETS_DIR / "table.xml")
    obj.pos = [0.0, 0.0, z]
    obj.fixed = True
    return obj


def cube(name: str, pos: list[float]) -> mjk.SceneObject:
    obj = mjk.SceneObject()
    obj.name = name
    obj.shape = mjk.Shape.BOX
    obj.size = [CUBE_HS, CUBE_HS, CUBE_HS]
    obj.pos = pos
    obj.rgba = [0.1, 0.35, 1.0, 1.0]
    obj.mass = 0.1
    obj.condim = mjk.Condim.Torsional
    obj.friction = [0.8, 0.02, 0.001]
    return obj


def gen3(z: float = 0.0, attachments: Sequence[mjk.AttachmentSpec] = ()) -> mjk.RobotSpec:
    spec = mjk.RobotSpec()
    spec.path = str(mjk.ASSETS_DIR / "kinova_gen3/gen3.xml")
    spec.pos = [0.0, 0.0, z]
    spec.attachments = list(attachments)
    return spec


def gripper(site: str = "pinch_site") -> mjk.AttachmentSpec:
    spec = mjk.AttachmentSpec()
    spec.mjcf_path = str(mjk.ASSETS_DIR / "robotiq_2f85/2f85.xml")
    spec.attach_to = mjk.AttachTarget(mjk.AttachKind.Site, site)
    spec.prefix = "g_"
    return spec


def gripper_tool() -> mjk.ToolFrameSpec:
    tool = mjk.ToolFrameSpec()
    tool.tool_body = "g_base_mount"
    tool.tcp_site = "g_pinch"
    return tool


def jnt(values) -> kdl.JntArray:
    q = kdl.JntArray(len(values))
    for i, value in enumerate(values):
        q[i] = value
    return q


def gravity(dyn: kdl.ChainDynParam, q_values) -> list[float]:
    g = kdl.JntArray(len(q_values))
    dyn.JntToGravity(jnt(q_values), g)
    return [g[i] for i in range(g.rows())]


def rnea_torque(robot: mjk.Robot, rnea, n_segments: int, q_des) -> list[float]:
    n = robot.n_joints
    q, qd = robot.jnt_pos_msr, robot.jnt_vel_msr
    qdd = jnt([RNEA_KP[i] * (q_des[i] - q[i]) - RNEA_KD[i] * qd[i] for i in range(n)])
    tau = kdl.JntArray(n)
    wrenches = [kdl.Wrench.Zero() for _ in range(n_segments)]
    if rnea.CartToJnt(jnt(q), jnt(qd), qdd, wrenches, tau) < 0:
        raise RuntimeError("PyKDL RNEA failed")
    return [tau[i] for i in range(n)]


def solve_near_seed(chain, limits, seed: list[float], target: kdl.Frame) -> list[float]:
    """Damped-least-squares IK stepped from seed, so the answer stays on the seed's branch."""
    fk = kdl.ChainFkSolverPos_recursive(chain)
    ik = kdl.ChainIkSolverVel_wdls(chain, 1e-5, 150)
    ik.setLambda(0.05)
    q = jnt(seed)
    dq = kdl.JntArray(q.rows())
    for step in range(301):
        current = kdl.Frame()
        fk.JntToCart(q, current)
        dx = kdl.diff(current, target)
        if dx.vel.Norm() <= 2e-3 and dx.rot.Norm() <= 2e-2:
            return [q[i] for i in range(q.rows())]
        if step == 300:
            break
        if dx.vel.Norm() > 0.05:
            dx.vel = dx.vel * (0.05 / dx.vel.Norm())
        if dx.rot.Norm() > 0.20:
            dx.rot = dx.rot * (0.20 / dx.rot.Norm())
        if ik.CartToJnt(q, dx, dq) < 0:
            raise RuntimeError("PyKDL IK velocity step failed")
        # joint_limits are +-inf for an unlimited joint, so the clamp leaves it alone.
        for i in range(q.rows()):
            q[i] = min(limits[i][1], max(limits[i][0], q[i] + dq[i]))
    raise RuntimeError("PyKDL IK did not converge")


def pick_place_phases(robot: mjk.Robot) -> list[Phase]:
    """Joint waypoints in the arm's base frame, so they serve every arm placed like this one."""
    chain = robot.kdl_chain()
    seed = HOME

    # Base-frame heights: the TCP at the cube centre, then above it.
    def solve(xy, z: float) -> list[float]:
        nonlocal seed
        target = kdl.Frame(robot.tip_T_tcp.M, kdl.Vector(xy[0], xy[1], z))
        seed = solve_near_seed(chain, robot.joint_limits, seed, target)
        return seed

    pick_above = solve(PICK, CUBE_HS + 0.20)
    pick = solve(PICK, CUBE_HS)
    lift = solve(PICK, CUBE_HS + 0.30)
    place_above = solve(PLACE, CUBE_HS + 0.20)
    place = solve(PLACE, CUBE_HS)
    closed = GRIPPER_CLOSED
    return [
        Phase("HOME", HOME, 1.0, 2.5, 0.08, 0.0),
        Phase("PICK_ABOVE", pick_above, 5.0, 7.0, 0.08, 0.0),
        Phase("PICK", pick, 5.0, 8.0, 0.03, 0.0),
        Phase("CLOSE", pick, 1.5, 2.5, -1.0, closed),
        Phase("LIFT", lift, 3.0, 5.0, 0.08, closed),
        Phase("PLACE_ABOVE", place_above, 3.0, 5.0, 0.08, closed),
        Phase("PLACE", place, 5.0, 8.0, 0.03, closed),
        Phase("OPEN", place, 1.0, 2.0, -1.0, 0.0),
        Phase("RETREAT", place_above, 2.0, 4.0, 0.08, 0.0),
        Phase("HOLD", place_above, 1.0, 1.0, -1.0, 0.0),
    ]
