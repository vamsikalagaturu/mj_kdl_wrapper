#!/usr/bin/env python3
"""The Gen3 drags a towel on the table with RNEA computed torque; Python counterpart of
ex_table_towel.cpp. Headless it exits 1 unless the towel lay on the table while dragged, came clear
of it at the end, and stayed finite.

Timestep 2 ms, not 1 ms: the compliant arm and the lightly damped towel keep each other swinging,
so the implicit cloth solve iterates every step. 1 ms runs at about 0.8x real time on a laptop CPU,
2 ms about 1.8x; MuJoCo's modeling guide gives 1-4 ms as typical for cloth."""

from __future__ import annotations

import numpy as np
import PyKDL as kdl

import mj_kdl_wrapper as mjk
from mj_kdl_wrapper.examples.common import (
    GRIPPER_CLOSED,
    HOME,
    SURFACE_Z,
    Phase,
    ResetRequested,
    gen3,
    gravity,
    gripper,
    gripper_tool,
    gui_requested,
    jnt,
    rnea_torque,
    scene,
    solve_near_seed,
    table,
    until_not_reset,
    verdict,
)

TOWEL_LENGTH = 0.30  # [m] the towel hangs this far below the TCP
ON_TABLE = 0.06  # [m] of towel lying on the table while dragged
DRAG_Y = 0.25  # [m] left and right of the start
TOUCH_HEIGHT = 0.010  # [m] above the table: a vertex on it
MIN_ON_TABLE = 9  # towel vertices on the table while dragged
MIN_CLEARANCE = 0.02  # [m] lowest vertex above the table at the end


def build_env() -> tuple[mjk.Env, mjk.Robot]:
    towel = mjk.AttachmentSpec()
    towel.mjcf_path = str(mjk.ASSETS_DIR / "towel.xml")
    towel.attach_to = mjk.AttachTarget(mjk.AttachKind.Body, "g_base")
    towel.prefix = "towel_"
    spec = scene([gen3(SURFACE_Z, [gripper(), towel])], [table()])
    spec.timestep = 0.002  # see the module docstring
    spec.integrator = mjk.Integrator.Discrete
    spec.solver = mjk.Solver.Newton

    env = mjk.Env.build(spec)
    env.model.opt.tolerance = 1e-6  # MuJoCo's modeling guide, for cloth under discrete + Newton
    return env, env.create_robot("base_link", "bracelet_link", tool=gripper_tool())


def phases(robot: mjk.Robot) -> list[Phase]:
    """The home TCP pose moved down, left, right and up, the orientation kept; IK once."""
    chain = robot.kdl_chain()
    x_home = kdl.Frame()
    kdl.ChainFkSolverPos_recursive(chain).JntToCart(jnt(HOME), x_home)
    down = (TOWEL_LENGTH - ON_TABLE) - x_home.p.z()
    waypoints, seed = [], HOME
    offsets = ((0.0, 0.0, down), (0.0, DRAG_Y, down), (0.0, -DRAG_Y, down), (0.0, -DRAG_Y, 0.0))
    for offset in offsets:
        target = kdl.Frame(x_home.M, x_home.p + kdl.Vector(*offset))
        seed = solve_near_seed(chain, robot.joint_limits, seed, target)
        waypoints.append(seed)
    low, left, right, up = waypoints
    closed = GRIPPER_CLOSED
    return [
        Phase("CLOSE", HOME, 1.0, 1.0, -1.0, closed),
        Phase("DOWN", low, 2.0, 3.0, 0.03, closed),
        Phase("DRAG_LEFT", left, 2.0, 3.0, 0.03, closed),
        Phase("DRAG_RIGHT", right, 3.0, 4.0, 0.03, closed),
        Phase("UP", up, 2.0, 3.0, 0.03, closed),
        Phase("HOLD", up, 1.0, 1.0, -1.0, closed),
    ]


def towel_heights(env) -> np.ndarray:
    m, d = env.model, env.data
    first, count = m.flex_vertadr[0], m.flex_vertnum[0]
    return d.flexvert_xpos[first : first + count] - [0.0, 0.0, SURFACE_Z]


def run_phase(env, robot, fingers, solver, phase: Phase, state: dict) -> bool:
    """One update() per step: it reads the state and applies the previous cycle's command."""
    print(f"State: {phase.name}")
    start = robot.jnt_pos_msr[:]
    t0 = env.data.time
    while True:
        env.update()
        elapsed = env.data.time - t0
        alpha = min(1.0, max(0.0, elapsed / phase.duration)) if phase.duration > 0.0 else 1.0
        q_des = [s + alpha * (t - s) for s, t in zip(start, phase.target)]
        robot.jnt_trq_cmd = rnea_torque(robot, *solver, q_des)
        fingers.ctrl[0] = phase.gripper
        err = max(abs(t - m) for t, m in zip(phase.target, robot.jnt_pos_msr))
        done_pose = phase.settle_tol < 0.0 or err <= phase.settle_tol
        if (elapsed >= phase.duration and done_pose) or elapsed >= phase.timeout:
            return True
        if not env.step():
            return False
        state["viewer"].pace()
        if state["reset"]:
            state["reset"] = False
            raise ResetRequested()
        if phase.name in ("DRAG_LEFT", "DRAG_RIGHT"):
            on_table = int((towel_heights(env)[:, 2] < TOUCH_HEIGHT).sum())
            state["on_table_max"] = max(state["on_table_max"], on_table)


def main() -> int:
    gui = gui_requested()
    env, robot = build_env()
    viewer = mjk.Viewer()
    viewer.paused = True
    try:
        robot.set_control_mode(mjk.CtrlMode.TORQUE)
        chain = robot.kdl_chain()
        gravity_vec = kdl.Vector(*env.spec.gravity)
        solver = (kdl.ChainIdSolver_RNE(chain, gravity_vec), chain.getNrOfSegments())
        dyn = kdl.ChainDynParam(chain, gravity_vec)
        fingers = env.data.actuator("g_fingers_actuator")
        plan = phases(robot)
        state = {"reset": False, "on_table_max": 0}

        def on_reset(ctx):
            robot.set_joint_pos(HOME)
            fingers.ctrl[0] = 0.0
            robot.jnt_trq_cmd = gravity(dyn, HOME)
            state["on_table_max"] = 0
            state["reset"] = True

        env.on_reset = on_reset
        env.reset()
        state["reset"] = False
        if gui:
            viewer.open(env, "ex_table_towel.py")
        state["viewer"] = viewer

        completed = until_not_reset(
            lambda: all(run_phase(env, robot, fingers, solver, p, state) for p in plan)
        )
        env.update()

        heights = towel_heights(env)
        finite = bool(np.isfinite(heights).all())
        lowest = float(heights[:, 2].min())
        count = len(heights)
        print(
            f"towel vertices on the table while dragged: {state['on_table_max']}/{count} "
            f"(at least {MIN_ON_TABLE})"
        )
        print(
            f"lowest towel vertex at the end: {lowest:.3f} m above the table "
            f"(at least {MIN_CLEARANCE} m)" + ("" if finite else "; the cloth went non-finite")
        )
    finally:
        viewer.close()
        env.close()
    ok = completed and finite and state["on_table_max"] >= MIN_ON_TABLE and lowest >= MIN_CLEARANCE
    return 0 if gui else verdict(ok, "the towel was dragged on the table and lifted clear")


if __name__ == "__main__":
    raise SystemExit(main())
