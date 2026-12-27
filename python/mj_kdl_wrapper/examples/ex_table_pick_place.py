#!/usr/bin/env python3
"""Table pick-place with joint impedance, pushed while carrying the cube; Python counterpart
of ex_table_pick_place.cpp. Headless it exits 1 unless the cube is placed, the push deflection
matches J K^-1 J^T F, the arm springs back, the cube stays in hand and the elbow stays up."""

from __future__ import annotations

import math

import PyKDL as kdl

import mj_kdl_wrapper as mjk
from mj_kdl_wrapper.examples.common import (
    CUBE_HS,
    HOME,
    PICK,
    PLACE,
    SURFACE_Z,
    Phase,
    ResetRequested,
    cube,
    gen3,
    gravity,
    gripper,
    gripper_tool,
    gui_requested,
    jnt,
    pick_place_phases,
    scene,
    table,
    until_not_reset,
    verdict,
)

# Joint impedance [Nm/rad], [Nm s/rad].
KP = [100.0, 200.0, 100.0, 200.0, 100.0, 200.0, 100.0]
KD = [10.0, 20.0, 10.0, 20.0, 10.0, 20.0, 10.0]
CUBE_START = [PICK[0], PICK[1], SURFACE_Z + CUBE_HS]
MAX_PLACE_ERR = 0.005  # [m] in the table plane

PUSH_BODY = "bracelet_link"
PUSH_PHASE = "PLACE_ABOVE"
PUSH_FORCE = 20.0  # [N] along world +x, across the carry along +y
PUSH_DIR = kdl.Vector(1.0, 0.0, 0.0)
PUSH_ON, PUSH_OFF, PUSH_RAMP = 0.8, 2.0, 0.2  # [s] into the phase; rise and fall
SETTLE = 0.5  # [s] after the push, when the residual is taken

MIN_DEFLECTION = 0.010  # [m]
DEFLECTION_RATIO = (0.85, 1.15)  # measured / predicted
MAX_RESIDUAL = 0.004  # [m]
MAX_CUBE_SLIP = 0.010  # [m] cube centre from the TCP while pushed
MIN_ELBOW_HEIGHT = 0.45  # [m] forearm_link origin above the table


def build_env() -> tuple[mjk.Env, mjk.Robot]:
    spec = scene([gen3(SURFACE_Z, [gripper()])], [table(), cube("cube", CUBE_START)])
    env = mjk.Env.build(spec)
    return env, env.create_robot("base_link", "bracelet_link", tool=gripper_tool())


def new_metrics() -> dict:
    return {
        "lag0": kdl.Vector(),  # TCP minus its reference just before the push
        "peak": 0.0,  # [m] along the push
        "predicted": 0.0,  # [m] J K^-1 J^T F at the peak
        "residual": -1.0,  # [m] along the push, SETTLE after it; < 0 until taken
        "cube_slip": 0.0,
        "elbow_min": math.inf,  # [m] world z
    }


def push_scale(t_rel: float) -> float:
    rise = (t_rel - PUSH_ON) / PUSH_RAMP
    fall = (PUSH_OFF - t_rel) / PUSH_RAMP
    return min(1.0, max(0.0, min(rise, fall)))


def measure_push(env, robot, state: dict, q_ref, cube_pos, t_rel: float, force) -> None:
    """Deflection against the reference of the same cycle, and what the stiffness predicts."""
    m, fk, jac_solver = state["metrics"], state["fk"], state["jac"]
    base = kdl.Vector(0.0, 0.0, SURFACE_Z)
    tcp, ref = kdl.Frame(), kdl.Frame()
    fk.JntToCart(jnt(robot.jnt_pos_msr), tcp)
    fk.JntToCart(jnt(q_ref), ref)
    m["cube_slip"] = max(m["cube_slip"], (cube_pos - base - tcp.p).Norm())
    lag = tcp.p - ref.p
    if t_rel < PUSH_ON:
        m["lag0"] = lag
    deflection = kdl.dot(lag - m["lag0"], PUSH_DIR)
    if t_rel >= PUSH_OFF + SETTLE and m["residual"] < 0.0:
        m["residual"] = abs(deflection)
    # Only at full force: on the ramps the arm lags the changing force.
    full = PUSH_ON + PUSH_RAMP <= t_rel <= PUSH_OFF - PUSH_RAMP
    if not full or deflection <= m["peak"]:
        return

    # dq = K^-1 J_push^T F at the pushed body's centre of mass, seen at the TCP through J.
    n = robot.n_joints
    jac = kdl.Jacobian(n)
    jac_solver.JntToJac(jnt(q_ref), jac)
    jac_push = kdl.Jacobian(jac)
    jac_push.changeRefPoint(kdl.Vector(*env.data.body(PUSH_BODY).xipos) - base - ref.p)
    dx = kdl.Vector()
    for i in range(n):
        dx += jac.getColumn(i).vel * (kdl.dot(jac_push.getColumn(i).vel, force) / KP[i])
    m["peak"] = deflection
    m["predicted"] = kdl.dot(dx, PUSH_DIR)


def run_phase(env, robot, fingers, dyn, phase: Phase, state: dict) -> bool:
    """One update() per step: it reads the state and applies the previous cycle's command."""
    print(f"State: {phase.name}")
    start = robot.jnt_pos_msr[:]
    t0 = env.data.time
    push = env.data.body(PUSH_BODY)
    pushing = phase.name == PUSH_PHASE
    while True:
        env.update()
        elapsed = env.data.time - t0
        alpha = min(1.0, max(0.0, elapsed / phase.duration)) if phase.duration > 0.0 else 1.0
        q, qd = robot.jnt_pos_msr, robot.jnt_vel_msr
        q_ref = [start[i] + alpha * (phase.target[i] - start[i]) for i in range(len(q))]
        g = gravity(dyn, q)
        robot.jnt_trq_cmd = [
            g[i] + KP[i] * (q_ref[i] - q[i]) - KD[i] * qd[i] for i in range(len(q))
        ]
        fingers.ctrl[0] = phase.gripper
        cube_pos = env.body_frame("cube").p if pushing else None
        err = max(abs(t - m) for t, m in zip(phase.target, q))
        done_pose = phase.settle_tol < 0.0 or err <= phase.settle_tol
        if (elapsed >= phase.duration and done_pose) or elapsed >= phase.timeout:
            return True
        if not env.step():
            return False
        state["viewer"].pace()
        if state["reset"]:
            state["reset"] = False
            raise ResetRequested()
        metrics = state["metrics"]
        metrics["elbow_min"] = min(metrics["elbow_min"], env.body_frame("forearm_link").p.z())
        force = PUSH_DIR * (PUSH_FORCE * push_scale(elapsed) if pushing else 0.0)
        push.xfrc_applied[:] = [force.x(), force.y(), force.z(), 0.0, 0.0, 0.0]
        if pushing:
            measure_push(env, robot, state, q_ref, cube_pos, elapsed, force)


def main() -> int:
    gui = gui_requested()
    env, robot = build_env()
    viewer = mjk.Viewer()
    viewer.paused = True
    try:
        robot.set_control_mode(mjk.CtrlMode.TORQUE)
        fingers = env.data.actuator("g_fingers_actuator")
        chain = robot.kdl_chain()
        dyn = kdl.ChainDynParam(chain, kdl.Vector(*env.spec.gravity))
        phases = pick_place_phases(robot)
        state = {
            "reset": False,
            "metrics": new_metrics(),
            "fk": kdl.ChainFkSolverPos_recursive(chain),
            "jac": kdl.ChainJntToJacSolver(chain),
        }

        def on_reset(ctx):
            robot.set_joint_pos(HOME)
            env.set_body_pose("cube", CUBE_START)
            fingers.ctrl[0] = 0.0
            robot.jnt_trq_cmd = gravity(dyn, HOME)
            state["metrics"] = new_metrics()
            state["reset"] = True

        env.on_reset = on_reset
        env.reset()
        state["reset"] = False
        if gui:
            viewer.open(env, "ex_table_pick_place.py")
        state["viewer"] = viewer

        completed = until_not_reset(
            lambda: all(run_phase(env, robot, fingers, dyn, p, state) for p in phases)
        )
        env.update()

        p = env.body_frame("cube").p
        place_err = math.hypot(p.x() - PLACE[0], p.y() - PLACE[1])
        on_table = abs(p.z() - (SURFACE_Z + CUBE_HS)) < 0.002
        m = state["metrics"]
        ratio = m["peak"] / m["predicted"] if m["predicted"] > 0.0 else 0.0
        elbow_h = m["elbow_min"] - SURFACE_Z
        print(
            f"cube final position: [{p.x():.4f}, {p.y():.4f}, {p.z():.4f}] "
            f"place error {place_err * 1000:.4f} mm (limit {MAX_PLACE_ERR * 1000} mm)"
            + ("" if on_table else ", not on the table")
        )
        print(
            f"push deflection: {m['peak'] * 1000:.4f} mm (at least {MIN_DEFLECTION * 1000} mm), "
            f"stiffness predicts {m['predicted'] * 1000:.4f} mm, ratio {ratio:.4f} "
            f"(limits {DEFLECTION_RATIO[0]}..{DEFLECTION_RATIO[1]})"
        )
        print(
            f"deflection {SETTLE} s after the push: {m['residual'] * 1000:.4f} mm "
            f"(limit {MAX_RESIDUAL * 1000} mm)"
        )
        print(
            f"cube from the TCP while pushed: {m['cube_slip'] * 1000:.4f} mm "
            f"(limit {MAX_CUBE_SLIP * 1000} mm)"
        )
        print(
            f"lowest elbow above the table: {elbow_h * 1000:.4f} mm "
            f"(limit {MIN_ELBOW_HEIGHT * 1000} mm)"
        )
    finally:
        viewer.close()
        env.close()
    ok = (
        completed
        and on_table
        and place_err <= MAX_PLACE_ERR
        and m["peak"] >= MIN_DEFLECTION
        and DEFLECTION_RATIO[0] <= ratio <= DEFLECTION_RATIO[1]
        and 0.0 <= m["residual"] <= MAX_RESIDUAL
        and m["cube_slip"] <= MAX_CUBE_SLIP
        and elbow_h >= MIN_ELBOW_HEIGHT
    )
    return 0 if gui else verdict(ok, "the cube was placed through the push")


if __name__ == "__main__":
    raise SystemExit(main())
