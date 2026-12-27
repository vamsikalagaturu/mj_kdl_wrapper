#!/usr/bin/env python3
"""Joint POSITION then VELOCITY control on the Gen3; Python counterpart of ex_joint_ctrl.cpp."""

from __future__ import annotations

import math

import mj_kdl_wrapper as mjk
from mj_kdl_wrapper.examples.common import HOME, gen3, gui_requested, scene, verdict

TARGET_POSE = [0.3, 0.5, 2.9, -2.0, 0.3, 1.2, 1.3]
MOTION_DURATION = 2.0  # [s]
HOLD_TIME = 1.0  # [s]
MAX_ERR = 0.01  # [rad]
VEL_GAIN = 500.0  # velocity actuator kv [Nm s/rad]
KV = 2.0  # [rad/s per rad]
MAX_VEL = 0.6  # [rad/s]
TOL = 0.01  # [rad]
TIMEOUT = 5.0  # [s]


def main() -> int:
    gui = gui_requested()
    robot_spec = gen3()
    velocity = mjk.CtrlModeSpec()
    velocity.mode = mjk.CtrlMode.VELOCITY
    velocity.kv = VEL_GAIN
    robot_spec.modes = [velocity]

    env = mjk.Env.build(scene([robot_spec]))
    viewer = mjk.Viewer()
    viewer.paused = True
    try:
        robot = env.create_robot("base_link", "bracelet_link")
        state = {"restart": False}

        def on_reset(ctx):
            robot.set_joint_pos(HOME)
            robot.jnt_pos_cmd = HOME
            state["restart"] = True

        env.on_reset = on_reset
        env.reset()
        if gui:
            viewer.open(env, "ex_joint_ctrl.py")

        motion, t_start = "position", 0.0
        pos_err = vel_err = math.inf
        vel_time = 0.0
        while True:
            if state["restart"]:
                state["restart"] = False
                robot.set_control_mode(mjk.CtrlMode.POSITION)
                motion, t_start = "position", env.data.time
                pos_err = vel_err = math.inf
            env.update()
            t = env.data.time - t_start
            if motion == "position":
                alpha = min(1.0, max(0.0, t / MOTION_DURATION))
                robot.jnt_pos_cmd = [h + alpha * (g - h) for h, g in zip(HOME, TARGET_POSE)]
                max_err = max(abs(g - q) for g, q in zip(TARGET_POSE, robot.jnt_pos_msr))
                if t >= MOTION_DURATION + HOLD_TIME:
                    pos_err = max_err
                    robot.set_control_mode(mjk.CtrlMode.VELOCITY)
                    motion, t_start = "velocity", env.data.time
                    continue
            else:
                errors = [h - q for h, q in zip(HOME, robot.jnt_pos_msr)]
                max_err = max(abs(e) for e in errors)
                robot.jnt_vel_cmd = [max(-MAX_VEL, min(MAX_VEL, KV * e)) for e in errors]
                if max_err < TOL or t >= TIMEOUT:
                    vel_err, vel_time = max_err, t
                    break
            if not env.step():
                break
            viewer.pace()
        pos_ok, vel_ok = pos_err <= MAX_ERR, vel_err < TOL
        status = "converged" if vel_ok else "not converged"
        print(f"POSITION: max joint error at the target {pos_err:.4f} rad (limit {MAX_ERR} rad)")
        print(
            f"VELOCITY: max joint error at home {vel_err:.4f} rad "
            f"({status} at t = {vel_time:.2f} s, timeout {TIMEOUT} s)"
        )
    finally:
        viewer.close()
        env.close()
    return 0 if gui else verdict(pos_ok and vel_ok, "both motions reached their goal")


if __name__ == "__main__":
    raise SystemExit(main())
