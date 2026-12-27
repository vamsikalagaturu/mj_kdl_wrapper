#!/usr/bin/env python3
"""KDL gravity compensation on the Gen3; Python counterpart of src/examples/ex_gravity_comp.cpp."""

from __future__ import annotations

import PyKDL as kdl

import mj_kdl_wrapper as mjk
from mj_kdl_wrapper.examples.common import (
    HOME,
    gen3,
    gravity,
    gui_requested,
    jnt,
    scene,
    verdict,
)

STEPS = 15000  # 15 s
MAX_DRIFT = 0.0001  # [m]


def main() -> int:
    gui = gui_requested()
    spec = scene([gen3()])
    env = mjk.Env.build(spec)
    viewer = mjk.Viewer()
    viewer.paused = True
    try:
        robot = env.create_robot("base_link", "bracelet_link")
        robot.set_control_mode(mjk.CtrlMode.TORQUE)
        chain = robot.kdl_chain()
        fk = kdl.ChainFkSolverPos_recursive(chain)
        dyn = kdl.ChainDynParam(chain, kdl.Vector(*spec.gravity))

        def on_reset(ctx):
            robot.set_joint_pos(HOME)
            robot.jnt_trq_cmd = gravity(dyn, HOME)

        env.on_reset = on_reset
        env.reset()
        if gui:
            viewer.open(env, "ex_gravity_comp.py")

        start = kdl.Frame()
        fk.JntToCart(jnt(HOME), start)
        steps = 0
        while steps < STEPS:
            state = env.poll()
            if state == mjk.RunState.Stopped:
                break
            if state == mjk.RunState.Run:
                env.update()
                robot.jnt_trq_cmd = gravity(dyn, robot.jnt_pos_msr)
                env.step()
                steps += 1
            viewer.pace()
        env.update()

        end = kdl.Frame()
        fk.JntToCart(jnt(robot.jnt_pos_msr), end)
        drift = (end.p - start.p).Norm()
        print(f"EE drift after {STEPS} steps: {drift * 1000:.4f} mm (limit {MAX_DRIFT * 1000} mm)")
    finally:
        viewer.close()
        env.close()
    return 0 if gui else verdict(drift <= MAX_DRIFT, "the arm holds its pose")


if __name__ == "__main__":
    raise SystemExit(main())
