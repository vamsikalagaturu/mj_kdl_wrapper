#!/usr/bin/env python3
"""KDL gravity compensation on the Gen3; Python counterpart of src/examples/ex_gravity_comp.cpp."""

from __future__ import annotations

import argparse

import PyKDL as kdl

import mj_kdl_wrapper as mjk

HOME_POSE = [0.0, 0.2618, 3.1416, -2.2689, 0.0, 0.9599, 1.5708]
STEPS = 15000  # 15 s
MAX_DRIFT = 0.0001  # [m]


def joints(values) -> kdl.JntArray:
    q = kdl.JntArray(len(values))
    for i, value in enumerate(values):
        q[i] = value
    return q


def gravity(dyn: kdl.ChainDynParam, q_values) -> list[float]:
    g = kdl.JntArray(len(q_values))
    dyn.JntToGravity(joints(q_values), g)
    return [g[i] for i in range(g.rows())]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gui", action="store_true")
    args = parser.parse_args()

    spec = mjk.SceneSpec()
    spec.timestep = 0.001
    spec.gravity = (0.0, 0.0, -9.81)
    spec.use_stage = True
    robot_spec = mjk.RobotSpec()
    robot_spec.path = str(mjk.ASSETS_DIR / "kinova_gen3/gen3.xml")
    spec.robots = [robot_spec]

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
            robot.set_joint_pos(HOME_POSE)
            robot.jnt_trq_cmd = gravity(dyn, HOME_POSE)

        env.on_reset = on_reset
        env.reset()
        if args.gui:
            viewer.open(env, "ex_gravity_comp.py")

        start = kdl.Frame()
        fk.JntToCart(joints(HOME_POSE), start)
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
        fk.JntToCart(joints(robot.jnt_pos_msr), end)
        drift = (end.p - start.p).Norm()
        print(f"EE drift after {STEPS} steps: {drift * 1000:.4f} mm (limit {MAX_DRIFT * 1000} mm)")
    finally:
        viewer.close()
        env.close()
    if args.gui:
        return 0
    ok = drift <= MAX_DRIFT
    print(f"{'PASS' if ok else 'FAIL'}: the arm holds its pose")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
