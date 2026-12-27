#!/usr/bin/env python3
"""Two arms facing each other across a table each pick and place a cube with RNEA computed
torque; Python counterpart of ex_rnea_pick_place.cpp. Headless it exits 1 unless both cubes
are placed, both elbows stay up, the free objects stay put, the arms never touch and RNEA
never fails."""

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
    pick_place_phases,
    rnea_torque,
    scene,
    table,
    until_not_reset,
    verdict,
)

MAX_PLACE_ERR = 0.005  # [m] in the table plane
MIN_ELBOW_HEIGHT = 0.45  # [m] forearm_link origin above the table
MAX_DISTURB = 0.001  # [m] free-object displacement

# Base x, y [m] and yaw [rad] on the tabletop: facing each other, each arm in its own half.
BASES = [(-0.70, -0.12, 0.0), (0.70, 0.12, math.pi)]
PREFIXES = ["r1_", "r2_"]
FREE_OBJECTS = [
    ("red_box", mjk.Shape.BOX, 0.0, 0.42, 0.03, (1.0, 0.2, 0.2)),
    ("green_box", mjk.Shape.BOX, 0.0, -0.42, 0.03, (0.2, 1.0, 0.2)),
    ("yellow_box", mjk.Shape.BOX, -0.45, 0.42, 0.04, (1.0, 0.85, 0.1)),
    ("orange_sphere", mjk.Shape.SPHERE, 0.45, -0.42, 0.035, (1.0, 0.55, 0.0)),
    ("purple_sphere", mjk.Shape.SPHERE, 0.0, 0.0, 0.025, (0.7, 0.0, 0.9)),
]
# Both look at the table centre: overview from -y above, side from +y.
CAMERAS = [
    ("overview", [0.0, -1.3, 1.9], [0.410747, 0.0, 0.0, 0.911749], 55.0),
    ("side", [0.0, 1.5, 1.15], [0.0, 0.633989, 0.773342, 0.0], 50.0),
]


def world_T_base(arm: int) -> kdl.Frame:
    x, y, yaw = BASES[arm]
    return kdl.Frame(kdl.Rotation.RotZ(yaw), kdl.Vector(x, y, SURFACE_Z))


def cube_spot(arm: int, xy) -> list[float]:
    """A cube's centre resting on the table at xy in the arm's base frame, in the world frame."""
    return list(world_T_base(arm) * kdl.Vector(xy[0], xy[1], CUBE_HS))


def free_object(name, shape, x, y, half, rgb) -> mjk.SceneObject:
    obj = mjk.SceneObject()
    obj.name = name
    obj.shape = shape
    box = shape == mjk.Shape.BOX
    obj.size = [half, half if box else 0.0, half if box else 0.0]
    obj.pos = [x, y, SURFACE_Z + half]
    obj.rgba = [*rgb, 1.0]
    obj.mass = 0.1
    obj.friction = [1.0, 0.005, 0.0001]  # MuJoCo's geom default
    return obj


def camera(name, pos, quat, fovy) -> mjk.CameraSpec:
    cam = mjk.CameraSpec()
    cam.name = name
    cam.pos = pos
    cam.quat = quat
    cam.fovy = fovy
    return cam


def build_env() -> tuple[mjk.Env, list[mjk.Robot]]:
    robot_specs = []
    for (x, y, yaw), prefix in zip(BASES, PREFIXES):
        robot_spec = gen3(attachments=[gripper()])
        robot_spec.prefix = prefix
        robot_spec.pos = [x, y, SURFACE_Z]
        robot_spec.quat = [0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)]
        robot_specs.append(robot_spec)

    cubes = [cube(p + "cube", cube_spot(a, PICK)) for a, p in enumerate(PREFIXES)]
    spec = scene(robot_specs, [table(), *cubes, *(free_object(*o) for o in FREE_OBJECTS)])
    spec.cameras = [camera(*c) for c in CAMERAS]
    env = mjk.Env.build(spec)
    tool = gripper_tool()
    robots = [env.create_robot("base_link", "bracelet_link", p, tool=tool) for p in PREFIXES]
    for i, robot in enumerate(robots):
        robot.name = f"arm{i + 1}"
    return env, robots


def measure(env, state: dict) -> None:
    """What a viewer sees: the elbows, the free objects and any arm-to-arm contact."""
    m = state["metrics"]
    for a, prefix in enumerate(PREFIXES):
        z = env.body_frame(prefix + "forearm_link").p.z()
        m["elbow_min"][a] = min(m["elbow_min"][a], z)
    for name, rest in state["rest"].items():
        m["disturb"] = max(m["disturb"], (env.body_frame(name).p - rest).Norm())
    model, data, roots = env.model, env.data, state["roots"]
    for c in range(data.ncon):
        r0, r1 = (model.body_rootid[model.geom_bodyid[g]] for g in data.contact[c].geom)
        if {r0, r1} == roots:
            m["arm_contacts"] += 1


def run_phase(env, robots, fingers, solvers, phase: Phase, state: dict) -> bool:
    """One update() per step for both arms: it reads the state and applies the previous
    cycle's command."""
    print(f"State: {phase.name}")
    starts = [r.jnt_pos_msr[:] for r in robots]
    t0 = env.data.time
    while True:
        env.update()
        elapsed = env.data.time - t0
        alpha = min(1.0, max(0.0, elapsed / phase.duration)) if phase.duration > 0.0 else 1.0
        err = 0.0
        for robot, finger, (rnea, n_seg), start in zip(robots, fingers, solvers, starts):
            q_des = [s + alpha * (t - s) for s, t in zip(start, phase.target)]
            robot.jnt_trq_cmd = rnea_torque(robot, rnea, n_seg, q_des)
            finger.ctrl[0] = phase.gripper
            err = max(err, *(abs(t - m) for t, m in zip(phase.target, robot.jnt_pos_msr)))
        done_pose = phase.settle_tol < 0.0 or err <= phase.settle_tol
        if (elapsed >= phase.duration and done_pose) or elapsed >= phase.timeout:
            return True
        if not env.step():
            return False
        state["viewer"].pace()
        if state["reset"]:
            state["reset"] = False
            raise ResetRequested()
        measure(env, state)


def new_metrics() -> dict:
    return {"elbow_min": [math.inf, math.inf], "disturb": 0.0, "arm_contacts": 0}


def main() -> int:
    gui = gui_requested()
    env, robots = build_env()
    viewer = mjk.Viewer()
    viewer.paused = True
    try:
        print(f"cameras: {' '.join(env.model.camera(i).name for i in range(env.model.ncam))}")
        fingers = [env.data.actuator(p + "g_fingers_actuator") for p in PREFIXES]
        gravity_vec = kdl.Vector(*env.spec.gravity)
        solvers, dyns = [], []
        for robot in robots:
            robot.set_control_mode(mjk.CtrlMode.TORQUE)
            chain = robot.kdl_chain()
            solvers.append((kdl.ChainIdSolver_RNE(chain, gravity_vec), chain.getNrOfSegments()))
            dyns.append(kdl.ChainDynParam(chain, gravity_vec))
        # Same waypoints for both arms: each target is in its own base frame.
        phases = pick_place_phases(robots[0])
        state = {
            "reset": False,
            "metrics": new_metrics(),
            "rest": {name: kdl.Vector(x, y, SURFACE_Z + h) for name, _, x, y, h, _ in FREE_OBJECTS},
            "roots": {env.model.body_rootid[env.model.body(p + "base_link").id] for p in PREFIXES},
        }

        def on_reset(ctx):
            for a, (robot, finger, dyn) in enumerate(zip(robots, fingers, dyns)):
                robot.set_joint_pos(HOME)
                env.set_body_pose(PREFIXES[a] + "cube", cube_spot(a, PICK))
                finger.ctrl[0] = 0.0
                robot.jnt_trq_cmd = gravity(dyn, HOME)
            state["metrics"] = new_metrics()
            state["reset"] = True

        env.on_reset = on_reset
        env.reset()
        state["reset"] = False
        if gui:
            viewer.open(env, "ex_rnea_pick_place.py")
        state["viewer"] = viewer

        completed = until_not_reset(
            lambda: all(run_phase(env, robots, fingers, solvers, p, state) for p in phases)
        )
        env.update()

        m = state["metrics"]
        ok = completed
        for a, prefix in enumerate(PREFIXES):
            p = env.body_frame(prefix + "cube").p
            spot = cube_spot(a, PLACE)
            place_err = math.hypot(p.x() - spot[0], p.y() - spot[1])
            on_table = abs(p.z() - spot[2]) < 0.002
            elbow_h = m["elbow_min"][a] - SURFACE_Z
            print(
                f"arm {a + 1}: cube at [{p.x():.4f}, {p.y():.4f}, {p.z():.4f}] "
                f"place error {place_err * 1000:.4f} mm (limit {MAX_PLACE_ERR * 1000} mm)"
                + ("" if on_table else ", not on the table")
                + f"; lowest elbow above the table {elbow_h * 1000:.4f} mm "
                f"(limit {MIN_ELBOW_HEIGHT * 1000} mm)"
            )
            ok = ok and on_table and place_err <= MAX_PLACE_ERR and elbow_h >= MIN_ELBOW_HEIGHT
        print(
            f"largest free-object displacement: {m['disturb'] * 1000:.4f} mm "
            f"(limit {MAX_DISTURB * 1000} mm)"
        )
        print(f"arm-to-arm contacts: {m['arm_contacts']} (limit 0)")
        ok = ok and m["disturb"] <= MAX_DISTURB and m["arm_contacts"] == 0
    finally:
        viewer.close()
        env.close()
    return 0 if gui else verdict(ok, "both arms placed their cubes and left the rest alone")


if __name__ == "__main__":
    raise SystemExit(main())
