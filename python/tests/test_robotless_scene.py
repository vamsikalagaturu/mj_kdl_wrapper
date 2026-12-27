"""Robot-less scenes: a scene with no robots builds with SceneSpec's timestep and gravity, and a
mesh-backed SceneObject compiles."""

import pytest

import mj_kdl_wrapper as mjk

CABINET = mjk.ASSETS_DIR / "cabinet/cabinet.xml"


def test_bundled_asset_path_resolves():
    assert CABINET.exists()
    assert (CABINET.parent / "cabinet_drawer.stl").exists()


def _cube() -> mjk.SceneObject:
    obj = mjk.SceneObject()
    obj.name = "cube"
    obj.shape = mjk.Shape.BOX
    obj.size = [0.03, 0.03, 0.03]
    obj.pos = [0.0, 0.0, 0.5]
    obj.rgba = [1.0, 0.0, 0.0, 1.0]
    obj.mass = 0.2
    obj.friction = [1.0, 0.005, 0.0001]
    return obj


def _spec(objects) -> mjk.SceneSpec:
    spec = mjk.SceneSpec()
    spec.timestep = 0.001
    spec.gravity = (0.0, 0.0, -9.81)
    spec.use_stage = True
    spec.objects = objects
    return spec


def test_fixed_primitive_needs_no_mass():
    obj = _cube()
    obj.fixed = True
    obj.mass = None
    with mjk.Env.build(_spec([obj])) as env:
        assert env.step()


@pytest.mark.parametrize("field", ["size", "mass", "friction"])
def test_primitive_without_a_required_field_is_refused(field):
    obj = _cube()
    setattr(obj, field, None)
    with pytest.raises(RuntimeError, match=f"SceneObject.{field}"):
        mjk.Env.build(_spec([obj]))


def _drawn(name: str, shape: mjk.Shape) -> mjk.SceneObject:
    """Fixed, massless, with no colour or friction: a shape drawn on a body."""
    obj = mjk.SceneObject()
    obj.name = name
    obj.shape = shape
    obj.fixed = True
    obj.mass = 0.0
    obj.size = [0.05, 0.05, 0.08]
    return obj


def test_ellipsoid_and_mesh_build_on_mujoco_defaults():
    ball = _drawn("ball", mjk.Shape.ELLIPSOID)
    drawer = _drawn("drawer", mjk.Shape.MESH)
    drawer.mesh_path = str(CABINET.parent / "cabinet_drawer.stl")
    drawer.size = [1.0, 1.0, 1.0]
    with mjk.Env.build(_spec([ball, drawer])) as env:
        assert env.step()
        assert env.model.geom("ball_geom").type == 4  # mjGEOM_ELLIPSOID
        assert env.model.geom("drawer_geom").type == 7  # mjGEOM_MESH


def test_contact_bitmasks_and_group_reach_the_geom():
    # Drawn only, colliding only in a group the viewer hides, and left at MuJoCo's defaults.
    drawn = _drawn("drawn", mjk.Shape.BOX)
    drawn.contype, drawn.conaffinity, drawn.group = 0, 0, 2
    touched = _drawn("touched", mjk.Shape.SPHERE)
    touched.group = 3
    plain = _drawn("plain", mjk.Shape.CYLINDER)
    assert (plain.contype, plain.conaffinity, plain.group) == (1, 1, 0)
    with mjk.Env.build(_spec([drawn, touched, plain])) as env:
        geoms = {name: env.model.geom(f"{name}_geom") for name in ("drawn", "touched", "plain")}
        assert {
            name: (int(g.contype[0]), int(g.conaffinity[0]), int(g.group[0]))
            for name, g in geoms.items()
        } == {"drawn": (0, 0, 2), "touched": (1, 1, 3), "plain": (1, 1, 0)}


@pytest.mark.parametrize("mesh_path", ["", "no_such_mesh.stl"])
def test_mesh_without_a_file_is_refused(mesh_path):
    drawer = _drawn("drawer", mjk.Shape.MESH)
    drawer.mesh_path = mesh_path
    with pytest.raises(RuntimeError, match="drawer"):
        mjk.Env.build(_spec([drawer]))


@pytest.mark.parametrize("field", ["pos", "fovy"])
def test_camera_without_a_required_field_is_refused(field):
    cam = mjk.CameraSpec()
    cam.name = "top"
    cam.pos = [0.0, 0.0, 2.0]
    cam.fovy = 45.0
    setattr(cam, field, None)
    spec = _spec([_cube()])
    spec.cameras = [cam]
    with pytest.raises(RuntimeError, match=f"CameraSpec.{field}"):
        mjk.Env.build(spec)


def test_robotless_scene_applies_timestep():
    spec = mjk.SceneSpec()
    spec.timestep = 0.004
    spec.gravity = (0.0, 0.0, -9.81)
    spec.use_stage = True
    spec.objects = [_cube()]
    env = mjk.Env.build(spec)  # no robots
    try:
        assert env.model.opt.timestep == 0.004
        assert env.step()
    finally:
        env.close()


def test_mesh_scene_object_builds_and_moves():
    obj = mjk.SceneObject()
    obj.name = "cabinet"
    obj.mjcf_path = str(CABINET)
    obj.pos = [0.0, 0.0, 0.0]
    obj.fixed = True
    spec = mjk.SceneSpec()
    spec.timestep = 0.001
    spec.gravity = (0.0, 0.0, -9.81)
    spec.use_stage = True
    spec.objects = [obj]
    env = mjk.Env.build(spec)
    try:
        # The force pulls the drawer through the cabinet rails, then out onto the floor.
        closed = env.site_frame("grasp1").p
        env.data.body("drawer1").xfrc_applied[:3] = [40.0, 0.0, 0.0]
        for _ in range(120):
            env.step()
        guided = env.site_frame("grasp1").p
        assert guided.x() > closed.x() + 0.05
        assert abs(guided.y()) < 0.03
        for _ in range(400):
            env.step()
        env.data.body("drawer1").xfrc_applied[:] = 0.0
        for _ in range(400):
            env.step()
        opened = env.site_frame("grasp1").p
        assert opened.x() > closed.x() + 0.3
        assert opened.z() < closed.z() - 0.01
    finally:
        env.close()


def test_mesh_scene_object_applies_quat():
    from PyKDL import Vector

    obj = mjk.SceneObject()
    obj.name = "cabinet"
    obj.mjcf_path = str(CABINET)
    # extrinsic XYZ euler (30, 40, 50) deg
    obj.quat = [0.08080468869083995, 0.40219849353410964, 0.30337177447125957, 0.860042173697679]
    obj.fixed = True
    spec = mjk.SceneSpec()
    spec.timestep = 0.001
    spec.gravity = (0.0, 0.0, -9.81)
    spec.use_stage = False
    spec.objects = [obj]
    env = mjk.Env.build(spec)
    try:
        y = env.body_frame("cabinet").M * Vector(0.0, 1.0, 0.0)
        assert abs(y.x() + 0.456825992585671) < 1e-9
        assert abs(y.y() - 0.802872337479472) < 1e-9
        assert abs(y.z() - 0.383022221559489) < 1e-9
    finally:
        env.close()
