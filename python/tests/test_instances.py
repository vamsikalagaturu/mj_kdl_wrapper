import pytest

import mj_kdl_wrapper as mjk

Kind = mjk.ElementKind


def _instance(instance_id: str, path: str, x: float = 0.0, parent=None) -> mjk.ModelInstance:
    instance = mjk.ModelInstance()
    instance.id = instance_id
    instance.mjcf_path = str(mjk.ASSETS_DIR / path)
    instance.pos = [x, 0.0, 0.0]
    instance.parent = parent
    return instance


@pytest.fixture
def env():
    spec = mjk.SceneSpec()
    spec.timestep = 0.001
    spec.gravity = (0.0, 0.0, -9.81)
    spec.use_stage = True
    spec.instances = [
        _instance("arm1", "kinova_gen3/gen3.xml", -0.5),
        _instance("arm2", "kinova_gen3/gen3.xml", 0.5),
        _instance(
            "gripper1",
            "robotiq_2f85/2f85.xml",
            parent=mjk.ElementRef("arm1", "bracelet_link", Kind.Body),
        ),
    ]
    env = mjk.Env.build(spec)
    yield env
    del env


def test_one_file_twice_gives_each_instance_its_own_names(env):
    first = env.resolve(mjk.ElementRef("arm1", "joint_1", Kind.Joint))
    second = env.resolve(mjk.ElementRef("arm2", "joint_1", Kind.Joint))
    assert first != second


def test_a_robot_by_reference_spans_instances(env):
    tool = mjk.ToolFrameRef()
    tool.tool_body = mjk.ElementRef("gripper1", "base", Kind.Body)
    tool.tcp_site = mjk.ElementRef("gripper1", "pinch", Kind.Site)
    robot = env.create_robot_by_ref(
        mjk.ElementRef("arm1", "base_link", Kind.Body),
        mjk.ElementRef("arm1", "bracelet_link", Kind.Body),
        tool,
    )
    assert robot.n_joints == 7
    assert robot.joint_names[0] == env.resolve(mjk.ElementRef("arm1", "joint_1", Kind.Joint))


@pytest.mark.parametrize(
    ("ref", "named"),
    [
        (mjk.ElementRef("arm3", "joint_1", Kind.Joint), "arm3"),
        (mjk.ElementRef("arm1", "no_such_body", Kind.Body), "no_such_body"),
        (mjk.ElementRef("arm1", "joint_1", Kind.Body), "joint_1"),
    ],
)
def test_a_reference_that_does_not_resolve_names_itself(env, ref, named):
    with pytest.raises(Exception, match=named):
        env.resolve(ref)
