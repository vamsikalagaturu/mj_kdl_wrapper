/* test_init.cpp
 * Env and Robot lifecycle on the Kinova GEN3: init, reset (hook, ports, options), cleanup, an
 * adopted model pair, a chain adopted from outside, two Envs side by side, what a failure says,
 * required spec fields, ellipsoid and mesh objects and the floor height. Tests that need the
 * bundled Gen3 self-skip without it. */

#include "mj_kdl_wrapper/mj_kdl_wrapper.hpp"
#include "common.hpp"
#include "example_paths.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <string>
#include <vector>

namespace ex = mj_kdl_examples;
namespace fs = std::filesystem;

namespace mj_kdl {
void state_edited(Env *env); // what the viewer calls; not in the header
}

static std::string gen3_path() { return ex::find_asset("kinova_gen3/gen3.xml"); }

static mj_kdl::SceneSpec arm_scene(const std::string &mjcf, const std::string &prefix = "")
{
    mj_kdl::SceneSpec sc;
    sc.timestep  = 0.001;
    sc.gravity   = { 0.0, 0.0, -9.81 };
    sc.use_stage = true;
    mj_kdl::RobotSpec r;
    r.path   = mjcf;
    r.prefix = prefix;
    sc.robots.push_back(r);
    return sc;
}

static mj_kdl::SceneObject small_cube()
{
    mj_kdl::SceneObject cube;
    cube.name  = "cube";
    cube.shape = mj_kdl::Shape::BOX;
    cube.mass  = 0.1;
    for (int k = 0; k < 3; ++k) cube.size[k] = 0.02;
    for (int k = 0; k < 4; ++k) cube.rgba[k] = 1.0f;
    for (int k = 0; k < 3; ++k) cube.friction[k] = 0.5;
    cube.pos[0] = 0.5;
    cube.pos[2] = 0.02;
    return cube;
}

class InitTest : public testing::Test
{
  protected:
    mj_kdl::SceneSpec sc_;
    mj_kdl::Env       env_;
    mj_kdl::Robot     s;

    void SetUp() override
    {
        const std::string mjcf = gen3_path();
        if (!fs::exists(mjcf)) GTEST_SKIP() << mjcf << " not found";
        sc_ = arm_scene(mjcf);
        ASSERT_TRUE(mj_kdl::init_env(&env_, &sc_));
        ASSERT_TRUE(mj_kdl::init_robot_from_mjcf(&s, &env_, "base_link", "bracelet_link"));
    }

    int joint(int i) const { return mj_name2id(env_.model, mjOBJ_JOINT, s.joint_names[i].c_str()); }
    double qpos(int i) const { return env_.data->qpos[env_.model->jnt_qposadr[joint(i)]]; }
    int    dof(int i) const { return env_.model->jnt_dofadr[joint(i)]; }
    int    servo(int i) const
    {
        for (int a = 0; a < env_.model->nu; ++a) {
            if (env_.model->actuator_trnid[2 * a] == joint(i) && env_.model->actuator_group[a] == 1)
                return a;
        }
        return -1;
    }
};

TEST(Version, LibraryMatchesTheHeaders)
{
    EXPECT_EQ(mj_kdl::version_number(), MJ_KDL_VERSION_HEADER);
}

TEST_F(InitTest, BasicDOF)
{
    EXPECT_EQ(s.n_joints, 7) << "expected 7 KDL joints, got " << s.n_joints;
    EXPECT_EQ(env_.robots.size(), 1u) << "init_robot_from_mjcf() registers the robot";
}

TEST_F(InitTest, SimulationAdvance)
{
    mj_kdl::set_joint_pos(&s, ex::home_q(7));
    const double t0 = env_.data->time;
    for (int k = 0; k < 100; ++k) mj_kdl::step(&env_);
    EXPECT_NEAR(env_.data->time - t0, 100 * sc_.timestep, 1e-9);
}

TEST_F(InitTest, ResetRestoresTheKeyframePose)
{
    ASSERT_GT(env_.model->nkey, 0) << "the bundled Gen3 has a home keyframe";
    KDL::JntArray q_displaced = ex::home_q(7);
    for (unsigned i = 0; i < 7; ++i) q_displaced(i) += 0.3;
    mj_kdl::set_joint_pos(&s, q_displaced);
    for (int k = 0; k < 50; ++k) mj_kdl::step(&env_);

    mj_kdl::reset(&env_);
    for (int i = 0; i < s.n_joints; ++i) {
        const int adr = env_.model->jnt_qposadr[joint(i)];
        EXPECT_DOUBLE_EQ(qpos(i), env_.model->key_qpos[adr]) << "joint " << i;
    }
    EXPECT_EQ(env_.data->time, 0.0);
}

TEST_F(InitTest, ResetOptionsPickTheKeyframeOrTheModelDefault)
{
    ASSERT_GE(env_.model->nkey, 2) << "the bundled Gen3 has home and retract keyframes";
    mj_kdl::ResetOptions options;
    options.keyframe       = 1;
    mj_kdl::ResetInfo info = mj_kdl::reset(&env_, &options);
    EXPECT_TRUE(info.used_keyframe);
    EXPECT_EQ(info.keyframe, 1);
    for (int i = 0; i < s.n_joints; ++i) {
        const int adr = env_.model->jnt_qposadr[joint(i)];
        EXPECT_DOUBLE_EQ(qpos(i), env_.model->key_qpos[env_.model->nq + adr]) << "joint " << i;
        EXPECT_DOUBLE_EQ(s.jnt_pos_msr[i], qpos(i));
    }

    options.use_keyframe = false;
    info                 = mj_kdl::reset(&env_, &options);
    EXPECT_FALSE(info.used_keyframe);
    EXPECT_EQ(info.keyframe, -1);
    for (int i = 0; i < s.n_joints; ++i) {
        const int adr = env_.model->jnt_qposadr[joint(i)];
        EXPECT_DOUBLE_EQ(qpos(i), env_.model->qpos0[adr]) << "joint " << i;
    }
}

TEST_F(InitTest, ResetSyncsCmdPorts)
{
    for (int i = 0; i < s.n_joints; ++i) {
        s.jnt_pos_cmd[i] = 99.0;
        s.jnt_trq_cmd[i] = 42.0;
    }

    mj_kdl::reset(&env_);

    for (int i = 0; i < s.n_joints; ++i) {
        EXPECT_DOUBLE_EQ(s.jnt_pos_cmd[i], qpos(i));
        EXPECT_DOUBLE_EQ(s.jnt_trq_cmd[i], 0.0);
    }
}

TEST_F(InitTest, ResetRestoresEveryPort)
{
    for (int i = 0; i < s.n_joints; ++i) {
        s.jnt_pos_msr[i]   = 7.0;
        s.jnt_vel_msr[i]   = 7.0;
        s.jnt_vel_cmd[i]   = 3.0;
        s.jnt_trq_cmd[i]   = 3.0;
        s.jnt_saturated[i] = 1;
    }

    mj_kdl::reset(&env_);

    for (int i = 0; i < s.n_joints; ++i) {
        EXPECT_DOUBLE_EQ(s.jnt_pos_msr[i], qpos(i));
        EXPECT_DOUBLE_EQ(s.jnt_vel_msr[i], env_.data->qvel[dof(i)]);
        EXPECT_DOUBLE_EQ(s.jnt_pos_cmd[i], qpos(i));
        EXPECT_EQ(s.jnt_vel_cmd[i], 0.0);
        EXPECT_EQ(s.jnt_trq_cmd[i], 0.0);
        EXPECT_EQ(s.jnt_saturated[i], 0);
    }
}

TEST_F(InitTest, ResetInvokesOnResetCallback)
{
    int call_count = 0;
    env_.on_reset  = [&](mj_kdl::ResetContext *) { ++call_count; };
    mj_kdl::reset(&env_);

    EXPECT_EQ(call_count, 1) << "on_reset was not called by reset()";
}

TEST_F(InitTest, ResetWithoutAHookStillReseedsTheRobot)
{
    ASSERT_FALSE(env_.on_reset);
    s.jnt_pos_cmd[0]             = 99.0;
    const mj_kdl::ResetInfo info = mj_kdl::reset(&env_);
    EXPECT_TRUE(info.used_keyframe);
    EXPECT_DOUBLE_EQ(s.jnt_pos_cmd[0], qpos(0));
}

TEST_F(InitTest, EnvResetInvokesHookAndSyncsRobot)
{
    int call_count = 0;
    env_.on_reset  = [&](mj_kdl::ResetContext *ctx) {
        ++call_count;
        EXPECT_EQ(ctx->env, &env_);
        EXPECT_EQ(ctx->model, env_.model);
        EXPECT_EQ(ctx->data, env_.data);
    };

    for (int i = 0; i < s.n_joints; ++i) {
        s.jnt_pos_cmd[i]                = 99.0;
        s.jnt_trq_cmd[i]                = 42.0;
        env_.data->qfrc_applied[dof(i)] = 12.0;
    }

    mj_kdl::ResetInfo info = mj_kdl::reset(&env_);

    EXPECT_EQ(call_count, 1);
    EXPECT_TRUE(info.used_keyframe);
    EXPECT_EQ(info.keyframe, 0);
    for (int i = 0; i < s.n_joints; ++i) {
        EXPECT_DOUBLE_EQ(s.jnt_pos_msr[i], qpos(i));
        EXPECT_DOUBLE_EQ(s.jnt_pos_cmd[i], qpos(i));
        EXPECT_DOUBLE_EQ(s.jnt_trq_cmd[i], 0.0);
        EXPECT_DOUBLE_EQ(env_.data->qfrc_applied[dof(i)], 0.0);
    }
}

TEST_F(InitTest, PollHoldsATickAndTheNextStepTakesItsAnswer)
{
    bool              pause = true;
    int               polls = 0;
    std::vector<int>  steps; // what on_step was told, in order
    mj_kdl::EnvHooks &hooks = env_.hooks[&steps];
    hooks.on_poll           = [&](mj_kdl::Env *, bool *run) {
        ++polls;
        if (pause) *run = false;
        return true;
    };
    hooks.on_step   = [&](mj_kdl::Env *, bool integrate) { steps.push_back(integrate); };
    const double t0 = env_.data->time;

    EXPECT_EQ(mj_kdl::poll(&env_), mj_kdl::RunState::Paused);
    // The pause ends before step(): this tick was not computed, so it must not integrate.
    pause = false;
    EXPECT_TRUE(mj_kdl::step(&env_));
    EXPECT_DOUBLE_EQ(env_.data->time, t0);
    EXPECT_EQ(polls, 1);

    EXPECT_EQ(mj_kdl::poll(&env_), mj_kdl::RunState::Run);
    pause = true;
    EXPECT_EQ(mj_kdl::poll(&env_), mj_kdl::RunState::Run) << "a Run handed out stands";
    EXPECT_EQ(polls, 2);
    EXPECT_TRUE(mj_kdl::step(&env_));
    EXPECT_GT(env_.data->time, t0);

    const double t1 = env_.data->time;
    EXPECT_TRUE(mj_kdl::step(&env_)) << "without a poll() step() polls itself";
    EXPECT_DOUBLE_EQ(env_.data->time, t1);
    EXPECT_EQ(polls, 3);
    EXPECT_EQ(steps, (std::vector<int>{ 0, 1, 0 }));

    pause    = false;
    s.paused = true;
    EXPECT_EQ(mj_kdl::poll(&env_), mj_kdl::RunState::Paused) << "every robot is paused";

    hooks.on_poll = [](mj_kdl::Env *, bool *) { return false; };
    EXPECT_EQ(mj_kdl::poll(&env_), mj_kdl::RunState::Stopped);
    EXPECT_FALSE(mj_kdl::step(&env_));
}

TEST_F(InitTest, StateEditReadsBackThenCallsTheHook)
{
    int calls          = 0;
    env_.on_state_edit = [&](mj_kdl::Env *env) {
        ++calls;
        EXPECT_DOUBLE_EQ(s.jnt_pos_msr[0], 0.25);
        EXPECT_FALSE(mj_kdl::scene_add_object(env, small_cube())) << "a rebuild under the hook";
    };
    env_.hooks[&calls].on_poll = [&](mj_kdl::Env *env, bool *) {
        env->data->qpos[env->model->jnt_qposadr[joint(0)]] = 0.25;
        mj_kdl::state_edited(env);
        return true;
    };
    EXPECT_EQ(mj_kdl::poll(&env_), mj_kdl::RunState::Run);
    EXPECT_EQ(calls, 1);
}

TEST_F(InitTest, ResetKeepsARequestedControlMode)
{
    s.ctrl_mode = mj_kdl::CtrlMode::TORQUE;
    mj_kdl::reset(&env_);
    EXPECT_EQ(s.ctrl_mode, mj_kdl::CtrlMode::TORQUE);

    mj_kdl::update(&env_);
    EXPECT_TRUE(env_.model->opt.disableactuator & (1 << 1)) << "POSITION group off";
    EXPECT_FALSE(env_.model->opt.disableactuator & (1 << 2)) << "TORQUE group on";
}

TEST_F(InitTest, OnResetPrimesCommandsAndMovesAreReadBack)
{
    env_.on_reset = [&](mj_kdl::ResetContext *ctx) {
        s.jnt_trq_cmd[0] = 1.5;
        ctx->data->qpos[ctx->model->jnt_qposadr[joint(1)]] += 0.2;
    };
    mj_kdl::reset(&env_);
    EXPECT_DOUBLE_EQ(s.jnt_trq_cmd[0], 1.5) << "primed in the hook, not overwritten";
    EXPECT_DOUBLE_EQ(s.jnt_pos_msr[1], qpos(1)) << "a move in the hook is read back";
}

TEST_F(InitTest, CleanupRobotUnregistersIt)
{
    const int a = servo(0);
    ASSERT_GE(a, 0);
    mj_kdl::cleanup(&s);
    EXPECT_TRUE(env_.robots.empty());

    env_.data->ctrl[a] = 0.123;
    s.jnt_pos_cmd.assign(7, 1.0);
    mj_kdl::update(&env_);
    EXPECT_EQ(env_.data->ctrl[a], 0.123) << "update() no longer commands the robot";
}

TEST_F(InitTest, ChainFromOutsideDrivesTheSameJoints)
{
    mj_kdl::Robot given;
    ASSERT_TRUE(mj_kdl::init_robot_from_chain(&given, &env_, s.chain, s.joint_names));
    EXPECT_EQ(env_.robots.size(), 2u);
    EXPECT_EQ(given.n_joints, s.n_joints);
    EXPECT_EQ(given.chain.getNrOfSegments(), s.chain.getNrOfSegments());

    KDL::JntArray q = ex::home_q(7);
    q(1) += 0.1;
    mj_kdl::set_joint_pos(&given, q);
    mj_kdl::update(&env_);
    for (int i = 0; i < 7; ++i) {
        EXPECT_DOUBLE_EQ(given.jnt_pos_msr[i], q(i));
        EXPECT_DOUBLE_EQ(s.jnt_pos_msr[i], q(i)) << "both robots read the same joints";
    }

    std::vector<std::string> short_list(s.joint_names.begin(), s.joint_names.end() - 1);
    mj_kdl::Robot            wrong;
    EXPECT_FALSE(mj_kdl::init_robot_from_chain(&wrong, &env_, s.chain, short_list));
    mj_kdl::cleanup(&given);
}

TEST(TwoEnvs, StepIndependently)
{
    const std::string mjcf = gen3_path();
    if (!fs::exists(mjcf)) GTEST_SKIP() << mjcf << " not found";

    mj_kdl::SceneSpec sc = arm_scene(mjcf);
    sc.use_stage         = false;

    mj_kdl::Env   a, b;
    mj_kdl::Robot ra, rb;
    ASSERT_TRUE(mj_kdl::init_env(&a, &sc));
    ASSERT_TRUE(mj_kdl::init_env(&b, &sc));
    ASSERT_TRUE(mj_kdl::init_robot_from_mjcf(&ra, &a, "base_link", "bracelet_link"));
    ASSERT_TRUE(mj_kdl::init_robot_from_mjcf(&rb, &b, "base_link", "bracelet_link"));

    KDL::JntArray q = ex::home_q(7);
    mj_kdl::set_joint_pos(&ra, q);
    q(1) += 0.5;
    mj_kdl::set_joint_pos(&rb, q);

    KDL::Frame fa, fb;
    ASSERT_TRUE(mj_kdl::get_body_frame(&a, "bracelet_link", &fa));
    ASSERT_TRUE(mj_kdl::get_body_frame(&b, "bracelet_link", &fb));
    EXPECT_GT((fa.p - fb.p).Norm(), 0.05) << "each Env computes its own frames";

    for (int k = 0; k < 20; ++k) mj_kdl::step(&a);
    EXPECT_GT(a.data->time, 0.0);
    EXPECT_EQ(b.data->time, 0.0) << "stepping one Env leaves the other alone";

    KDL::Frame fb_again;
    ASSERT_TRUE(mj_kdl::get_body_frame(&b, "bracelet_link", &fb_again));
    EXPECT_TRUE(KDL::Equal(fb, fb_again, 1e-12));
}

TEST(EnvSpec, OwnsItsStringsAcrossARebuild)
{
    const std::string mjcf = gen3_path();
    if (!fs::exists(mjcf)) GTEST_SKIP() << mjcf << " not found";

    mj_kdl::Env   env;
    mj_kdl::Robot robot;
    {
        const mj_kdl::SceneSpec sc = arm_scene(std::string(mjcf), std::string("arm_"));
        ASSERT_TRUE(mj_kdl::init_env(&env, &sc));
    }
    ASSERT_TRUE(mj_kdl::init_robot_from_mjcf(&robot, &env, "arm_base_link", "arm_bracelet_link"));

    const mj_kdl::Status added = mj_kdl::scene_add_object(&env, small_cube());
    ASSERT_TRUE(added) << added.error;
    EXPECT_EQ(env.spec.robots[0].prefix, "arm_");

    for (int k = 0; k < 10; ++k) ASSERT_TRUE(mj_kdl::step(&env));
    mj_kdl::update(&env);
    EXPECT_GT(env.data->time, 0.0);
    EXPECT_EQ(robot.n_joints, 7);
    mj_kdl::cleanup(&env);
}

TEST(EnvAdopt, RunsOnTheCallersPairAndNeverFreesIt)
{
    const std::string mjcf = gen3_path();
    if (!fs::exists(mjcf)) GTEST_SKIP() << mjcf << " not found";

    std::vector<std::pair<mjModel *, mjData *>> owned;
    mj_kdl::Env                                 env;
    mj_kdl::Robot                               robot;
    env.adopt = [&](mjModel *m, mjData *d) {
        mjModel *om = mj_copyModel(nullptr, m);
        mjData  *od = mj_makeData(om);
        mj_copyData(od, m, d);
        mj_kdl::destroy_scene(m, d);
        owned.emplace_back(om, od);
        return owned.back();
    };

    const mj_kdl::SceneSpec sc = arm_scene(mjcf);
    ASSERT_TRUE(mj_kdl::init_env(&env, &sc));
    ASSERT_EQ(owned.size(), 1u);
    EXPECT_EQ(env.model, owned[0].first);
    ASSERT_TRUE(mj_kdl::init_robot_from_mjcf(&robot, &env, "base_link", "bracelet_link"));
    for (int k = 0; k < 10; ++k) ASSERT_TRUE(mj_kdl::step(&env));

    ASSERT_TRUE(mj_kdl::scene_add_object(&env, small_cube()));
    ASSERT_EQ(owned.size(), 2u);
    EXPECT_EQ(env.model, owned[1].first);
    EXPECT_EQ(robot.model, owned[1].first);
    EXPECT_GT(owned[1].first->nbody, owned[0].first->nbody);
    for (int k = 0; k < 10; ++k) ASSERT_TRUE(mj_kdl::step(&env));

    const fs::path xml = fs::temp_directory_path() / "mj_kdl_adopted.xml";
    EXPECT_TRUE(mj_kdl::save_model_xml(env.model, xml.c_str())) << "the spec follows the pair";
    fs::remove(xml);

    mj_kdl::cleanup(&env);
    // Both pairs are still the caller's: usable here, freed once here (ASan sees a double free).
    for (auto &[m, d] : owned) {
        mj_step(m, d);
        mj_deleteData(d);
        mj_deleteModel(m);
    }
}

TEST(SceneFloor, PlacedAtFloorZ)
{
    mj_kdl::SceneSpec sc;
    sc.timestep  = 0.001;
    sc.gravity   = { 0.0, 0.0, -9.81 };
    sc.use_stage = true;
    sc.floor_z   = -0.72;

    mjModel *model = nullptr;
    mjData  *data  = nullptr;
    ASSERT_TRUE(mj_kdl::build_scene(&model, &data, &sc));

    // By type: the ground plane is unnamed so it cannot clash with an asset's geom "floor".
    int floor_id = -1;
    for (int i = 0; i < model->ngeom; ++i) {
        if (model->geom_type[i] == mjGEOM_PLANE) floor_id = i;
    }
    ASSERT_GE(floor_id, 0);
    EXPECT_DOUBLE_EQ(model->geom_pos[3 * floor_id + 2], -0.72);

    mj_kdl::destroy_scene(model, data);
}

TEST_F(InitTest, AFailureSaysWhy)
{
    mj_kdl::Robot  other;
    mj_kdl::Status s = mj_kdl::init_robot_from_mjcf(&other, &env_, "no_such_body", "bracelet_link");
    EXPECT_FALSE(s);
    EXPECT_NE(s.error.find("no_such_body"), std::string::npos) << s.error;

    mj_kdl::SceneObject cube;
    cube.name  = "unweighed_cube";
    cube.shape = mj_kdl::Shape::BOX;
    s          = mj_kdl::scene_add_object(&env_, cube);
    EXPECT_FALSE(s);
    EXPECT_NE(s.error.find("unweighed_cube"), std::string::npos) << s.error;
    s = mj_kdl::scene_remove_object(&env_, "no_such_object");
    EXPECT_FALSE(s);
    EXPECT_NE(s.error.find("no_such_object"), std::string::npos) << s.error;
}

TEST(SceneSpecRequired, AnUnsetFieldFailsTheBuild)
{
    const auto builds = [](const mj_kdl::SceneSpec &sc) {
        mjModel   *model = nullptr;
        mjData    *data  = nullptr;
        const bool ok    = static_cast<bool>(mj_kdl::build_scene(&model, &data, &sc));
        mj_kdl::destroy_scene(model, data);
        return ok;
    };
    mj_kdl::SceneSpec base;
    base.timestep  = 0.001;
    base.gravity   = { 0.0, 0.0, -9.81 };
    base.use_stage = false;

    mj_kdl::SceneObject cube = small_cube();
    cube.friction[0]         = 1.0;
    cube.friction[1]         = 0.005;
    cube.friction[2]         = 0.0001;

    mj_kdl::SceneSpec complete = base;
    complete.objects           = { cube };
    EXPECT_TRUE(builds(complete));

    mj_kdl::SceneSpec no_mass = complete;
    no_mass.objects[0].mass   = NAN;
    EXPECT_FALSE(builds(no_mass));

    mj_kdl::SceneSpec no_friction      = complete;
    no_friction.objects[0].friction[1] = NAN;
    EXPECT_FALSE(builds(no_friction));

    mj_kdl::CameraSpec cam;
    cam.name   = "cam";
    cam.pos[0] = cam.pos[1]   = 0.0;
    cam.pos[2]                = 1.0;
    mj_kdl::SceneSpec no_fovy = base;
    no_fovy.cameras.push_back(cam);
    EXPECT_FALSE(builds(no_fovy));

    mj_kdl::SceneSpec no_timestep = base;
    no_timestep.timestep          = NAN;
    no_timestep.gravity           = { 0.0, 0.0, -9.81 };
    EXPECT_FALSE(builds(no_timestep));
}

static mj_kdl::SceneObject drawn_shape(const std::string &name, mj_kdl::Shape shape)
{
    // Fixed, massless and with no colour or friction: what a scene draws on a body.
    mj_kdl::SceneObject o;
    o.name  = name;
    o.shape = shape;
    o.fixed = true;
    o.mass  = 0.0;
    for (int k = 0; k < 3; ++k) o.size[k] = 0.05;
    return o;
}

TEST(SceneObjectShapes, EllipsoidAndMeshTakeMuJoCoDefaultsAndAddNoMass)
{
    const std::string stl = ex::find_asset("cabinet/cabinet_drawer.stl");
    if (!fs::exists(stl)) GTEST_SKIP() << stl << " not found";

    mj_kdl::SceneSpec sc;
    sc.timestep  = 0.001;
    sc.gravity   = { 0.0, 0.0, -9.81 };
    sc.use_stage = false;

    mj_kdl::SceneObject cube = small_cube();
    mj_kdl::SceneObject ball = drawn_shape("ball", mj_kdl::Shape::ELLIPSOID);
    ball.size[2]             = 0.08;
    ball.attach_to           = { mj_kdl::AttachKind::Body, "cube" };
    mj_kdl::SceneObject mesh = drawn_shape("drawer", mj_kdl::Shape::MESH);
    mesh.mesh_path           = stl;
    for (int k = 0; k < 3; ++k) mesh.size[k] = 1.0;
    mesh.attach_to             = { mj_kdl::AttachKind::Body, "cube" };
    mj_kdl::SceneObject scaled = mesh;
    scaled.name                = "drawer_x2";
    for (int k = 0; k < 3; ++k) scaled.size[k] = 2.0;
    sc.objects = { cube, ball, mesh, scaled };

    mjModel       *m = nullptr;
    mjData        *d = nullptr;
    mj_kdl::Status s = mj_kdl::build_scene(&m, &d, &sc);
    ASSERT_TRUE(s) << s.error;

    const int ball_geom   = mj_name2id(m, mjOBJ_GEOM, "ball_geom");
    const int mesh_geom   = mj_name2id(m, mjOBJ_GEOM, "drawer_geom");
    const int scaled_geom = mj_name2id(m, mjOBJ_GEOM, "drawer_x2_geom");
    ASSERT_GE(ball_geom, 0);
    ASSERT_GE(mesh_geom, 0);
    ASSERT_GE(scaled_geom, 0);
    EXPECT_EQ(m->geom_type[ball_geom], mjGEOM_ELLIPSOID);
    EXPECT_DOUBLE_EQ(m->geom_size[3 * ball_geom + 2], 0.08);
    EXPECT_EQ(m->geom_type[mesh_geom], mjGEOM_MESH);
    EXPECT_NEAR(m->geom_rbound[scaled_geom], 2.0 * m->geom_rbound[mesh_geom], 1e-9);

    // Unset colour and friction are MuJoCo's own defaults, read from a default geom.
    mjSpec  *ref  = mj_makeSpec();
    mjsGeom *dflt = mjs_addGeom(mjs_findBody(ref, "world"), nullptr);
    for (int k = 0; k < 4; ++k)
        EXPECT_FLOAT_EQ(m->geom_rgba[4 * ball_geom + k], static_cast<float>(dflt->rgba[k]));
    for (int k = 0; k < 3; ++k)
        EXPECT_DOUBLE_EQ(m->geom_friction[3 * mesh_geom + k], dflt->friction[k]);
    EXPECT_EQ(m->geom_group[mesh_geom], dflt->group);
    mj_deleteSpec(ref);
    EXPECT_EQ(m->geom_contype[mesh_geom], mj_kdl::SceneObject{}.contype);
    EXPECT_EQ(m->geom_conaffinity[mesh_geom], mj_kdl::SceneObject{}.conaffinity);

    // mass = 0: the cube's subtree weighs what the cube alone states.
    const int cube_body = mj_name2id(m, mjOBJ_BODY, "cube");
    ASSERT_GE(cube_body, 0);
    EXPECT_NEAR(m->body_subtreemass[cube_body], 0.1, 1e-12);
    mj_kdl::destroy_scene(m, d);
}

TEST(SceneObjectShapes, ContactBitmasksAndGroupReachTheGeom)
{
    mj_kdl::SceneSpec sc;
    sc.timestep  = 0.001;
    sc.gravity   = { 0.0, 0.0, -9.81 };
    sc.use_stage = false;

    // Drawn only, colliding only in a group the viewer hides, and left at MuJoCo's defaults.
    mj_kdl::SceneObject drawn   = drawn_shape("drawn", mj_kdl::Shape::BOX);
    drawn.contype               = 0;
    drawn.conaffinity           = 0;
    drawn.group                 = 2;
    mj_kdl::SceneObject touched = drawn_shape("touched", mj_kdl::Shape::SPHERE);
    touched.group               = 3;
    mj_kdl::SceneObject plain   = drawn_shape("plain", mj_kdl::Shape::CYLINDER);
    sc.objects                  = { drawn, touched, plain };

    mjModel       *m = nullptr;
    mjData        *d = nullptr;
    mj_kdl::Status s = mj_kdl::build_scene(&m, &d, &sc);
    ASSERT_TRUE(s) << s.error;

    struct Expected
    {
        const char *geom;
        int         contype, conaffinity, group;
    };
    for (const auto &[name, contype, conaffinity, group] : { Expected{ "drawn_geom", 0, 0, 2 },
                                                             Expected{ "touched_geom", 1, 1, 3 },
                                                             Expected{ "plain_geom", 1, 1, 0 } }) {
        const int g = mj_name2id(m, mjOBJ_GEOM, name);
        ASSERT_GE(g, 0) << name;
        EXPECT_EQ(m->geom_contype[g], contype) << name;
        EXPECT_EQ(m->geom_conaffinity[g], conaffinity) << name;
        EXPECT_EQ(m->geom_group[g], group) << name;
    }
    mj_kdl::destroy_scene(m, d);
}

TEST(SceneObjectShapes, IncompleteShapesFailTheBuild)
{
    const auto fails_naming = [](const mj_kdl::SceneObject &o) {
        mj_kdl::SceneSpec sc;
        sc.timestep      = 0.001;
        sc.gravity       = { 0.0, 0.0, -9.81 };
        sc.use_stage     = false;
        sc.objects       = { o };
        mjModel       *m = nullptr;
        mjData        *d = nullptr;
        mj_kdl::Status s = mj_kdl::build_scene(&m, &d, &sc);
        mj_kdl::destroy_scene(m, d);
        EXPECT_FALSE(s) << o.name;
        EXPECT_NE(s.error.find(o.name), std::string::npos) << s.error;
    };

    fails_naming(drawn_shape("mesh_without_file", mj_kdl::Shape::MESH));

    mj_kdl::SceneObject missing_mesh = drawn_shape("missing_mesh", mj_kdl::Shape::MESH);
    missing_mesh.mesh_path           = "no_such_mesh.stl";
    fails_naming(missing_mesh);

    mj_kdl::SceneObject part_rgba = drawn_shape("part_rgba", mj_kdl::Shape::ELLIPSOID);
    part_rgba.rgba[0]             = 1.0f;
    fails_naming(part_rgba);

    mj_kdl::SceneObject part_friction = drawn_shape("part_friction", mj_kdl::Shape::ELLIPSOID);
    part_friction.friction[0]         = 1.0;
    fails_naming(part_friction);

    mj_kdl::SceneObject flat = drawn_shape("flat_ellipsoid", mj_kdl::Shape::ELLIPSOID);
    flat.size[2]             = NAN;
    fails_naming(flat);
}

int main(int argc, char *argv[])
{
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
