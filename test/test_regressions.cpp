// Regressions from the 0.4.0 audit; headless, self-skips without the bundled Gen3.

#include "mj_kdl_wrapper/mj_kdl_wrapper.hpp"
#include "example_paths.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static mj_kdl::SceneObject make_box(const std::string &name, double x)
{
    mj_kdl::SceneObject box;
    box.name  = name;
    box.shape = mj_kdl::Shape::BOX;
    box.fixed = true;
    for (int k = 0; k < 3; ++k) box.size[k] = 0.02;
    box.pos[0] = x;
    box.pos[1] = 0.5;
    box.pos[2] = 0.02;
    for (int k = 0; k < 4; ++k) box.rgba[k] = k == 0 || k == 3 ? 1.0f : 0.0f;
    box.friction[0] = 1.0;
    box.friction[1] = 0.005;
    box.friction[2] = 0.0001;
    return box;
}

class RebuildTest : public testing::Test
{
  protected:
    mj_kdl::SceneSpec spec_;
    mj_kdl::Env       env_;
    mj_kdl::Robot     robot_;

    void SetUp() override
    {
        const std::string gen3 = mj_kdl_examples::find_asset("kinova_gen3/gen3.xml");
        if (gen3.empty()) GTEST_SKIP() << "kinova_gen3/gen3.xml not found";
        spec_.timestep  = 0.001;
        spec_.gravity  = {0.0, 0.0, -9.81};
        spec_.use_stage = true;
        spec_.robots.emplace_back();
        spec_.robots.back().path = gen3;
        ASSERT_TRUE(mj_kdl::init_env(&env_, &spec_));
        ASSERT_TRUE(mj_kdl::init_robot_from_mjcf(&robot_, &env_, "base_link", "bracelet_link"));
    }

    double qpos(const char *joint) const
    {
        return env_.data->qpos[env_.model->jnt_qposadr[mj_name2id(env_.model, mjOBJ_JOINT, joint)]];
    }
    double ctrl(const char *actuator) const
    {
        return env_.data->ctrl[mj_name2id(env_.model, mjOBJ_ACTUATOR, actuator)];
    }
};

TEST_F(RebuildTest, AddObjectKeepsThePhysicsStateAndTheCommands)
{
    ASSERT_TRUE(mj_kdl::set_control_mode(&robot_, mj_kdl::CtrlMode::TORQUE));
    for (int k = 0; k < 50; ++k) {
        mj_kdl::update(&env_);
        robot_.jnt_trq_cmd[1] = 5.0;
        mj_kdl::step(&env_);
    }
    mj_kdl::update(&env_);
    const double time   = env_.data->time;
    const double q2     = qpos("joint_2");
    const double u2     = ctrl("joint_2_torque");
    const auto   q_msr  = robot_.jnt_pos_msr;
    const auto   trq_in = robot_.jnt_trq_cmd;
    ASSERT_NE(q2, 0.0);
    ASSERT_NE(u2, 0.0);

    ASSERT_TRUE(mj_kdl::scene_add_object(&env_, make_box("box", 0.5)));
    EXPECT_EQ(env_.data->time, time);
    EXPECT_EQ(qpos("joint_2"), q2);
    EXPECT_EQ(ctrl("joint_2_torque"), u2) << "the command survives the mode switch";
    EXPECT_EQ(robot_.ctrl_mode, mj_kdl::CtrlMode::TORQUE);
    EXPECT_EQ(robot_.jnt_trq_cmd, trq_in);
    mj_kdl::update(&env_);
    EXPECT_EQ(robot_.jnt_pos_msr, q_msr);
}

static double max_abs(const std::vector<double> &values)
{
    double m = 0.0;
    for (double v : values) m = std::max(m, std::abs(v));
    return m;
}

TEST_F(RebuildTest, ARebuildKeepsTheMeasuredTorques)
{
    mj_kdl::reset(&env_);
    for (int k = 0; k < 500; ++k) {
        mj_kdl::update(&env_);
        mj_kdl::step(&env_);
    }
    mj_kdl::update(&env_);
    ASSERT_LT(max_abs(robot_.jnt_trq_msr), 0.1) << "gravity is compensated in POSITION";

    ASSERT_TRUE(mj_kdl::scene_add_object(&env_, make_box("box", 0.5)));
    mj_kdl::update(&env_);
    EXPECT_LT(max_abs(robot_.jnt_trq_msr), 0.1);
}

TEST_F(RebuildTest, ARebuildKeepsAModeSetByRobotIndex)
{
    mj_kdl::cleanup(&robot_);
    ASSERT_TRUE(mj_kdl::set_control_mode(&env_, 0, mj_kdl::CtrlMode::TORQUE));
    const int disabled = env_.model->opt.disableactuator;
    ASSERT_TRUE(mj_kdl::scene_add_object(&env_, make_box("box", 0.5)));
    EXPECT_EQ(env_.model->opt.disableactuator, disabled);
}

TEST_F(RebuildTest, AResetHookThatMovesTheArmReadsItsOwnTorques)
{
    KDL::JntArray q(robot_.n_joints);
    q(1)           = 0.26;
    q(3)           = -2.2;
    env_.on_reset  = [&](mj_kdl::ResetContext *) {
        mj_kdl::set_joint_pos(&robot_, q);
        for (int i = 0; i < robot_.n_joints; ++i) robot_.jnt_pos_cmd[i] = q(i);
    };
    mj_kdl::ResetOptions options;
    options.use_keyframe = false;
    mj_kdl::reset(&env_, &options);
    EXPECT_LT(max_abs(robot_.jnt_trq_msr), 0.1) << "the servos already hold the new pose";
}

TEST_F(RebuildTest, TheFirstTorqueStepCarriesNoGravityCompensation)
{
    mj_kdl::reset(&env_);
    for (int k = 0; k < 500; ++k) {
        mj_kdl::update(&env_);
        mj_kdl::step(&env_);
    }
    ASSERT_TRUE(mj_kdl::set_control_mode(&robot_, mj_kdl::CtrlMode::TORQUE));
    for (int i = 0; i < robot_.n_joints; ++i) robot_.jnt_trq_cmd[i] = env_.data->qfrc_bias[i];
    mj_kdl::update(&env_);
    mj_kdl::step(&env_);
    mj_kdl::update(&env_);
    EXPECT_LT(max_abs(robot_.jnt_vel_msr), 1e-4) << "exact gravity torques hold the arm";
}

TEST_F(RebuildTest, AReinitDropsTheOldOverlays)
{
    mj_kdl::add_trace_segment(&env_, KDL::Vector(0, 0, 0), KDL::Vector(1, 1, 1));
    ASSERT_EQ(mj_kdl::overlay_geoms(&env_).size(), 1u);
    ASSERT_TRUE(mj_kdl::init_env(&env_, &spec_));
    EXPECT_TRUE(mj_kdl::overlay_geoms(&env_).empty());
}

// An MJCF file for the length of a test.
struct TempMjcf
{
    fs::path path;
    TempMjcf(const char *name, const char *xml) : path(fs::temp_directory_path() / name)
    {
        std::ofstream(path) << xml;
    }
    ~TempMjcf() { fs::remove(path); }
};

static mj_kdl::SceneSpec empty_scene()
{
    mj_kdl::SceneSpec spec;
    spec.timestep  = 0.001;
    spec.gravity   = { 0.0, 0.0, 0.0 };
    spec.use_stage = false;
    return spec;
}

// The orientation actuator takes several controls, so the motor's id is not its ctrl address.
TEST(MultiControlActuator, TheMotorAfterItGetsItsOwnCommand)
{
    const TempMjcf    xml("mj_kdl_multi_ctrl.xml", R"(<mujoco><worldbody><body name="ball">
      <joint name="ball" type="ball"/><geom type="box" size=".1 .1 .1"/>
      <body name="arm" pos="0 0 .3"><joint name="hinge" type="hinge"/>
      <geom type="box" size=".05 .05 .05"/></body></body></worldbody>
      <actuator><orientation name="ori" joint="ball" kp="10"/>
      <motor name="motor" joint="hinge" gear="2"/></actuator></mujoco>)");
    mj_kdl::SceneSpec spec = empty_scene();
    spec.robots.emplace_back();
    spec.robots.back().path = xml.path.string();
    spec.robots.back().modes.clear();
    mj_kdl::Env env;
    ASSERT_TRUE(mj_kdl::init_env(&env, &spec));
    const int motor = mj_name2id(env.model, mjOBJ_ACTUATOR, "motor");
    const int ctrl  = env.model->actuator_ctrladr[motor];
    ASSERT_NE(ctrl, motor);

    mj_kdl::Robot arm;
    ASSERT_TRUE(mj_kdl::init_robot_from_mjcf(&arm, &env, "ball", "arm"));
    ASSERT_EQ(arm.ctrl_mode, mj_kdl::CtrlMode::TORQUE);
    arm.jnt_trq_cmd[0] = 3.0;
    mj_kdl::update(&env);
    EXPECT_EQ(env.data->ctrl[ctrl], 1.5) << "torque over gear";
    EXPECT_EQ(env.data->ctrl[motor], 0.0);

    EXPECT_EQ(mj_kdl::bind_scene_actuator(&env.scene, "ori"), nullptr) << "several controls";
    const mj_kdl::SceneActuatorSlot *slot = mj_kdl::bind_scene_actuator(&env.scene, "hinge");
    ASSERT_NE(slot, nullptr);
    EXPECT_EQ(slot->ctrl_id, ctrl);
}

TEST(SceneOptions, AModelAskingForRK4IsRefusedUnlessTheSceneSetsAnother)
{
    const TempMjcf    xml("mj_kdl_rk4.xml", R"(<mujoco><option integrator="RK4"/><worldbody>
      <body name="b"><geom type="box" size=".1 .1 .1"/></body></worldbody></mujoco>)");
    mj_kdl::SceneSpec spec = empty_scene();
    spec.robots.emplace_back();
    spec.robots.back().path = xml.path.string();
    mj_kdl::Env          env;
    const mj_kdl::Status s = mj_kdl::init_env(&env, &spec);
    EXPECT_FALSE(s);
    EXPECT_NE(s.error.find("RK4"), std::string::npos) << s.error;
    spec.integrator = mj_kdl::Integrator::Euler;
    EXPECT_TRUE(mj_kdl::init_env(&env, &spec));
}

// The offset composes with the root's own orientation, whichever way that is authored.
TEST(AttachOffset, KeepsARootAuthoredInEulerAnglesOnEveryParent)
{
    const TempMjcf stand("mj_kdl_stand.xml", R"(<mujoco><worldbody><body name="stand">
      <geom type="box" size=".1 .1 .1"/><site name="top" pos="0 0 1"/></body></worldbody></mujoco>)");
    const TempMjcf part("mj_kdl_euler.xml", R"(<mujoco><compiler angle="degree"/><worldbody>
      <body name="part" euler="0 0 30"><geom type="box" size=".1 .1 .1"/></body></worldbody>
      </mujoco>)");
    for (const mj_kdl::ElementRef &parent :
         { mj_kdl::ElementRef{ "", "stand", mj_kdl::ElementKind::Body },
           mj_kdl::ElementRef{ "", "top", mj_kdl::ElementKind::Site } }) {
        mj_kdl::SceneSpec   spec = empty_scene();
        mj_kdl::SceneObject base;
        base.name      = "stand";
        base.mjcf_path = stand.path.string();
        base.fixed     = true;
        spec.objects   = { base };
        mj_kdl::ModelInstance inst;
        inst.id        = "x";
        inst.mjcf_path = part.path.string();
        inst.parent    = parent;
        inst.quat[2] = inst.quat[3] = std::sqrt(0.5); // 90 deg about z
        spec.instances = { inst };
        mj_kdl::Env          env;
        const mj_kdl::Status s = mj_kdl::init_env(&env, &spec);
        ASSERT_TRUE(s) << s.error;
        KDL::Frame frame;
        ASSERT_TRUE(mj_kdl::get_body_frame(&env, "x/part", &frame));
        double roll, pitch, yaw;
        frame.M.GetRPY(roll, pitch, yaw);
        EXPECT_NEAR(yaw, 120.0 * M_PI / 180.0, 1e-9) << "on " << parent.name;
    }
}

TEST_F(RebuildTest, FailedRemoveKeepsTheObjectOrder)
{
    spec_.objects.push_back(make_box("base", 0.5));
    auto child      = make_box("child", 0.0);
    child.attach_to = { mj_kdl::AttachKind::Body, "base" };
    spec_.objects.push_back(child);
    ASSERT_TRUE(mj_kdl::init_env(&env_, &spec_));

    EXPECT_FALSE(mj_kdl::scene_remove_object(&env_, "base")) << "child needs its parent";
    ASSERT_EQ(env_.spec.objects.size(), 2u);
    EXPECT_EQ(env_.spec.objects[0].name, "base");
    EXPECT_EQ(env_.spec.objects[1].name, "child");
    EXPECT_TRUE(mj_kdl::scene_add_object(&env_, make_box("more", -0.5)));
}

TEST_F(RebuildTest, RemovingARobotsJointFailsAndLeavesTheEnv)
{
    const fs::path xml = fs::temp_directory_path() / "mj_kdl_regressions_door.xml";
    std::ofstream(xml) << R"(<mujoco><worldbody><body name="door" pos="0 1 0.5">
      <joint name="door_hinge" type="hinge" axis="0 0 1"/>
      <geom type="box" size="0.2 0.02 0.3" mass="1"/></body></worldbody></mujoco>)";
    mj_kdl::SceneObject door_obj;
    door_obj.name      = "door";
    door_obj.mjcf_path = xml.string();
    door_obj.fixed     = true;
    ASSERT_TRUE(mj_kdl::scene_add_object(&env_, door_obj));
    KDL::Chain chain;
    chain.addSegment(KDL::Segment("door", KDL::Joint("door_hinge", KDL::Joint::RotZ)));
    mj_kdl::Robot door;
    ASSERT_TRUE(mj_kdl::init_robot_from_chain(&door, &env_, chain, { "door_hinge" }));

    mjModel *const model = env_.model;
    EXPECT_FALSE(mj_kdl::scene_remove_object(&env_, "door"));
    fs::remove(xml);
    EXPECT_EQ(env_.model, model);
    EXPECT_EQ(env_.spec.objects.size(), 1u);
    mj_kdl::update(&env_);
    mj_kdl::step(&env_);
    EXPECT_EQ(door.jnt_pos_msr.size(), 1u);
}

TEST_F(RebuildTest, FailedReinitLeavesTheRobotAsItWas)
{
    mj_kdl::ToolFrameSpec tool;
    tool.tcp_site = "no_such_site";
    EXPECT_FALSE(
      mj_kdl::init_robot_from_mjcf(&robot_, &env_, "base_link", "spherical_wrist_2_link", "", &tool)
    );
    EXPECT_EQ(robot_.n_joints, 7);
    EXPECT_EQ(robot_.chain.getNrOfJoints(), 7u);
    EXPECT_EQ(robot_.jnt_pos_msr.size(), 7u);
    EXPECT_EQ(env_.robots.size(), 1u);
    mj_kdl::update(&env_);
    mj_kdl::step(&env_);
}

TEST_F(RebuildTest, AnOnResetSetBeforeInitEnvIsKept)
{
    mj_kdl::Env env;
    int         calls = 0;
    env.on_reset      = [&calls](mj_kdl::ResetContext *) { ++calls; };
    ASSERT_TRUE(mj_kdl::init_env(&env, &spec_));
    mj_kdl::reset(&env);
    EXPECT_EQ(calls, 1);
}

TEST_F(RebuildTest, AnAttachmentLeftAtTheWorldIsRefused)
{
    mj_kdl::SceneSpec      spec = spec_;
    mj_kdl::AttachmentSpec loose;
    loose.mjcf_path = spec.robots[0].path;
    loose.prefix    = "loose_";
    spec.robots[0].attachments.push_back(loose);
    mj_kdl::Env          env;
    const mj_kdl::Status s = mj_kdl::init_env(&env, &spec);
    EXPECT_FALSE(s);
    EXPECT_NE(s.error.find("attach_to is the world"), std::string::npos) << s.error;
}

TEST_F(RebuildTest, APortPointerSurvivesAReset)
{
    ASSERT_TRUE(mj_kdl::set_control_mode(&robot_, mj_kdl::CtrlMode::TORQUE));
    double       *torque   = &robot_.jnt_trq_cmd[1];
    const double *position = &robot_.jnt_pos_msr[1];

    mj_kdl::reset(&env_);
    *torque = 5.0;
    mj_kdl::update(&env_);
    EXPECT_EQ(ctrl("joint_2_torque"), 5.0) << "a command written through a held pointer";
    EXPECT_EQ(*position, qpos("joint_2")) << "a measurement read through a held pointer";
}

TEST(LogLevel, IsASeverityThreshold)
{
    const auto level = mj_kdl::get_log_level();
    const auto logs  = [](mj_kdl::LogLevel threshold) {
        mj_kdl::set_log_level(threshold);
        testing::internal::CaptureStderr();
        MJ_LOG_INFO("info");
        MJ_LOG_WARN("warn");
        MJ_LOG_ERROR("error");
        return testing::internal::GetCapturedStderr();
    };
    const std::string info = logs(mj_kdl::LogLevel::INFO);
    EXPECT_NE(info.find("info"), std::string::npos);
    EXPECT_NE(info.find("error"), std::string::npos);
    const std::string warn = logs(mj_kdl::LogLevel::WARN);
    EXPECT_EQ(warn.find("info"), std::string::npos);
    EXPECT_NE(warn.find("warn"), std::string::npos);
    EXPECT_NE(warn.find("error"), std::string::npos);
    const std::string error = logs(mj_kdl::LogLevel::ERROR);
    EXPECT_EQ(error.find("warn"), std::string::npos);
    EXPECT_NE(error.find("error"), std::string::npos);
    EXPECT_TRUE(logs(mj_kdl::LogLevel::NONE).empty());
    mj_kdl::set_log_level(level);
}

int main(int argc, char *argv[])
{
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
