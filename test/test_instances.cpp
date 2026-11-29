/* test_instances.cpp
 * ModelInstances composed straight into the scene: two Gen3 arms from one file and a 2F-85 on one
 * of them, each element reached by (instance, authored name, kind) through resolve() and the
 * reference-taking robot init. Self-skips when a bundled model is missing. */

#include "mj_kdl_wrapper/mj_kdl_wrapper.hpp"
#include "example_paths.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <string>

namespace ex = mj_kdl_examples;
namespace fs = std::filesystem;
using mj_kdl::ElementKind;
using mj_kdl::ElementRef;

class InstancesTest : public testing::Test
{
  protected:
    mj_kdl::Env env;

    void SetUp() override
    {
        const std::string gen3    = ex::find_asset("kinova_gen3/gen3.xml");
        const std::string gripper = ex::find_asset("robotiq_2f85/2f85.xml");
        if (!fs::exists(gen3) || !fs::exists(gripper)) GTEST_SKIP() << "bundled models not found";

        mj_kdl::SceneSpec scene;
        scene.timestep  = 0.001;
        scene.gravity   = { 0.0, 0.0, -9.81 };
        scene.use_stage = true;
        mj_kdl::ModelInstance arm1, arm2, gripper1;
        arm1.id            = "arm1";
        arm1.mjcf_path     = gen3;
        arm1.pos[0]        = -0.5;
        arm2.id            = "arm2";
        arm2.mjcf_path     = gen3;
        arm2.pos[0]        = 0.5;
        gripper1.id        = "gripper1";
        gripper1.mjcf_path = gripper;
        gripper1.parent    = ElementRef{ "arm1", "bracelet_link", ElementKind::Body };
        scene.instances    = { arm1, arm2, gripper1 };
        mj_kdl::SiteSpec mark;
        mark.instance = "gripper1";
        mark.body     = "base";
        mark.name     = "tool_mark";
        mj_kdl::SiteSpec authored;
        authored.instance = "gripper1";
        authored.body     = "base";
        authored.name     = "pinch";
        authored.pos[0]   = 1.0;
        scene.sites       = { mark, authored };
        mj_kdl::CameraSpec wrist;
        wrist.name     = "wrist_view";
        wrist.instance = "arm1";
        wrist.body     = "bracelet_link";
        wrist.pos[0] = wrist.pos[1] = wrist.pos[2] = 0.0;
        wrist.fovy                                 = 60.0;
        scene.cameras                              = { wrist };
        ASSERT_TRUE(mj_kdl::init_env(&env, &scene));
    }

    void TearDown() override { mj_kdl::cleanup(&env); }
};

TEST_F(InstancesTest, OneFileTwiceGivesEachInstanceItsOwnNames)
{
    std::string first, second;
    int         id = -1;
    ASSERT_TRUE(mj_kdl::resolve(&env.resolver, { "arm1", "joint_1", ElementKind::Joint }, &first));
    ASSERT_TRUE(
      mj_kdl::resolve(&env.resolver, { "arm2", "joint_1", ElementKind::Joint }, &second, &id)
    );
    EXPECT_NE(first, second);
    EXPECT_EQ(id, mj_name2id(env.model, mjOBJ_JOINT, second.c_str()));
}

TEST_F(InstancesTest, AMountedInstanceIsReachedByItsAuthoredName)
{
    std::string pinch;
    int         id = -1;
    ASSERT_TRUE(
      mj_kdl::resolve(&env.resolver, { "gripper1", "pinch", ElementKind::Site }, &pinch, &id)
    );
    EXPECT_GE(id, 0);
    std::string mount;
    ASSERT_TRUE(
      mj_kdl::resolve(&env.resolver, { "gripper1", "base_mount", ElementKind::Body }, &mount)
    );
    std::string bracelet;
    ASSERT_TRUE(
      mj_kdl::resolve(&env.resolver, { "arm1", "bracelet_link", ElementKind::Body }, &bracelet)
    );
    const int mount_id = mj_name2id(env.model, mjOBJ_BODY, mount.c_str());
    EXPECT_EQ(
      env.model->body_parentid[mount_id], mj_name2id(env.model, mjOBJ_BODY, bracelet.c_str())
    );
}

TEST_F(InstancesTest, ARobotByReferenceSpansInstances)
{
    mj_kdl::Robot        arm;
    mj_kdl::ToolFrameRef tool;
    tool.tool_body = ElementRef{ "gripper1", "base", ElementKind::Body };
    tool.tcp_site  = ElementRef{ "gripper1", "pinch", ElementKind::Site };
    ASSERT_TRUE(mj_kdl::init_robot_from_mjcf(
      &arm,
      &env,
      { "arm1", "base_link", ElementKind::Body },
      { "arm1", "bracelet_link", ElementKind::Body },
      &tool
    ));
    std::string joint_1;
    ASSERT_TRUE(mj_kdl::resolve(&env.resolver, { "arm1", "joint_1", ElementKind::Joint }, &joint_1)
    );
    EXPECT_EQ(arm.joint_names.front(), joint_1);
    EXPECT_EQ(arm.chain.getNrOfJoints(), 7u);
    mj_kdl::cleanup(&arm);
}

TEST_F(InstancesTest, SitesAndCamerasLandOnAnInstancesBody)
{
    std::string base, bracelet;
    ASSERT_TRUE(mj_kdl::resolve(&env.resolver, { "gripper1", "base", ElementKind::Body }, &base));
    ASSERT_TRUE(
      mj_kdl::resolve(&env.resolver, { "arm1", "bracelet_link", ElementKind::Body }, &bracelet)
    );
    std::string mark, view;
    int         site = -1, cam = -1;
    ASSERT_TRUE(
      mj_kdl::resolve(&env.resolver, { "gripper1", "tool_mark", ElementKind::Site }, &mark, &site)
    );
    EXPECT_EQ(env.model->site_bodyid[site], mj_name2id(env.model, mjOBJ_BODY, base.c_str()));
    ASSERT_TRUE(
      mj_kdl::resolve(&env.resolver, { "arm1", "wrist_view", ElementKind::Camera }, &view, &cam)
    );
    EXPECT_EQ(env.model->cam_bodyid[cam], mj_name2id(env.model, mjOBJ_BODY, bracelet.c_str()));
    EXPECT_EQ(mj_name2id(env.model, mjOBJ_SITE, "tool_mark"), -1);
}

TEST_F(InstancesTest, ASiteTheAssetAuthorsKeepsTheAssetsPlace)
{
    std::string pinch;
    int         site = -1;
    ASSERT_TRUE(
      mj_kdl::resolve(&env.resolver, { "gripper1", "pinch", ElementKind::Site }, &pinch, &site)
    );
    EXPECT_NE(env.model->site_pos[3 * site], 1.0);
}

TEST_F(InstancesTest, EachModelsAuthoredOptionsAreAdopted)
{
    // gen3.xml authors the integrator, 2f85.xml the cone and impratio; they do not conflict
    EXPECT_EQ(env.model->opt.integrator, mjINT_IMPLICITFAST);
    EXPECT_EQ(env.model->opt.cone, mjCONE_ELLIPTIC);
    EXPECT_DOUBLE_EQ(env.model->opt.impratio, 10.0);
    EXPECT_DOUBLE_EQ(env.model->opt.timestep, 0.001);
}

TEST_F(InstancesTest, AReferenceThatDoesNotResolveNamesItself)
{
    std::string          name;
    const mj_kdl::Status unknown =
      mj_kdl::resolve(&env.resolver, { "arm3", "joint_1", ElementKind::Joint }, &name);
    ASSERT_FALSE(unknown);
    EXPECT_NE(unknown.error.find("arm3"), std::string::npos);
    const mj_kdl::Status missing =
      mj_kdl::resolve(&env.resolver, { "arm1", "no_such_body", ElementKind::Body }, &name);
    ASSERT_FALSE(missing);
    EXPECT_NE(missing.error.find("no_such_body"), std::string::npos);
    const mj_kdl::Status kind =
      mj_kdl::resolve(&env.resolver, { "arm1", "joint_1", ElementKind::Body }, &name);
    ASSERT_FALSE(kind);
    EXPECT_NE(kind.error.find("joint_1"), std::string::npos);
}

int main(int argc, char *argv[])
{
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
