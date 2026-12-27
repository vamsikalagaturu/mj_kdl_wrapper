/* test_viewer.cpp
 * The viewer component. Without a display: a window that cannot open is an error open_viewer()
 * returns, and the Env carries on without it. The DISABLED_ test opens a real window (the
 * ThreadSanitizer job runs it under Xvfb): --gtest_also_run_disabled_tests. */

#include "mj_kdl_wrapper/mj_kdl_wrapper.hpp"
#include "mj_kdl_wrapper/viewer.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>

namespace fs = std::filesystem;

static mj_kdl::SceneSpec stage_scene()
{
    mj_kdl::SceneSpec sc;
    sc.timestep  = 0.001;
    sc.gravity   = { 0.0, 0.0, -9.81 };
    sc.use_stage = true;
    return sc;
}

TEST(Viewer, AViewerThatCannotOpenReturnsAnError)
{
    mj_kdl::SceneSpec sc = stage_scene();
    mj_kdl::Env       env;
    ASSERT_TRUE(mj_kdl::init_env(&env, &sc));

    const char       *display       = std::getenv("DISPLAY");
    const char       *wayland       = std::getenv("WAYLAND_DISPLAY");
    const std::string saved_display = display ? display : "";
    const std::string saved_wayland = wayland ? wayland : "";
    setenv("DISPLAY", ":987", 1);
    unsetenv("WAYLAND_DISPLAY");

    mj_kdl::Viewer viewer;
    // Twice: a failed open leaves the process free to open another window.
    for (int i = 0; i < 2; ++i) {
        const mj_kdl::Status s = mj_kdl::open_viewer(&viewer, &env);
        EXPECT_FALSE(s);
        EXPECT_EQ(s.error.find("another viewer"), std::string::npos) << s.error;
    }

    display ? setenv("DISPLAY", saved_display.c_str(), 1) : unsetenv("DISPLAY");
    if (wayland) setenv("WAYLAND_DISPLAY", saved_wayland.c_str(), 1);
    EXPECT_FALSE(mj_kdl::is_running(&viewer));
    EXPECT_TRUE(env.hooks.empty());
    EXPECT_TRUE(mj_kdl::step(&env));
}

// The window looks through a camera that a rebuild takes away, then the scene goes on without it.
TEST(Viewer, DISABLED_AWindowFollowsRebuildsWhileTheEnvSteps)
{
    const fs::path dir = fs::temp_directory_path() / "mj_kdl_viewer_test";
    fs::create_directories(dir);
    std::ofstream(dir / "prop.xml") << R"(<mujoco><worldbody><body name="prop">
      <geom type="box" size=".1 .1 .1"/><camera name="prop_cam" pos="0 -1 .5" xyaxes="1 0 0 0 1 2"/>
      </body></worldbody></mujoco>)";

    mj_kdl::SceneSpec sc = stage_scene();
    mj_kdl::Env       env;
    ASSERT_TRUE(mj_kdl::init_env(&env, &sc));
    mj_kdl::SceneObject prop;
    prop.name      = "prop";
    prop.mjcf_path = (dir / "prop.xml").string();
    prop.fixed     = true;
    ASSERT_TRUE(mj_kdl::scene_add_object(&env, prop));

    mj_kdl::Viewer viewer;
    viewer.ini_path = (dir / "viewer.ini").string();
    ASSERT_TRUE(mj_kdl::use_camera(&viewer, env.model, "prop_cam"));
    const mj_kdl::Status opened = mj_kdl::open_viewer(&viewer, &env, "viewer test");
    ASSERT_TRUE(opened) << opened.error;
    mj_kdl::Viewer second;
    EXPECT_FALSE(mj_kdl::open_viewer(&second, &env)) << "ImGui holds one window per process";

    // Until the window drew a few frames, each of which changes its measured rate; under a
    // sanitizer and a software renderer one can take seconds.
    const auto run = [&env, &viewer] {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
        for (int frames = 0; frames < 5;) {
            ASSERT_LT(std::chrono::steady_clock::now(), deadline) << "the window draws no frames";
            const double fps = viewer.fps;
            mj_kdl::update(&env);
            ASSERT_TRUE(mj_kdl::step(&env));
            frames += viewer.fps != fps;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    };
    run();
    ASSERT_TRUE(mj_kdl::scene_remove_object(&env, "prop"));
    run();
    ASSERT_TRUE(mj_kdl::scene_add_object(&env, prop));
    run();
    mj_kdl::reset(&env);
    run();
    EXPECT_TRUE(mj_kdl::is_running(&viewer));
    mj_kdl::cleanup(&viewer);
    fs::remove_all(dir);
}

int main(int argc, char *argv[])
{
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
