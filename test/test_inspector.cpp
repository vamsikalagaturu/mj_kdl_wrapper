/* test_inspector.cpp
 * The Explorer's Spec, Model and Data tabs draw every element of a model, without a window: they
 * read the mjSpec of a libmujoco built with another C++ library (src/studio_gui_spec.cpp). */

#include <gtest/gtest.h>

#include <memory>
#include <string>

#include <imgui.h>
#include <imgui_internal.h>
#include <mujoco/mujoco.h>

#include "studio/ux/gui_spec.h"

namespace studio = mujoco::studio;

// The first name is short and the second long: std::string stores the two differently.
static constexpr const char *kModel = R"(
<mujoco>
  <default>
    <default class="arm"/>
    <default class="a_class_name_too_long_for_a_short_string"/>
  </default>
  <asset>
    <texture name="tex" type="2d" builtin="checker" width="8" height="8"/>
    <material name="mat" texture="tex"/>
    <mesh name="tetra" vertex="0 0 0  1 0 0  0 1 0  0 0 1"/>
  </asset>
  <worldbody>
    <light name="light"/>
    <camera name="cam"/>
    <body name="a" childclass="arm">
      <joint name="hinge"/>
      <geom name="ball" size="0.1" material="mat" user="1 2 3"/>
      <site name="site"/>
      <body name="b" childclass="a_class_name_too_long_for_a_short_string">
        <geom name="mesh" type="mesh" mesh="tetra"/>
      </body>
    </body>
  </worldbody>
  <actuator><motor name="motor" joint="hinge"/></actuator>
  <sensor><jointpos name="sensor" joint="hinge"/></sensor>
  <tendon><fixed name="tendon"><joint joint="hinge" coef="1"/></fixed></tendon>
  <equality><weld name="weld" body1="a" body2="b" active="false"/></equality>
  <contact>
    <pair name="pair" geom1="ball" geom2="mesh"/>
    <exclude name="exclude" body1="a" body2="b"/>
  </contact>
  <custom>
    <numeric name="numeric" data="1 2 3"/>
    <text name="text" data="some text"/>
    <tuple name="tuple"><element objtype="body" objname="a"/></tuple>
  </custom>
  <keyframe><key name="key" qpos="0.5"/></keyframe>
</mujoco>)";

class Inspector : public testing::Test
{
  protected:
    void SetUp() override
    {
        char error[500] = {};
        spec.reset(mj_parseXMLString(kModel, nullptr, error, sizeof(error)));
        ASSERT_TRUE(spec) << error;
        model.reset(mj_compile(spec.get(), nullptr));
        ASSERT_TRUE(model) << mjs_getError(spec.get());
        data.reset(mj_makeData(model.get()));

        ImGui::CreateContext();
        ImGuiIO &io    = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.DisplaySize = ImVec2(2000, 4000);
        io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;
    }
    void TearDown() override { ImGui::DestroyContext(); }

    // The text `gui` draws.
    template<typename Gui> static std::string drawn(Gui &&gui)
    {
        ImGui::NewFrame();
        ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
        ImGui::Begin("Inspector");
        ImGui::LogToBuffer();
        gui();
        std::string text = ImGui::GetCurrentContext()->LogBuffer.c_str();
        ImGui::LogFinish();
        ImGui::End();
        ImGui::Render();
        return text;
    }

    std::string spec_tab(mjtObj type, const char *name)
    {
        mjsElement *element = mjs_findElement(spec.get(), type, name);
        EXPECT_NE(element, nullptr) << name;
        return drawn([&] { studio::ElementSpecGui(element); });
    }

    std::unique_ptr<mjSpec, decltype(&mj_deleteSpec)>   spec{ nullptr, mj_deleteSpec };
    std::unique_ptr<mjModel, decltype(&mj_deleteModel)> model{ nullptr, mj_deleteModel };
    std::unique_ptr<mjData, decltype(&mj_deleteData)>   data{ nullptr, mj_deleteData };
};

TEST_F(Inspector, EveryTabDrawsEveryElement)
{
    int elements = 0;
    for (int type = mjOBJ_BODY; type < mjNOBJECT; ++type) {
        for (mjsElement *e = mjs_firstElement(spec.get(), static_cast<mjtObj>(type)); e;
             e             = mjs_nextElement(spec.get(), e)) {
            SCOPED_TRACE(mju_type2Str(type));
            EXPECT_FALSE(drawn([&] { studio::ElementSpecGui(e); }).empty());
            drawn([&] { studio::ElementModelGui(model.get(), e); });
            drawn([&] { studio::ElementDataGui(data.get(), e); });
            ++elements;
        }
    }
    EXPECT_GE(elements, 20);
}

TEST_F(Inspector, TheSpecTabShowsTheSpecsText)
{
    const auto has = [](const std::string &text, const char *part) {
        return text.find(part) != std::string::npos;
    };
    EXPECT_TRUE(has(spec_tab(mjOBJ_BODY, "a"), "arm"));
    EXPECT_TRUE(has(spec_tab(mjOBJ_BODY, "b"), "a_class_name_too_long_for_a_short_string"));
    EXPECT_TRUE(has(spec_tab(mjOBJ_GEOM, "mesh"), "tetra"));
    EXPECT_TRUE(has(spec_tab(mjOBJ_MATERIAL, "mat"), "tex"));
    EXPECT_TRUE(has(spec_tab(mjOBJ_NUMERIC, "numeric"), "[3 values]"));
    EXPECT_TRUE(has(spec_tab(mjOBJ_TEXT, "text"), "some text"));
}
