# C++ API Guide {#page_api_cpp}

This page collects the C++ wrapper usage notes that are too detailed for the
README. For complete function signatures, see the generated Doxygen API pages
for `include/mj_kdl_wrapper/mj_kdl_wrapper.hpp` (the core), `render.hpp` (the recorder,
`mj_kdl_wrapper::render`) and `viewer.hpp` (the window, `mj_kdl_wrapper::viewer`).

Coming from 0.5? See [Migrating to 0.6](@ref page_migration). Units, frames and what persists
between calls: [Conventions](@ref page_conventions).

## Errors

Every call that can fail on its input returns `mj_kdl::Status`. It converts to `true` on
success; on failure `error` says why (the same text is logged):

```cpp
if (mj_kdl::Status s = mj_kdl::init_env(&env, &sc); !s) {
    std::cerr << "init_env failed: " << s.error << "\n";
    return 1;
}
```

Per-cycle getters (`get_body_frame()`, `get_site_frame()`) return `bool`, and the
`bind_scene_*()` calls return a pointer (`nullptr` when the name does not resolve).

## Resolving Models And Assets

The examples and tests resolve paths through `example_paths.hpp` (a header-only
helper under `src/examples/`) against the source `assets/` directory, compiled in as
`MJ_KDL_ASSETS_DIR`:

- `mj_kdl_examples::asset("kinova_gen3/gen3.xml")` returns the bundled file's path and
  throws when it is missing.
- `mj_kdl_examples::find_asset(...)` returns `""` instead, which is how tests self-skip.

The Python counterpart is `mjk.ASSETS_DIR / "kinova_gen3/gen3.xml"`. `cmake --install` copies
the same files into `~/.cache/mj_kdl_wrapper/assets` for programs outside this tree. Any other MJCF
(e.g. MuJoCo Menagerie's) goes into `RobotSpec::path`; one that brings its own floor needs
`use_stage = false`.

## Load From MJCF

`SceneSpec` has no defaults for `timestep` or `use_stage`.
Those are choices, not values the library can guess. `timestep` starts unset (NaN), and
`build_scene()` fails unless it is > 0. String fields throughout the specs are `std::string`;
empty means "not set", and the `Env` keeps its own copy of the spec. `SceneSpec::robots` may be empty; object-only
scenes are valid. `use_stage = true` builds the scene on a stage MJCF that supplies the floor,
sky, haze and lights: by default the bundled `assets/stage/default.xml` (an infinite checker floor
plane, a gradient skybox and two spot lights), or the file named by `SceneSpec::stage`;
`use_stage = false` builds on an empty world. `floor_z` (default `0.0`) is added to the height of
every plane on the stage's worldbody, for scenes whose world frame is not at ground level.
`speculative_contacts` (default `false`) turns on MuJoCo 4's speculative contacts, which add a
contact before an impact so a fast convex geom does not pass through a thin one within a step
(MuJoCo's `doc/computation/speculative.rst`); a scene MJCF that enables the flag keeps it.
`integrator` and `solver` (`Integrator::Robot`, `Solver::Robot` by default) keep the first
robot's MuJoCo options (Gen3: implicitfast, Newton) unless set; cloth and other flex elasticity
needs `Integrator::Discrete` (or `Euler`), as MuJoCo 4.0 no longer supports it under the
implicit integrators. RK4 is not offered: `step()` is split in two and MuJoCo would run it as
Euler, so a model whose `<option>` asks for it fails the build unless `integrator` is set.

```cpp
#include "example_paths.hpp"
#include "mj_kdl_wrapper/mj_kdl_wrapper.hpp"

mj_kdl::SceneSpec sc;
sc.timestep  = 0.001;   // [s]; required, must be > 0
sc.gravity  = {0.0, 0.0, -9.81};
sc.use_stage = true;
sc.robots.push_back(mj_kdl::RobotSpec{
    .path = mj_kdl_examples::asset("kinova_gen3/gen3.xml")
});

mj_kdl::Env env;   // owns the model/data; not copied or moved
mj_kdl::init_env(&env, &sc);
```

Every control mode writes its command to actuators, so each robot joint needs one in the MJCF.
`build_scene()` adds the actuators for the extra modes in `RobotSpec::modes` from the one each
joint already has; a joint with none (a raw URDF import, say) gets none, and
`set_control_mode()` refuses the mode.

For an object-only scene, add MJCF or primitive `SceneObject` entries and leave
`sc.robots` empty:

```cpp
mj_kdl::SceneObject cabinet{
    .name      = "cabinet",
    .mjcf_path = mj_kdl_examples::asset("cabinet/cabinet.xml"),
    .fixed     = true,
};
sc.objects.push_back(cabinet);
mj_kdl::init_env(&env, &sc);
```

`save_model_xml(model, path)` writes a live model from `build_scene()` or `init_env()` back to
MJCF, including runtime changes to its real-valued fields. Use it when you want to build a
combined scene once and reload the merged model later through MuJoCo.
`build_scene(&model, &data, &sc)` compiles a raw pair without an `Env` (for such tools);
`destroy_scene(model, data)` frees it.

```cpp
mj_kdl::save_model_xml(env.model, "combined_scene.xml");
mj_saveModel(env.model, "combined_scene.mjb", nullptr, 0);
```

`SceneSpec` and `build_scene()` are the only way in: plugins, decorations, objects, robots,
cameras, compilation and ownership all follow the same path.

`env.model` and `env.data` are plain MuJoCo pointers, so any `mj_*` call works on them
directly. To run the `Env` on a pair of your own, set `env.adopt` before `init_env()`: it
receives each compiled `(mjModel*, mjData*)` (at init and at every `scene_add_object()` /
`scene_remove_object()` rebuild) and returns the pair the `Env` runs on, which the `Env` then
never frees; freeing it, and the compiled pair when you return a different one, is yours.

## Logging

`LogLevel` is a severity threshold, `INFO` < `WARN` < `ERROR` < `NONE`: a message prints when
its level is at or above the threshold. The default, `INFO`, prints everything; `WARN` prints
warnings and errors, `ERROR` errors only, `NONE` nothing. It is one library-wide setting:

```cpp
mj_kdl::set_log_level(mj_kdl::LogLevel::WARN);   // quiet the scene-construction INFO lines
```

Your own code can log through the same threshold with `MJ_LOG_INFO()`, `MJ_LOG_WARN()` and
`MJ_LOG_ERROR()`, which print to stderr with the file, line and function; the argument may
stream:

```cpp
MJ_LOG_WARN("joint " << i << " saturated");
```

## Init A KDL Chain

```cpp
mj_kdl::Robot robot;
mj_kdl::init_robot_from_mjcf(&robot, &env, "base_link", "bracelet_link");

unsigned n = robot.n_joints;  // 7 for Kinova GEN3
KDL::ChainDynParam dyn(robot.chain, KDL::Vector(0, 0, -9.81));
```

Init registers the robot with `env`, which reads, commands and resets it from then
on; the `Env` never deletes it, and a `Robot` is neither copied nor moved. After
init, the port vectors (`RobotPorts`, which `Robot` derives from) are sized to
`n_joints`, ordered like the KDL chain, and hold the current pose. Use
`joint_names` and `joint_limits` to inspect that order before writing
controllers; the MuJoCo index maps are private.

When a tool or gripper is attached, pass a `ToolFrameSpec` so KDL dynamics
include the full tool inertia and FK uses the TCP site. `tool_body` is the tool's root body:
for the 2F-85 that is `g_base_mount`, whose mass (inferred from its mesh) KDL would otherwise
miss. The inertia is lumped at the pose the model is in when the robot is initialized:

```cpp
const mj_kdl::ToolFrameSpec tool{ .tool_body = "g_base_mount", .tcp_site = "g_pinch" };
mj_kdl::init_robot_from_mjcf(&robot, &env, "base_link", "bracelet_link", "", &tool);

KDL::ChainDynParam dyn(robot.chain, KDL::Vector(0, 0, -9.81));
KDL::JntArray q(n), g(n);
dyn.JntToGravity(q, g);
```

For a wrist force-torque sensor, attach the sensor MJCF first, then attach the
gripper to a site exported by that sensor asset:

```cpp
mj_kdl::AttachmentSpec ft_sensor{
    .mjcf_path = mj_kdl_examples::asset("ft_sensor.xml"),
    .attach_to = { mj_kdl::AttachKind::Site, "pinch_site" },
};

mj_kdl::AttachmentSpec gripper{
    .mjcf_path = mj_kdl_examples::asset("robotiq_2f85/2f85.xml"),
    .attach_to = { mj_kdl::AttachKind::Site, "wrist_ft_site" },
    .prefix    = "g_",
};

mj_kdl::RobotSpec robot_spec;
robot_spec.path = mj_kdl_examples::asset("kinova_gen3/gen3.xml");
robot_spec.attachments = { ft_sensor, gripper };
```

Then register the logical force-torque sensor through `ToolFrameSpec`. MuJoCo
stores it as separate `<force>` and `<torque>` sensors; the wrapper combines one
pair into a `KDL::Wrench`.

```cpp
mj_kdl::ForceTorqueSensorSpec ft{ .name = "wrist_ft", .frame_site = "wrist_ft_site" };
mj_kdl::ToolFrameSpec tool{
    .tool_body  = "g_base_mount",
    .tcp_site   = "g_pinch",
    .ft_sensors = { ft },
};

mj_kdl::update(&env);
KDL::Wrench wrench = robot.ft_sensors[0].wrench;   // robot.ft_sensors, in ToolFrameSpec order
```

When `force_sensor` and `torque_sensor` are omitted, the wrapper resolves
`{name}_force` and `{name}_torque`.

When the chain comes from the same description that produced the MJCF (so the solvers use the
authored dynamics), pass it instead of deriving it; `joint_names` are the MuJoCo joints in chain
order, and no tool inertia is lumped onto it:

```cpp
mj_kdl::init_robot_from_chain(&robot, &env, chain, joint_names, "", &tool);
```

## Attach MJCF Bodies

`AttachTarget` is a tagged pair of `AttachKind { World, Body, Site, Frame }`
and an element name. The Kinova GEN3 MJCF exports `pinch_site` on the bracelet,
which already encodes the tool offset and flip, so a gripper attaches with no
manual `pos` or `quat`:

```cpp
mj_kdl::AttachmentSpec gripper{
    .mjcf_path          = mj_kdl_examples::asset("robotiq_2f85/2f85.xml"),
    .attach_to          = { mj_kdl::AttachKind::Site, "pinch_site" },
    .prefix             = "g_",
    .contact_exclusions = {},
};

mj_kdl::RobotSpec robot_spec;
robot_spec.path = mj_kdl_examples::asset("kinova_gen3/gen3.xml");
robot_spec.attachments.push_back(gripper);

mj_kdl::SceneSpec sc;
sc.timestep  = 0.001;
sc.gravity  = {0.0, 0.0, -9.81};
sc.use_stage = true;
sc.robots.push_back(robot_spec);
mj_kdl::init_env(&env, &sc);
```

Optional `pos` and `quat` on the attachment spec are composed with the parent
site pose, so you can still add small offsets. `quat` is `[x, y, z, w]` and
defaults to identity `{ 0, 0, 0, 1 }`:

```cpp
gripper.pos[2] = 0.005; // +5 mm along the tool z
// +15 deg about the tool z
gripper.quat[0] = 0.0;
gripper.quat[1] = 0.0;
gripper.quat[2] = 0.130526;
gripper.quat[3] = 0.991445;
```

If a model has no suitable site, attach by body name instead:

```cpp
gripper.attach_to = { mj_kdl::AttachKind::Body, "bracelet_link" };
gripper.pos[2]    = -0.061525;
// 180 deg about x is exactly [x, y, z, w] = { 1, 0, 0, 0 }
gripper.quat[0]   = 1.0;
gripper.quat[3]   = 0.0;
```

Chains are supported: push multiple `AttachmentSpec` entries in order, such as
mount, force-torque sensor, then gripper. Each entry's `attach_to` may reference
any body, site, or frame added by prior entries.

## Multi-Robot Scene

```cpp
mj_kdl::SceneSpec sc;
sc.timestep  = 0.001;
sc.gravity  = {0.0, 0.0, -9.81};
sc.use_stage = true;
sc.robots = {
    mj_kdl::RobotSpec{ .path = "gen3.xml", .prefix = "r1_", .pos = { -0.5, 0.0, 0.0 } },
    mj_kdl::RobotSpec{ .path = "gen3.xml", .prefix = "r2_", .pos = { 0.5, 0.0, 0.0 } },
};
mj_kdl::init_env(&env, &sc);

mj_kdl::Robot robot1, robot2;
mj_kdl::init_robot_from_mjcf(&robot1, &env, "base_link", "bracelet_link", "r1_");
mj_kdl::init_robot_from_mjcf(&robot2, &env, "base_link", "bracelet_link", "r2_");
robot1.name = "left";
robot2.name = "right";
```

With more than one robot, each gets a prefix of its own, so all their names are built the same
way. The `prefix` argument is prepended to every name the call resolves: base and tip bodies,
tool body, TCP site and F/T sensor names. `("base_link", "bracelet_link", "r2_")` and
`("r2_base_link", "r2_bracelet_link", "")` build the same robot.

`Robot::name` is the caller's label for the robot, set before or after init; the viewer's
Robots section shows it. Unnamed, a robot is shown by its base body (`r1_base_link`).

Each robot gets a group of actuators per control mode (see
[Torque control](@ref page_howto_torque_control)), so the two can run different modes.

## Table And Scene Objects

`SceneObject` and `RobotSpec` share the same `attach_to` field, so a robot can
follow a tabletop site without hand-threading world-frame heights. Build order
in `build_scene()` is decorations, objects in declaration order, robots, then
cameras. A robot's `attach_to` can reference any prior object, and a child
object's `attach_to` can reference any earlier object in `SceneSpec::objects`.

`SceneObject` invents no values for `shape`, `size`, `rgba`, `mass`, or
`friction`: the numbers start unset (NaN). For MJCF-backed objects, when `mjcf_path` is set,
they are ignored (`rgba` with `has_rgba` recolours the asset). A primitive is a `BOX`,
`SPHERE`, `CYLINDER`, `ELLIPSOID` (`size` = radii) or `MESH` (`mesh_path` names an STL, OBJ
or MSH file and `size` is its scale), built through mjSpec. What a primitive may leave unset
takes MuJoCo's own default: `rgba` on any primitive, `mass` (from the default density) and
`friction` on a fixed one. A fixed primitive with `mass = 0` adds no mass to its parent.
`contype`, `conaffinity` and `group` start at MuJoCo's defaults (1, 1, 0): a primitive that is
only drawn sets `contype = conaffinity = 0`, and one that only collides goes in a group the
viewer and recorder do not draw by default (3-5; keys 0-5 toggle groups in the viewer).
`build_scene()` fails, naming the object, when:

- `shape == Shape::Unspecified`, or a `MESH` has no `mesh_path` or it is not a file;
- a size the shape uses is unset or not positive;
- `rgba` or `friction` is only partly set;
- `friction` is unset on a non-fixed primitive;
- `mass` is unset or not positive on a non-fixed primitive.

```cpp
mj_kdl::SceneSpec sc;
sc.timestep  = 0.001;
sc.gravity  = {0.0, 0.0, -9.81};
sc.use_stage = true;

mj_kdl::SceneObject table{
    .name      = "table",
    .mjcf_path = mj_kdl_examples::asset("table.xml"),  // ships a table_top site
    .pos       = { 0.0, 0.0, 0.7 },
    .fixed     = true,
};
sc.objects.push_back(table);

std::string mount = "table_top";   // the asset's own site name; SceneObject::prefix would prepend to it

sc.robots.push_back(mj_kdl::RobotSpec{
    .path      = mj_kdl_examples::asset("kinova_gen3/gen3.xml"),
    .attach_to = { mj_kdl::AttachKind::Site, mount },
});

sc.objects.push_back(mj_kdl::SceneObject{
    .name      = "fixture",
    .mjcf_path = "fixture.xml",
    .attach_to = { mj_kdl::AttachKind::Body, "table" },
    .pos       = { 0.0, 0.0, 0.0 },
    .fixed     = true,
});

sc.objects.push_back(mj_kdl::SceneObject{
    .name     = "red_cube",
    .shape    = mj_kdl::Shape::BOX,
    .size     = { 0.03, 0.03, 0.03 },
    .pos      = { 0.35, 0.10, 0.73 },
    .rgba     = { 1.0f, 0.0f, 0.0f, 1.0f },
    .mass     = 0.1,
    .condim   = mj_kdl::Condim::Torsional,
    .friction = { 0.8, 0.02, 0.001 },
});

mj_kdl::init_env(&env, &sc);
```

MuJoCo restricts free joints to top-level bodies, so a non-fixed primitive with
a free joint must stay world-anchored.

## Cameras And Poses

Add fixed world cameras through `SceneSpec::cameras`. `pos` and `fovy` are
required; `quat` is `[x, y, z, w]` and defaults to identity `{ 0, 0, 0, 1 }`.

```cpp
sc.cameras.push_back(mj_kdl::CameraSpec{
    .name = "overview",
    .pos  = { 1.8, -2.0, 1.4 },
    .fovy = 45.0,
});
```

After building, the model holds robot MJCF cameras and cameras added through the scene spec.
`use_camera()` switches the viewer to a fixed camera; pass `nullptr` or `""` to return to the
free camera. A recorder's camera is its `vr.cam`, written directly:

```cpp
for (int i = 0; i < env.model->ncam; ++i) {
    MJ_LOG_INFO("camera: " << mj_id2name(env.model, mjOBJ_CAMERA, i));
}
mj_kdl::use_camera(&viewer, env.model, "overview");   // viewer.hpp
vr.cam.type       = mjCAMERA_FIXED;
vr.cam.fixedcamid = mj_name2id(env.model, mjOBJ_CAMERA, "overview");
```

Use `get_body_frame()` and `get_site_frame()` to read world poses as
`KDL::Frame`. They recompute the kinematics only when the state has changed
since they were last computed, so many reads per step cost one forward pass and a
direct `qpos` write is picked up with no extra call.
`set_body_pose()` teleports a free body and zeroes its velocity. The quaternion is
`[x, y, z, w]`, like every quaternion in the API.

```cpp
KDL::Frame tcp;
mj_kdl::get_site_frame(&env, "g_pinch", &tcp);

const double pos[3]  = { 0.45, 0.0, 0.75 };
const double quat[4] = { 0.0, 0.0, 0.0, 1.0 };   // [x, y, z, w]: identity
mj_kdl::set_body_pose(&env, "red_cube", pos, quat);
```

A joint no `Robot` owns is read through a slot: `bind_scene_joint(&env.scene, name)` once,
then its `position` and `velocity` after each `update(&env)`. Or read `env.data->qpos` at the
joint's `jnt_qposadr` directly.

## Control Loop

```cpp
mj_kdl::set_control_mode(&robot, mj_kdl::CtrlMode::TORQUE);   // seeds the torque ports, no jump

mj_kdl::Viewer viewer;                 // #include "mj_kdl_wrapper/viewer.hpp"
mj_kdl::open_viewer(&viewer, &env);   // optional; the loop is the same headless

KDL::JntArray q(n), g(n);
while (env.data->time < 5.0) {
    mj_kdl::update(&env);
    for (unsigned i = 0; i < n; ++i) q(i) = robot.jnt_pos_msr[i];
    dyn.JntToGravity(q, g);
    for (unsigned i = 0; i < n; ++i) robot.jnt_trq_cmd[i] = g(i);
    if (!mj_kdl::step(&env)) break;   // false only once the window is closed
    mj_kdl::pace_realtime(&viewer);   // no-op while the viewer is closed
}

mj_kdl::cleanup(&env);   // closes the viewer, frees model/data
```

`step(&env)` advances one timestep (`mj_step2()` then `mj_step1()`), so joint
state, frames and position/velocity sensors all describe the new state. It
returns false once the viewer window is closed. A loop without a viewer links only the core
and drops the `Viewer` lines. To hold the controllers too while the viewer is paused, open each
tick with `poll(&env)`; see [Loop Pacing](@ref page_howto_pacing).

`update(&env)` does both halves of the port synchronization for every registered
robot and every scene slot: it reads MuJoCo joint state into `jnt_pos_msr`,
`jnt_vel_msr`, and `jnt_trq_msr` (the active mode's actuator torque) and the F/T
wrenches, then applies the command ports. Each control mode has its own
actuators: `POSITION` writes `jnt_pos_cmd`, `VELOCITY` `jnt_vel_cmd`, `TORQUE`
`jnt_trq_cmd`, to that mode's actuator `ctrl` (gear applied, clamped to `ctrlrange`, flagged
in `jnt_saturated`). Nothing is written to `qfrc_applied`. `set_control_mode(&robot, mode)`
switches modes without a jump (setting `robot.ctrl_mode` directly switches at the next
`update()` without seeding, keeping commands you primed), and `joint_force_limits(&robot)` returns each joint's torque limit in the
active mode. Which modes a robot offers is set in `RobotSpec::modes`, and for an attached arm
in `AttachmentSpec::modes`; see
[Torque control](@ref page_howto_torque_control).

Scene slots cover what no `Robot` chain owns: bind them once with
`bind_scene_joint()`, `bind_scene_free_body()`, `bind_scene_wrench()` and
`bind_scene_actuator()` on `&env.scene`, then `update(&env)` samples and applies
them. A gripper drive is an actuator slot:

```cpp
auto *fingers = mj_kdl::bind_scene_actuator(&env.scene, "g_fingers_actuator");
fingers->command = 0.82;   // ctrl units (the 2F-85's driver angle, closed); next update(&env)
```

Use `set_joint_pos(&robot, q)` to seed joint state directly in KDL order;
frames read afterwards follow the new positions.

```cpp
KDL::JntArray q_home(robot.n_joints);
for (unsigned i = 0; i < robot.n_joints; ++i) q_home(i) = 0.0;
mj_kdl::set_joint_pos(&robot, q_home);
```

## Reset

`reset(Env*)` resets everything the `Env` holds: MuJoCo data to the keyframe (or
the model default); then every registered robot's ports and F/T readings and every scene
slot, seeded from the reset state so nothing jumps (a requested `ctrl_mode` is kept); then
the optional `on_reset` hook; then the measurements are read from the result. Because the
hook runs after the re-seed, it can prime commands, and a pose it sets is what the ports
read. Use it to put objects, controllers, and task state back at their episode start values:

```cpp
mj_kdl::Robot robot;
mj_kdl::init_robot_from_mjcf(&robot, &env, "base_link", "bracelet_link");

env.on_reset = [&](mj_kdl::ResetContext *ctx) {
    mj_kdl::set_joint_pos(&robot, q_home);
    episode_step = 0;
};

mj_kdl::ResetOptions opts;
opts.keyframe = 0;
mj_kdl::ResetInfo info = mj_kdl::reset(&env, &opts);
```

Each part's runtime state is one struct (`ForceTorqueReading`, and the
`Scene*Reading` / `Scene*Command` bases of the slots) that reset assigns afresh,
so a field added to one is reset without further code; a part without a reset
overload does not compile. `RobotPorts` is rewritten in place instead: its vectors
are sized once by `init_robot_*()`, so a pointer to a port element stays valid
across resets. The viewer's reset button (and `Backspace`) runs the same path inside
`poll()` or `step()`, hook included. `on_reset` may be set before or after `init_env()`.

`Env::on_state_edit` is called when the user replaces the state without a reset: loads a frame of
the viewer's history or edits its State panel.

`cleanup(&env)` closes the viewer, frees the model/data and forgets the robots,
which are not deleted.

## Headless Video Recording

The recorder is the `mj_kdl_wrapper::render` library (`render.hpp`), built when
`MJ_KDL_WITH_RENDER` allows it. It renders offscreen with MuJoCo's Filament renderer, on a
thread of its own from a snapshot of the state, and needs no display.

```cpp
// Link mj_kdl_wrapper::render; ffmpeg in PATH.
#include "mj_kdl_wrapper/render.hpp"

mj_kdl::VideoRecorder vr;
mj_kdl::init_video_recorder(
    &vr, env.model, "sim.mp4", mj_kdl::VideoResolution::R1080p);

vr.cam.azimuth   = 135.0;
vr.cam.elevation = -20.0;
vr.cam.distance  = 2.5;

for (int i = 0; i < 6000; ++i) {
    mj_kdl::update(&env);
    mj_kdl::step(&env);
    mj_kdl::record_frame(&vr, &env);
}

mj_kdl::cleanup(&vr);
```

To get frames into memory instead of a file, initialize offscreen rendering only and read each
frame as top-down RGB8:

```cpp
mj_kdl::VideoRecorder vr;
mj_kdl::init_offscreen(&vr, env.model, 640, 480);
std::vector<std::uint8_t> rgb(640 * 480 * 3);
mj_kdl::render_rgb(&vr, &env, rgb.data());
mj_kdl::cleanup(&vr);
```

Interactive recording is available from the viewer:

1. Open the `Recording` section of the `Options` panel.
2. Set `File`, `Camera`, `Resolution`, and `FPS`.
3. Press `Start recording`.
4. Press `Stop recording`.

The recorder camera list includes `Current`, `Free`, `Tracking`, robot MJCF
cameras, and cameras added through `SceneSpec::cameras`.

## Recording What The Window Shows

Recording is offscreen only: a `VideoRecorder` has its own renderer and
its own thread, so a window never stalls on a readback while it records. To
record the view a freshly opened GUI window shows, point the recorder at the
default free camera:

```cpp
mjv_defaultFreeCamera(env.model, &vr.cam);   // the view a window opens with
```

The viewer's `Recording` section offers `Current`, `Free`, `Tracking`, and the
fixed model cameras; every one of them renders offscreen through a `VideoRecorder`, inside
`step()`. `Current` follows the camera the window is being driven with, frame by frame.

## Overlays

`add_trace_segment(&env, a, b, rgba)` and `add_overlay_arrow(&env, from, dir, length, rgba)`
append world-space geoms to the `Env`; `clear_trace(&env)` removes them all, and
`overlay_geoms(&env)` returns a copy. They are part of the core, work headless, and the
viewer and every recorder draw them on top of the model. Clear once per frame before
appending that frame's overlays:

```cpp
const float yellow[4] = { 1.0f, 0.9f, 0.1f, 1.0f };
mj_kdl::clear_trace(&env);
mj_kdl::add_trace_segment(&env, prev_tcp, tcp, yellow);
```

## Runtime Add And Remove Objects

```cpp
mj_kdl::scene_add_object(&env, cube);
mj_kdl::scene_remove_object(&env, "red_cube");
```

Both append to or erase from `env.spec.objects` and rebuild. The model/data are
replaced; the time, `qpos`/`qvel` (by joint name and type) and `act`/`ctrl` (by actuator
name) carry over, and the port commands are kept. Registered robots, scene slots, the viewer
and `VideoRecorder`s (through `EnvHooks::on_rebuild`) follow the new model; a slot whose name is gone is unbound and skipped.
If a robot or F/T sensor cannot be rebound, the call returns the error and the `Env` is left
as it was. Both fail when called from `on_reset`. MuJoCo ids you cached yourself must be
recomputed. In Python, `Env.add_object()` and `Env.remove_object()` do the
same. See [Python API guide](python.md) for Python ownership rules.

## Viewer Loop

The viewer is the `mj_kdl_wrapper::viewer` library (`viewer.hpp`), a MuJoCo Studio window
(Filament rendering, Dear ImGui panels), built when `MJ_KDL_WITH_VIEWER` allows it. The caller
owns the `Viewer`:

```cpp
#include "mj_kdl_wrapper/viewer.hpp"

mj_kdl::Viewer viewer;
if (!mj_kdl::open_viewer(&viewer, &env, "title")) return 1;
```

`open_viewer()` returns an error `Status` when there is no display. The window runs on a
thread of its own and draws a copy of the state that `step(&env)` publishes; its pause,
reset, perturbation, edited controls (they win over `update()` until a reset), physics
options and recording reach the `Env` inside `poll()` or `step()`, through `Env::hooks`. Only the thread
that steps the `Env` touches it. It works the same for object-only scenes. Pass `&viewer` to
`is_running()`, `key_pressed()`, `capture_key()`, `use_camera()` and `set_free_camera()`.
Keys are `ImGuiKey` codes from `<imgui.h>`, e.g. `mj_kdl::key_pressed(&viewer,
ImGuiKey_UpArrow)`. `pace_realtime(&viewer)` paces a loop to the viewer's real-time factor
and does nothing while it is closed. `cleanup(&viewer)`, its destructor or `cleanup(&env)`
closes the window.

## Viewer Controls

The window is MuJoCo Studio's: its menus (File, Simulation, View, Plugins, Help), panels,
toolbar, Explorer, profiler, console and key bindings, with every action carried out by the
`Env` inside `step()`. `Help -> Help` (`F1`) lists all keys. The most used:

| Input | Action |
|-------|--------|
| Left drag | Orbit camera |
| Right drag | Pan camera (`Shift`: in the horizontal plane) |
| Scroll | Zoom |
| Double-click body | Select body (`PgUp`: its parent) |
| Right double-click | Look at the point; with `Ctrl`, track the body |
| `[` / `]`, `Esc` | Previous / next camera, back to the free camera |
| `Space` | Pause or resume |
| Left / Right arrow | Step back / forward through the history while paused |
| `Backspace` | Reset (to the keyframe chosen in the Simulation panel, if any) |
| `-` / `=` | Slower / faster, along Studio's speeds from 100% down to 0.1% |
| `Tab` / `Shift+Tab` | Hide or show the Options / Explorer and Inspector panels |
| `F2`, `F3`, `F11` | Info overlay, profiler, full screen |
| `Ctrl+S`, `Ctrl+P`, `Ctrl+L`, `Ctrl+Q` | Save XML, save a screenshot (WebP), reload, quit |

`capture_key()` withholds a key from these bindings. To push the selected body: `Ctrl` +
right-drag applies force (`Shift`: in the horizontal plane), `Ctrl` + left-drag applies
torque; with the Perturb section's Force or Torque chosen, a plain left drag does the same.
While paused, a drag moves a free body (or mocap body) to the drag target.

The history behind Step Back/Fwd and the timeline scrubber is recorded on the thread that
steps the `Env`; scrubbing pauses and loads that frame into `env.data`. Reload builds the
scene again from its MJCF files and keeps the state. The Explorer shows a read-only copy of
the scene's `mjSpec`. Open Model, Unload, the spec Editor and the graphics-mode switch are
disabled, because the `Env` owns the model. The wrapper adds an `Equality` section to the
Inspector and, to the Options panel, `Robots` (each robot's name and active control mode,
read-only, and each joint's position between its limits), `Frames` (checkboxes that draw body and site frames, under a name filter),
`Perturb` and `Recording`. The Explorer's Data tab starts with a `Frame` choice (world, or any
body or site, as RViz's Fixed Frame) and the element's `Pose` in it: `pos` [m], `quat_xyzw`
and `rpy` [rad] about the frame's fixed axes; Studio's list of every `mjData` field follows,
folded under `All fields (mjData)`. Right-click a row to copy its values. `View -> Add Camera View` opens a fixed camera's image (colour,
depth or segmentation) in a window of its own. On open, the free camera frames
the whole scene in the part of the window the panels leave free.

`Viewer` fields, read by `open_viewer()` (Python: the same names on `mjk.Viewer`):

| Field | Default | Meaning |
|-------|---------|---------|
| `paused` | `false` | open paused; while open it follows the window's pause |
| `realtime_factor` | `1.0` | `pace_realtime()` speed; the Speed slider sets it |
| `window_width`, `window_height` | `1600`, `900` | window size [px] |
| `min_panel_width` | `18` | narrowest a side panel may be dragged [font heights] |
| `theme` | `ViewerTheme::Dark` | theme unless the settings file names another |
| `ini_path` | empty | layout and theme file; empty is Studio's `~/.mujoco.ini` |
| `record_path`, `record_resolution`, `record_fps` | `recording.mp4`, `R720p`, `30` | the Recording panel's starting values |
| `framing_frames` | `5` | frames the start camera is re-fitted while the layout settles |
| `speed_window` | `0.5` | measured speed: sim time over this much wall time [s] |
| `plugin_max_geoms` | `2000` | geoms Studio's ScenePlugins may add per frame |
| `joint_limit_margin` | `0.05` | part of a joint's range counted as near a limit (0..0.5): its bar in the Robots section turns red |
| `joint_limit_highlight` | `true` | a translucent red sphere (half `stat.meansize` across) on each robot joint within `joint_limit_margin` of a limit; window and camera views only (never in recordings); the Robots section toggles it |
| `manipulability_ellipsoid` | `false` | each robot's TCP velocity ellipsoid at its TCP (window and camera views only); the Robots section toggles it |
| `manipulability_scale` | `0.3` | drawn size of the ellipsoid: metres per m/s of TCP speed per rad/s of joint speed |
