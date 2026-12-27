# CLAUDE.md

## What this is

- C++ library bridging MuJoCo 4.2 physics with Orocos KDL kinematics and dynamics; Python bindings via pybind11 return PyKDL types.
- Primary target: Kinova GEN3 7-DOF arm, optionally with a Robotiq 2F-85 gripper.
- A plain C/C++ CMake package; the only ROS part is the optional `camera_ros` target (`MJ_KDL_WITH_ROS`, default `AUTO`).
- Three libraries: core `mj_kdl_wrapper` (MuJoCo + KDL, no GL or window), `mj_kdl_wrapper::render` (Filament offscreen recorder, `MJ_KDL_WITH_RENDER`) and `mj_kdl_wrapper::viewer` (Studio window, `MJ_KDL_WITH_VIEWER`); both options AUTO/ON/OFF, default AUTO; the viewer needs render.

## Build

- MuJoCo 4.2.0 is the release archive (`FetchContent`, sha256 pinned; `FETCHCONTENT_SOURCE_DIR_MUJOCO_RELEASE` names an unpacked one): `libmujoco`, `libmujoco_filament`, headers, plugins, assets. MuJoCo itself is never compiled.
- The archive's C++ classes (`mujoco::Renderer`, `mujoco::studio`) are built with libc++, so only the C API (`mj_*`, `mjrf_*`) of its libraries is used. Render and the viewer compile those classes from `third_party/mujoco` (`MJ_KDL_MUJOCO_DIR`, same tag) into the static `mj_kdl_mujoco_renderer` / `mj_kdl_mujoco_studio`, linked with `--exclude-libs,ALL` so their symbols never leave our libraries.
- For the same reason never read an `mjSpec`'s `std::string` or `std::vector` members directly: use `mjs_getString()`, `mjs_getDouble()`, `mjs_getInStringVec()`. Studio's Spec tab does read them, so `src/studio_gui_spec.cpp` compiles `gui_spec.cc` with a table that goes through those calls.
- ImGui, ImPlot, SDL2 and libwebp (viewer) are fetched at the commits in MuJoCo's `cmake/third_party_deps`; ImGui must match the one inside `libmujoco_filament`.
- apt: `libeigen3-dev ffmpeg`; `libvulkan1` and a driver (`mesa-vulkan-drivers` without a GPU) to run render; `libx11-dev` (and the X/Wayland/GL headers SDL2 uses) for the viewer; ffmpeg only for recording.
- CMake builds the secorolab Orocos KDL fork from `third_party/orocos_kinematics_dynamics` (`MJ_KDL_OROCOS_KDL_DIR`); it never clones it; system `liborocos-kdl` is never used.
- `vcs import < mj_kdl_wrapper.repos` (vcstool, pip or apt) checks out the fork (branch `vereshchagin-driver-weighting`) and MuJoCo (tag `4.2.0`).
- `cmake/Versions.cmake` holds `MJ_KDL_MUJOCO_VERSION`, which must match the `.repos` tag (CMake validates `mjVERSION_HEADER`), the archives' sha256 and googletest; `scripts/update_mujoco_version.py` moves them together.
- MuJoCo's own providers find the assets: `libmujoco_filament` its materials (`../bin/assets` in the archive, `<libdir>/assets` installed), `studio::RegisterProviders()` the fonts in `assets/` next to `libmj_kdl_viewer`.
- The recorder renders on Vulkan (Filament's OpenGL opens an X display even offscreen); the window uses OpenGL.
- Always build with all flags and pass the tests before calling a task done:
  ```bash
  vcs import < mj_kdl_wrapper.repos
  cmake -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_TESTS=ON -DBUILD_DOCS=ON
  cmake --build build --parallel $(nproc)
  cmake --build build --target docs
  ctest --test-dir build --output-on-failure
  ```

## Tests

- All: `ctest --test-dir build --output-on-failure`.
- One binary: `./build/test/test_init`.
- `test_render` and `test_viewer` exist only when their components are built; the C++ examples (and their `ex_*_headless` tests) need the viewer.
- Tests load the bundled models from `assets/` (`MJ_KDL_ASSETS_DIR`) and self-skip only when one is missing there.

## Python bindings

- Package under `python/`, built by scikit-build-core (`pyproject.toml` sets `-DBUILD_PYTHON_BINDINGS=ON -DBUILD_TESTS=OFF -DBUILD_EXAMPLES=OFF`).
- A wheel build (`SKBUILD`) links the same release archive and builds render and viewer (`pyproject.toml` forces them ON); it bundles no MuJoCo library and loads the identical ones of the `mujoco` package (`$ORIGIN/../mujoco`), so the process holds one of each.
- Python views and records through the same C++ code: `mjk.Viewer` (`open(env, title)`, then `env.step()` and `viewer.pace()`) and `mjk.VideoRecorder` bind `mj_kdl::Viewer` and `mj_kdl::VideoRecorder`. Never add a second, Python-side UI: C++ and Python must not differ.
- Install: `vcs import < mj_kdl_wrapper.repos` then `uv pip install .` into `.venv` (`uv venv .venv --python 3.12`); tests: `.venv/bin/pytest -q python/tests`. Python >= 3.12 (CI tests 3.12 and 3.14, the default python3 of Ubuntu 24.04 and 26.04).
- `python/mj_kdl_wrapper/examples/ex_*.py` mirror `src/examples/ex_*.cpp`, run headless by default, take `--gui`, and end by themselves.
- The wheel maps only `mj_kdl_wrapper` -> `python/mj_kdl_wrapper`; CMake installs the repo-root `assets/` into it. Never map `assets/` in the wheel: the editable install would put the workspace `src/` on `sys.path`.
- Python examples and tests load models as `str(mjk.ASSETS_DIR / "kinova_gen3/gen3.xml")`; `ASSETS_DIR` is the packaged `assets/`.

## Formatting and linting

- `clang-format --style=file -i <file>` (the pre-commit hook runs it); `clang-tidy -p build <file>`.
- Column limit 100; indent 4, continuations 2; see `.clang-format` and `.clang-tidy`.

## Architecture

- Core: `include/mj_kdl_wrapper/mj_kdl_wrapper.hpp`, `src/mj_kdl_wrapper.cpp`. Render: `render.hpp`, `src/render.cpp`. Viewer: `viewer.hpp`, `src/viewer.cpp`, built on Studio's components (`studio/hal`, `studio/render`, `studio/ux`), never on `LaunchStudio`/`App`.
- Key types (namespace `mj_kdl`):
  - `Status`: returned by every call that can fail on its input; `if (!s)` then `s.error`.
  - `ModelInstance`: one MJCF composed straight into the scene under the namespace `<id>/` (never nested), mounted on `parent` (an `ElementRef` body, site or frame of an earlier instance; the worldbody when unset), pose, `CtrlModeSpec`s, `free`, contact exclusions.
  - `ElementRef`: an element as its own MJCF names it -- instance id, authored name, `ElementKind`; an empty instance names a scene element (stage, `SceneObject`, `SiteSpec`, `RobotSpec`) by its scene name. `resolve()` gives the scene name through the `SceneResolver` `build_scene()` fills (`env.resolver`).
  - `RobotSpec`: the older composition, kept: MJCF path, position, `quat` `[x, y, z, w]`, prefix, `CtrlModeSpec`s, `AttachmentSpec` chain; empty strings mean unset.
  - `AttachmentSpec`: attachment MJCF, attach body, pose, prefix, contact exclusions.
  - `SceneSpec`: robots, objects (`SceneObject`, MJCF-backed included), sites (`SiteSpec`, named in the scene), cameras (`CameraSpec`), instances, timestep, gravity, stage.
  - `Env`: owns `mjModel*`/`mjData*`, registered `Robot`s, `env.scene`, the reset hook, overlay geoms and `env.hooks` (`EnvHooks` of the components following it); never copied or moved.
  - `Robot`: derives from `RobotPorts`; holds the KDL chain, joint names and limits, F/T sensors; MuJoCo index maps are private (`_impl`).
  - `SceneState` (`env.scene`): joints, free bodies, wrenches and actuators outside any `Robot`, bound with `bind_scene_*()`.
  - `Viewer` (viewer): owned by the caller; `open_viewer(&viewer, &env)` runs a window thread that draws a copy of the state `step()` publishes; its actions reach the Env inside `poll()` (`EnvHooks::on_poll`), its forces and edited controls inside `step()` (`EnvHooks::on_step`). Keys are ImGuiKey codes.
  - `VideoRecorder` (render): Filament offscreen rendering to MP4 (`record_frame()`) or a buffer (`render_rgb()`), on a thread of its own, from a state snapshot.
- Conventions (units, frames, xyzw quaternions, F/T sign, what persists): `docs/conventions.md`.
- Usage flow: `init_env()` -> `init_robot_from_mjcf()` (by `ElementRef`, or by name and prefix) -> optional `open_viewer()` -> loop `update()`, write ports, `step()`, `pace_realtime()` -> `reset()` -> `cleanup()`.
- The core is single-threaded: only the thread that steps an Env touches it; the viewer and recorders work from copies (overlay calls are the thread-safe exception).
- `update(&env)`: reads `qpos`/`qvel`/`qfrc_actuator` into the measured ports and the F/T wrenches, writes the active mode's command to its actuators' `ctrl`, then samples and applies scene slots.
- Each control mode is an actuator group toggled through `opt.disableactuator` (`docs/howto/torque_control.md`).
- `step(&env)` is `mj_step2` then `mj_step1`, so frames and sensors after it describe the new state.
- `poll(&env)` opens a tick and returns `RunState` (`Run`, `Paused`, `Stopped`); the next `step()` takes that answer, and a `step()` without one polls itself (`docs/howto/loop_pacing.md`).
- `Env::on_state_edit`: the user replaced the state without a reset (viewer history, State panel).
- Reset by construction: each part's runtime state is one struct (`ForceTorqueReading`, `Scene*Reading`, `Scene*Command`) that `reset()` assigns afresh, via a `reset_part()` overload per part.
- Exception: `RobotPorts` is rewritten in place by `seed_ports()`, because callers hold pointers into it; a new port field needs a line there.
- New runtime state belongs in one of those structs.
- `build_scene()` starts from the stage MJCF (`SceneSpec::stage`; the bundled `assets/stage/default.xml`, compiled into the core, when empty; an empty world when `use_stage` is false), merges MJCF through `mjSpec` (objects, then robots, then instances in order), adds each site as soon as its body exists so a later instance can mount on it, then cameras.
- `scene_add_object` / `scene_remove_object` rebuild the model and re-resolve robots and scene slots; the viewer and recorders follow through `EnvHooks::on_rebuild`.
- Bundled `assets/` (the only models used): Gen3 with armature, 2F-85 (ctrl is the driver angle 0..0.82 rad; the tool body is its root `base_mount`: `g_base_mount` with the `g_` attachment prefix), table, cabinet, mug, cube, towel (cloth flex, needs the discrete integrator), door latch, F/T sensor.
- C++ examples and tests resolve them with `mj_kdl_examples::asset()` / `find_asset()` (`src/examples/example_paths.hpp`) from the source `assets/`; nothing is fetched.
- `cmake --install` copies `assets/` and the two model licenses into `~/.cache/mj_kdl_wrapper/assets` (skipped for wheels); motion-spec's generated controllers read them there.

## Branching

- Work on `dev` or a feature branch off it; PRs into `dev` may squash.
- `main` is protected (admins included): no direct push, no force-push or deletion; merging needs a PR with `build`, `test`, `docs`, `bindings (3.12/3.14)` and `colcon (jazzy/lyrical)` passing (the bindings checks follow the default Python of Ubuntu 24.04 and 26.04; the protection rule must follow). `deploy-docs` only runs on releases and is not required.

## Versioning and releases

- `MJ_KDL_VERSION` in `cmake/Versions.cmake` is the only version: `project(VERSION)`, the CMake package config, `mj_kdl_wrapper.pc` and `pyproject.toml` (scikit-build-core regex provider) read it.
- `mj_kdl::version()` (Python `mjk.version()`, the viewer's Help menu) is generated at each build by `cmake/BuildVersion.cmake`: `X.Y.Z` from the `vX.Y.Z` tag or a source package, else `X.Y.Z-dev+<commit>[.dirty]`; `mj_kdl_wrapper.__version__` is always the package's `X.Y.Z`.
- MuJoCo's semantics (its `VERSIONING.md`), `X.Y.Z`:
  - `X`: breaking changes and/or significant new features; 1.0 is the first;
  - `Y`: breaking changes, possibly new features;
  - `Z`: new features or bug fixes, API- and ABI-compatible -- unlike MuJoCo, no ABI break, since `SameMinorVersion` lets a build pick up a new `Z` without recompiling.
- The CMake package matches within `X.Y` (`SameMinorVersion`).
- `MJ_KDL_VERSION_HEADER` (generated `mj_kdl_wrapper/version.hpp`, from `cmake/version.hpp.in`) is `X * 1000000 + Y * 1000 + Z`, MuJoCo's encoding; `mj_kdl::version_number()` (Python `mjk.version_number()`) returns the library's, so a mismatch shows headers and library from different releases.
- `dev` always carries the next version, never the last released one.
- Cutting `vX.Y.Z`:
  - check `MJ_KDL_VERSION` already reads `X.Y.Z`;
  - open a PR `dev` -> `main` with all required checks passing;
  - merge it with a merge commit (`gh pr merge --merge`), never squash, so `dev` can fast-forward afterwards;
  - on `main`, fast-forward, `git tag -a vX.Y.Z`, push the tag; never tag `dev`;
  - publish the GitHub release for the tag, which deploys the docs to <https://mj-kdl-wrapper.vamsi.sh/>;
  - fast-forward `dev` to `main`, bump `MJ_KDL_VERSION` to the next patch, commit on `dev`.
- If `dev` cannot fast-forward to `main`, something landed on `main` outside the release PR: find out what before resolving.

## Code style

- `/** ... */` for Doxygen comments on public declarations in the header.
- `//` for single-line comments, standalone or trailing.
- `/* ... */` only for multi-line block comments in the implementation.
- No border lines (`//---`, `// ===`, `// ***`).
- ASCII only in comments and string literals: `->`, `<-`, `<->`, `-`, `...` instead of arrows, dashes or ellipses.
