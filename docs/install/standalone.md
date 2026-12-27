# Standalone Installation Guide

Full reference for building and installing `mj_kdl_wrapper` without ROS, as a
plain CMake C++ library and/or a Python package. For ROS 2 / colcon, see the
[ROS 2 Installation Guide](ros2.md).

Instructions target Ubuntu/Debian. CMake checks `mjVERSION_HEADER` and stops if
`MJ_KDL_MUJOCO_DIR` points at an unsupported MuJoCo release.

## Contents

- [Dependency versions](#dependency-versions)
- [System packages](#system-packages)
- [C++ (CMake)](#c-cmake)
  - [Default build](#default-build)
  - [Install](#install)
  - [Where the dependencies come from](#where-the-dependencies-come-from)
  - [One shared KDL across several projects](#one-shared-kdl-across-several-projects)
- [Python](#python)
- [Generate documentation](#generate-documentation)
- [All CMake options](#all-cmake-options)

## Dependency versions

| Dependency | Version / source | Notes |
|------------|------------------|-------|
| MuJoCo | `4.2.0`, `MJ_KDL_MUJOCO_VERSION` in `cmake/Versions.cmake`, tag in `mj_kdl_wrapper.repos` | The release archive, downloaded by CMake (sha256 pinned; Linux x86_64 and aarch64); render and the viewer also compile sources of the tag. The wheel depends on `mujoco==4.2.0` |
| Orocos KDL | secorolab fork, branch `vereshchagin-driver-weighting`, from `mj_kdl_wrapper.repos` | Built from source; system `liborocos-kdl` is not used |
| vcstool | any | Checks out the KDL fork and MuJoCo's source (`vcs import < mj_kdl_wrapper.repos`) |
| CMake | `>=3.19` | Required to configure the C++ build |
| C++ compiler | C++20-capable | `CMAKE_CXX_STANDARD` is set to 20 |
| Python | `>=3.12` | Required for the Python package (the default python3 of Ubuntu 24.04) |
| scikit-build-core | `>=0.11.2` | Python build backend |
| pybind11 | `>=2.13` | Python binding build dependency |

## System packages

```bash
sudo apt update
sudo apt install \
  cmake g++ git python3-dev python3-pip python3-venv vcstool \
  libeigen3-dev ffmpeg doxygen \
  libvulkan1 mesa-vulkan-drivers \
  libegl-dev libgl1-mesa-dev libwayland-dev libxkbcommon-dev \
  libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev
```

`doxygen` is only needed for the docs target; `python3-dev`/`python3-venv` only
for the Python package; `ffmpeg` only for recording. The render library needs nothing to build
and a Vulkan driver to run: the GPU's, or `mesa-vulkan-drivers` on a machine without one. The
last two lines are the headers SDL2 builds the viewer's window with; without them `AUTO` leaves
the viewer out, and the Python package, which always builds it, fails.
`vcstool` is also on PyPI (`pip install vcstool`); ROS apt sources name it `python3-vcstool`.

## C++ (CMake)

A standard CMake project. The default build is self-contained: it downloads the MuJoCo release
and builds the Orocos KDL fork that `vcs import` checked out; the robot models ship in `assets/`.
No system MuJoCo or KDL is ever used.

It makes up to three libraries:

| Target | Header | What |
|--------|--------|------|
| `mj_kdl_wrapper::mj_kdl_wrapper` | `mj_kdl_wrapper.hpp` | the core: MuJoCo + KDL, no GL or window |
| `mj_kdl_wrapper::render` | `render.hpp` | `VideoRecorder`: offscreen rendering with MuJoCo's Filament renderer, MP4 through ffmpeg (`MJ_KDL_WITH_RENDER`) |
| `mj_kdl_wrapper::viewer` | `viewer.hpp` | `Viewer`: a MuJoCo Studio window (`MJ_KDL_WITH_VIEWER`, needs render) |

### Default build

```bash
git clone https://github.com/vamsikalagaturu/mj_kdl_wrapper.git
cd mj_kdl_wrapper

# check out the KDL fork and MuJoCo's source into third_party/
vcs import < mj_kdl_wrapper.repos

# configure
cmake -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo

# compile
cmake --build build --parallel $(nproc)

# run the test suite
ctest --test-dir build --output-on-failure
```

What happens during configure/build:

- **MuJoCo** is the 4.2.0 release archive, downloaded into `build/_deps/mujoco_release-src`:
  `libmujoco`, the Filament renderer `libmujoco_filament`, headers, plugins and materials. Nothing
  of MuJoCo itself is compiled, and no system paths are searched.
- **render / viewer** compile the C++ renderer and Studio components the archive leaves out, from
  `MJ_KDL_MUJOCO_DIR` (default `third_party/mujoco`, tag `4.2.0`, where `vcs import` puts it), plus,
  for the viewer, ImGui, ImPlot, SDL2 and libwebp, downloaded at the versions that MuJoCo pins.
  Configure stops when the checkout is missing or its `mjVERSION_HEADER` is not 4.2.0. They are
  built when `MJ_KDL_WITH_RENDER` / `MJ_KDL_WITH_VIEWER` allow it (`AUTO`: render always, the
  viewer when X11 is found); configure prints `render : ON|OFF` and
  `viewer : ON|OFF`.
- **Orocos KDL** (the secorolab fork) is built from `MJ_KDL_OROCOS_KDL_DIR` (default
  `third_party/orocos_kinematics_dynamics`, where `vcs import` puts it) via
  `ExternalProject` into `build/orocos_kdl_install`. CMake never clones it; configure stops
  when the checkout is missing. `vcs pull third_party` updates it.
- **Robot models** (Gen3, Robotiq gripper, table, mug, ...) ship in `assets/`. The C++
  examples and tests load them from there via `example_paths.hpp`; tests self-skip when one
  is missing.

### Install

```bash
# choose the prefix at configure time
cmake -B build -DCMAKE_INSTALL_PREFIX="$HOME/ws"
cmake --build build --parallel $(nproc)
cmake --install build
```

The install is self-contained. Alongside `libmj_kdl_wrapper.so`, the render and viewer
libraries when built, their headers, and the `mj_kdl_wrapper` CMake package config, MuJoCo and
the built Orocos KDL fork are installed into the same prefix:

```
<prefix>/lib/libmj_kdl_wrapper.so
<prefix>/lib/libmj_kdl_render.so             # with render
<prefix>/lib/libmj_kdl_viewer.so             # with the viewer
<prefix>/lib/libmujoco.so*
<prefix>/lib/libmujoco_filament.so           # with render
<prefix>/lib/mujoco_plugin/...
<prefix>/lib/assets/...                      # Filament materials, Studio fonts (with render)
<prefix>/lib/liborocos-kdl.so*
<prefix>/include/mj_kdl_wrapper/...
<prefix>/include/mujoco/...
<prefix>/include/kdl/...
<prefix>/lib/cmake/mj_kdl_wrapper/...
<prefix>/lib/pkgconfig/mj_kdl_wrapper.pc
<prefix>/lib/pkgconfig/orocos-kdl.pc
<prefix>/share/orocos_kdl/cmake/...
<prefix>/share/doc/mj_kdl_wrapper/...        # LICENSE, NOTICE and third-party licenses
```

The wrapper is rpath'd to `$ORIGIN` as a `DT_RPATH`, not a `DT_RUNPATH`, so it loads the
co-installed MuJoCo and KDL without a build tree, and an `LD_LIBRARY_PATH` holding a system
`liborocos-kdl` cannot swap it out. Consumers:

```cmake
find_package(mj_kdl_wrapper REQUIRED)              # pulls KDL in transitively
target_link_libraries(my_app mj_kdl_wrapper::mj_kdl_wrapper)
# the optional libraries are components:
find_package(mj_kdl_wrapper REQUIRED COMPONENTS render viewer)
target_link_libraries(my_app mj_kdl_wrapper::viewer)   # brings render and the core
# or use KDL directly:
find_package(orocos_kdl REQUIRED)
target_link_libraries(my_app orocos-kdl)
```

A requested version matches only within its minor version: `find_package(mj_kdl_wrapper 0.3)`
does not accept `0.4.x`. The exported target carries `-Wl,--disable-new-dtags`, so a consumer
executable gets a `DT_RPATH` too.

Without CMake, use pkg-config; it covers the core library only. `mj_kdl_wrapper.pc` requires
`orocos-kdl`, which the bundled fork installs next to it, links `-lmujoco` from the same
library directory and carries the rpath (`DT_RPATH`) to it:

```bash
export PKG_CONFIG_PATH="$HOME/ws/lib/pkgconfig"
g++ -std=c++20 my_app.cpp -o my_app $(pkg-config --cflags --libs mj_kdl_wrapper)
```

With a KDL consumed from elsewhere (`MJ_KDL_OROCOS_KDL_INSTALL_DIR` or
`MJ_KDL_OROCOS_KDL_FROM_PACKAGE`), that KDL's `lib/pkgconfig` must be on `PKG_CONFIG_PATH`
as well (a colcon overlay puts it there); the rpath to its library directory is in
`mj_kdl_wrapper.pc`.

A consumer wanting MuJoCo without KDL links `mujoco::mujoco`, which the config recreates for
the copy installed in the prefix:

```cmake
find_package(mj_kdl_wrapper REQUIRED)
target_link_libraries(my_app mujoco::mujoco)       # MuJoCo alone
```

`MJ_KDL_MUJOCO_VERSION` is set alongside it.

Set `-DMJ_KDL_INSTALL_BUNDLED_KDL=OFF` to keep KDL out of a shared prefix such as
`/usr/local`, where it could shadow a distro KDL - but then the install is no
longer self-contained: the library has no rpath to any KDL, so the loader takes the first
`liborocos-kdl` it finds, possibly a system one without the fork's solvers. Configure warns.
To share one KDL, prefer [One shared KDL across several projects](#one-shared-kdl-across-several-projects).

### Where the dependencies come from

Each dependency has a default source, or can point at something you already have:

| To... | Set |
|-------|-----|
| Use a MuJoCo 4.2.0 source checkout from elsewhere | `-DMJ_KDL_MUJOCO_DIR=~/src/mujoco` |
| Use an unpacked MuJoCo 4.2.0 release instead of downloading it | `-DFETCHCONTENT_SOURCE_DIR_MUJOCO_RELEASE=~/mujoco-4.2.0` |
| Download MuJoCo and the viewer's libraries once for several build directories | `-DFETCHCONTENT_BASE_DIR=~/.cache/mj_kdl_wrapper/deps` in each |
| Build the core only | `-DMJ_KDL_WITH_RENDER=OFF -DMJ_KDL_WITH_VIEWER=OFF` |
| Build a KDL fork checkout from elsewhere | `-DMJ_KDL_OROCOS_KDL_DIR=~/src/orocos_kinematics_dynamics` |
| Build a different KDL branch/tag | check it out in `third_party/orocos_kinematics_dynamics` |
| Reuse a prebuilt KDL by prefix | `-DMJ_KDL_OROCOS_KDL_INSTALL_DIR=$HOME/ws` |
| Consume KDL via its CMake package | `-DMJ_KDL_OROCOS_KDL_FROM_PACKAGE=ON` |
| Keep bundled KDL out of the install prefix | `-DMJ_KDL_INSTALL_BUNDLED_KDL=OFF` |
| Choose build / install locations | `cmake -B <build-dir> -DCMAKE_INSTALL_PREFIX=<prefix>` |

KDL precedence when more than one is set: `MJ_KDL_OROCOS_KDL_FROM_PACKAGE` >
`MJ_KDL_OROCOS_KDL_INSTALL_DIR` > the in-tree build (`MJ_KDL_OROCOS_KDL_DIR`).

### One shared KDL across several projects

The default build bundles a private KDL, which is correct for a single project.
When several projects need KDL, build the fork once into a shared prefix and point
all of them at it, so exactly one `liborocos-kdl` exists (no duplicate copies or
rebuilds):

```bash
# 1. Build the fork once into the shared prefix
cmake -S <kdl-src>/orocos_kdl -B build/orocos_kdl \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_INSTALL_PREFIX=$HOME/ws
cmake --build build/orocos_kdl --parallel $(nproc)
cmake --install build/orocos_kdl

# 2. Build the wrapper (and any sibling) against that shared KDL
cmake -B build -DCMAKE_INSTALL_PREFIX=$HOME/ws \
  -DMJ_KDL_OROCOS_KDL_INSTALL_DIR=$HOME/ws
cmake --build build --parallel $(nproc)
cmake --install build
```

`MJ_KDL_OROCOS_KDL_FROM_PACKAGE=ON` is the equivalent when the shared KDL is on
`CMAKE_PREFIX_PATH` as a CMake package rather than a known prefix - this is how
the [ROS 2 workflow](ros2.md) shares one KDL across a colcon overlay.

## Python

`pip install` builds the extension with the core, render and viewer libraries and bundles the
secorolab Orocos KDL fork and PyKDL, so Python gets the same viewer (`mjk.Viewer`) and
recorder (`mjk.VideoRecorder`) as C++. It builds as the C++ libraries do, so it needs
`vcs import < mj_kdl_wrapper.repos` and the viewer's apt headers first. The wheel depends on
`mujoco==4.2.0` and loads that package's `libmujoco`, Filament renderer and plugins, the same
files as in the release archive, so a process holds one of each; MP4 recording needs ffmpeg on
`PATH`. The build is isolated - it does not reuse any C++ build tree. Python >= 3.12.

PyKDL is bundled inside the wheel as a top-level extension module. It imports as
`PyKDL` but does not appear as a separate package in `pip list` / `uv pip list`.

```bash
git clone https://github.com/vamsikalagaturu/mj_kdl_wrapper.git
cd mj_kdl_wrapper
vcs import < mj_kdl_wrapper.repos
uv venv .venv --python 3.12
uv pip install .
```

Verify:

```bash
python -c "import PyKDL, mujoco, mj_kdl_wrapper as mjk; print(mujoco.mj_versionString(), mjk.__mujoco_version__)"
```

### Python build options

All optional, passed via scikit-build-core:

| To... | Add |
|-------|-----|
| Editable install (dev), auto-rebuild on import | `uv pip install -e . --config-settings=editable.rebuild=true` |
| Put the build dir outside the source tree | `--config-settings=build-dir=/path/build_py/{wheel_tag}` |
| Build KDL from an existing checkout | `--config-settings=cmake.define.MJ_KDL_OROCOS_KDL_DIR=/path` |
| Reuse a prebuilt KDL+PyKDL prefix (skip bundling) | `--config-settings=cmake.define.MJ_KDL_OROCOS_KDL_INSTALL_DIR=/prefix` |

The shared-KDL option needs a prefix that also ships `PyKDL`; a C++-only install
prefix has KDL but no `PyKDL`, so the default (bundle) is right for standalone use.

### Models and examples

The wheel ships the `assets/` models (`mj_kdl_wrapper.ASSETS_DIR`) and the examples
(`mj_kdl_wrapper.examples`), which load the models from there:

```bash
python -m mj_kdl_wrapper.examples.ex_gravity_comp
```

Model paths and other model sources are documented in the
[Python Bindings API Guide](../api/python.md).

## Generate documentation

```bash
cmake -B build -DBUILD_DOCS=ON
cmake --build build --target docs
```

Open `build/docs/html/index.html`. The docs include the C++ headers, C++
examples, Markdown guides, Python stubs, and Python examples, and link KDL types
locally via a `kdl.tag` generated from the KDL the wrapper uses (the docs target builds
the fork first when it is the bundled one). Requires `doxygen` 1.9.8 or newer.

## All CMake options

Paths / sources:

| Flag | Default | Description |
|------|---------|-------------|
| `MJ_KDL_MUJOCO_DIR` | `third_party/mujoco` | MuJoCo source checkout (`vcs import < mj_kdl_wrapper.repos`) that render and the viewer compile parts of; the core needs none |
| `FETCHCONTENT_SOURCE_DIR_MUJOCO_RELEASE` | (empty) | An unpacked MuJoCo release archive to use instead of the download |
| `MJ_KDL_OROCOS_KDL_DIR` | `third_party/orocos_kinematics_dynamics` | Fork source checkout (`vcs import < mj_kdl_wrapper.repos`), built in place |
| `MJ_KDL_OROCOS_KDL_INSTALL_DIR` | (empty) | Pre-installed Orocos KDL prefix to consume (skips building and bundling the fork) |
| `MJ_KDL_OROCOS_KDL_FROM_PACKAGE` | `OFF` | Consume Orocos KDL via `find_package(orocos_kdl)` on `CMAKE_PREFIX_PATH`; skips building and bundling the fork |

Build toggles:

| Flag | Default | Description |
|------|---------|-------------|
| `MJ_KDL_WITH_RENDER` | `AUTO` | Build `mj_kdl_wrapper::render` (`VideoRecorder`, Filament offscreen rendering): `AUTO` and `ON` build it, `OFF` does not; `ON` in a wheel build |
| `MJ_KDL_WITH_VIEWER` | `AUTO` | Build `mj_kdl_wrapper::viewer` (MuJoCo Studio window): `AUTO` when X11 is found and render is built, `ON` requires both, `OFF` never; `ON` in a wheel build |
| `BUILD_EXAMPLES` | `ON` | Build the `src/examples/ex_*` programs; only with the viewer |
| `BUILD_TESTS` | `ON` | Build and register GoogleTest tests with CTest |
| `BUILD_DOCS` | `OFF` | Generate Doxygen HTML docs (`cmake --build build --target docs`) |
| `BUILD_PYTHON_BINDINGS` | `OFF` | Build the pybind11 extension (driven by the Python build) |
| `MJ_KDL_INSTALL_CPP_PACKAGE` | `ON` (`OFF` under scikit-build) | Install the C++ library, headers, CMake package config and `mj_kdl_wrapper.pc` |
| `MJ_KDL_INSTALL_BUNDLED_KDL` | `ON` | Install the built Orocos KDL fork into the prefix so the install is self-contained; `OFF` leaves the library without a path to KDL (configure warns). No effect with `MJ_KDL_OROCOS_KDL_INSTALL_DIR` / `MJ_KDL_OROCOS_KDL_FROM_PACKAGE` |
| `MJ_KDL_WITH_ROS` | `AUTO` | Build `mj_kdl_wrapper::camera_ros` (publishes a rendered camera as `sensor_msgs/Image` + `CameraInfo`): `AUTO` when `rclcpp` and `sensor_msgs` are found, `ON` requires them, `OFF` never |
